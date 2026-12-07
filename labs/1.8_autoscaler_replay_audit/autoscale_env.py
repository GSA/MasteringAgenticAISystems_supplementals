"""
Chapter 1.8 Lab: the provided code. Read it; you do not need to edit it.

A small, deterministic teaching model of an LLM agent deployment: a four-hour
deadline-day traffic trace, the metrics each pod would report at a given load,
the launch manifests, the audit rules already written for you, the replay loop,
the reports, and the optional model reviewer.

The metric formulas are made up to behave like an LLM service whose bottleneck
is the GPU. They are not NVIDIA NIM telemetry. All data is synthetic.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

TICK_S = 60  # the replay makes one scaling decision per minute
POD_RPS = 50  # requests per second one ready pod can serve
POD_HOURLY_USD = 6.0
READY_DELAY_TICKS = 3  # a new pod loads its model for 3 minutes
BREACH_MILLI = 1000  # queue ratio above this: users wait longer than compute

Q = "nim_queue_to_compute_ratio_milliunits"
G = "nim_gpu_utilization_percent"
R = "http_requests_per_second"
C = "cpu"

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
VARIANTS = ("static_peak", "cpu_only", "gpu_only", "symmetric", "reference", "draft")

# Kubernetes' default scaling behavior, with 60-second periods to match the tick.
DEFAULT_BEHAVIOR: dict = {
    "scaleUp": {
        "stabilizationWindowSeconds": 0,
        "selectPolicy": "Max",
        "policies": [
            {"type": "Percent", "value": 100, "periodSeconds": 60},
            {"type": "Pods", "value": 4, "periodSeconds": 60},
        ],
    },
    "scaleDown": {
        "stabilizationWindowSeconds": 300,
        "selectPolicy": "Max",
        "policies": [{"type": "Percent", "value": 100, "periodSeconds": 60}],
    },
}


@dataclass(frozen=True)
class AuditContext:
    """Facts about this launch that the manifest does not state."""

    model_load_s: int = 180
    pod_hourly_usd: float = POD_HOURLY_USD
    monthly_budget_usd: float = 90000.0
    hours_per_month: int = 720


DEFAULT_CONTEXT = AuditContext()


@dataclass(frozen=True)
class Finding:
    """One broken audit rule."""

    rule: str  # "R1" to "R8"
    name: str  # RULES[rule][0]
    target: str  # the object (and container) at fault
    message: str


RULES: dict[str, tuple[str, str]] = {
    "R1": (
        "LIVENESS_STARTUP",
        "livenessProbe initialDelaySeconds + periodSeconds x failureThreshold "
        "(defaults 0, 10, 3) is at least the model load time",
    ),
    "R2": (
        "READINESS_FASTER",
        "a readinessProbe exists, and its initialDelaySeconds and periodSeconds "
        "are each no larger than the livenessProbe's (defaults 0, 10)",
    ),
    "R3": ("RESOURCES_MATCH", "each container's resource requests equal its limits"),
    "R4": ("MIN_REPLICAS_HA", "the autoscaler's minReplicas (default 1) is at least 2"),
    "R5": (
        "MAX_REPLICAS_BUDGET",
        "maxReplicas x pod hourly price x hours per month fits the monthly budget",
    ),
    "R6": (
        "QUEUE_METRIC",
        "the autoscaler scales on a Pods metric named *queue_to_compute*",
    ),
    "R7": (
        "ASYMMETRIC_BEHAVIOR",
        "the scaleDown stabilization window (default 300 s) is longer than the "
        "scaleUp window (default 0 s)",
    ),
    "R8": ("STATELESS_ROUTING", 'the Service\'s sessionAffinity is "None"'),
}


def traffic_trace() -> list[int]:
    """Requests per second for each of 240 minutes of deadline day."""
    trace = []
    for t in range(240):
        if t < 50:  # quiet morning
            rps = 60
        elif t < 60:  # offices open
            rps = 60 + 18 * (t - 49)
        elif t < 120:  # business hours: a swing every 3 minutes
            rps = 240 if ((t - 60) // 3) % 2 == 0 else 160
        elif t < 130:  # the deadline spike
            rps = 200 + 56 * (t - 119)
        elif t < 190:  # plateau
            rps = 760
        elif t < 220:  # wind-down
            rps = 760 - 22 * (t - 189)
        else:
            rps = 100
        trace.append(rps)
    return trace


def observe(lam: float, ready: int) -> dict[str, float]:
    """The per-pod metrics when `ready` pods share `lam` requests per second."""
    if ready == 0:
        return {Q: 1800, G: 97, R: float(lam), C: 45}
    rho = lam / (ready * POD_RPS)  # load as a share of capacity
    queued = min(rho, 0.9)
    return {
        Q: round(200 * queued / (1 - queued)),  # 800 at 80% load, at most 1800
        G: round(min(97.0, 94 * rho)),
        R: round(lam / ready, 1),
        C: round(20 + 25 * min(rho, 1.0)),  # never above 45: the GPU is the limit
    }


def load_manifest(path: Union[str, Path]) -> list[dict]:
    """The objects in a JSON `kind: List` manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "List":
        raise ValueError(f"{path}: expected a JSON object with kind List")
    return data["items"]


def find(objects: list[dict], kind: str) -> Optional[dict]:
    """The first object of this kind, or None."""
    return next((obj for obj in objects if obj.get("kind") == kind), None)


def _must(objects: list[dict], kind: str) -> dict:
    obj = find(objects, kind)
    if obj is None:
        raise ValueError(f"the manifest has no {kind}")
    return obj


def policy_from_hpa(hpa: dict) -> tuple[int, int, list[tuple[str, float]], dict]:
    """(minReplicas, maxReplicas, [(metric, target)], behavior) from an HPA."""
    spec = hpa["spec"]
    targets = []
    for metric in spec.get("metrics", []):
        if metric["type"] == "Pods":
            pods = metric["pods"]
            target = float(pods["target"]["averageValue"])
            targets.append((pods["metric"]["name"], target))
        elif metric["type"] == "Resource":
            resource = metric["resource"]
            target = float(resource["target"]["averageUtilization"])
            targets.append((resource["name"], target))
        else:
            raise ValueError(f"unsupported metric type {metric['type']!r}")
    given = spec.get("behavior", {})
    behavior = {
        side: copy.deepcopy({**default, **given.get(side, {})})
        for side, default in DEFAULT_BEHAVIOR.items()
    }
    return spec.get("minReplicas", 1), spec["maxReplicas"], targets, behavior


def variant(name: str) -> list[dict]:
    """A fresh copy of one of the six configurations in VARIANTS."""
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; choose from {VARIANTS}")
    if name == "draft":
        return load_manifest(MANIFEST_DIR / "draft.json")
    objects = load_manifest(MANIFEST_DIR / "reference.json")
    deployment = _must(objects, "Deployment")["spec"]
    hpa = _must(objects, "HorizontalPodAutoscaler")["spec"]
    if name == "static_peak":
        deployment["replicas"] = hpa["minReplicas"] = hpa["maxReplicas"]
    elif name == "cpu_only":
        target = {"type": "Utilization", "averageUtilization": 75}
        hpa["metrics"] = [
            {"type": "Resource", "resource": {"name": C, "target": target}}
        ]
    elif name == "gpu_only":
        hpa["metrics"] = [m for m in hpa["metrics"] if m["pods"]["metric"]["name"] == G]
    elif name == "symmetric":
        hpa["behavior"]["scaleUp"]["stabilizationWindowSeconds"] = 0
        hpa["behavior"]["scaleDown"] = copy.deepcopy(DEFAULT_BEHAVIOR["scaleDown"])
        hpa["behavior"]["scaleDown"]["stabilizationWindowSeconds"] = 0
    return objects


def _finding(rule: str, target: str, message: str) -> Finding:
    return Finding(rule, RULES[rule][0], target, message)


def provided_checks(objects: list[dict]) -> list[Finding]:
    """Rules R2, R3, and R8. You write the other five in audit()."""
    deployment = _must(objects, "Deployment")
    findings = []
    for box in deployment["spec"]["template"]["spec"]["containers"]:
        target = f"Deployment/{deployment['metadata']['name']} container {box['name']}"
        live = box.get("livenessProbe")
        ready = box.get("readinessProbe")
        if ready is None:
            findings.append(_finding("R2", target, "there is no readinessProbe"))
        elif live is not None:
            slower = [
                key
                for key, default in (("initialDelaySeconds", 0), ("periodSeconds", 10))
                if ready.get(key, default) > live.get(key, default)
            ]
            if slower:
                message = f"readiness is slower than liveness on {', '.join(slower)}"
                findings.append(_finding("R2", target, message))
        resources = box.get("resources", {})
        limits = resources.get("limits", {})
        # Kubernetes copies a limit into a request that was left out.
        requests = {**limits, **resources.get("requests", {})}
        differ = [
            f"{key} (request {value}, limit {limits.get(key, 'none')})"
            for key, value in requests.items()
            if value != limits.get(key)
        ]
        if not limits:
            findings.append(_finding("R3", target, "no resource limits are declared"))
        elif differ:
            message = f"requests differ from limits: {', '.join(differ)}"
            findings.append(_finding("R3", target, message))
    service = find(objects, "Service")
    if service is not None:
        affinity = service["spec"].get("sessionAffinity", "None")
        if affinity != "None":
            target = f"Service/{service['metadata']['name']}"
            message = f"sessionAffinity is {affinity}: users stick to one pod"
            findings.append(_finding("R8", target, message))
    return findings


# --- The replay loop and the reports ------------------------------------------
SHORT = {Q: "queue", G: "gpu", R: "rate", C: "cpu"}
COLUMNS = (
    "policy",
    "audit findings",
    "breach min",
    "pod-minutes",
    "pod-hours",
    "cost $",
    "scale events",
    "reversals",
    "peak pods",
)


def replay(  # pylint: disable=too-many-locals
    objects: list[dict],
    desired_fn: Callable,
    next_fn: Callable,
    trace: Optional[list[int]] = None,
) -> dict:
    """Run a manifest minute by minute with your two autoscaler functions."""
    deployment = _must(objects, "Deployment")
    hpa = _must(objects, "HorizontalPodAutoscaler")
    min_r, max_r, targets, behavior = policy_from_hpa(hpa)
    # Each pod is the minute it started; the first ones are ready at minute 0.
    pods = [-READY_DELAY_TICKS] * deployment["spec"]["replicas"]
    history: list[int] = []
    rows = []
    breaches = pod_minutes = events = reversals = last = 0
    peak = len(pods)
    for t, rps in enumerate(traffic_trace() if trace is None else trace):
        total = len(pods)
        ready = sum(t - started >= READY_DELAY_TICKS for started in pods)
        seen = observe(rps, ready)
        breaches += seen[Q] > BREACH_MILLI
        pod_minutes += total
        if min_r == max_r:  # static capacity: no autoscaler decision to make
            desired, driver, new = total, "fixed", total
        else:
            desired, driver = desired_fn(ready, total, seen, targets, min_r, max_r)
            history.append(desired)
            new = next_fn(total, history, behavior, min_r, max_r)
        metrics = (seen[Q], seen[G], seen[R], seen[C])
        rows.append((t, rps, ready, total, *metrics, desired, driver, new))
        if new != total:
            direction = 1 if new > total else -1
            events += 1
            reversals += last == -direction
            last = direction
            # Add pods that start now, or keep the oldest: newest go first.
            pods = sorted(pods + [t] * (new - total))[:new]
            peak = max(peak, new)
    return {
        "breach_minutes": breaches,
        "pod_minutes": pod_minutes,
        "pod_hours": pod_minutes / 60,
        "cost_usd": round(pod_minutes * POD_HOURLY_USD / 60, 2),
        "scale_events": events,
        "reversals": reversals,
        "peak_pods": peak,
        "rows": rows,
    }


def show_trace() -> None:
    """Demand every 10 minutes, and the pods needed to stay at 80% load."""
    print("| minute | requests per second | pods needed at 80% load |")
    print("|---|---|---|")
    for t, rps in list(enumerate(traffic_trace()))[::10]:
        print(f"| {t:>6} | {rps:>19} | {math.ceil(rps / (0.8 * POD_RPS)):>23} |")


def print_summary(result: dict) -> None:
    """The totals of one replay."""
    print(f"breach minutes (queue ratio > {BREACH_MILLI}): {result['breach_minutes']}")
    print(f"pod-hours: {result['pod_hours']:.2f}   cost: ${result['cost_usd']:.2f}")
    print(
        f"scale events: {result['scale_events']}   reversals: {result['reversals']}"
        f"   peak pods: {result['peak_pods']}"
    )


def print_ticks(result: dict, lo: int, hi: int) -> None:
    """Minutes lo to hi - 1 of a replay, one decision per line."""
    print("minute  rps ready total queue gpu rate cpu desired driver        next")
    for row in result["rows"][lo:hi]:
        t, rps, ready, total, queue, gpu, rate, cpu, desired, driver, new = row
        print(
            f"{t:>6} {rps:>4} {ready:>5} {total:>5} {queue:>5} {gpu:>3} {rate:>4} "
            f"{cpu:>3} {desired:>7} {SHORT.get(driver, driver):<13} {new:>4}"
        )


def compare_table(audit_fn: Callable, simulate_fn: Callable) -> list[dict]:
    """Audit and replay all six configurations; print one table row for each."""
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    table, pending = [], set()
    for name in VARIANTS:
        row: dict[str, Any] = dict.fromkeys(COLUMNS, "-")
        row["policy"] = name
        try:
            ids = [f.rule for f in audit_fn(variant(name))]
            one = f" ({ids[0]})" if len(ids) == 1 else ""
            row["audit findings"] = f"{len(ids)}{one}"
        except NotImplementedError as exc:
            pending.add(str(exc))
        try:
            result = simulate_fn(variant(name))
            values = (
                result["breach_minutes"],
                result["pod_minutes"],
                f"{result['pod_hours']:.2f}",
                f"{result['cost_usd']:.2f}",
                result["scale_events"],
                result["reversals"],
                result["peak_pods"],
            )
            row.update(zip(COLUMNS[2:], values))
        except NotImplementedError as exc:
            pending.add(str(exc))
        print("| " + " | ".join(str(row[c]) for c in COLUMNS) + " |")
        table.append(row)
    for todo in sorted(pending):
        print(f"{todo} not done yet: cells that need it show -")
    return table


# --- The optional second reviewer (a model) -----------------------------------
REVIEW_RETRIES = 2  # JSON repair attempts, so one review costs at most 3 calls
REVIEW_SCHEMA = {
    "type": "array",
    "maxItems": 8,
    "items": {
        "type": "object",
        "required": ["rule", "reason"],
        "properties": {
            "rule": {"type": "string", "enum": list(RULES)},
            "reason": {"type": "string"},
        },
    },
}


def second_review(llm: Any, objects: list[dict]) -> list[dict]:
    """Ask a model which audit rules the manifest breaks (1 to 3 calls)."""
    catalog = "\n".join(
        f"{rule} {name}: {text}" for rule, (name, text) in RULES.items()
    )
    ctx = DEFAULT_CONTEXT
    prompt = (
        "You review a Kubernetes launch manifest for an LLM agent. List only the "
        "rules it breaks, each with a one-sentence reason. Reply [] if none.\n\n"
        f"Rules (each states what must be true):\n{catalog}\n\n"
        f"Context: the model takes {ctx.model_load_s} s to load; a pod costs "
        f"${ctx.pod_hourly_usd:.2f} an hour; the monthly budget is "
        f"${ctx.monthly_budget_usd:,.0f} for {ctx.hours_per_month} hours.\n\n"
        f"Manifest:\n{json.dumps(objects)}"
    )
    return llm.generate_json(prompt, REVIEW_SCHEMA, retries=REVIEW_RETRIES)


def agreement(findings: list[Finding], review: list[dict]) -> dict:
    """Compare the model's review with the code audit, rule by rule."""
    code = {f.rule for f in findings}
    model = {item["rule"] for item in review}
    print("| rule | name | code audit | model review | model matches code |")
    print("|---|---|---|---|---|")
    for rule, (name, _) in RULES.items():
        first = "FAIL" if rule in code else "PASS"
        second = "FAIL" if rule in model else "PASS"
        same = "PASS" if first == second else "FAIL"
        print(f"| {rule} | {name} | {first} | {second} | {same} |")
    missed, extra = sorted(code - model), sorted(model - code)
    matches = len(RULES) - len(missed) - len(extra)
    print(f"The model matches the code on {matches} of {len(RULES)} rules.")
    print(f"Missed by the model: {', '.join(missed) or 'none'}")
    print(f"Flagged only by the model: {', '.join(extra) or 'none'}")
    for item in review:
        print(f"  model on {item['rule']}: {item['reason']}")
    return {"matches": matches, "missed": missed, "extra": extra}
