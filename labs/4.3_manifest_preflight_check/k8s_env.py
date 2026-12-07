"""
Chapter 4.3 Lab: the provided code. Read it; you do not need to edit it.

Helpers for a Kubernetes manifest bundle (stored as JSON, shown as YAML), the
catalog of ten preflight rules, and eight of those rules. Everything here works
on plain dictionaries: nothing talks to a cluster, and these checks are a
teaching subset of what the Kubernetes API server validates.

All data is synthetic.
"""

from __future__ import annotations

import json
import re
from collections import namedtuple
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union

GPU_KEY = "nvidia.com/gpu"
DRAFT_PATH = Path(__file__).resolve().parent / "manifests" / "draft.json"
WORKLOAD_KINDS = ("Deployment", "StatefulSet")
HPA = "HorizontalPodAutoscaler"
KILLING_PROBES = {"startupProbe", "livenessProbe"}  # these two restart a container
# ResourceQuota key -> the container resource it adds up
QUOTA_KEYS = {
    "requests.cpu": "cpu",
    "requests.memory": "memory",
    f"requests.{GPU_KEY}": GPU_KEY,
}

Finding = namedtuple("Finding", "rule obj message")  # obj is "Kind/name"


@dataclass(frozen=True)
class LintContext:
    """Facts about this launch that the manifests do not state."""

    model_load_s: dict = field(  # seconds on a warm node, by container name
        default_factory=lambda: {
            "coordinator": 5,
            "policy-expert": 150,
            "vector-store": 20,
        }
    )
    slow_factor: float = 1.6  # a cold node loads this many times slower
    horizon_s: int = 900  # how long the probe dry run watches a pod
    min_serving: int = 2  # pods that must keep serving during a rollout


DEFAULT_CONTEXT = LintContext()


@dataclass
class PodTimeline:
    """What happened to one pod in the probe simulator."""

    restarts: int  # number of kills
    first_serving_at: Optional[int]  # first second Ready and able to answer
    broken_traffic_s: int  # seconds Ready but unable to answer
    state: str  # "Ready", "CrashLoopBackOff", or "NotReady"
    events: list[tuple[int, str]]  # (second, label), in time order


RULES: dict[str, tuple[str, str]] = {
    "K1": (
        "SELECTOR_MATCH",
        "a Deployment or StatefulSet has a selector, and its pod template "
        "carries those labels",
    ),
    "K2": (
        "SERVICE_ROUTES",
        "a Service's selector matches a workload's pods, and each targetPort "
        "matches one of their container ports",
    ),
    "K3": (
        "REFS_RESOLVE",
        "an autoscaler's target and a pod's volume claims exist, and minReplicas "
        "is not above maxReplicas",
    ),
    "K4": (
        "RESOURCES",
        "each container sets CPU and memory requests and limits, no request is "
        "above its limit, and GPUs are whole numbers with a limit equal to any "
        "request",
    ),
    "K5": (
        "QUOTA_FIT",
        "requests at peak (autoscaler maximum plus rollout surge) fit the "
        "namespace ResourceQuota",
    ),
    "K6": (
        "PROBES_PRESENT",
        "a container with ports has a readinessProbe and a livenessProbe",
    ),
    "K7": (
        "PROBE_DRYRUN",
        "with a cold-node model load, the probes cause no restart and send no "
        "traffic before the model has loaded",
    ),
    "K8": (
        "ROLLOUT_CAPACITY",
        "a rollout of a Deployment with ports can make progress and keeps the "
        "minimum number of pods serving",
    ),
    "K9": (
        "LEAST_PRIVILEGE",
        "each container runs as non-root and does not allow privilege escalation",
    ),
    "K10": (
        "STATEFUL_STORAGE",
        "a Deployment with more than one pod does not share a ReadWriteOnce "
        "volume claim",
    ),
}
LEARNER_RULES = {"K4": "your TODO 1", "K7": "your TODO 2"}


# --- Reading and showing a bundle ---------------------------------------------
_SCALE = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40}
_SCALE.update({"k": 10**3, "M": 10**6, "G": 10**9, "T": 10**12})
_QUANTITY = re.compile(r"(\d+(?:\.\d+)?|\.\d+)(Ki|Mi|Gi|Ti|m|k|M|G|T)?")


def parse_quantity(q: Union[str, int, float]) -> float:
    """A Kubernetes quantity as a number: "500m" -> 0.5, "1Gi" -> 1073741824.0.

    Ki, Mi, Gi, Ti are powers of 1024; k, M, G, T powers of 1000; m is a
    thousandth. Booleans and any other text raise ValueError.
    """
    if isinstance(q, (int, float)) and not isinstance(q, bool):
        return float(q)
    match = _QUANTITY.fullmatch(q) if isinstance(q, str) else None
    if match is None:
        raise ValueError(f"not a quantity this lab reads: {q!r}")
    number, suffix = float(match.group(1)), match.group(2)
    if suffix == "m":
        return number / 1000
    return number * _SCALE.get(suffix, 1)


def load_bundle(path: Union[str, Path]) -> list[dict]:
    """The objects in a JSON `kind: List` manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") != "List":
        raise ValueError(f"{path}: expected a JSON object with kind List")
    return data["items"]


def save_bundle(objs: list[dict], path: Union[str, Path]) -> None:
    """Write the objects as one JSON `kind: List` manifest."""
    bundle = {"apiVersion": "v1", "kind": "List", "items": objs}
    Path(path).write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")


_PLAIN = re.compile(r"[A-Za-z_/][A-Za-z0-9_./-]*(:[A-Za-z0-9_./-]+)*")
_RESERVED = {"true", "false", "null", "yes", "no", "on", "off", "y", "n"}


def _scalar(value: Any) -> str:
    if isinstance(value, str):
        if _PLAIN.fullmatch(value) and value.lower() not in _RESERVED:
            return value
    return json.dumps(value)


def _block(value: Any, indent: int) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict) and value:
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{_scalar(key)}:")
                lines += _block(item, indent + 2)
            else:
                lines.append(f"{pad}{_scalar(key)}: {_scalar(item)}")
    elif isinstance(value, list) and value:
        for item in value:
            inner = _block(item, indent + 2)
            lines += [f"{pad}- {inner[0].lstrip()}", *inner[1:]]
    else:
        lines.append(pad + _scalar(value))
    return lines


def to_yaml(obj: Any) -> str:
    """A block-style YAML view of one object or a list of objects."""
    return "\n".join(_block(obj, 0))


# --- Finding things in a bundle -----------------------------------------------
def ref(obj: dict) -> str:
    """The "Kind/name" label of one object."""
    return f"{obj['kind']}/{obj['metadata']['name']}"


def find(objs: list[dict], kind: str, name: Optional[str] = None) -> list[dict]:
    """The objects of this kind (and name, if given). Always a list."""
    return [
        obj
        for obj in objs
        if obj["kind"] == kind and (name is None or obj["metadata"]["name"] == name)
    ]


def workloads(objs: list[dict]) -> list[dict]:
    """The Deployments and StatefulSets."""
    return [obj for obj in objs if obj["kind"] in WORKLOAD_KINDS]


def containers(workload: dict) -> list[dict]:
    """The containers in a workload's pod template."""
    return workload["spec"]["template"]["spec"]["containers"]


def probes_of(container: dict) -> dict:
    """The three probes in the shape simulate_pod() takes (None if absent)."""
    return {
        kind: container.get(f"{kind}Probe")
        for kind in ("startup", "liveness", "readiness")
    }


def hpa_for(objs: list[dict], workload: dict) -> Optional[dict]:
    """The HorizontalPodAutoscaler that targets this workload, or None."""
    for hpa in find(objs, HPA):
        target = hpa["spec"]["scaleTargetRef"]
        if f"{target['kind']}/{target['name']}" == ref(workload):
            return hpa
    return None


def _labels(workload: dict) -> dict:
    return workload["spec"]["template"].get("metadata", {}).get("labels", {})


def _claims(workload: dict) -> list[str]:
    volumes = workload["spec"]["template"]["spec"].get("volumes", [])
    return [
        volume["persistentVolumeClaim"]["claimName"]
        for volume in volumes
        if "persistentVolumeClaim" in volume
    ]


def resolve_int_or_percent(
    value: Union[int, str, None], default: str, round_up: bool, base: int
) -> int:
    """A maxSurge or maxUnavailable value as a number of pods out of `base`."""
    value = default if value is None else value
    if isinstance(value, str) and value.endswith("%"):
        share = int(value[:-1]) * base
        return -(-share // 100) if round_up else share // 100
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"expected a number or a percentage, got {value!r}")


# --- Quota arithmetic ---------------------------------------------------------
def _planned_pods(objs: list[dict], workload: dict) -> tuple[int, int]:
    """(most pods the workload is meant to run, extra pods during a rollout)."""
    hpa = hpa_for(objs, workload)
    spec = workload["spec"]
    base = hpa["spec"]["maxReplicas"] if hpa else spec.get("replicas", 1)
    strategy = spec.get("strategy", {})
    surge = 0
    rolling = strategy.get("type", "RollingUpdate") == "RollingUpdate"
    if workload["kind"] == "Deployment" and rolling:
        wanted = strategy.get("rollingUpdate", {}).get("maxSurge")
        surge = resolve_int_or_percent(wanted, "25%", True, base)
    return base, surge


def _request(container: dict, key: str) -> float:
    resources = container.get("resources") or {}
    asked = resources.get("requests") or {}
    caps = resources.get("limits") or {}
    # A limit with no request becomes the request.
    return parse_quantity(asked.get(key, caps.get(key, 0)))


def quota_usage(objs: list[dict]) -> dict:
    """Requests at peak, keyed like a ResourceQuota (memory in bytes)."""
    totals = dict.fromkeys(QUOTA_KEYS, 0.0)
    for workload in workloads(objs):
        pods = sum(_planned_pods(objs, workload))
        for container in containers(workload):
            for quota_key, resource in QUOTA_KEYS.items():
                totals[quota_key] += pods * _request(container, resource)
    return totals


def _amount(quota_key: str, value: float) -> str:
    return f"{value / 2**30:g}Gi" if quota_key.endswith("memory") else f"{value:g}"


def _quota_rows(objs: list[dict]) -> Iterator[tuple[dict, str, float, Any]]:
    usage = quota_usage(objs)
    for quota in find(objs, "ResourceQuota"):
        for key, hard in quota["spec"]["hard"].items():
            if key in usage:
                yield quota, key, usage[key], hard


def quota_report(objs: list[dict]) -> None:
    """Print peak pods per workload and peak requests against the quota."""
    for workload in workloads(objs):
        base, surge = _planned_pods(objs, workload)
        source = "autoscaler maximum" if hpa_for(objs, workload) else "replicas"
        print(f"{ref(workload)}: peak pods {base + surge} = {source} {base} + {surge}")
    print("\n| quota key | peak requests | quota | check |")
    print("|---|---|---|---|")
    for _, key, peak, hard in _quota_rows(objs):
        check = "PASS" if peak <= parse_quantity(hard) else "FAIL"
        print(f"| {key} | {_amount(key, peak)} | {hard} | {check} |")


# --- The eight provided rules -------------------------------------------------
def _k1_k3(objs: list[dict]) -> Iterator[Finding]:
    claims = {c["metadata"]["name"] for c in find(objs, "PersistentVolumeClaim")}
    for workload in workloads(objs):
        selector = (workload["spec"].get("selector") or {}).get("matchLabels")
        if not selector:
            yield Finding("K1", ref(workload), "missing required field 'selector'")
        elif not selector.items() <= _labels(workload).items():
            message = "selector does not match template labels"
            yield Finding("K1", ref(workload), message)
        for claim in _claims(workload):
            if claim not in claims:
                yield Finding("K3", ref(workload), f"PVC {claim} not found")
    for hpa in find(objs, HPA):
        spec = hpa["spec"]
        target = spec["scaleTargetRef"]
        if not find(objs, target["kind"], target["name"]):
            wanted = f"{target['kind']}/{target['name']}"
            yield Finding("K3", ref(hpa), f"scaleTargetRef {wanted} not found")
        if spec.get("minReplicas", 1) > spec["maxReplicas"]:
            yield Finding("K3", ref(hpa), "minReplicas > maxReplicas")


def _k2(objs: list[dict]) -> Iterator[Finding]:
    for service in find(objs, "Service"):
        selector = service["spec"].get("selector") or {}
        chosen = [w for w in workloads(objs) if selector.items() <= _labels(w).items()]
        if not selector or not chosen:
            yield Finding("K2", ref(service), "selector matches 0 pods")
            continue
        ports = [
            port for w in chosen for c in containers(w) for port in c.get("ports", [])
        ]
        for port in service["spec"]["ports"]:
            target = port.get("targetPort", port["port"])
            key = "containerPort" if isinstance(target, int) else "name"
            if target not in [p.get(key) for p in ports]:
                message = f"targetPort {target} matches no container port"
                yield Finding("K2", ref(service), message)


def _k5(objs: list[dict]) -> Iterator[Finding]:
    for quota, key, peak, hard in _quota_rows(objs):
        if peak > parse_quantity(hard):
            message = f"{key}: peak {_amount(key, peak)} > quota {hard}"
            yield Finding("K5", ref(quota), message)


def _k6_k9(objs: list[dict]) -> Iterator[Finding]:
    for workload in workloads(objs):
        pod = workload["spec"]["template"]["spec"].get("securityContext", {})
        for box in containers(workload):
            if box.get("ports"):
                for probe in ("readinessProbe", "livenessProbe"):
                    if probe not in box:
                        message = f"{box['name']}: no {probe}"
                        yield Finding("K6", ref(workload), message)
            own = box.get("securityContext", {})
            non_root = own.get("runAsNonRoot", pod.get("runAsNonRoot")) is True
            if not (non_root and own.get("allowPrivilegeEscalation") is False):
                message = f"{box['name']}: not least-privilege"
                yield Finding("K9", ref(workload), message)


def _k8_k10(objs: list[dict], ctx: LintContext) -> Iterator[Finding]:
    modes = {
        c["metadata"]["name"]: set(c["spec"]["accessModes"])
        for c in find(objs, "PersistentVolumeClaim")
    }
    for workload in find(objs, "Deployment"):
        spec, hpa = workload["spec"], hpa_for(objs, workload)
        if hpa is not None or spec.get("replicas", 1) > 1:
            for claim in _claims(workload):
                single = {"ReadWriteOnce", "ReadWriteOncePod"}
                if claim in modes and modes[claim] <= single:
                    message = f"shares ReadWriteOnce PVC {claim}"
                    yield Finding("K10", ref(workload), message)
        if not any(box.get("ports") for box in containers(workload)):
            continue
        base = hpa["spec"].get("minReplicas", 1) if hpa else spec.get("replicas", 1)
        strategy = spec.get("strategy", {})
        if strategy.get("type", "RollingUpdate") == "Recreate":
            message = f"Recreate stops all {base} pods before starting new ones"
            yield Finding("K8", ref(workload), message)
            continue
        rolling = strategy.get("rollingUpdate", {})
        surge = resolve_int_or_percent(rolling.get("maxSurge"), "25%", True, base)
        down = resolve_int_or_percent(rolling.get("maxUnavailable"), "25%", False, base)
        if surge == 0 and down == 0:
            message = "maxSurge and maxUnavailable are both 0"
            yield Finding("K8", ref(workload), message)
        elif base - down < ctx.min_serving:
            message = f"rollout can drop to {base - down} serving pods"
            yield Finding("K8", ref(workload), message)


def sort_findings(findings: list[Finding]) -> list[Finding]:
    """Findings ordered by rule number, then object, then message."""
    return sorted(findings, key=lambda f: (int(f.rule[1:]), f.obj, f.message))


def provided_findings(
    objs: list[dict], ctx: LintContext = DEFAULT_CONTEXT
) -> list[Finding]:
    """Rules K1, K2, K3, K5, K6, K8, K9, and K10. Your TODOs power K4 and K7."""
    return sort_findings(
        [
            *_k1_k3(objs),
            *_k2(objs),
            *_k5(objs),
            *_k6_k9(objs),
            *_k8_k10(objs, ctx),
        ]
    )


# --- Printing -----------------------------------------------------------------
def _replicas(obj: dict) -> str:
    spec = obj.get("spec", {})
    if obj["kind"] in WORKLOAD_KINDS:
        return str(spec.get("replicas", 1))
    if obj["kind"] == HPA:
        return f"{spec.get('minReplicas', 1)} to {spec['maxReplicas']}"
    return "-"


def _ports(obj: dict) -> str:
    if obj["kind"] in WORKLOAD_KINDS:
        found = [
            str(port["containerPort"])
            for box in containers(obj)
            for port in box.get("ports", [])
        ]
    elif obj["kind"] == "Service":
        found = [
            f"{p['port']} -> {p.get('targetPort', p['port'])}"
            for p in obj["spec"]["ports"]
        ]
    else:
        found = []
    return ", ".join(found) or "-"


def show(objs: list[dict]) -> None:
    """One inventory row per object."""
    print("| kind | name | replicas | ports |")
    print("|---|---|---|---|")
    for obj in objs:
        name = obj["metadata"]["name"]
        print(f"| {obj['kind']} | {name} | {_replicas(obj)} | {_ports(obj)} |")


def print_rules() -> None:
    """The ten preflight rules and who checks each."""
    print("| rule | name | what must be true | checked by |")
    print("|---|---|---|---|")
    for rule, (name, text) in RULES.items():
        who = LEARNER_RULES.get(rule, "provided")
        print(f"| {rule} | {name} | {text} | {who} |")


def print_findings(findings: list[Finding]) -> None:
    """One line per finding, then the count."""
    for finding in findings:
        name = RULES[finding.rule][0]
        print(f"{finding.rule} {name} | {finding.obj} | {finding.message}")
    print(f"{len(findings)} findings")


# --- The three probe designs and their comparison -----------------------------
DESIGNS: dict[str, dict] = {
    "chapter": {"liveness": {"initialDelaySeconds": 60, "periodSeconds": 15}},
    "long_delay": {
        "liveness": {
            "initialDelaySeconds": 180,
            "periodSeconds": 10,
            "failureThreshold": 3,
        },
        "readiness": {"periodSeconds": 5},
    },
    "startup": {
        "startup": {"periodSeconds": 10, "failureThreshold": 30},
        "liveness": {"periodSeconds": 10, "failureThreshold": 3},
        "readiness": {"periodSeconds": 5},
    },
}
COMPARE_COLUMNS = (
    "design",
    "load s",
    "state",
    "restarts",
    "first serving s",
    "broken traffic s",
    "hang detected after s",
)


def compare_table(simulate_fn: Callable[..., PodTimeline]) -> list[tuple]:
    """Print one row per design and load time, using your simulator.

    The last column is a second run: the model loads in 60 s, the process stops
    answering at 90 s, and the value is the seconds from then to the first kill.
    """
    rows = []
    for name, probes in DESIGNS.items():
        hung = simulate_fn(probes, 60, hang_at_s=90)
        kills = [t for t, label in hung.events if label.startswith("kill")]
        caught = kills[0] - 90 if kills else "never"
        for load in (150, 240):
            run = simulate_fn(probes, load)
            first = "none" if run.first_serving_at is None else run.first_serving_at
            broken = run.broken_traffic_s
            row = (name, load, run.state, run.restarts, first, broken, caught)
            rows.append(row)
    # Printed only now, so an unfinished simulator leaves no empty table behind.
    print("| " + " | ".join(COMPARE_COLUMNS) + " |")
    print("|" + "---|" * len(COMPARE_COLUMNS))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    return rows


# --- The optional model reviewer ----------------------------------------------
REVIEW_SCHEMA = {
    "type": "array",
    "maxItems": 12,
    "items": {
        "type": "object",
        "required": ["rule", "obj", "reason"],
        "properties": {
            "rule": {"type": "string", "enum": list(RULES)},
            "obj": {"type": "string"},
            "reason": {"type": "string"},
        },
    },
}


def llm_review(llm: Any, objs: list[dict]) -> list[dict]:
    """Ask a model which rules the bundle breaks (1 call, at most 3)."""
    catalog = "\n".join(f"{rule} {name}: {t}" for rule, (name, t) in RULES.items())
    ctx = DEFAULT_CONTEXT
    prompt = (
        "You review a Kubernetes bundle for an AI agent before launch. List each "
        'broken rule once per object at fault, with "obj" written as Kind/name '
        "(for example Service/coordinator). Reply [] if every rule holds.\n\n"
        f"Rules (each states what must be true):\n{catalog}\n\n"
        f"Context: model load seconds on a warm node, by container: "
        f"{ctx.model_load_s}. A cold node is {ctx.slow_factor} times slower, and "
        f"no probe succeeds until the model has loaded. At least "
        f"{ctx.min_serving} pods must keep serving during a rollout.\n\n"
        f"Bundle:\n{to_yaml(objs)}"
    )
    return llm.generate_json(prompt, REVIEW_SCHEMA, retries=2)


def score_review(findings: list[Finding], review: list[dict]) -> dict:
    """Compare a model's review with the linter by distinct (rule, object)."""
    code = {(f.rule, f.obj) for f in findings}
    model = {(item["rule"], item["obj"].strip()) for item in review}
    groups: dict[str, Any] = {
        "matched": sorted(code & model),
        "missed": sorted(code - model),
        "extra": sorted(model - code),
    }
    for label, pairs in groups.items():
        listed = ", ".join(f"{rule} {obj}" for rule, obj in pairs) or "none"
        print(f"{label} ({len(pairs)}): {listed}")
    groups["recall"] = len(groups["matched"]) / len(code) if code else 1.0
    print(f"recall: {len(groups['matched'])} of {len(code)}")
    return groups


# --- The walk-through that `python3 starter.py` prints ------------------------
def walk_through(objs: list[dict]) -> None:
    """The four We Do steps."""
    print("We Do 1: the bundle\n")
    show(objs)
    print("\n" + to_yaml(find(objs, "Deployment", "policy-expert")[0]))
    print("\nWe Do 2: the provided rules on the draft")
    print_findings(provided_findings(objs))
    print("\nWe Do 3: peak requests against the quota")
    quota_report(objs)
    print("\nWe Do 4: the rule catalog")
    print_rules()
    print()
