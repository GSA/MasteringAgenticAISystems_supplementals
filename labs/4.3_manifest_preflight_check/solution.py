"""Chapter 4.3 Lab: Preflight-check an agent's Kubernetes bundle (reference solution)

Check the GrantDesk bundle's resources, simulate its health probes for a slow
model load, and patch it until all ten preflight rules pass.
Run `python3 solution.py` (standard library only; no model or cluster is used).
"""

from __future__ import annotations

import copy  # noqa: F401  # pylint: disable=unused-import
import math
from typing import Optional

# Re-exported so that the notebook can call, for example, starter.show(...).
# pylint: disable=unused-import
from k8s_env import (  # noqa: F401
    DEFAULT_CONTEXT,
    DESIGNS,
    DRAFT_PATH,
    GPU_KEY,
    KILLING_PROBES,
    Finding,
    LintContext,
    PodTimeline,
    compare_table,
    containers,
    find,
    llm_review,
    load_bundle,
    parse_quantity,
    print_findings,
    print_rules,
    probes_of,
    provided_findings,
    quota_report,
    quota_usage,
    ref,
    resolve_int_or_percent,
    save_bundle,
    score_review,
    show,
    sort_findings,
    to_yaml,
    walk_through,
    workloads,
)

# pylint: enable=unused-import


# --- TODO 1: can this container be scheduled and contained? -------------------
def check_resources(container: dict) -> list[str]:
    """Problems with one container's requests and limits ([] means none).

    For cpu then memory: "'cpu' request missing", "'cpu' limit missing",
    "'memory' request 16Gi exceeds limit 12Gi" (values as written). Then, if
    GPU_KEY is in requests or limits, the first that applies of "... must be a
    whole number", "... request without limit", "... request must equal limit".
    """
    resources = container.get("resources") or {}
    requests = resources.get("requests") or {}
    limits = resources.get("limits") or {}
    problems = []
    for key in ("cpu", "memory"):
        if key not in requests:
            problems.append(f"'{key}' request missing")
        if key not in limits:
            problems.append(f"'{key}' limit missing")
        if key in requests and key in limits:
            asked, cap = requests[key], limits[key]
            if parse_quantity(asked) > parse_quantity(cap):
                problems.append(f"'{key}' request {asked} exceeds limit {cap}")
    gpus = [side[GPU_KEY] for side in (requests, limits) if GPU_KEY in side]
    if gpus:
        if not all(parse_quantity(count).is_integer() for count in gpus):
            problems.append(f"'{GPU_KEY}' must be a whole number")
        elif GPU_KEY not in limits:
            problems.append(f"'{GPU_KEY}' request without limit")
        elif len({parse_quantity(count) for count in gpus}) > 1:
            problems.append(f"'{GPU_KEY}' request must equal limit")
    return problems


# --- TODO 2: when is the pod killed, and when does it get traffic? ------------
# pylint: disable-next=too-many-locals,too-many-branches,too-many-statements
def simulate_pod(
    probes: dict, load_s: int, horizon_s: int = 900, hang_at_s: Optional[int] = None
) -> PodTimeline:
    """Run one pod second by second under its startup, liveness, readiness probes.

    A probe fires at container ages initialDelaySeconds (0) + k * periodSeconds
    (10) and succeeds when load_s <= age < hang_at_s. failureThreshold (3)
    failures in a row: startup and liveness kill, readiness marks NotReady.
    Kill n restarts after min(10 * 2**(n-1), 300) s. Bad input: ValueError.
    """
    timing = {}  # kind -> (delay, period, threshold) for the probes that exist
    for kind, probe in probes.items():
        if probe is not None:
            delay = probe.get("initialDelaySeconds", 0)
            period = probe.get("periodSeconds", 10)
            threshold = probe.get("failureThreshold", 3)
            if period < 1 or threshold < 1:
                raise ValueError("periodSeconds and failureThreshold must be >= 1")
            timing[kind] = (delay, period, threshold)
    if load_s < 0 or horizon_s <= 0:
        raise ValueError("load_s must be >= 0 and horizon_s > 0")

    def fires(kind: str, age: int) -> bool:
        if kind not in timing:
            return False
        delay, period, _ = timing[kind]
        return age >= delay and (age - delay) % period == 0

    run = PodTimeline(0, None, 0, "NotReady", [])
    start, ready = 0, False
    while start < horizon_s:
        run.events.append((start, "start"))
        started, ready, kill = "startup" not in timing, False, ""
        failed = dict.fromkeys(timing, 0)  # failures in a row
        for age in range(horizon_s - start):
            now = start + age
            healthy = age >= load_s and (hang_at_s is None or age < hang_at_s)
            if not started and fires("startup", age):
                if healthy:
                    started = True
                    run.events.append((now, "startup-ok"))
                else:
                    failed["startup"] += 1
                    if failed["startup"] >= timing["startup"][2]:
                        kill = "kill:startup"
            if started and fires("liveness", age):
                failed["liveness"] = 0 if healthy else failed["liveness"] + 1
                if failed["liveness"] >= timing["liveness"][2]:
                    kill = "kill:liveness"
            if kill:
                break
            was_ready = ready
            if started and "readiness" not in timing:
                ready = True
            elif started and fires("readiness", age):
                failed["readiness"] = 0 if healthy else failed["readiness"] + 1
                if healthy:
                    ready = True
                elif failed["readiness"] >= timing["readiness"][2]:
                    ready = False
            if ready != was_ready:
                run.events.append((now, "ready" if ready else "unready"))
            if ready and healthy and run.first_serving_at is None:
                run.first_serving_at = now
            run.broken_traffic_s += ready and not healthy
        if not kill:
            break
        run.events.append((now, kill))
        run.restarts += 1
        ready = False
        start = now + min(10 * 2 ** (run.restarts - 1), 300)
    if ready:
        run.state = "Ready"
    elif run.restarts:
        run.state = "CrashLoopBackOff"
    return run


# --- TODO 3: ship a bundle that passes ----------------------------------------
def fix_bundle(objects: list[dict]) -> list[dict]:
    """A patched deep copy of the draft for which lint() returns [].

    Keep every object, name, and image; leave the quota, the autoscaler bounds,
    replicas, and the GPU count of 1 alone. The policy-expert container needs a
    startupProbe, with liveness periodSeconds * failureThreshold <= 60.
    """
    fixed = copy.deepcopy(objects)
    expert = find(fixed, "Deployment", "policy-expert")[0]["spec"]
    box = expert["template"]["spec"]["containers"][0]
    service = find(fixed, "Service", "policy-expert")[0]["spec"]
    service["selector"] = dict(expert["template"]["metadata"]["labels"])
    box["resources"]["limits"].update({"memory": "16Gi", GPU_KEY: 1})
    for kind, path, period, threshold in (
        ("startup", "/health", 10, 30),  # patient: up to 290 s to load
        ("liveness", "/health", 10, 3),  # quick: a hang is caught in 30 s
        ("readiness", "/ready", 5, 3),
    ):
        box[f"{kind}Probe"] = {
            "httpGet": {"path": path, "port": 8000},
            "periodSeconds": period,
            "failureThreshold": threshold,
        }
    box["securityContext"] = {"runAsNonRoot": True, "allowPrivilegeEscalation": False}
    expert["strategy"] = {  # no surge: the GPU quota has no room for one
        "type": "RollingUpdate",
        "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1},
    }
    return fixed


# --- Provided: the linter, the comparison, and the walk-through ---------------
def lint(objs: list[dict], ctx: LintContext = DEFAULT_CONTEXT) -> list[Finding]:
    """All ten rules: the provided eight, K4 (TODO 1), and K7 (TODO 2)."""
    findings = provided_findings(objs, ctx)
    for workload in workloads(objs):
        for box in containers(workload):
            name = box["name"]
            for problem in check_resources(box):
                findings.append(Finding("K4", ref(workload), f"{name}: {problem}"))
            if name not in ctx.model_load_s or not box.keys() & KILLING_PROBES:
                continue
            load = math.ceil(ctx.model_load_s[name] * ctx.slow_factor)
            run = simulate_pod(probes_of(box), load, ctx.horizon_s)
            if run.restarts:
                seen = f"restart loop, {run.restarts} restarts in {ctx.horizon_s} s"
                message = f"{name}: {seen} at load {load} s"
                findings.append(Finding("K7", ref(workload), message))
            elif run.broken_traffic_s:
                early = f"Ready before model loaded, {run.broken_traffic_s} s"
                findings.append(Finding("K7", ref(workload), f"{name}: {early}"))
    return sort_findings(findings)


def compare_probe_designs() -> list[tuple]:
    """Print the three probe designs side by side (uses TODO 2)."""
    return compare_table(simulate_pod)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    draft = load_bundle(DRAFT_PATH)
    walk_through(draft)
    tries = (
        lambda: check_resources({}),
        lambda: simulate_pod(DESIGNS["startup"], 150),
        lambda: fix_bundle(draft),
    )
    done = True
    for number, attempt in enumerate(tries, 1):
        try:
            attempt()
            print(f"TODO {number}: written (test_lab.py checks it)")
        except NotImplementedError:
            done = False
            print(f"TODO {number} not done yet")
    if done:
        print()
        compare_probe_designs()
        print("\nThe fixed bundle:")
        print_findings(lint(fix_bundle(draft)))


if __name__ == "__main__":
    main()
