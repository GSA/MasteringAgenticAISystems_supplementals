"""
Chapter 4.3 Lab: Preflight-check an agent's Kubernetes bundle (your starter)

Write the three functions marked TODO, keeping their names and signatures.
Run `python3 starter.py` for the walk-through and `python3 test_lab.py` for the
self-check (standard library only; no model or cluster is used).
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


# --- TODO 3: ship a bundle that passes ----------------------------------------
def fix_bundle(objects: list[dict]) -> list[dict]:
    """A patched deep copy of the draft for which lint() returns [].

    Keep every object, name, and image; leave the quota, the autoscaler bounds,
    replicas, and the GPU count of 1 alone. The policy-expert container needs a
    startupProbe, with liveness periodSeconds * failureThreshold <= 60.
    """
    raise NotImplementedError("TODO 3")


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
