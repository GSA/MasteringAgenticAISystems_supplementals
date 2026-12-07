"""
Chapter 1.8 Lab: Autoscaler Replay and Manifest Audit (starter)

Decide how many pods the FileRight Assistant needs each minute, replay six
configurations against a deadline-day trace, and audit the launch manifest.
Implement TODO 1 to TODO 3 (the three functions that raise
NotImplementedError). Their docstrings and lab.md say exactly what to do.
Run `python3 starter.py` (standard library only; no model is called).
"""

# Unused names are expected until the TODOs are written.
# pylint: disable=unused-argument,unused-import

from __future__ import annotations

import math  # noqa: F401  (you will need math.ceil)
from typing import Optional

# Re-exported so that the notebook can call, for example, starter.variant(...).
from autoscale_env import (  # noqa: F401
    BREACH_MILLI,
    DEFAULT_CONTEXT,
    POD_HOURLY_USD,
    POD_RPS,
    READY_DELAY_TICKS,
    RULES,
    TICK_S,
    VARIANTS,
    AuditContext,
    C,
    Finding,
    G,
    Q,
    R,
    agreement,
    compare_table,
    find,
    load_manifest,
    observe,
    policy_from_hpa,
    print_summary,
    print_ticks,
    provided_checks,
    replay,
    second_review,
    show_trace,
    traffic_trace,
    variant,
)


# --- TODO 1: how many pods would put every metric back on target? -------------
def desired_replicas(
    ready: int,
    total: int,
    observed: dict[str, float],
    targets: list[tuple[str, float]],
    min_r: int,
    max_r: int,
    tolerance: float = 0.1,
) -> tuple[int, str]:
    """(replica count, driving metric) for one autoscaler decision.

    For each (name, target) in order, skipping names missing from `observed`:
    ratio = observed / target; if abs(ratio - 1) <= tolerance recommend `total`,
    else ceil(round(ready * ratio, 6)). Return the highest recommendation,
    clamped to [min_r, max_r], with the first metric that gave it. With no
    ready pod return (clamped total, "no_ready_pods"); with every metric
    skipped, (clamped total, "no_metrics"). Empty `targets`: ValueError.
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2: how far may the autoscaler move right now? ----------------------
def next_replicas(
    total: int, history: list[int], behavior: dict, min_r: int, max_r: int
) -> int:
    """The replica count to set now.

    `history` holds desired counts, oldest first, ending with this minute's.
    A side's window is the last stabilizationWindowSeconds // TICK_S + 1
    counts (a short history uses what exists). Start at `total`; raise it to
    the LOWEST count in the scaleUp window; then lower it to the HIGHEST count
    in the scaleDown window. Limit the step with that direction's policies:
    "Percent" allows ceil(total * value / 100) pods, "Pods" allows value pods;
    selectPolicy "Max" (default) takes the larger step, "Min" the smaller,
    "Disabled" keeps `total`. Clamp the result to [min_r, max_r].
    """
    raise NotImplementedError("TODO 2")


# --- TODO 3: what would fail on launch day? ----------------------------------
def audit(objects: list[dict], ctx: AuditContext = DEFAULT_CONTEXT) -> list[Finding]:
    """provided_checks() plus R1, R4, R5, R6, R7, sorted by rule number.

    Absent fields take the default in parentheses.
    R1, per container with a livenessProbe: initialDelaySeconds (0) +
    periodSeconds (10) * failureThreshold (3) < ctx.model_load_s.
    R4: the HPA's minReplicas (1) < 2.
    R5: maxReplicas * ctx.pod_hourly_usd * ctx.hours_per_month >
    ctx.monthly_budget_usd; the message shows the worst case like $432,000.
    R6: no "Pods" metric whose name contains "queue_to_compute".
    R7: the scaleDown window (300) is not longer than the scaleUp window (0).
    A manifest without a Deployment or an HPA raises ValueError.
    """
    raise NotImplementedError("TODO 3")


# --- Provided: the replay, the comparison, and the walk-through --------------
def simulate(objects: list[dict], trace: Optional[list[int]] = None) -> dict:
    """Replay a manifest against the trace with TODO 1 and TODO 2."""
    return replay(objects, desired_replicas, next_replicas, trace)


def compare() -> list[dict]:
    """Print the six-configuration table (uses all three TODOs)."""
    return compare_table(audit, simulate)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    print("We Do 1: deadline-day demand\n")
    show_trace()
    print("\nWe Do 2: what each pod reports")
    for rps, ready in ((240, 6), (160, 6), (760, 14)):
        seen = observe(rps, ready)
        print(
            f"observe({rps}, {ready}): queue {seen[Q]}, GPU {seen[G]}, "
            f"requests/s per pod {seen[R]}, CPU {seen[C]}"
        )
    print("\nWe Do 3: always run 20 pods")
    print_summary(simulate(variant("static_peak")))
    print("\nWe Do 4: the provided audit rules on the draft manifest")
    for f in provided_checks(variant("draft")):
        print(f"{f.rule} {f.name} ({f.target}): {f.message}")
    print()
    behavior = policy_from_hpa({"spec": {"maxReplicas": 2}})[3]  # the defaults
    probes = (
        lambda: desired_replicas(1, 1, {Q: 800}, [(Q, 800.0)], 1, 2),
        lambda: next_replicas(1, [1], behavior, 1, 2),
        lambda: audit(variant("draft")),
    )
    done = True
    for number, probe in enumerate(probes, 1):
        try:
            probe()
            print(f"TODO {number}: written (test_lab.py checks it)")
        except NotImplementedError:
            done = False
            print(f"TODO {number} not done yet")
    if done:
        print()
        compare()


if __name__ == "__main__":
    main()
