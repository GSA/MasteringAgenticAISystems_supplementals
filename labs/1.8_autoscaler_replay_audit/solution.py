"""
Chapter 1.8 Lab: Autoscaler Replay and Manifest Audit (reference solution)

Decide how many pods the FileRight Assistant needs each minute, replay six
configurations against a deadline-day trace, and audit the launch manifest.
Run `python3 solution.py` (standard library only; no model is called).
"""

from __future__ import annotations

import math
from typing import Optional

# Re-exported so that the notebook can call, for example, starter.variant(...).
# pylint: disable=unused-import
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

# pylint: enable=unused-import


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
    if not targets:
        raise ValueError("an autoscaler needs at least one metric target")
    held = max(min_r, min(max_r, total))
    if ready == 0:
        return held, "no_ready_pods"
    recommendations = []
    for name, target in targets:
        if name in observed:
            ratio = observed[name] / target
            within = abs(ratio - 1) <= tolerance
            count = total if within else math.ceil(round(ready * ratio, 6))
            recommendations.append((count, name))
    if not recommendations:
        return held, "no_metrics"
    best, driver = max(recommendations, key=lambda pair: pair[0])
    return max(min_r, min(max_r, best)), driver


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
    up, down = behavior["scaleUp"], behavior["scaleDown"]
    up_window = up["stabilizationWindowSeconds"] // TICK_S
    down_window = down["stabilizationWindowSeconds"] // TICK_S
    lowest = min(history[-(up_window + 1) :])
    highest = max(history[-(down_window + 1) :])
    wanted = min(max(total, lowest), highest)
    if wanted != total:
        side = up if wanted > total else down
        select = side.get("selectPolicy", "Max")
        steps = [
            (
                math.ceil(total * p["value"] / 100)
                if p["type"] == "Percent"
                else p["value"]
            )
            for p in side["policies"]
        ]
        if select == "Disabled":
            wanted = total
        else:
            step = max(steps) if select == "Max" else min(steps)
            wanted = max(total - step, min(total + step, wanted))
    return max(min_r, min(max_r, wanted))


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
    deployment = find(objects, "Deployment")
    hpa = find(objects, "HorizontalPodAutoscaler")
    if deployment is None or hpa is None:
        raise ValueError("audit needs a Deployment and a HorizontalPodAutoscaler")
    findings = provided_checks(objects)

    def add(rule: str, target: str, message: str) -> None:
        findings.append(Finding(rule, RULES[rule][0], target, message))

    for box in deployment["spec"]["template"]["spec"]["containers"]:
        probe = box.get("livenessProbe")
        if probe is None:
            continue
        allowed = probe.get("initialDelaySeconds", 0)
        allowed += probe.get("periodSeconds", 10) * probe.get("failureThreshold", 3)
        if allowed < ctx.model_load_s:
            add(
                "R1",
                f"Deployment/{deployment['metadata']['name']} container {box['name']}",
                f"liveness allows {allowed} s; the model needs {ctx.model_load_s} s",
            )
    spec, name = hpa["spec"], f"HorizontalPodAutoscaler/{hpa['metadata']['name']}"
    if spec.get("minReplicas", 1) < 2:
        add("R4", name, "minReplicas below 2: one pod failure stops the service")
    worst = spec["maxReplicas"] * ctx.pod_hourly_usd * ctx.hours_per_month
    if worst > ctx.monthly_budget_usd:
        budget = f"the budget is ${ctx.monthly_budget_usd:,.0f}"
        add("R5", name, f"maxReplicas allows ${worst:,.0f} a month; {budget}")
    if not any(
        m["type"] == "Pods" and "queue_to_compute" in m["pods"]["metric"]["name"]
        for m in spec.get("metrics", [])
    ):
        add("R6", name, "no queue-to-compute metric: scaling cannot see waiting users")
    behavior = spec.get("behavior", {})
    up = behavior.get("scaleUp", {}).get("stabilizationWindowSeconds", 0)
    down = behavior.get("scaleDown", {}).get("stabilizationWindowSeconds", 300)
    if down <= up:
        add("R7", name, f"scaleDown window {down} s, scaleUp window {up} s")
    return sorted(findings, key=lambda f: int(f.rule[1:]))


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
