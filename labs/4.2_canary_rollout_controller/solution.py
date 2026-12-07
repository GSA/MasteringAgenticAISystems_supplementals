"""
Chapter 4.2 Lab: canary rollout controller (reference solution).

The three TODOs are p95/summarize, canary_verdict, and run_rollout. Everything
else is provided and identical in starter.py. Traffic comes from rollout_env.py;
the printed tables come from rollout_views.py.
"""

from __future__ import annotations

import math  # noqa: F401  (you will want math.ceil in TODO 1)
from dataclasses import dataclass

# Some imports are only used by the TODOs, or re-exported for the notebook.
# pylint: disable=unused-import
import rollout_views as views
from rollout_env import (  # noqa: F401  (some names are only used by the TODOs)
    GATED,
    RELEASES,
    SEED,
    WINDOW_MIN,
    Policy,
    Record,
    Version,
    serve_window,
    two_proportion_z,
)
from rollout_views import (  # noqa: F401  (re-exported for the notebook)
    naive_window_check,
    paired_records,
    paired_sample,
    plan_stages,
    print_paired,
    print_timeline,
    show_traffic,
)


@dataclass(frozen=True)
class WindowStats:
    """What one arm (stable or canary) has shown so far."""

    n: int
    successes: int
    success_rate: float
    p95_latency_s: float | None
    n_judged: int
    mean_quality: float | None


@dataclass(frozen=True)
class Verdict:
    """The decision at the end of one window, and why."""

    action: str  # "ROLLBACK", "WAIT", or "PASS"
    reasons: list[str]


@dataclass(frozen=True)
class TimelineRow:
    """One 30-minute window of a rollout."""

    window: int
    end_minute: int
    pct: int
    action: str
    canary_n: int
    canary_judged: int
    reasons: list[str]


@dataclass(frozen=True)
class RolloutResult:
    """How a rollout ended."""

    release: str
    policy: str
    status: str  # "ROLLED_BACK", "PAUSED", or "PROMOTED"
    end_minute: int
    final_pct: int
    canary_exposure: int
    reasons: list[str]
    timeline: list[TimelineRow]


# -- Your three TODOs --------------------------------------------------------


def p95(values: list[float]) -> float | None:
    """TODO 1: nearest-rank 95th percentile, or None for an empty list."""
    if not values:
        return None
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def summarize(records: list[Record]) -> WindowStats:
    """TODO 1: size, success rate, p95 latency, and judged quality."""
    n = len(records)
    successes = sum(r.success for r in records)
    scores = [r.quality for r in records if r.judged and r.quality is not None]
    return WindowStats(
        n,
        successes,
        successes / n if n else 0.0,
        p95([r.latency_s for r in records]),
        len(scores),
        sum(scores) / len(scores) if scores else None,
    )


def canary_verdict(stable: WindowStats, canary: WindowStats, policy: Policy) -> Verdict:
    """TODO 2: ROLLBACK, WAIT, or PASS for the canary against stable."""
    breaches: list[str] = []
    waiting: list[str] = []
    n, need = min(stable.n, canary.n), policy.min_requests

    if n < need:
        waiting.append(f"success_rate: waiting n={n}/{need}")
    else:
        drop = round(stable.success_rate - canary.success_rate, 6)
        z = two_proportion_z(stable.successes, stable.n, canary.successes, canary.n)
        significant = policy.z_crit is None or z >= policy.z_crit
        if drop > policy.max_success_drop and significant:
            limit = policy.max_success_drop * 100
            breaches.append(
                f"success_rate -{drop * 100:.1f} pp (limit {limit:.1f} pp, z={z:.2f})"
            )

    slow, base = canary.p95_latency_s, stable.p95_latency_s
    if n < need or slow is None or base is None:
        waiting.append(f"p95_latency: waiting n={n}/{need}")
    elif round(slow - base, 6) > policy.max_p95_increase_s:
        limit = policy.max_p95_increase_s
        breaches.append(f"p95_latency +{slow - base:.2f} s (limit {limit:.2f} s)")

    if policy.max_quality_drop is not None:
        judged = min(stable.n_judged, canary.n_judged)
        old, new = stable.mean_quality, canary.mean_quality
        if judged < policy.min_judged or old is None or new is None:
            waiting.append(f"quality: waiting judged={judged}/{policy.min_judged}")
        elif round(old - new, 6) > policy.max_quality_drop:
            limit = policy.max_quality_drop
            breaches.append(f"quality -{old - new:.3f} (limit {limit:.3f})")

    if breaches:
        return Verdict("ROLLBACK", breaches)
    if waiting:
        return Verdict("WAIT", waiting)
    return Verdict("PASS", [])


def run_rollout(release: Version, policy: Policy, seed: int = SEED) -> RolloutResult:
    """TODO 3: drive the stages until rollback, pause, or promotion."""
    stages = policy.stages
    rising = all(a < b for a, b in zip(stages, stages[1:]))
    if not stages or not rising or stages[0] < 1 or stages[-1] > 99:
        raise ValueError(f"stages must be strictly increasing within 1-99: {stages}")
    stable: list[Record] = []
    canary: list[Record] = []
    timeline: list[TimelineRow] = []
    stage = in_stage = window = 0
    while True:
        pct = stages[stage]
        for record in serve_window(window, pct, release, seed):
            (canary if record.version == "canary" else stable).append(record)
        in_stage += 1
        seen = summarize(canary)
        verdict = canary_verdict(summarize(stable), seen, policy)
        minute = (window + 1) * WINDOW_MIN
        row = (window, minute, pct, verdict.action, seen.n, seen.n_judged)
        timeline.append(TimelineRow(*row, verdict.reasons))
        status, final_pct = "", pct
        if verdict.action == "ROLLBACK":
            status = "ROLLED_BACK"
        elif verdict.action == "PASS":
            if stage == len(stages) - 1:
                status, final_pct = "PROMOTED", 100
            else:
                stage, in_stage = stage + 1, 0
        elif in_stage >= policy.max_windows_per_stage:
            status = "PAUSED"
        if status:
            head = (release.name, policy.name, status, minute, final_pct)
            return RolloutResult(*head, len(canary), verdict.reasons, timeline)
        window += 1


# -- Provided: run your controller -------------------------------------------


def compare_releases(seed: int = SEED) -> None:
    """Every policy against every release."""
    views.compare_table(run_rollout, seed)


def seed_sweep(seeds: range = range(50)) -> None:
    """How often each policy promotes, pauses, or rolls back across seeds."""
    views.sweep_table(run_rollout, seeds)


def report(sweep: bool = False) -> None:
    """The Analyst path: decisions, the evidence behind them, and stage timing."""
    compare_releases()
    print()
    views.evidence_table(run_rollout, summarize)
    print()
    plan_stages()
    if sweep:
        print()
        seed_sweep()


def main() -> None:
    """The We Do output, then your comparison table or the unfinished TODOs."""
    show_traffic()
    print()
    plan_stages()
    print("\nThe three limits on window 0 with no gates (canary vs stable)")
    for name in RELEASES:
        action, detail = naive_window_check(name)
        print(f"  {name:<16}{action:<10}{detail}")
    print()
    empty = WindowStats(0, 0, 0.0, None, 0, None)
    unfinished = []
    for probe in (
        lambda: summarize([]),
        lambda: canary_verdict(empty, empty, GATED),
        lambda: run_rollout(RELEASES["v2.4-concise"], GATED),
    ):
        try:
            probe()
        except NotImplementedError as exc:
            unfinished.append(str(exc))
    for todo in dict.fromkeys(unfinished):
        print(f"{todo}: not implemented yet")
    if not unfinished:
        compare_releases()


if __name__ == "__main__":
    main()
