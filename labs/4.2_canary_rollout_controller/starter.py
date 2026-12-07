"""
Chapter 4.2 Lab: canary rollout controller (your file).

Implement the three TODOs below: p95/summarize, canary_verdict, and run_rollout.
Keep their names and signatures. Everything else is provided. lab.md has the full
task. Traffic comes from rollout_env.py; the printed tables from rollout_views.py.

    python3 starter.py     # We Do output, then your comparison table
    python3 test_lab.py    # the self-check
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
    raise NotImplementedError("TODO 1")


def summarize(records: list[Record]) -> WindowStats:
    """TODO 1: size, success rate, p95 latency, and judged quality."""
    raise NotImplementedError("TODO 1")


def canary_verdict(stable: WindowStats, canary: WindowStats, policy: Policy) -> Verdict:
    """TODO 2: ROLLBACK, WAIT, or PASS for the canary against stable."""
    raise NotImplementedError("TODO 2")


def run_rollout(release: Version, policy: Policy, seed: int = SEED) -> RolloutResult:
    """TODO 3: drive the stages until rollback, pause, or promotion."""
    raise NotImplementedError("TODO 3")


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
