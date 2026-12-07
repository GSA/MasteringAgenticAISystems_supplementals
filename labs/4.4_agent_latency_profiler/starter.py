"""
Chapter 4.4 Lab: Agent Latency Profiler (your starting point)

PermitPal misses its p95 latency objective and someone wants to buy a GPU.
Implement the three TODO functions below. They say where a request's time goes,
why the GPU sits idle, and whether a change really made things faster. Keep the
names and signatures: test_lab.py calls them. Everything else is provided, and
profkit.py holds the helpers.

Run `python3 starter.py` for the report, or call `report()` in a notebook.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# pylint: disable-next=unused-import
from profkit import (  # noqa: F401  (some of these are for your TODOs)
    CATEGORIES,
    IDLE_VERDICTS,
    active_category,
    load_recorded,
    percentile,
    profile_live,
    run_live_compare,
    run_main,
    run_report,
)

DATA, TRACES = load_recorded()


@dataclass
class Breakdown:
    """Where one request's wall time went."""

    total_s: float
    seconds: dict[str, float]  # CATEGORIES and "overhead"
    shares: dict[str, float]  # the same keys, as fractions of total_s
    bottleneck: str


@dataclass
class IdleReport:
    """When the GPU was idle, and what that points to."""

    mean_util: float
    idle_fraction: float
    idle_s: dict[str, float]  # CATEGORIES, "overhead", "between_requests"
    verdict: str  # "GPU_BUSY" or one of IDLE_VERDICTS


@dataclass
class Verdict:
    """A before/after comparison of two measured configurations."""

    changed: list[str]
    before: dict[str, float]  # p50, p95, p99, n
    after: dict[str, float]
    delta_p95: float  # before p95 minus after p95 (positive is faster)
    noise_s: float
    verdict: str  # IMPROVED, REGRESSED, WITHIN_NOISE, CONFOUNDED
    meets_slo: bool


def attribute(trace: list[dict]) -> Breakdown:
    """TODO 1: charge every moment of the request to exactly one category.

    Where leaf ranges overlap, the one listed first in CATEGORIES wins; time
    with no leaf is "overhead". lab.md has the full contract.
    """
    raise NotImplementedError("TODO 1")


def gpu_idle(
    samples: list[tuple[float, float]],
    ranges: list[dict],
    period: float = 0.1,
    idle_below: float = 5.0,
    busy_below: float = 0.20,
) -> IdleReport:
    """TODO 2: line up idle GPU samples with what the agent was doing.

    Sample (t, util_pct) covers [t, t + period); charge an idle one to
    active_category(ranges, t + period / 2). lab.md has the full contract.
    """
    raise NotImplementedError("TODO 2")


def compare(
    before: dict, after: dict, warmup: int = 1, slo_p95_s: float = 2.0
) -> Verdict:
    """TODO 3: is the change real, given warmup and run-to-run noise?

    Each side is {"config": dict, "runs": [[latency_s, ...], ...]}.
    lab.md has the full contract.
    """
    raise NotImplementedError("TODO 3")


# Provided: these call your functions.


def live_compare(llm: Any, runs: int = 2, requests: int = 4, warmup: int = 1) -> dict:
    """Measure sequential against parallel tools (16 model calls by default)."""
    return run_live_compare(llm, compare, runs, requests, warmup)


def report(llm: Any = None) -> None:
    """The findings on the recorded data. Pass llm to add one live request."""
    run_report(attribute, gpu_idle, compare, llm)


def main() -> None:
    """Timeline, report, and one live request if a model backend exists."""
    run_main(report)


if __name__ == "__main__":
    main()
