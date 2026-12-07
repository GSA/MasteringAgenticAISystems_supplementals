"""
Chapter 4.4 Lab: Agent Latency Profiler (reference solution)

PermitPal misses its p95 latency objective and someone wants to buy a GPU.
These three functions say where a request's time goes, why the GPU sits idle,
and whether a change really made things faster.

Run `python3 solution.py` for the report, or call `report()` in a notebook.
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
    roots = [r for r in trace if r["cat"] == "request"]
    if len(roots) != 1:
        raise ValueError("a trace needs exactly one request range")
    for item in trace:
        if item["cat"] not in CATEGORIES + ("request", "step"):
            raise ValueError(f"unknown category: {item['cat']}")
        if item["end"] < item["start"]:
            raise ValueError(f"{item['name']} ends before it starts")
    start, end = roots[0]["start"], roots[0]["end"]
    leaves = [
        (max(r["start"], start), min(r["end"], end), r["cat"])
        for r in trace
        if r["cat"] in CATEGORIES
    ]
    leaves = [leaf for leaf in leaves if leaf[1] > leaf[0]]
    points = sorted({start, end, *(p for a, b, _ in leaves for p in (a, b))})
    seconds = dict.fromkeys(CATEGORIES + ("overhead",), 0.0)
    for a, b in zip(points, points[1:]):
        active = {cat for s, e, cat in leaves if s <= (a + b) / 2 < e}
        seconds[next((c for c in CATEGORIES if c in active), "overhead")] += b - a
    seconds = {cat: round(value, 6) for cat, value in seconds.items()}
    total = round(end - start, 6)
    shares = {c: round(v / total, 6) if total else 0.0 for c, v in seconds.items()}
    # max() keeps the first of equal values, which is the tie rule.
    return Breakdown(total, seconds, shares, max(seconds, key=lambda c: seconds[c]))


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
    if not samples or period <= 0:
        raise ValueError("need at least one sample and a positive period")
    idle_s = dict.fromkeys(CATEGORIES + ("overhead", "between_requests"), 0.0)
    idle = [t for t, util in samples if util < idle_below]
    for t in idle:
        idle_s[active_category(ranges, t + period / 2)] += period
    idle_s = {label: round(value, 6) for label, value in idle_s.items()}
    fraction = len(idle) / len(samples)
    verdict = "GPU_BUSY"
    if fraction >= busy_below:
        verdict_of = {
            "tool": "WAITING_ON_IO",
            "retrieval": "WAITING_ON_IO",
            "preprocess": "CPU_PREPROCESSING",
            "overhead": "ORCHESTRATION_GAPS",
            "between_requests": "STARVED_FOR_WORK",
            "llm": "IDLE_INSIDE_LLM",
        }
        groups = dict.fromkeys(IDLE_VERDICTS, 0.0)
        for label, value in idle_s.items():
            groups[verdict_of[label]] += value
        verdict = max(groups, key=lambda g: round(groups[g], 6))
    mean = sum(util for _, util in samples) / len(samples)
    return IdleReport(round(mean, 6), round(fraction, 6), idle_s, verdict)


def compare(
    before: dict, after: dict, warmup: int = 1, slo_p95_s: float = 2.0
) -> Verdict:
    """TODO 3: is the change real, given warmup and run-to-run noise?

    Each side is {"config": dict, "runs": [[latency_s, ...], ...]}.
    lab.md has the full contract.
    """
    old, new = before["config"], after["config"]
    changed = sorted(
        k for k in {*old, *new} if k not in old or k not in new or old[k] != new[k]
    )
    if not changed:
        raise ValueError("the two configs are identical: nothing to compare")
    if min(len(before["runs"]), len(after["runs"])) < 2:
        raise ValueError("need at least 2 runs per side to see run-to-run noise")
    if not 0 <= warmup < min(map(len, [*before["runs"], *after["runs"]])):
        raise ValueError("warmup must leave at least one request in every run")
    stats: list[dict[str, float]] = []
    spreads: list[float] = []
    for side in (before, after):
        kept = [x for run in side["runs"] for x in run[warmup:]]
        stats.append({f"p{q}": percentile(kept, q) for q in (50, 95, 99)})
        stats[-1]["n"] = len(kept)
        per_run = [percentile(run[warmup:], 95) for run in side["runs"]]
        spreads.append(max(per_run) - min(per_run))
    noise = round(max(spreads), 6)
    delta = round(stats[0]["p95"] - stats[1]["p95"], 6)
    if len(changed) > 1:
        verdict = "CONFOUNDED"
    elif delta > noise:
        verdict = "IMPROVED"
    elif -delta > noise:
        verdict = "REGRESSED"
    else:
        verdict = "WITHIN_NOISE"
    meets = stats[1]["p95"] <= slo_p95_s
    return Verdict(changed, stats[0], stats[1], delta, noise, verdict, meets)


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
