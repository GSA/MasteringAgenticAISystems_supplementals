"""
Chapter 7.3 Lab: Workflow Profile Advisor (starter)

You run GrantDesk, a fictional grants-office assistant. Answers take 3.0
simulated seconds and your team lead wants to "parallelize everything". Read
lab.md first: it walks you through the provided parts (desk_env.py).

Your job: implement track, recommend and validate (TODO 1 to TODO 3). Do not
change their names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps, shows
which TODOs are finished, and prints your report.
"""

from __future__ import annotations

import json  # noqa: F401  (you will need it in TODO 1)
import math  # noqa: F401  (you will need it in TODO 3)
import sys
from typing import Any, Callable

import desk_env as desk
from desk_env import (  # noqa: F401  # pylint: disable=unused-import
    Check,
    Rec,
    Recorder,
    compare_runs,
    format_rec,
    load_config,
    load_profiles,
    parallel_groups,
    show_config,
    summarize,
    workflow_latency_ms,
)

PROFILES = load_profiles()


def track(name: str, fn: Callable, recorder: Recorder) -> Callable:
    """TODO 1: wrap any callable so each call leaves one record.

    Return wrapped(**kwargs). It reads recorder.clock(), calls fn(**kwargs),
    reads the clock again, appends one record to recorder.records and returns
    fn's result unchanged. If fn raises, append the record with tokens 0,
    cost_usd 0.0 and status "error:<ExceptionClassName>", then re-raise.
    The record's keys and the cost formula are in lab.md, "You Do".
    """
    raise NotImplementedError("TODO 1")


def recommend(
    records: list[dict], config: dict, min_parallel_gain: float = 0.30
) -> list[Rec]:
    """TODO 2: rank caching and parallelization by the latency each would remove.

    Use only records with status "ok". Cache: one Rec per function that was
    called again with the same args_key (SKIP_VOLATILE if its config says
    "volatile": true). Parallel: one Rec per group in parallel_groups(steps)
    that ran back to back (RECOMMEND only if latency_pct > min_parallel_gain).
    Full rules, rounding and sort order are in lab.md, "You Do".
    """
    raise NotImplementedError("TODO 2")


def validate(
    rec: Rec, before: list[dict], after: list[dict], tolerance: float = 0.20
) -> Check:
    """TODO 3: compare the predicted saving with what a re-profile measured.

    Raise ValueError if rec predicts no positive saving, or if before and after
    cover different request sets. measured_ms is the drop in
    workflow_latency_ms; ratio is measured / predicted; the verdict rules are
    in lab.md, "You Do".
    """
    raise NotImplementedError("TODO 3")


def run_live(llm: Any, ids: tuple[str, ...] = desk.LIVE_IDS) -> list[dict]:
    """Replay 3 requests on a real clock, a real model writing replies (3 calls)."""
    return desk.run_live(llm, track, ids)


def report() -> None:
    """Rank, re-rank after caching, and validate three re-profiles."""
    desk.print_report(sys.modules[__name__])


def main() -> None:
    """Walk through the whole lab."""
    desk.run_main(sys.modules[__name__])


if __name__ == "__main__":
    main()
