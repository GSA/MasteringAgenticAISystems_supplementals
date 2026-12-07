"""
Chapter 3.10 Lab: cost-per-success scorecard (your starting point).

Four configurations of the fictional Riverbend County Benefits Help Desk agent
ran the same 36 tasks. Your four functions price each run, find the wasted
steps, score cost per successful task by category, and judge each candidate
against the baseline. All prices are fictional. Implement TODO 1 to TODO 4 and
keep their names and signatures; lab.md gives the full task.

    python3 starter.py           # offline: the We Do steps and the report
    python3 starter.py --live    # also 8 real model calls (needs a backend)
"""

from __future__ import annotations

# Some imports are there for your TODOs, and PRICES is a read-only default.
# pylint: disable=unused-import,dangerous-default-value
import json  # noqa: F401
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple  # noqa: F401

import runlog_helpers as helpers
from runlog_data import CATEGORIES, PRICES  # noqa: F401
from runlog_helpers import (  # noqa: F401
    Row,
    Run,
    compose_router,
    live_agent,
    load_runs,
    naive_table,
    pareto_front,
    show_prices,
    show_run,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


# ---- You Do -------------------------------------------------------------------
def run_cost(run: Run, prices: Mapping[str, Any] = PRICES) -> Row:
    """TODO 1: price one run. Every step is one model call.

    Return in_tokens, out_tokens, total_tokens, llm_calls, tool_calls,
    token_usd (each step at its own model's rates), fee_usd (per tool call;
    unlisted tools are free), usd (both), and token_source (default
    "reported"). ValueError: unknown model (name it) or negative tokens.
    """
    raise NotImplementedError("TODO 1")


def waste_profile(run: Run) -> Row:
    """TODO 2: which steps bought the answer? "route" steps are not counted.

    Useful = the last "answer" step plus all it reaches through "uses". Another
    tool step is "redundant" if an earlier step made the same call (same tool
    and args, in any key order); every other unused step is "dead_end". Return
    total_steps, useful, redundant, dead_end, exec_eff (useful / total) and
    wasted_tokens (in + out of unused steps). ValueError: no "answer" step.
    """
    raise NotImplementedError("TODO 2")


def scorecard(runs: Sequence[Run], prices: Mapping[str, Any] = PRICES) -> List[Row]:
    """TODO 3: one row per (config, category) that has runs.

    Configs in first-appearance order, then CATEGORIES order. Keys: config,
    category, n, successes, success_rate, tokens_per_task, out_share (output /
    all tokens), llm_calls_per_task, tool_calls_per_task, steps_per_task,
    exec_eff (pooled: all useful / all steps), cost_per_task, fee_share (fees /
    usd), cost_per_success, tokens_per_success (both None with 0 successes) and
    estimated (any run estimated). ValueError: unknown category. Don't mutate.
    """
    raise NotImplementedError("TODO 3")


def judge(
    card: Sequence[Row],
    baseline: str,
    candidate: str,
    mix: Mapping[str, float],
    max_drop: float = 0.10,
) -> Row:
    """TODO 4: judge candidate against baseline, per category and at a task mix.

    Return {"rows": [one per category, then "MIX"], "decision": str}. Row keys:
    category, step_reduction and token_reduction (1 - candidate / baseline),
    success_delta (candidate - baseline), baseline_cps, candidate_cps,
    cps_change (candidate / baseline - 1; None if either is None) and verdict:
    "HARMFUL" if success_delta < -max_drop, else "GAIN" if cps_change < 0, else
    "NO_GAIN". MIX uses mix-weighted per-task values; its cost per success is
    weighted cost / weighted success. Decision: "REJECT" if any category is
    HARMFUL, else "ADOPT" if MIX is a GAIN, else "HOLD". ValueError: mix keys
    are not CATEGORIES, weights don't sum to 1, or a config lacks a category.
    """
    raise NotImplementedError("TODO 4")


# ---- Provided: these hand your four functions to runlog_helpers -------------
def live_compare(llm: Any) -> List[Run]:
    """4 questions x 2 answer styles = 8 real model calls."""
    return helpers.live_compare(llm, scorecard)


def report(runs: Sequence[Run]) -> None:
    """Scorecard, waste shares, decisions against the baseline, and picks."""
    helpers.report(runs, run_cost, waste_profile, scorecard, judge)


def main(argv: Sequence[str]) -> int:
    """The We Do steps, then the report; --live adds the 8-call comparison."""
    runs = load_runs()
    print("We Do 1: one trajectory")
    show_run(runs, "baseline-E01")
    print("\nWe Do 2: the naive table")
    naive_table(runs)
    print("\nWe Do 3: the rate card")
    show_prices()
    print("\nWe Do 4: the router, and its one misroute")
    show_run(compose_router(runs), "router-E11")
    print("\nReport")
    report(runs)
    print()
    if "--live" not in argv:
        print("SKIP live comparison: add --live to make 8 real model calls.")
        return 0
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    live_compare(labkit.connect(needs={"text"}, call_budget=20, required=False))
    labkit.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
