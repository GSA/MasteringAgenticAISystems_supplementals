"""
Chapter 5.2 Lab: Tree-of-Thought Search Controller (your file)

The AI review board of the fictional Office of Digital Services, State of
Westbrook, wants evidence before a "deep reasoning mode" is switched on. You
search the Game of 24 breadth-first and depth-first, count every model call, and
measure how often the state rater is wrong.

Write the three functions marked TODO. See lab.md, "You Do", for the exact rules.
game24.py, tot_parts.py, and tot_demo.py are provided; you do not need to edit
them. Read greedy_search in tot_parts.py first: TODO 1 is close to it.

Run `python3 starter.py` for the We Do steps and `python3 test_lab.py` to check.
"""

from __future__ import annotations

# pylint: disable=fixme,unused-import
import sys
from typing import Any, Callable, Optional

import tot_demo
from game24 import (  # noqa: F401  (most are for the TODOs)
    LIVE_PUZZLE,
    IllegalThought,
    State,
    apply_thought,
    solvable,
)
from tot_demo import (  # noqa: F401  (part of this module's API)
    live_peek,
    live_vote,
    show_rules,
    show_tree_size,
    single_pass,
    we_do_replay,
)
from tot_parts import (  # noqa: F401  (most are for the TODOs)
    BudgetExhausted,
    CallMeter,
    Evaluator,
    Proposer,
    SearchResult,
)

# TODO 1: breadth-first search with a beam -----------------------------------


def bfs_search(  # pylint: disable=too-many-locals
    root: State,
    proposer: Proposer,
    evaluator: Evaluator,
    breadth: int,
    max_depth: int,
    meter: CallMeter,
    prune_below: Optional[float] = 1.0,
) -> SearchResult:
    """Beam search: keep the `breadth` best states per depth (lab.md, TODO 1)."""
    raise NotImplementedError("TODO 1")


# TODO 2: depth-first search with a threshold and backtracking ---------------


def dfs_search(
    root: State,
    proposer: Proposer,
    evaluator: Evaluator,
    max_depth: int,
    meter: CallMeter,
    threshold: float = 1.0,
) -> SearchResult:
    """Follow the best child down; back up when it fails (lab.md, TODO 2)."""
    raise NotImplementedError("TODO 2")


# TODO 3: how often is the rater wrong? --------------------------------------


def calibration_report(rated: list) -> dict:
    """How often the rater is wrong, by the exact solver (lab.md, TODO 3)."""
    raise NotImplementedError("TODO 3")


# Provided: the live run and reports, wired to the three functions above -----


def live_tot(
    llm: Any,
    nums: tuple = LIVE_PUZZLE,
    breadth: int = 2,
    k: int = 3,
    max_depth: int = 3,
    budget: int = 14,
    cache: Optional[bool] = None,
) -> tuple:
    """(SearchResult, ValueEvaluator, LLMProposer) for one live BFS."""
    return tot_demo.run_live_tot(
        llm, bfs_search, nums, breadth, k, max_depth, budget, cache
    )


def live_report(llm: Any, out: Callable[[str], Any] = print) -> None:
    """Single pass versus ToT, calibration, and one vote (up to 16 calls)."""
    tot_demo.live_report(llm, live_tot, calibration_report, out)


def compare(out: Callable[[str], Any] = print) -> list:
    """The offline strategy table (no model calls)."""
    return tot_demo.compare(bfs_search, dfs_search, out)


def main() -> None:
    tot_demo.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
