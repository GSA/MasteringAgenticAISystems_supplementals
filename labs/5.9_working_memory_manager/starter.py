"""
Chapter 5.9 Lab: working-memory manager (your work).

Implement the three functions marked TODO. Keep their names and signatures.
`python3 starter.py` walks through the lab; `python3 test_lab.py` checks you.
The types and helpers you need come from wm_env.py.
"""

from __future__ import annotations

import sys
from typing import Callable

from wm_env import (  # noqa: F401  # pylint: disable=unused-import
    TIER_SPLIT,
    Budget,
    BudgetError,
    Context,
    MemoryState,
    SummaryCheck,
    count_tokens,
    critical_terms,
    search_archive,
    walkthrough,
    wants_recall,
)


def plan_budget(  # pylint: disable=dangerous-default-value
    window: int,
    system_tokens: int,
    task_tokens: int,
    output_reserve: int,
    reserve_pct: int = 15,
    split: dict = TIER_SPLIT,
) -> Budget:
    """Reserve output and a safety margin first; split what is left for history."""
    # TODO 1: safety is reserve_pct of the window, rounded up with integers.
    #   history = what is left; ledger, summaries and page_in take their percent
    #   of history (rounded down) and recent gets the remainder.
    #   Raise ValueError for bad input or when no history is left (see lab.md).
    raise NotImplementedError("TODO 1")


def assemble_hierarchical(
    mem: MemoryState, budget: Budget, search: Callable = search_archive
) -> Context:
    """Pinned facts, summaries, recalled turns, then recent turns, each capped."""
    # TODO 2: the current turn is mem.recent[-1]. Fill the four tiers within
    #   budget.ledger, budget.summaries, budget.page_in and budget.recent, record
    #   every item left out, and do not change mem (see lab.md for each rule).
    raise NotImplementedError("TODO 2")


def validate_summary(
    source: str, summary: str, max_ratio: float = 0.35
) -> SummaryCheck:
    """What disappeared, what appeared from nowhere, and how long is it."""
    # TODO 3: compare critical_terms(source) with the summary in both directions,
    #   compute coverage and the length ratio, and decide ok (see lab.md).
    raise NotImplementedError("TODO 3")


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
