"""
Chapter 5.2 Lab: Tree-of-Thought Search Controller (reference solution)

Run `python3 solution.py` for the We Do steps and the offline comparison.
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


def _expand(
    state: State, proposer: Proposer, meter: CallMeter, result: SearchResult, seen: set
) -> tuple:
    """One propose call, then keep the legal new children: (goal or None, live)."""
    thoughts = proposer.propose(state, meter)
    result.expanded += 1
    children = []
    for thought in thoughts:
        try:
            child = apply_thought(state, thought)
        except IllegalThought:
            result.illegal += 1
            continue
        if child.key in seen:
            result.duplicates += 1
            continue
        seen.add(child.key)
        result.generated += 1
        if child.is_goal:
            return child, []
        if not child.is_terminal:  # a lone number that is not 24 is dead
            children.append(child)
    return None, children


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
    result = SearchResult()
    frontier = [root]
    try:
        for _ in range(max_depth):
            seen: set = set()  # merge repeats across the whole depth
            children: list = []
            for state in frontier:
                goal, found = _expand(state, proposer, meter, result, seen)
                if goal is not None:
                    return result.finish("found", meter, goal)
                children += found
            values = evaluator.score(children, meter) if children else []
            survivors = [
                (child, value)
                for child, value in zip(children, values)
                if prune_below is None or value >= prune_below
            ]
            result.pruned += len(children) - len(survivors)
            if not survivors:
                return result.finish("exhausted", meter)
            survivors.sort(key=lambda pair: -pair[1])  # stable: ties keep order
            frontier = [child for child, _ in survivors[:breadth]]
        return result.finish("max_depth", meter)
    except BudgetExhausted:
        return result.finish("budget", meter)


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
    result = SearchResult()

    def visit(state: State, depth: int) -> Optional[State]:
        if depth == max_depth:
            return None
        goal, children = _expand(state, proposer, meter, result, set())
        if goal is not None:
            return goal
        values = evaluator.score(children, meter) if children else []
        kept = [(c, v) for c, v in zip(children, values) if v >= threshold]
        result.pruned += len(children) - len(kept)
        for child, _ in sorted(kept, key=lambda pair: -pair[1]):
            goal = visit(child, depth + 1)
            if goal is not None:
                return goal
            result.backtracks += 1
        return None

    try:
        goal = visit(root, 0)
    except BudgetExhausted:
        return result.finish("budget", meter)
    return result.finish("exhausted" if goal is None else "found", meter, goal)


# TODO 3: how often is the rater wrong? --------------------------------------


def calibration_report(rated: list) -> dict:
    """How often the rater is wrong, by the exact solver (lab.md, TODO 3)."""
    counts = {"sure": 0, "maybe": 0, "impossible": 0}
    right = dict(counts)  # how many under each label really are solvable
    for state, label in rated:
        clean = label.strip().lower()
        if clean not in counts:
            raise ValueError(f"unknown rating: {label!r}")
        counts[clean] += 1
        right[clean] += solvable(state)
    pruned = counts["impossible"]
    kept = counts["sure"] + counts["maybe"]
    wasted = kept - right["sure"] - right["maybe"]
    return {
        "n": pruned + kept,
        "counts": counts,
        "solvable": right,
        "false_prune_rate": right["impossible"] / pruned if pruned else None,
        "wasted_keep_rate": wasted / kept if kept else None,
    }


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
