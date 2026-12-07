"""
Chapter 5.5 Lab: starter code for the MCTS window planner.

Fill in TODO 1 to TODO 5. Keep the names and signatures: test_lab.py calls them.
The task for each one is in lab.md, section "You Do". Everything else is
provided: the window (window_env.py), and the tree node, one-child expansion,
printing and reports (planner_parts.py). Run `python3 starter.py` at any time.
"""

from __future__ import annotations

# Some imports are only re-exported or are there for the TODOs, and the provided
# wrappers are the same in starter.py and solution.py on purpose.
# pylint: disable=unused-import,duplicate-code
import math  # noqa: F401  (TODO 1 needs it)
import random  # noqa: F401  (TODO 4 needs it)
from typing import Any, Callable, Iterable, Optional

import planner_parts as parts
from planner_parts import (  # noqa: F401  (re-exported for the notebook and tests)
    LLMEvaluator,
    Node,
    build_value_prompt,
    expand,
    parse_value,
    principal_variation,
    print_root,
    tree_stats,
)
from window_env import (  # noqa: F401  (your TODOs use these)
    C_GRID,
    SQRT2,
    is_terminal,
    rollout,
    sample_reward,
)


def uct_score(value_sum: float, visits: int, parent_visits: int, c: float) -> float:
    """TODO 1: UCT = mean reward + c * sqrt(ln(parent visits) / visits)."""
    raise NotImplementedError("TODO 1")


def select_child(node: Node, c: float) -> Node:
    """TODO 2: the child with the highest UCT score; the first one wins a tie."""
    raise NotImplementedError("TODO 2")


def backpropagate(path: list[Node], reward: float) -> None:
    """TODO 3: count the visit and add the reward on every node of the path."""
    raise NotImplementedError("TODO 3")


def run_mcts(
    iterations: int,
    c: float = SQRT2,
    seed: int = 0,
    evaluator: Optional[Callable[[tuple], float]] = None,
) -> Node:
    """TODO 4: select, expand, simulate, backpropagate, `iterations` times."""
    raise NotImplementedError("TODO 4")


def recommend(root: Node) -> str:
    """TODO 5: the most-visited first action; ties go to the higher mean."""
    raise NotImplementedError("TODO 5")


# --- Provided: these run your five functions ------------------------------


def c_sweep(
    iterations: int = 500,
    seeds: Iterable[int] = range(1, 21),
    cs: Iterable[float] = C_GRID,
) -> list:
    """Try each exploration constant on many seeds and print the table."""
    return parts.sweep_table(run_mcts, recommend, iterations, seeds, cs)


def compare_guided(llm: Any, iterations: int = 48, seed: int = 7) -> Optional[dict]:
    """Random rollouts against a model value estimator (at most 16 calls)."""
    return parts.guided_comparison(run_mcts, recommend, llm, iterations, seed)


def report(llm: Any = None) -> None:
    """The analyst summary: the window, flat sampling, the tree, and C."""
    parts.analyst_report(run_mcts, recommend, c_sweep, llm)


def main() -> None:
    """Walk through We Do 1 to 3 and show which TODOs are finished."""
    import sys  # pylint: disable=import-outside-toplevel

    parts.walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
