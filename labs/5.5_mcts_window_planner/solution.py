"""
Chapter 5.5 Lab: reference solution for the MCTS window planner.

Same public API as starter.py. Try your own version before reading this one.
Run it with `python3 solution.py`. It needs no model for anything except the
optional value-estimator comparison.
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
    if visits < 0 or c < 0:
        raise ValueError("visits and c must not be negative")
    if visits == 0:
        return math.inf  # an untried child always goes first
    if parent_visits < visits:
        raise ValueError("a child cannot have more visits than its parent")
    return value_sum / visits + c * math.sqrt(math.log(parent_visits) / visits)


def select_child(node: Node, c: float) -> Node:
    """TODO 2: the child with the highest UCT score; the first one wins a tie."""
    if not node.children:
        raise ValueError("this node has no children to select from")
    # max() keeps the first of equal scores, and children keep insertion order.
    return max(
        node.children.values(),
        key=lambda child: uct_score(child.W, child.N, node.N, c),
    )


def backpropagate(path: list[Node], reward: float) -> None:
    """TODO 3: count the visit and add the reward on every node of the path."""
    if not 0 <= reward <= 1:
        raise ValueError(f"reward must be between 0 and 1, got {reward!r}")
    for node in path:
        node.N += 1
        node.W += reward  # one agent, so the reward is never negated


def run_mcts(
    iterations: int,
    c: float = SQRT2,
    seed: int = 0,
    evaluator: Optional[Callable[[tuple], float]] = None,
) -> Node:
    """TODO 4: select, expand, simulate, backpropagate, `iterations` times."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    # One generator for the whole search (a seeded simulation, not security).
    rng = random.Random(seed)  # nosec B311
    root = Node(())
    for _ in range(iterations):  # the hard budget
        node = root
        path = [root]
        # Selection: walk down while every action here has already been tried.
        while not node.untried and not is_terminal(node.state):
            node = select_child(node, c)
            path.append(node)
        # Expansion: add exactly one child.
        if not is_terminal(node.state):
            node = expand(node)
            path.append(node)
        # Simulation: run a finished plan, or estimate an unfinished one.
        reward: float
        if is_terminal(node.state):
            reward = sample_reward(node.state, rng)
        elif evaluator is None:
            reward = rollout(node.state, rng)
        else:
            reward = evaluator(node.state)
        # Backpropagation (it rejects a reward outside 0 to 1).
        backpropagate(path, reward)
    return root


def recommend(root: Node) -> str:
    """TODO 5: the most-visited first action; ties go to the higher mean."""
    if not root.children:
        raise ValueError("search first: the root has no children")
    best = max(root.children.values(), key=lambda child: (child.N, child.mean))
    return str(best.action)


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
