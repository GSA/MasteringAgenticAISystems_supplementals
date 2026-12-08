"""
Chapter 5.12 lab: your working file.

Train a tabular Q-learning agent to route permit cases, then check whether a
"+5 per stage" bonus teaches it to close cases or to bounce them.

Implement TODO 1 to TODO 4 (instructions in lab.md, section "You Do"), then run:

    python3 starter.py      (offline; no model, no third-party packages)
    python3 test_lab.py
"""

# Q is the textbook name for the table, and the signatures follow the algorithm.
# pylint: disable=invalid-name,too-many-arguments,too-many-positional-arguments
# pylint: disable=too-many-locals
# starter.py and solution.py repeat the same provided code on purpose.
# pylint: disable=duplicate-code

from __future__ import annotations

import random
import sys
from typing import Any, Collection, Dict, Iterable, List, Optional

import case_report
from case_env import (
    GAMMA,
    WORKFLOW,
    Env,
    QTable,
    RewardFn,
    TrainResult,
    naive_progress_bonus,
    random_baseline,
    show_workflow,
    solve_with_dp,
)
from case_report import propose_potential

__all__ = [
    "TrainResult",
    "show_workflow",
    "solve_with_dp",
    "naive_progress_bonus",
    "random_baseline",
    "epsilon_greedy",
    "td_update",
    "train_q",
    "potential_shaping",
    "value_propagation",
    "compare_rewards",
    "seed_sweep",
    "propose_potential",
    "live_potential_demo",
    "report",
    "main",
]


def epsilon_greedy(q_row: List[float], epsilon: float, rng: random.Random) -> int:
    """TODO 1: explore with probability epsilon, otherwise take the best action.

    Draw rng.random() exactly once. Below epsilon, return a random index from
    rng.randrange; otherwise the index of the largest value (ties: lowest).
    ValueError for an empty q_row or an epsilon outside 0 to 1.
    """
    raise NotImplementedError("TODO 1")


def td_update(
    Q: QTable,
    s: str,
    a: int,
    r: float,
    s_next: str,
    done: bool,
    alpha: float,
    gamma: float,
) -> float:
    """TODO 2: move Q[s][a] toward the TD target and return the TD error.

    The target is r if done, else r + gamma * max(Q[s_next]). Terminal states
    have no row in Q, so never read Q[s_next] when done.
    """
    raise NotImplementedError("TODO 2")


def train_q(
    env: Env = WORKFLOW,
    episodes: int = 1000,
    *,
    seed: int = 7,
    alpha: float = 0.5,
    gamma: float = GAMMA,
    eps_start: float = 1.0,
    eps_min: float = 0.01,
    eps_decay: float = 0.995,
    max_steps: int = 50,
    reward_fn: Optional[RewardFn] = None,
    snapshot_at: Collection[int] = (),
) -> TrainResult:
    """TODO 3: learn a Q-table from episodes of trial and error.

    Learn from reward_fn's number when given, but report true rewards. Record
    each episode's epsilon, return, length and outcome, copy the Q-table after
    the episodes in snapshot_at, then decay epsilon. See lab.md for the steps.
    """
    raise NotImplementedError("TODO 3")


def potential_shaping(phi: Dict[str, float], gamma: float) -> RewardFn:
    """TODO 4: potential-based shaping.

    Return fn(s, a, r, s_next, done) that gives
    r + gamma * phi[s_next] - phi[s], counting phi[s_next] as 0 when done.
    """
    raise NotImplementedError("TODO 4")


# --- provided below this line: identical in starter.py and solution.py ---

THIS = sys.modules[__name__]  # the reports call the functions defined above


def value_propagation(
    result: Optional[TrainResult] = None,
) -> Dict[str, Dict[str, float]]:
    """V(s) at episodes 19, 50, 100 and 1000, next to the exact optimum."""
    return case_report.value_propagation(THIS, result)


def compare_rewards(seed: int = 7) -> List[Dict[str, Any]]:
    """True reward, naive +5 bonus and potential shaping, judged on true rewards."""
    return case_report.compare_rewards(THIS, seed)


def seed_sweep(seeds: Iterable[int] = range(20)) -> Dict[str, Dict[str, int]]:
    """Where each reward design ends up across many seeds."""
    return case_report.seed_sweep(THIS, seeds)


def live_potential_demo(llm: Any) -> Optional[Dict[str, float]]:
    """Optional: a real model rates the stages; compare two uses of its hint."""
    return case_report.live_potential_demo(THIS, llm)


def report(sweep: bool = False) -> None:
    """The whole decision in printed tables (the Analyst path)."""
    case_report.report(THIS, sweep)


def main() -> None:
    """The We Do steps, then your comparison. Never needs a model."""
    case_report.main(THIS)


if __name__ == "__main__":
    main()
