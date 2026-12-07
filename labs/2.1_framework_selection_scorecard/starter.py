"""
Chapter 2.1 Lab: Framework Selection Scorecard (your working file)

Eight teams at the fictional Westmarch Office of Digital Services each propose an
agent and a framework. The provided functions show the portfolio, the cited fit
matrix, and the scorecard. You write the three TODOs that rank the frameworks,
flag architectural mismatches, and measure how much each answer depends on the
weights. Run `python3 starter.py` at any time (no model calls).
"""

from __future__ import annotations

import itertools  # noqa: F401  (for TODO 3)
from collections import Counter  # noqa: F401  (for TODO 3)
from typing import Optional

# show_matrix is used from the notebook
from board import build_board, show_matrix, show_portfolio  # noqa: F401
from selection_data import (  # noqa: F401  (VETOES is for TODO 1)
    DIMENSIONS,
    EQUAL_WEIGHTS,
    FIT,
    FRAMEWORKS,
    PROJECTS,
    VETOES,
)

# ---------------------------------------------------------------------------
# Provided (the We Do section walks through these; printing code is in board.py)
# ---------------------------------------------------------------------------


def score(
    profile: dict,
    framework: str,
    weights: Optional[dict] = None,
    explain: bool = False,
) -> float:
    """Sum of weight x fit, divided by 2 x sum of weights: 0.0 to 1.0, unrounded."""
    if framework not in FRAMEWORKS:
        raise ValueError(f"unknown framework: {framework!r}")
    weights = EQUAL_WEIGHTS if weights is None else weights
    raw: float = 0
    for dim in DIMENSIONS:
        fit = FIT[dim][profile[dim]][framework]
        raw += weights[dim] * fit
        if explain:
            print(f"  {dim} = {profile[dim]}: weight {weights[dim]} x fit {fit}")
    return raw / (2 * sum(weights[dim] for dim in DIMENSIONS))


def recommend(
    profile: dict, weights: Optional[dict] = None, min_fit: float = 0.5
) -> str:
    """The top-ranked framework, or "NO_FIT" when even it scores below min_fit."""
    name, value = rank(profile, weights)[0]
    return name if value >= min_fit else "NO_FIT"


def board_report(
    evidence: Optional[dict] = None, weights: Optional[dict] = None
) -> list[dict]:
    """Print the portfolio scorecard and what-ifs, and return one dict per project.

    evidence maps a project id to the Evidence of that project's spike. The
    stability column always describes the equal-weight winner.
    """
    return build_board(
        evidence,
        weights,
        rank=rank,
        recommend=recommend,
        audit=audit,
        weight_stability=weight_stability,
    )


# ---------------------------------------------------------------------------
# TODOs
# ---------------------------------------------------------------------------


def rank(profile: dict, weights: Optional[dict] = None) -> list[tuple[str, float]]:
    """TODO 1: (framework, score) best first, without vetoed frameworks.

    weights=None means EQUAL_WEIGHTS. Raise ValueError when the weight keys are
    not exactly DIMENSIONS, a weight is not an int or float (a bool does not
    count) or is negative, all weights are 0, or a profile value is not in
    FIT[dimension] (name the dimension in the message). Drop the frameworks in
    VETOES[flag] for every flag that is true in the profile. Score the rest with
    score(), sort by score (highest first), break ties by FRAMEWORKS order, and
    round each score to 3 decimals.
    """
    raise NotImplementedError("TODO 1")


def audit(profile: dict, proposed: str) -> list[str]:
    """TODO 2: mismatch codes for the proposed framework, in MISMATCH_CODES order.

    Raise ValueError for a framework that is not in FRAMEWORKS. Return [] or:
      OVER_ENGINEERING         LangGraph, linear control flow, simple state
      UNNECESSARY_ABSTRACTION  Semantic Kernel, focused deployment
      CYCLES_AS_WORKAROUNDS    LangChain, cyclic control flow
      FORCED_ITERATION         CrewAI, cyclic control flow
      DETERMINISM_VIOLATION    AutoGen, determinism_required
    """
    raise NotImplementedError("TODO 2")


def weight_stability(profile: dict, levels: tuple = (0, 1, 2, 3)) -> dict:
    """TODO 3: how often the equal-weight winner still wins under other weights.

    Try every vector in itertools.product(levels, repeat=4), in DIMENSIONS
    order, skipping the all-zero one. Return a dict with:
      winner  the equal-weight winner
      share   fraction of vectors it still wins, rounded to 3 decimals
      n       number of vectors tried
      others  {framework: wins} for the other winners, most wins first, then
              FRAMEWORKS order
      label   ROBUST (share >= 0.90), SENSITIVE (>= 0.70), or FRAGILE
    """
    raise NotImplementedError("TODO 3")


def main() -> None:
    """The offline walk-through: portfolio, hand score, scorecard. No model calls."""
    show_portfolio()
    print("\nWorked example by hand: P2, Grant Research Assistant")
    for name in ("LangGraph", "LangChain"):
        print(f"P2 {name}", score(PROJECTS["P2"], name, explain=True))
    print("\nScorecard without spike evidence:")
    board_report(None)


if __name__ == "__main__":
    main()
