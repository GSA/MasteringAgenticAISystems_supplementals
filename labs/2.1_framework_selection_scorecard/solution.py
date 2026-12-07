"""
Chapter 2.1 Lab: Framework Selection Scorecard (reference solution)

Eight teams at the fictional Westmarch Office of Digital Services each propose an
agent and a framework. This module ranks five frameworks with a cited fit matrix,
flags architectural mismatches, and measures how much each answer depends on the
weights. Run `python3 solution.py` for the scorecard (no model calls).
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Optional

# show_matrix is used from the notebook
from board import build_board, show_matrix, show_portfolio  # noqa: F401
from selection_data import (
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
    """TODO 1: (framework, score) best first, without vetoed frameworks."""
    weights = EQUAL_WEIGHTS if weights is None else weights
    if set(weights) != set(DIMENSIONS):
        raise ValueError(f"weights need exactly these keys: {DIMENSIONS}")
    for dim, value in weights.items():
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not number or value < 0:
            raise ValueError(f"weight for {dim} must be a number >= 0: {value!r}")
    if not any(weights.values()):
        raise ValueError("at least one weight must be above 0")
    for dim in DIMENSIONS:
        if profile.get(dim) not in FIT[dim]:
            raise ValueError(f"unknown value for {dim}: {profile.get(dim)!r}")
    vetoed = {f for flag, names in VETOES.items() if profile.get(flag) for f in names}
    scored = [(f, score(profile, f, weights)) for f in FRAMEWORKS if f not in vetoed]
    # round(..., 9) keeps exact ties tied when the weights are floats
    scored.sort(key=lambda item: (-round(item[1], 9), FRAMEWORKS.index(item[0])))
    return [(name, round(value, 3)) for name, value in scored]


def audit(profile: dict, proposed: str) -> list[str]:
    """TODO 2: mismatch codes for the proposed framework, in MISMATCH_CODES order."""
    if proposed not in FRAMEWORKS:
        raise ValueError(f"unknown framework: {proposed!r}")
    flow = profile["control_flow"]
    simple_chain = flow == "linear" and profile["state"] == "simple"
    checks = [
        ("OVER_ENGINEERING", proposed == "LangGraph" and simple_chain),
        (
            "UNNECESSARY_ABSTRACTION",
            proposed == "Semantic Kernel" and profile["deployment"] == "focused",
        ),
        ("CYCLES_AS_WORKAROUNDS", proposed == "LangChain" and flow == "cyclic"),
        ("FORCED_ITERATION", proposed == "CrewAI" and flow == "cyclic"),
        (
            "DETERMINISM_VIOLATION",
            proposed == "AutoGen" and bool(profile["determinism_required"]),
        ),
    ]
    return [code for code, hit in checks if hit]


def weight_stability(profile: dict, levels: tuple = (0, 1, 2, 3)) -> dict:
    """TODO 3: how often the equal-weight winner still wins under other weights."""
    winner = rank(profile)[0][0]
    counts: Counter[str] = Counter()
    for vector in itertools.product(levels, repeat=len(DIMENSIONS)):
        if any(vector):
            counts[rank(profile, dict(zip(DIMENSIONS, vector)))[0][0]] += 1
    total = sum(counts.values())
    share = counts[winner] / total
    label = "ROBUST" if share >= 0.9 else "SENSITIVE" if share >= 0.7 else "FRAGILE"
    others = sorted(
        (f for f in counts if f != winner),
        key=lambda f: (-counts[f], FRAMEWORKS.index(f)),
    )
    return {
        "winner": winner,
        "share": round(share, 3),
        "n": total,
        "others": {f: counts[f] for f in others},
        "label": label,
    }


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
