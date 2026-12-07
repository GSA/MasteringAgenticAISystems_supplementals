"""
Chapter 5.3 Lab: self-consistency voter (reference solution, same API as starter.py).

Run it:  python3 solution.py   (prints the We Do outputs and the report; no model)

The result types, We Do helpers and report are provided in voter_tools.py and
re-exported here, so `solution.sc_cost(5)` and `solution.report(bank)` work.
"""

from __future__ import annotations

import re
import sys
from typing import Any, Callable

import voter_tools
from sample_bank import Bank
from voter_tools import (
    NUMBER,
    AdaptiveResult,
    SamplesExhausted,
    VoteResult,
    from_list,
    last_number,
    last_number_failures,
    raw_answer,
    sc_cost,
    show_question,
)

__all__ = [
    "NUMBER",
    "AdaptiveResult",
    "SamplesExhausted",
    "VoteResult",
    "adaptive_vote",
    "evaluate",
    "extract_answer",
    "from_list",
    "last_number",
    "last_number_failures",
    "main",
    "raw_answer",
    "report",
    "route",
    "sc_cost",
    "show_question",
    "vote",
]


def extract_answer(text: str, kind: str) -> str | None:
    """TODO 1: the normalized final answer of one chain, or None to abstain.

    kind is "number" or "choice"; anything else raises ValueError.
    """
    if kind not in ("number", "choice"):
        raise ValueError(f"unknown kind: {kind!r}")
    value = raw_answer(text)
    if not value:
        return None
    if kind == "number":
        match = NUMBER.search(value)
        if match is None:
            return None
        digits = match.group(0).replace(",", "")
        return digits.rstrip("0").rstrip(".") if "." in digits else digits
    letter = re.search(r"\b[A-D]\b", value.upper().replace("OPTION", " "))
    return letter.group(0) if letter else None


def vote(answers: list[str | None], weights: list[float] | None = None) -> VoteResult:
    """TODO 2: majority vote, or quality-weighted vote when weights are given."""
    if weights is not None and len(weights) != len(answers):
        raise ValueError("answers and weights differ in length")
    if weights is not None and any(w < 0 for w in weights):
        raise ValueError("weights must not be negative")
    tally: dict[str, float] = {}  # keeps first-appearance order
    for i, answer in enumerate(answers):
        if answer is not None:
            weight = 1.0 if weights is None else weights[i]
            tally[answer] = tally.get(answer, 0.0) + weight
    n_valid = sum(answer is not None for answer in answers)
    n_abstain = len(answers) - n_valid
    if not tally:
        return VoteResult(None, 0.0, False, 0, n_abstain)
    top = max(tally.values())
    leaders = [answer for answer, score in tally.items() if top - score <= 1e-9]
    total = sum(tally.values())
    share = tally[leaders[0]] / total if total else 0.0
    return VoteResult(leaders[0], share, len(leaders) > 1, n_valid, n_abstain, tally)


def adaptive_vote(
    draw: Callable[[], str | None],
    k_min: int = 3,
    k_max: int = 10,
    unanimous_stop: bool = True,
) -> AdaptiveResult:
    """TODO 3: draw k_min samples, then more only while they can matter."""
    if not 1 <= k_min <= k_max:
        raise ValueError("need 1 <= k_min <= k_max")
    drawn = [draw() for _ in range(k_min)]
    while True:
        result = vote(drawn)
        counts = sorted(result.tally.values(), reverse=True)
        lead = sum(counts[:1]) - sum(counts[1:2])  # leader minus runner-up
        agreed = result.n_valid == k_min and len(counts) == 1
        if unanimous_stop and len(drawn) == k_min and agreed:
            reason = "unanimous_start"
        elif lead > k_max - len(drawn):
            reason = "decided"
        elif len(drawn) == k_max:
            reason = "budget"
        else:
            drawn.append(draw())
            continue
        return AdaptiveResult(result.answer, len(drawn), reason, result)


def route(
    result: VoteResult,
    auto_at: float = 0.8,
    review_at: float = 0.6,
    min_valid: int = 3,
) -> str:
    """TODO 4: "ANSWER", "ANSWER_WITH_REVIEW" or "ESCALATE" from the vote."""
    if not 0 < review_at <= auto_at <= 1:
        raise ValueError("need 0 < review_at <= auto_at <= 1")
    if result.answer is None or result.tie or result.n_valid < min_valid:
        return "ESCALATE"
    if result.share >= auto_at:
        return "ANSWER"
    if result.share >= review_at:
        return "ANSWER_WITH_REVIEW"
    return "ESCALATE"


# --- Provided -----------------------------------------------------------------


def evaluate(bank: Bank) -> dict[str, Any]:
    """Run every voting policy on the bank with the functions above."""
    return voter_tools.evaluate(sys.modules[__name__], bank)


def report(bank: Bank) -> None:
    """Print the policy, question-type and routing tables."""
    voter_tools.report(sys.modules[__name__], bank)


def main() -> None:
    """We Do steps 1 to 3, then the report."""
    voter_tools.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
