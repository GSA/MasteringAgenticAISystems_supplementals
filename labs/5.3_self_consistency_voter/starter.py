"""
Chapter 5.3 Lab: self-consistency voter. You edit this file (TODO 1 to TODO 4).

Run it:  python3 starter.py    (prints the We Do outputs and your report; no model)
Check:   python3 test_lab.py

The result types, We Do helpers and report are provided in voter_tools.py and
re-exported here, so `starter.sc_cost(5)` and `starter.report(bank)` work.
"""

from __future__ import annotations

import re  # noqa: F401  # pylint: disable=unused-import  # for your TODO 1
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
    raise NotImplementedError("TODO 1")


def vote(answers: list[str | None], weights: list[float] | None = None) -> VoteResult:
    """TODO 2: majority vote, or quality-weighted vote when weights are given."""
    raise NotImplementedError("TODO 2")


def adaptive_vote(
    draw: Callable[[], str | None],
    k_min: int = 3,
    k_max: int = 10,
    unanimous_stop: bool = True,
) -> AdaptiveResult:
    """TODO 3: draw k_min samples, then more only while they can matter."""
    raise NotImplementedError("TODO 3")


def route(
    result: VoteResult,
    auto_at: float = 0.8,
    review_at: float = 0.6,
    min_valid: int = 3,
) -> str:
    """TODO 4: "ANSWER", "ANSWER_WITH_REVIEW" or "ESCALATE" from the vote."""
    raise NotImplementedError("TODO 4")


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
