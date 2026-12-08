"""
Chapter 10.5 Lab: Autonomy-Level Controller and Accountability Ledger (starter)

You chair the AI governance board of Harbor County Benefits Services, a made-up
county office with six AI agents. Read lab.md first.

Your job: implement the four functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. The types, the
ledger, the season runner and the brief helpers are provided in board_support.py;
the synthetic fleet is in fleet_sim.py. Read both, edit only this file.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
"""

from __future__ import annotations

import math  # noqa: F401  (TODO 1)  pylint: disable=unused-import
import re  # noqa: F401  (TODO 4)  pylint: disable=unused-import
import sys
from typing import Any, Optional

import board_support as support
from board_support import (  # noqa: F401  pylint: disable=unused-import
    AUTHORITY,
    ID_RE,
    NUM_RE,
    ROSTER,
    Change,
    ControllerPolicy,
    Ledger,
    Recommendation,
    SeasonResult,
    build_brief_prompt,
    claim_classes,
    draft_brief,
    entry_class,
    evidence_problem,
    kill_signal,
    normalize_number,
    print_season,
    rollout_decision,
    sentences,
    show_fleet,
    show_rollout,
    weekly_facts,
)
from fleet_sim import MAX_LEVEL, WeekEvidence  # noqa: F401  pylint: disable=W0611

# pylint: disable=fixme


# ---------------------------------------------------------------------------
# TODO 1
# ---------------------------------------------------------------------------


def audit_sample_size(population: int, max_error_rate: float, confidence: float) -> int:
    """Audits that must all pass to bound the error rate, capped at `population`.

    Raise ValueError unless population is an int and both rates are strictly
    between 0 and 1. Return 0 if population <= 0. See lab.md, TODO 1.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2
# ---------------------------------------------------------------------------


def next_level(
    current: int,
    ev: WeekEvidence,
    history: list[WeekEvidence],
    policy: ControllerPolicy = ControllerPolicy(),
) -> Recommendation:
    """Recommend hold, promote, demote, suspend or notify. First match wins.

    The controller only recommends; it changes nothing. See lab.md, TODO 2, for
    the rule list, the actions, and the reason strings.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3
# ---------------------------------------------------------------------------


def apply_change(
    levels: dict,
    change: Change,
    ledger: Ledger,
    week: int,
    recommendation: Optional[Recommendation] = None,
) -> str:
    """Apply or refuse a change; record the attempt either way; return its ID.

    Never raise for a bad request. See lab.md, TODO 3, for the checks and the
    exact messages.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4
# ---------------------------------------------------------------------------


def check_brief(text: str, facts: dict) -> list[str]:
    """Problems in a drafted brief; [] means it matches the record.

    See lab.md, TODO 4, for the four rules and the exact messages.
    """
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: connect the machinery to the functions above
# ---------------------------------------------------------------------------


def _this_module() -> Any:
    return sys.modules[__name__]


def run_season(
    weeks: int = 12,
    mode: str = "controller",
    audits_override: Optional[dict[str, int]] = None,
    policy: Optional[ControllerPolicy] = None,
    impl: Any = None,
) -> SeasonResult:
    """Run the season with this module's functions (see board_support)."""
    return support.run_season(
        impl or _this_module(), weeks, mode, audits_override, policy
    )


def compare_policies(include_controller: bool = True) -> dict:
    """12-week totals for each way of overseeing the fleet."""
    return support.compare_policies(_this_module(), include_controller)


def brief_with_repair(
    llm: Any, facts: dict, max_rounds: int = 2, cache: Optional[bool] = None
) -> tuple[str, list[str], int]:
    """Draft, check and repair with this module's check_brief."""
    return support.brief_with_repair(llm, facts, check_brief, max_rounds, cache)


def show_brief(llm: Any, facts: dict) -> None:
    """Draft the brief and print what the checker says."""
    support.show_brief(_this_module(), llm, facts)


def todo_status() -> bool:
    """Print which TODOs are finished."""
    return support.todo_status(_this_module())


def main() -> None:
    """The whole walk-through (`python3 starter.py` or `solution.py`)."""
    support.walk_through(_this_module())


if __name__ == "__main__":
    main()
