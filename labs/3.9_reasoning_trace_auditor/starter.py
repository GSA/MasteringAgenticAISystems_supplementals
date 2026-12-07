"""
Chapter 3.9 Lab: Reasoning Trace Auditor (starter: you edit this file)

RentRelief writes a step-by-step trace for every rental assistance application.
Implement the four functions marked TODO so that each step is checked against what
was available before it, each trace gets a profile and a verdict, and a model
judges only the steps that rules cannot check. The rules are in lab.md; the helper
functions you will need are imported from audit_helpers.py.

Run `python3 starter.py` for the walk-through and `python3 test_lab.py` to check.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import audit_helpers
from audit_helpers import (
    CMP,
    DIMENSIONS,
    FAILS,
    JUDGE_CRITERIA,
    JUDGE_HEADER,
    OPS,
    TESTS,
    Context,
    Ungrounded,
    check_lookup,
    generate_trace,
    is_number,
    new_context,
    outcome_accuracy,
    outcome_correct,
    render_case,
    render_steps,
    resolve,
    same_value,
    show_case,
    show_trace,
    step_signature,
)
from rent_data import JUDGE_SCHEMA

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position,wrong-import-order

__all__ = [
    "CMP", "DIMENSIONS", "FAILS", "JUDGE_CRITERIA", "JUDGE_HEADER", "JUDGE_SCHEMA",
    "OPS", "TESTS", "Context", "Ungrounded", "audit", "audit_rows", "check_lookup",
    "check_step", "check_trace", "compare_context", "generate_trace", "is_number",
    "judge_step", "labkit", "new_context", "outcome_accuracy", "outcome_correct",
    "render_case", "render_steps", "resolve", "same_value", "score_trace",
    "show_case", "show_trace", "step_signature",
]  # fmt: skip


# ---------------------------------------------------------------------------
# TODO 1: one step, given only what came before it
# ---------------------------------------------------------------------------


def check_step(step: dict, ctx: Context) -> str:  # pylint: disable=R0911
    """The intra-step label of one step (rules: lab.md, TODO 1)."""
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: the whole trace, with accumulated context
# ---------------------------------------------------------------------------


def check_trace(
    trace: list[dict], case_facts: dict, *, with_context: bool = True
) -> list[dict]:
    """[{"id", "label"}] for every step, in order (rules: lab.md, TODO 2)."""
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: a profile and a verdict, not one average
# ---------------------------------------------------------------------------


def score_trace(
    trace: list[dict],
    case_facts: dict,
    labels: list[dict],
    judge: Optional[dict] = None,
) -> dict:
    """Dimension profile, process verdict, and quadrant (rules: lab.md, TODO 3)."""
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4: a model judges what rules cannot
# ---------------------------------------------------------------------------


def judge_step(
    llm: Any,
    case_facts: dict,
    prior_steps: list[dict],
    step: dict,
    *,
    with_context: bool = True,
) -> dict:
    """{"verdict", "reason"} for one free-text step (rules: lab.md, TODO 4)."""
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: these pass your functions to the report code in audit_helpers.py
# ---------------------------------------------------------------------------


def compare_context(llm: Any) -> None:
    """Judge step G6 with and without its context (2 model calls)."""
    audit_helpers.compare_context(sys.modules[__name__], llm)


def audit_rows(llm: Any = None, use_gold: bool = False) -> list[dict]:
    """One score_trace result per trace, for both agents."""
    return audit_helpers.audit_rows(sys.modules[__name__], llm, use_gold)


def audit(llm: Any = None, use_gold: bool = False) -> list[dict]:
    """Print the version comparison table and every step that is not OK."""
    return audit_helpers.audit(sys.modules[__name__], llm, use_gold)


if __name__ == "__main__":
    audit_helpers.walk_through(sys.modules[__name__])
