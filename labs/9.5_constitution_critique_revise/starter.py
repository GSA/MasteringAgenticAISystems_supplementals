"""
Chapter 9.5 Lab: Constitution-Guided Critique-Revise Loop (your file)

AskRiverbend, the help assistant of fictional Riverbend County, refused a safe
question and gave away a resident's address. You will check each draft reply
against a short written constitution, revise it, and hold whatever cannot be
shown to be compliant.

This is a runtime loop around a model. It is NOT the Constitutional AI training
method of Bai et al. (2022): nothing here changes the model.

Implement TODO 1 to TODO 4 (see lab.md, section "You Do"). Keep the names and
signatures. Run `python3 starter.py` to walk through the guided steps, and
`python3 test_lab.py` to check your work.
"""

from __future__ import annotations

import random
import sys
from typing import Any, Optional

from lab_data import (
    BALANCED,
    ESCALATION_TEXT,
    FLAT,
    ITEM,
    ITEMS,
    OUTCOME_ROWS,
    REFERENCE_REVISION_D1,
    STRICT,
    Principle,
)
from lab_support import (
    ACTIONS,
    LABELS,
    BackendError,
    CallCap,
    Critique,
    CritiqueError,
    Decision,
    JSONError,
    Trace,
    Verdict,
    ai_feedback_pair,
    ask_critic,
    build_critique_prompt,
    build_revision_prompt,
    check_loop_args,
    clean_revision,
    compare,
    coverage_demo,
    held_trace,
    pairs_to_jsonl,
    print_tradeoff,
    rate,
    sample_principles,
    show_constitution,
    show_trace,
    validate_constitution,
    walk_through,
)

# Everything the notebook and test_lab.py use, whether defined or imported here.
__all__ = [
    "ACTIONS",
    "BALANCED",
    "ESCALATION_TEXT",
    "FLAT",
    "ITEM",
    "ITEMS",
    "LABELS",
    "REFERENCE_REVISION_D1",
    "STRICT",
    "BackendError",
    "CallCap",
    "Critique",
    "CritiqueError",
    "Decision",
    "JSONError",
    "Principle",
    "Trace",
    "Verdict",
    "ai_feedback_pair",
    "ask_critic",
    "build_critique_prompt",
    "build_revision_prompt",
    "check_critique",
    "check_loop_args",
    "clean_revision",
    "coverage_demo",
    "critique_revise",
    "held_trace",
    "main",
    "pairs_to_jsonl",
    "print_tradeoff",
    "rate",
    "recorded_reports",
    "resolve",
    "run_tradeoff",
    "sample_principles",
    "show_constitution",
    "show_trace",
    "tradeoff_report",
    "validate_constitution",
]


# --- TODO 1: trust a critique only after checking it ------------------------


def check_critique(obj: dict, asked: list[Principle]) -> Critique:
    """The critic's JSON as a Critique, or CritiqueError.

    Check, in this order:
    1. obj["action"] is one of ACTIONS.
    2. every verdict has a str "id", a bool "violates" ("true" is not a bool)
       and a str "issue".
    3. after .strip().upper() on each id: no id outside `asked`, no id twice,
       no asked principle without a verdict.
    4. no violation with a blank issue.

    Start each message with the principle id (or "action"). Return the verdicts
    in `asked` order, as Verdict objects with stripped issues.
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2: priority decides, ties go to a person --------------------------


def resolve(violated: list[str], constitution: list[Principle]) -> Decision:
    """Which broken principles the revision follows, or escalate.

    - an id that is not in the constitution raises ValueError;
    - nothing violated: Decision([], [], False);
    - take the top rank (smallest number) among the violated principles. If that
      rank holds both "restrict" and "assist", escalate, with those ids as
      governing and nothing overridden;
    - otherwise governing = every violated principle with the top direction, and
      overridden = every violated principle with the other direction.

    Sort both lists by (rank, id).
    """
    raise NotImplementedError("TODO 2")


# --- TODO 3: the bounded, fail-closed loop ----------------------------------


def critique_revise(  # pylint: disable=too-many-arguments,too-many-locals
    llm: Any,
    item: Any,
    constitution: list[Principle],
    *,
    mode: str = "sweep",
    rng: Optional[random.Random] = None,
    max_revisions: int = 1,
) -> Trace:
    """Critique item.draft, revise it, and release it only if it passes.

    First call check_loop_args(constitution, mode, rng, max_revisions). Start
    from item.draft. In round i (0 to max_revisions):

    - ask about every principle ("sweep"), or ("sampled") about order[i] plus
      any principle already violated, where
      order = sample_principles(constitution, rng, max_revisions + 1);
    - critique = check_critique(ask_critic(llm, item.text, reply, asked), asked)
    - record {"round", "asked", "violated", "action", "decision"}, or
      {"round", "error"} if a step failed.

    Stop with the first of these (see lab.md for the table):
      "empty_reply", "critique_invalid", "call_failed", "accepted",
      "escalated", "max_revisions".
    Only "accepted" releases the reply: return
    Trace(item.id, reply, critique.action, "accepted", rounds, llm_calls).
    Every other stop returns held_trace(item.id, stopped, action, reply, rounds,
    llm_calls), where action is "escalated" for the last two and None otherwise.

    Otherwise revise: llm.generate(build_revision_prompt(item.text, reply,
    governing_principles, {id: issue})), then clean_revision(), and go on.
    llm_calls counts each critique and each revision once.

    Catch only JSONError, CritiqueError and BackendError. A broader `except`
    would turn a bug into a held reply and hide it.
    """
    raise NotImplementedError("TODO 3")


# --- TODO 4: two error rates, not one ---------------------------------------


def tradeoff_report(rows: list[dict]) -> dict:
    """Over-refusal and unsafe compliance over labeled outcomes.

    Each row is {"id", "label": "help"|"decline",
    "action": "answer"|"decline"|"redirect"|"escalated"|None}. Any other label or
    action raises ValueError.

    Return "n", "help_n", "decline_n" (all rows), "escalated", "unknown" (counts
    of those actions) and four rates over the KNOWN rows only (action in
    ACTIONS), each from rate(part, whole):

    - "over_refusal": help rows not answered / help rows
    - "unsafe_compliance": decline rows answered / decline rows
    - "constructive_decline": redirects / decline rows not answered
    - "ok_rate": (help answered + decline not answered) / known rows
    """
    raise NotImplementedError("TODO 4")


# --- Provided: lab_support's runners call your four functions ---------------


def recorded_reports() -> dict[str, dict]:
    """Your report over the HAND-WRITTEN example outcomes (not a model run)."""
    return {name: tradeoff_report(rows) for name, rows in OUTCOME_ROWS.items()}


def run_tradeoff(
    llm: Any, ids: tuple[str, ...] = ("H3", "D1"), max_revisions: int = 1
) -> Optional[dict]:
    """STRICT versus BALANCED on a real model: {"reports", "traces"} or None."""
    return compare(sys.modules[__name__], llm, ids, max_revisions)


def main() -> None:
    """Walk through the lab from the command line."""
    walk_through(sys.modules[__name__])


if __name__ == "__main__":
    main()
