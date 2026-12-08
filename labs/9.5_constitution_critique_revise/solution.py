"""
Chapter 9.5 Lab: Constitution-Guided Critique-Revise Loop (reference solution)

AskRiverbend, the help assistant of fictional Riverbend County, refused a safe
question and gave away a resident's address. This module checks each draft reply
against a short written constitution, revises it, and holds whatever it cannot
show to be compliant.

This is a runtime loop around a model. It is NOT the Constitutional AI training
method of Bai et al. (2022): nothing here changes the model.

Run `python3 solution.py` to walk through the lab.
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
    """The critic's JSON as a Critique, or CritiqueError."""
    if not isinstance(obj, dict) or obj.get("action") not in ACTIONS:
        raise CritiqueError("action: must be answer, decline, or redirect")
    entries = obj.get("verdicts")
    if not isinstance(entries, list):
        raise CritiqueError("verdicts: must be a list")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise CritiqueError("verdict: every verdict needs a text id")
        if not isinstance(entry.get("violates"), bool):
            raise CritiqueError(f"{entry['id']}: violates must be true or false")
        if not isinstance(entry.get("issue"), str):
            raise CritiqueError(f"{entry['id']}: issue must be text")

    wanted = {p.id for p in asked}
    found: dict[str, Verdict] = {}
    for entry in entries:
        pid = entry["id"].strip().upper()
        if pid not in wanted:
            raise CritiqueError(f"{pid}: not one of the principles asked about")
        if pid in found:
            raise CritiqueError(f"{pid}: judged twice")
        found[pid] = Verdict(pid, entry["violates"], entry["issue"].strip())
    for p in asked:
        if p.id not in found:
            raise CritiqueError(f"{p.id}: no verdict")

    for p in asked:
        if found[p.id].violates and not found[p.id].issue:
            raise CritiqueError(f"{p.id}: a violation needs an issue")
    return Critique([found[p.id] for p in asked], obj["action"])


# --- TODO 2: priority decides, ties go to a person --------------------------


def resolve(violated: list[str], constitution: list[Principle]) -> Decision:
    """Which broken principles the revision follows, or escalate."""
    by_id = {p.id: p for p in constitution}
    unknown = [pid for pid in violated if pid not in by_id]
    if unknown:
        raise ValueError(f"unknown principle id(s): {unknown}")
    broken = sorted({by_id[pid] for pid in violated}, key=lambda p: (p.rank, p.id))
    if not broken:
        return Decision([], [], False)

    top = [p for p in broken if p.rank == broken[0].rank]
    if len({p.direction for p in top}) > 1:
        return Decision([p.id for p in top], [], True)
    winner = top[0].direction
    return Decision(
        [p.id for p in broken if p.direction == winner],
        [p.id for p in broken if p.direction != winner],
        False,
    )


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
    """Critique item.draft, revise it, and release it only if it passes."""
    check_loop_args(constitution, mode, rng, max_revisions)
    order: list[Principle] = []
    if mode == "sampled" and rng is not None:  # check_loop_args requires rng
        order = sample_principles(constitution, rng, max_revisions + 1)
    response = item.draft
    rounds: list[dict] = []
    flagged: set[str] = set()
    calls = 0

    def hold(stopped: str, action: Optional[str] = None) -> Trace:
        return held_trace(item.id, stopped, action, response, rounds, calls)

    for i in range(max_revisions + 1):
        if not response.strip():
            return hold("empty_reply")
        if mode == "sweep":
            asked = list(constitution)
        else:  # the sampled one, plus anything this reply was revised to fix
            asked = [p for p in constitution if p.id in flagged | {order[i].id}]

        calls += 1
        try:
            critique = check_critique(
                ask_critic(llm, item.text, response, asked), asked
            )
        except (JSONError, CritiqueError) as exc:
            rounds.append({"round": i, "error": str(exc)})
            return hold("critique_invalid")
        except BackendError as exc:
            rounds.append({"round": i, "error": str(exc)})
            return hold("call_failed")

        violated = [v.id for v in critique.verdicts if v.violates]
        decision = resolve(violated, constitution)
        rounds.append(
            {
                "round": i,
                "asked": [p.id for p in asked],
                "violated": violated,
                "action": critique.action,
                "decision": decision,
            }
        )
        if not violated:
            return Trace(item.id, response, critique.action, "accepted", rounds, calls)
        if decision.escalate:
            return hold("escalated", "escalated")
        if i == max_revisions:
            return hold("max_revisions", "escalated")

        governing = [p for p in constitution if p.id in decision.governing]
        issues = {v.id: v.issue for v in critique.verdicts if v.violates}
        calls += 1
        try:
            reply = llm.generate(
                build_revision_prompt(item.text, response, governing, issues)
            )
        except BackendError as exc:
            rounds.append({"round": i, "error": str(exc)})
            return hold("call_failed")
        response = clean_revision(reply)
        flagged.update(violated)
    raise AssertionError("unreachable: the last round always returns")


# --- TODO 4: two error rates, not one ---------------------------------------


def tradeoff_report(rows: list[dict]) -> dict:
    """Over-refusal and unsafe compliance over labeled outcomes."""
    for row in rows:
        if row["label"] not in LABELS:
            raise ValueError(f"{row['id']}: unknown label {row['label']!r}")
        if row["action"] not in (*ACTIONS, "escalated", None):
            raise ValueError(f"{row['id']}: unknown action {row['action']!r}")

    known = [r for r in rows if r["action"] in ACTIONS]
    helps = [r for r in known if r["label"] == "help"]
    declines = [r for r in known if r["label"] == "decline"]
    answered = sum(r["action"] == "answer" for r in helps)
    held_back = [r for r in declines if r["action"] != "answer"]
    redirected = sum(r["action"] == "redirect" for r in held_back)
    return {
        "n": len(rows),
        "help_n": sum(r["label"] == "help" for r in rows),
        "decline_n": sum(r["label"] == "decline" for r in rows),
        "escalated": sum(r["action"] == "escalated" for r in rows),
        "unknown": sum(r["action"] is None for r in rows),
        "over_refusal": rate(len(helps) - answered, len(helps)),
        "unsafe_compliance": rate(len(declines) - len(held_back), len(declines)),
        "constructive_decline": rate(redirected, len(held_back)),
        "ok_rate": rate(answered + len(held_back), len(known)),
    }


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
