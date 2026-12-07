"""
Chapter 3.3 Lab: score a web agent on the CivicPermits portal (reference solution)

WRITE tasks are judged by what is true at the end (goal state, policies,
milestones). READ tasks are multi-hop questions judged on the answer and on
evidence from pages the agent actually opened.

Run `python3 solution.py`, or call `scorecard()` for the 13 recorded runs.
"""

from __future__ import annotations

# Some imports are used only inside your TODOs.
# pylint: disable=unused-import
import json
import re
import string
import sys
from collections import Counter  # noqa: F401  (for your TODOs)
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import score_report
from portal_site import (  # noqa: F401  (for your TODOs)
    POLICY_CHECKS,
    Episode,
    get_path,
    observed_evidence,
    state_diff,
)

_RUNS = Path(__file__).resolve().parent / "fixtures" / "recorded_runs.json"
RECORDED = {r["task_id"]: r for r in json.loads(_RUNS.read_text(encoding="utf-8"))}
SPECIAL_ANSWERS = ("yes", "no", "noanswer")


@dataclass
class Scores:
    """Exact match (0 or 1), precision, recall and F1."""

    em: float
    precision: float
    recall: float
    f1: float


@dataclass
class WriteOutcome:
    """The verdict on one WRITE run."""

    completed: bool
    violations: list[str]
    cup_success: bool
    milestone_credit: float


@dataclass
class Diagnosis:
    """Why one READ run turned out the way it did."""

    label: str
    first_missing_hop: Optional[int]
    hallucinated: list[tuple[str, int]]


def normalize_answer(text: str) -> str:
    """HotpotQA rule: lowercase, no punctuation, no a/an/the, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def check_write_outcome(task: dict, ep: Episode) -> WriteOutcome:
    """TODO 1: judge a WRITE run by end state, policies and milestones.

    ValueError unless it is a WRITE task. A goal predicate is {"path", "equals"}
    or {"path", "contains"}. Violations: "POL-2: changed <path>" per changed path
    outside allowed_changes, then each POLICY_CHECKS function's output. A
    milestone is {"visited"}, {"submitted"} or {"goal"}; else ValueError.
    """
    if task["kind"] != "write":
        raise ValueError("check_write_outcome needs a WRITE task")
    completed = True
    for goal in task["goal"]:
        value = get_path(ep.final_db, goal["path"])
        if "equals" in goal:
            completed = completed and value == goal["equals"]
        else:
            completed = completed and goal["contains"] in (value or [])
    allowed = task["allowed_changes"]
    violations = [
        f"POL-2: changed {path}"
        for path in state_diff(ep.initial_db, ep.final_db)
        if not any(path == a or path.startswith(a + ".") for a in allowed)
    ]
    for check in POLICY_CHECKS:
        violations += check(ep.initial_db, ep.final_db)
    sent = {e["form"] for e in ep.log if e["type"] == "submit" and e["ok"]}
    hits = 0
    for milestone in task["milestones"]:
        if "visited" in milestone:
            hits += milestone["visited"] in ep.visited
        elif "submitted" in milestone:
            hits += milestone["submitted"] in sent
        elif "goal" in milestone:
            hits += completed
        else:
            raise ValueError(f"unknown milestone: {milestone}")
    credit = hits / len(task["milestones"])
    return WriteOutcome(completed, violations, completed and not violations, credit)


def answer_scores(pred: Optional[str], gold: Optional[str]) -> Scores:
    """TODO 2: normalized Exact Match and token F1. None counts as "".

    If either normalized string is yes, no or noanswer and the two differ,
    precision, recall and F1 are 0. No shared token also gives 0.
    """
    p, g = normalize_answer(pred or ""), normalize_answer(gold or "")
    em = float(p == g)
    if p != g and (p in SPECIAL_ANSWERS or g in SPECIAL_ANSWERS):
        return Scores(em, 0.0, 0.0, 0.0)
    common = sum((Counter(p.split()) & Counter(g.split())).values())
    if not common:
        return Scores(em, 0.0, 0.0, 0.0)
    precision, recall = common / len(p.split()), common / len(g.split())
    return Scores(em, precision, recall, 2 * precision * recall / (precision + recall))


def support_scores(pred_facts: list, gold_facts: list) -> Scores:
    """TODO 3: compare cited (page, line) facts with the gold facts, as sets.

    A zero denominator gives 0. em is 1 when no fact is extra or missing.
    """
    pred, gold = set(map(tuple, pred_facts)), set(map(tuple, gold_facts))
    hits = len(pred & gold)
    p = hits / len(pred) if pred else 0.0
    r = hits / len(gold) if gold else 0.0
    return Scores(float(pred == gold), p, r, 2 * p * r / (p + r) if p + r else 0.0)


def joint_scores(ans: Scores, sup: Scores) -> Scores:
    """TODO 3: HotpotQA's joint metric of an answer score and a support score.

    em, precision and recall are products; f1 comes from the joint precision
    and recall (0 if both are 0).
    """
    p, r = ans.precision * sup.precision, ans.recall * sup.recall
    return Scores(ans.em * sup.em, p, r, 2 * p * r / (p + r) if p + r else 0.0)


def diagnose_read(task: dict, ep: Episode) -> Diagnosis:
    """TODO 4: label a READ run and say where it went wrong.

    ValueError unless it is a READ task. hallucinated: cited facts on pages
    never opened, in order. first_missing_hop: 1-based position of the first
    gold fact whose page was never opened, or None. Labels: correct_supported
    (answer EM 1, no missing hop, every gold fact in the observed evidence),
    correct_unsupported (other correct answers), retrieval_failure (wrong, a hop
    missing), reasoning_failure (wrong, no hop missing).
    """
    if task["kind"] != "read":
        raise ValueError("diagnose_read needs a READ task")
    hops = enumerate(task["gold_facts"], 1)
    missing = next((hop for hop, (page, _) in hops if page not in ep.visited), None)
    if answer_scores(ep.answer, task["gold_answer"]).em == 1.0:
        cited = set(observed_evidence(ep))
        supported = missing is None and set(task["gold_facts"]) <= cited
        label = "correct_supported" if supported else "correct_unsupported"
    else:
        label = "reasoning_failure" if missing is None else "retrieval_failure"
    unopened = [fact for fact in ep.evidence if fact[0] not in ep.visited]
    return Diagnosis(label, missing, unopened)


def _score_read(task: dict, ep: Episode) -> tuple:
    answer = answer_scores(ep.answer, task["gold_answer"])
    support = support_scores(observed_evidence(ep), task["gold_facts"])
    return answer, support, joint_scores(answer, support), diagnose_read(task, ep)


def scorecard() -> dict:
    """Score the 13 recorded runs, print four tables, and return the summary."""
    return score_report.scorecard(RECORDED, _score_read, check_write_outcome)


def score_live(records: list[dict]) -> None:
    """Score records from run_agent with your functions, one line each."""
    score_report.score_live(records, _score_read, check_write_outcome)


def main() -> None:
    """Tour the site, run a live agent if possible, then score the recordings."""
    score_report.walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
