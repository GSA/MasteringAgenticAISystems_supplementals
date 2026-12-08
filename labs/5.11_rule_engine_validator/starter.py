"""
Chapter 5.11 Lab: Forward-Chaining Rule Engine and Validator (starter)

You support the eligibility team of a fictional county heating-assistance
program. Read lab.md first: it explains the scenario and walks you through the
provided code (rules_kit.py, policy_data.py).

Your job: implement the four functions marked TODO below. Keep their names and
signatures, because test_lab.py calls them directly. TODO 2 needs TODO 1, and
TODOs 3 and 4 need TODO 2.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
"""

# While the TODOs are unwritten, some imports and arguments are not used yet.
# pylint: disable=unused-import,unused-argument

from __future__ import annotations

import itertools  # noqa: F401  (TODO 4)
import sys
from datetime import date  # noqa: F401  (TODO 1)
from typing import Any

import lab_reports
from rules_kit import (  # noqa: F401  (you will need these in the TODOs)
    Activation,
    Contradiction,
    Finding,
    Firing,
    Rule,
    RunResult,
    activations,
    grid_cases,
)

STRATEGIES = ("order", "priority", "specificity", "recency", "hybrid")
POLICIES = ("flag", "overwrite", "halt")
KINDS = ("unreachable", "redundant", "subsumed_conflict", "conflict", "gap")


def resolve(acts: list[Activation], strategy: str) -> Activation:
    """TODO 1: pick the activation to fire.

    "order": lowest act.index. "priority": highest rule.priority.
    "specificity": most conditions. "recency": newest rule.added (ISO date
    strings). "hybrid": priority, then specificity, then recency.
    All ties go to the lowest index. Raise ValueError for an empty list or an
    unknown strategy.
    """
    raise NotImplementedError("TODO 1")


def run(
    rules: list[Rule],
    facts: dict,
    strategy: str = "hybrid",
    on_contradiction: str = "flag",
    max_cycles: int = 100,
) -> RunResult:
    """TODO 2: forward-chain until nothing new can fire.

    Work on wm = dict(facts); never change `facts` or `rules`. Each cycle:
    acts = activations(rules, wm, fired). Empty: stop, "quiescence". Else, if
    max_cycles firings have happened: stop, "max_cycles". Else resolve, and add
    act.key to `fired`.

    A clash is an action whose attribute already holds a different value. Record
    each as Contradiction(cycle, attr, kept, proposed, kept_by, rejected_by),
    where kept_by is derived_by.get(attr, "INPUT").
    "flag": a rule with a clash applies none of its actions.
    "overwrite": it applies all of them.
    "halt": it applies none, the firing is recorded, stop with "contradiction".
    Without a clash, apply the actions that change wm. For every attribute you
    write, set derived_by[attr] to the rule id.

    Append Firing(cycle, rule_id, bindings, changed, agenda) each cycle, where
    changed is a dict of what was written and agenda is a tuple of the ids in
    `acts`. Cycles start at 1. Unknown on_contradiction: ValueError.
    Return RunResult(wm, trace, contradictions, derived_by, stopped_reason).
    """
    raise NotImplementedError("TODO 2")


def explain(result: RunResult, attr: str) -> list[str]:
    """TODO 3: why does attr have its value?

    Depth-first, two spaces of indent per level, each attribute explained once.
    Written by a rule (the firing that set it):
        {attr} = {value!r} <- {rule_id} (cycle {c}): a=v, b=w
    Supplied as a fact:
        {attr} = {value!r} (input)
    Not in working memory:
        {attr} is unknown: no rule concluded it
    Under the first two forms, one level deeper, one line per contradiction on
    that attribute (each note is a single output line):
        note: {rejected_by} (cycle {c}) proposed {proposed!r};
              kept {kept!r} from {kept_by}
    or, if that cycle's firing did write the attribute (the overwrite policy):
        note: {rejected_by} (cycle {c}) replaced {kept!r} from {kept_by}
              with {proposed!r}
    Then explain the firing's bindings, in condition order.
    """
    raise NotImplementedError("TODO 3")


def validate(
    rules: list[Rule],
    inputs: Any,
    grid: dict,
    decision_attr: str = "decision",
    strategy: str = "hybrid",
) -> list[Finding]:
    """TODO 4: static checks on the rules, then dynamic checks over every case.

    unreachable (one per rule, its first offending condition): the attribute is
    neither an input nor written by any action, or the condition is == on a
    non-input with a value no action writes. "missing" conditions never count.

    For two rules where A's conditions are a subset of B's (equal sets once,
    the earlier rule as A): identical actions are redundant (A, B); a shared
    action attribute with a different value is subsumed_conflict (A, B).

    Then run(..., strategy, "flag") on every case of grid_cases(grid): each
    sorted (kept_by, rejected_by) pair is one conflict, with count = number of
    cases and example = the first such case. Cases that end without
    decision_attr form one gap finding with rules = ().

    Return Finding(kind, rules, detail, count, example) objects sorted by kind
    (in the order of KINDS), then by rules. `detail` is free text.
    """
    raise NotImplementedError("TODO 4")


# --- Provided from here down (the printing code is in lab_reports.py) -------


def strategy_table() -> None:
    """CASE_A under each conflict-resolution strategy."""
    lab_reports.strategy_table(sys.modules[__name__])


def contradiction_table() -> None:
    """CASE_B under each contradiction policy."""
    lab_reports.contradiction_table(sys.modules[__name__])


def amendment_review(llm: Any) -> list[Finding]:
    """Translate the amendment with a model; print findings naming a candidate."""
    return lab_reports.amendment_review(sys.modules[__name__], llm)


def report(llm: Any = None) -> None:
    """Both tables, one explanation, base and fixed findings, amendment review."""
    lab_reports.report(sys.modules[__name__], llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    lab_reports.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
