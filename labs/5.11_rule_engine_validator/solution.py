"""
Chapter 5.11 Lab: Forward-Chaining Rule Engine and Validator (solution)

Reference implementation. See lab.md; the data types are in rules_kit.py.
"""

from __future__ import annotations

import itertools
import sys
from datetime import date
from typing import Any, Callable

import lab_reports
from rules_kit import (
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
    """TODO 1: pick the activation to fire. All ties go to the lowest index."""

    def age(act: Activation) -> int:  # smaller means newer
        return -date.fromisoformat(act.rule.added).toordinal()

    keys: dict[str, Callable[[Activation], tuple]] = {
        "order": lambda a: (a.index,),
        "priority": lambda a: (-a.rule.priority, a.index),
        "specificity": lambda a: (-len(a.rule.conditions), a.index),
        "recency": lambda a: (age(a), a.index),
        "hybrid": lambda a: (
            -a.rule.priority,
            -len(a.rule.conditions),
            age(a),
            a.index,
        ),
    }
    if not acts or strategy not in keys:
        raise ValueError(f"need activations and a strategy in {STRATEGIES}")
    return min(acts, key=keys[strategy])


def run(  # pylint: disable=too-many-locals
    rules: list[Rule],
    facts: dict,
    strategy: str = "hybrid",
    on_contradiction: str = "flag",
    max_cycles: int = 100,
) -> RunResult:
    """TODO 2: forward-chain until nothing new can fire."""
    if on_contradiction not in POLICIES:
        raise ValueError(f"on_contradiction must be one of {POLICIES}")
    result = RunResult(dict(facts), [], [], {}, "quiescence")
    wm = result.wm
    fired: set = set()
    while True:
        acts = activations(rules, wm, fired)
        if not acts:
            return result
        if len(result.trace) >= max_cycles:
            result.stopped_reason = "max_cycles"
            return result
        act = resolve(acts, strategy)
        fired.add(act.key)
        cycle, rule_id = len(result.trace) + 1, act.rule.id
        clash = [(a, v) for a, v in act.rule.actions if a in wm and wm[a] != v]
        for attr, value in clash:
            writer = result.derived_by.get(attr, "INPUT")
            result.contradictions.append(
                Contradiction(cycle, attr, wm[attr], value, writer, rule_id)
            )
        changed = {}
        if not clash or on_contradiction == "overwrite":
            changed = {a: v for a, v in act.rule.actions if a not in wm or wm[a] != v}
            wm.update(changed)
            result.derived_by.update(dict.fromkeys(changed, rule_id))
        agenda = tuple(a.rule.id for a in acts)
        result.trace.append(Firing(cycle, rule_id, act.bindings, changed, agenda))
        if clash and on_contradiction == "halt":
            result.stopped_reason = "contradiction"
            return result


def explain(result: RunResult, attr: str) -> list[str]:
    """TODO 3: why does attr have its value? Depth-first, each attribute once."""
    lines: list[str] = []
    seen: set = set()

    def visit(name: str, depth: int) -> None:
        seen.add(name)
        pad = "  " * depth
        bindings: tuple = ()
        if name not in result.wm:
            lines.append(f"{pad}{name} is unknown: no rule concluded it")
            return
        line = f"{pad}{name} = {result.wm[name]!r}"
        rule_id = result.derived_by.get(name)
        if rule_id is None:
            lines.append(f"{line} (input)")
        else:
            firing = [
                f for f in result.trace if f.rule_id == rule_id and name in f.changed
            ][-1]
            bindings = firing.bindings
            why = ", ".join(f"{a}={v!r}" for a, v in bindings)
            lines.append(f"{line} <- {rule_id} (cycle {firing.cycle}): {why}")
        for c in (c for c in result.contradictions if c.attr == name):
            who = f"{pad}  note: {c.rejected_by} (cycle {c.cycle})"
            old, new = f"{c.kept!r} from {c.kept_by}", repr(c.proposed)
            if name in result.trace[c.cycle - 1].changed:  # the overwrite policy
                lines.append(f"{who} replaced {old} with {new}")
            else:
                lines.append(f"{who} proposed {new}; kept {old}")
        for child, _ in bindings:
            if child not in seen:
                visit(child, depth + 1)

    visit(attr, 0)
    return lines


def validate(  # pylint: disable=too-many-locals,too-many-branches
    rules: list[Rule],
    inputs: Any,
    grid: dict,
    decision_attr: str = "decision",
    strategy: str = "hybrid",
) -> list[Finding]:
    """TODO 4: static checks on the rules, then dynamic checks over every case."""
    found: list[Finding] = []
    produced: dict = {}
    for attr, value in (action for rule in rules for action in rule.actions):
        produced.setdefault(attr, set()).add(value)
    for rule in rules:
        for attr, op, value in rule.conditions:
            if op == "missing" or attr in inputs:
                continue
            if attr not in produced or (op == "==" and value not in produced[attr]):
                why = f"nothing can make {attr} {op} {value!r} true"
                found.append(Finding("unreachable", (rule.id,), why))
                break
    for a, b in itertools.combinations(rules, 2):
        if not set(a.conditions) <= set(b.conditions):
            a, b = b, a  # make a the general rule
        if not set(a.conditions) <= set(b.conditions):
            continue
        then = dict(b.actions)
        if set(a.actions) == set(b.actions):
            why = f"{b.id} concludes nothing that {a.id} does not"
            found.append(Finding("redundant", (a.id, b.id), why))
        elif any(k in then and then[k] != v for k, v in a.actions):
            why = f"whenever {b.id} matches, {a.id} matches and disagrees"
            found.append(Finding("subsumed_conflict", (a.id, b.id), why))
    pairs: dict = {}
    gaps: list[dict] = []
    for case in grid_cases(grid):
        result = run(rules, case, strategy, "flag", max_cycles=len(rules))
        clashes = result.contradictions
        for pair in {tuple(sorted((c.kept_by, c.rejected_by))) for c in clashes}:
            pairs.setdefault(pair, []).append(case)
        if decision_attr not in result.wm:
            gaps.append(case)
    for pair, cases in pairs.items():
        why = " and ".join(pair) + " disagree"
        found.append(Finding("conflict", pair, why, len(cases), cases[0]))
    if gaps:
        why = f"no rule sets {decision_attr}"
        found.append(Finding("gap", (), why, len(gaps), gaps[0]))
    return sorted(found, key=lambda f: (KINDS.index(f.kind), f.rules))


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
