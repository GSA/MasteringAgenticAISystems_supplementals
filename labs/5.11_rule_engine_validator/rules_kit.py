"""
Chapter 5.11 Lab: provided code (read it, do not edit it).

The rule data types, the condition interpreter, the We Do tools, and the step
that turns a model's JSON reply into candidate rules. Standard library only;
labkit is imported only inside propose_rules.

A rule condition is data, an (attribute, operator, value) triple, evaluated by
condition_holds over the fixed set in OPS. Nothing here, and nothing you write,
needs eval or exec.
"""

# policy_data imports Rule from here; the two imports back are inside functions.
# pylint: disable=cyclic-import

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Iterator, Optional

OPS = ("==", "!=", "<", "<=", ">", ">=", "in", "missing")
_COMPARE: dict[str, Callable[[Any, Any], Any]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class Rule:
    """IF every condition holds THEN apply the actions ((attribute, value), ...)."""

    id: str
    conditions: tuple
    actions: tuple
    priority: int = 0
    added: str = "2024-07-01"
    text: str = ""


@dataclass(frozen=True)
class Activation:
    """One rule that matches now, with the values it matched on."""

    rule: Rule
    index: int  # position in the rule list (order of entry)
    bindings: tuple  # (attribute, value) in condition order

    @property
    def key(self) -> tuple:
        """What refraction remembers: this rule on these values."""
        return (self.rule.id, self.bindings)


@dataclass
class Firing:
    """One cycle of the engine."""

    cycle: int
    rule_id: str
    bindings: tuple
    changed: dict  # attributes this firing wrote
    agenda: tuple  # ids that could have fired in this cycle


@dataclass
class Contradiction:
    """A rule proposed a value for an attribute that already holds another."""

    cycle: int
    attr: str
    kept: Any  # the value that was there
    proposed: Any
    kept_by: str  # the rule that wrote it, or "INPUT"
    rejected_by: str  # the rule that proposed the other value


@dataclass
class RunResult:
    """Working memory and the record of how it got that way."""

    wm: dict
    trace: list[Firing]
    contradictions: list[Contradiction]
    derived_by: dict  # attribute -> id of the rule that wrote it
    stopped_reason: str  # "quiescence", "max_cycles", or "contradiction"


@dataclass
class Finding:
    """One problem the validator found in a rule base."""

    kind: str
    rules: tuple
    detail: str
    count: int = 1
    example: Optional[dict] = None


@dataclass
class ProofResult:
    """What backward chaining did to prove (or fail to prove) one goal."""

    proven: bool
    examined: list[str]  # rules tried, in order
    asked: list[str]  # inputs asked for, in order
    trail: list[str]


# ---------------------------------------------------------------------------
# The rule interpreter
# ---------------------------------------------------------------------------


def condition_holds(wm: dict, cond: tuple) -> bool:
    """Does one condition hold in working memory? Absent attributes never match,
    except with "missing". Values that cannot be compared do not match."""
    attr, op, value = cond
    if op not in OPS:
        raise ValueError(f"unknown operator {op!r}")
    if op == "missing":
        return attr not in wm
    if attr not in wm:
        return False
    if op == "in":
        return isinstance(value, tuple) and wm[attr] in value
    try:
        return bool(_COMPARE[op](wm[attr], value))
    except TypeError:
        return False


def matches(rule: Rule, wm: dict) -> bool:
    """Do all of the rule's conditions hold?"""
    return all(condition_holds(wm, cond) for cond in rule.conditions)


def activations(rules: list[Rule], wm: dict, fired: set) -> list[Activation]:
    """The conflict set (agenda): matching rules that have not fired on these
    values, in rule-list order."""
    agenda = []
    for index, rule in enumerate(rules):
        if matches(rule, wm):
            bindings = tuple((attr, wm.get(attr)) for attr, _, _ in rule.conditions)
            act = Activation(rule, index, bindings)
            if act.key not in fired:
                agenda.append(act)
    return agenda


def naive_run(
    rules: list[Rule], facts: dict, max_cycles: int = 10
) -> tuple[list[str], str]:
    """An engine WITHOUT refraction: always fire the first matching rule."""
    wm = dict(facts)
    fired: list[str] = []
    for _ in range(max_cycles):
        rule = next((r for r in rules if matches(r, wm)), None)
        if rule is None:
            return fired, "quiescence"
        wm.update(rule.actions)
        fired.append(rule.id)
    return fired, "max_cycles"


# ---------------------------------------------------------------------------
# Backward chaining
# ---------------------------------------------------------------------------


def prove(
    rules: list[Rule],
    goal: tuple,
    inputs: Any,
    ask: Callable[[str], Any],
    strategy: str = "hybrid",
) -> ProofResult:
    """Goal-driven reasoning: prove goal = (attribute, value) by working back
    through the rules that conclude it, asking only for the inputs it needs.

    Candidate rules are tried in "hybrid" order (or "order" of entry). This
    function has its own ordering and never calls your resolve().
    """
    if strategy == "hybrid":
        ordered = sorted(
            rules,
            key=lambda r: (
                -r.priority,
                -len(r.conditions),
                -date.fromisoformat(r.added).toordinal(),
            ),
        )
    elif strategy == "order":
        ordered = list(rules)
    else:
        raise ValueError("prove supports the 'hybrid' and 'order' strategies")
    answers: dict = {}
    proven: set = set()
    result = ProofResult(False, [], [], [])

    def pursue(target: tuple, depth: int, stack: frozenset) -> bool:
        pad, label = "  " * depth, f"{target[0]} == {target[1]!r}"
        if target in proven:
            result.trail.append(f"{pad}goal {label}: already proven")
            return True
        if target in stack:
            result.trail.append(f"{pad}goal {label}: already being pursued")
            return False
        result.trail.append(f"{pad}goal {label}")
        for rule in (r for r in ordered if target in r.actions):
            result.examined.append(rule.id)
            result.trail.append(f"{pad}  try {rule.id}")
            if all(holds(c, depth + 2, stack | {target}) for c in rule.conditions):
                proven.add(target)
                result.trail.append(f"{pad}  {rule.id} proves {label}")
                return True
        result.trail.append(f"{pad}goal {label}: not proven")
        return False

    def holds(cond: tuple, depth: int, stack: frozenset) -> bool:
        attr, op, value = cond
        pad = "  " * depth
        if attr in inputs:
            if attr not in answers:
                answers[attr] = ask(attr)
                result.asked.append(attr)
            known = {} if answers[attr] is None else {attr: answers[attr]}
            found = condition_holds(known, cond)
            result.trail.append(
                f"{pad}{attr} {op} {value!r}? input is {answers[attr]!r}: "
                f"{'yes' if found else 'no'}"
            )
            return found
        if op != "==":
            result.trail.append(f"{pad}{attr} {op} {value!r}: only == can be a subgoal")
            return False
        return pursue((attr, value), depth, stack)

    result.proven = pursue(goal, 0, frozenset())
    return result


# ---------------------------------------------------------------------------
# Cases and printing
# ---------------------------------------------------------------------------


def grid_cases(grid: dict) -> Iterator[dict]:
    """Every combination of the grid's values, in key order."""
    for values in itertools.product(*grid.values()):
        yield dict(zip(grid, values))


def format_rule(rule: Rule) -> str:
    """One rule as IF ... THEN text."""
    conditions = " AND ".join(
        f"{attr} {op}" if op == "missing" else f"{attr} {op} {value!r}"
        for attr, op, value in rule.conditions
    )
    actions = ", ".join(f"{attr}={value!r}" for attr, value in rule.actions)
    return f"IF {conditions} THEN {actions}"


def show_rules(rules: list[Rule]) -> None:
    """Print the rule base: id, priority, date added, specificity, IF ... THEN."""
    print(f"{'id':<5}{'pri':>4}  {'added':<12}{'spec':<6}rule")
    for rule in rules:
        print(
            f"{rule.id:<5}{rule.priority:>4}  {rule.added:<12}"
            f"{len(rule.conditions):<6}{format_rule(rule)}"
        )


def show_proof(proof: ProofResult) -> None:
    """Print a backward-chaining goal trail and its summary."""
    print("\n".join(proof.trail))
    print(f"proven: {'yes' if proof.proven else 'no'}")
    print(f"rules examined: {', '.join(proof.examined) or 'none'}")
    print(f"inputs asked: {', '.join(proof.asked) or 'none'}")


def print_findings(findings: list[Finding]) -> None:
    """Print validator findings as a text table; PASS when there are none."""
    if not findings:
        print("PASS: no findings")
        return
    example = next((f.example for f in findings if f.example), None)
    if example:
        print(f"example case columns: {', '.join(example)}")
    print(f"{'kind':<19}{'rules':<11}{'count':>5}  example case, or reason")
    for item in findings:
        shown = (
            ", ".join(str(v) for v in item.example.values())
            if item.example
            else item.detail
        )
        print(
            f"{item.kind:<19}{', '.join(item.rules) or '-':<11}{item.count:>5}  {shown}"
        )


def replace_rule(rules: list[Rule], rule_id: str, **changes: Any) -> list[Rule]:
    """A copy of the rule list with one rule changed. The original is untouched."""
    if rule_id not in {r.id for r in rules}:
        raise KeyError(rule_id)
    return [dataclasses.replace(r, **changes) if r.id == rule_id else r for r in rules]


# ---------------------------------------------------------------------------
# Candidate rules from a model
# ---------------------------------------------------------------------------

CANDIDATE_SCHEMA = {
    "type": "object",
    "required": ["rules"],
    "properties": {
        "rules": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["conditions", "actions"],
                "properties": {
                    "conditions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 5,
                        "items": {"type": "array", "minItems": 3, "maxItems": 3},
                    },
                    "actions": {"type": "object"},
                    "priority": {"type": "integer", "minimum": 0, "maximum": 100},
                    "text": {"type": "string"},
                },
            },
        }
    },
}


def build_translation_prompt(text: str) -> str:
    """Ask for the amendment, and only the amendment, as rules in our vocabulary."""
    # pylint: disable-next=import-outside-toplevel
    from policy_data import VOCABULARY

    return "\n".join(
        [
            "You translate county policy text into if-then rules for a rule engine.",
            "Translate only the amendment below. Do not restate existing policy.",
            "",
            VOCABULARY,
            "",
            f"Operators: {', '.join(OPS)}",
            'A rule is {"conditions": [[attribute, operator, value], ...], '
            '"actions": {attribute: value}, "priority": integer from 0 to 100, '
            '"text": "which clause"}.',
            "All conditions of one rule must hold together.",
            "Write numbers as JSON numbers and true or false as JSON booleans.",
            'Return {"rules": [...]} with at most 4 rules.',
            "",
            "Amendment:",
            text,
        ]
    )


def _plain(value: Any) -> bool:
    """A single JSON value the engine can compare and hash."""
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int))


def _condition(item: Any) -> tuple:
    if not isinstance(item, (list, tuple)) or len(item) != 3:
        raise ValueError("a condition is not an [attribute, operator, value] triple")
    attr, op, value = item
    if not isinstance(attr, str) or not attr:
        raise ValueError("an attribute name is not text")
    if op not in OPS:
        raise ValueError(f"unknown operator {op!r}")
    if op == "in":
        if not isinstance(value, (list, tuple)) or not all(map(_plain, value)):
            raise ValueError("'in' needs a list of plain values")
        return (attr, op, tuple(value))
    if not _plain(value):
        raise ValueError(f"the value compared with {attr} is not a plain value")
    return (attr, op, value)


def _candidate(item: Any, rule_id: str) -> Rule:
    if not isinstance(item, dict):
        raise ValueError("the item is not an object")
    conditions, actions = item.get("conditions"), item.get("actions")
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("no conditions")
    if not isinstance(actions, dict) or not actions:
        raise ValueError("no actions")
    if not all(_plain(value) for value in actions.values()):
        raise ValueError("an action value is not a plain value")
    priority = item.get("priority", 50)
    if not isinstance(priority, (int, float)) or not math.isfinite(priority):
        raise ValueError("priority is not a number")
    return Rule(
        rule_id,
        tuple(_condition(c) for c in conditions),
        tuple(actions.items()),
        int(min(100, max(0, priority))),
        "2026-12-01",
        str(item.get("text", "")),
    )


def parse_candidates(obj: Any) -> tuple[list[Rule], list[str]]:
    """(candidate rules, reasons for rejected items). Ids C1, C2, ... follow the
    position in the reply. A model's reply is only ever treated as data."""
    items = obj.get("rules") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return [], ["the reply has no 'rules' list"]
    rules, rejected = [], []
    for number, item in enumerate(items, 1):
        try:
            rules.append(_candidate(item, f"C{number}"))
        except ValueError as exc:
            rejected.append(f"C{number}: {exc}")
    return rules, rejected


def propose_rules(
    llm: Any, text: Optional[str] = None, cache: bool = True
) -> tuple[list[Rule], list[str]]:
    """Ask the model to translate policy text (default: the amendment) into
    candidate rules. At most 3 model calls: one, plus two JSON repairs."""
    # pylint: disable-next=import-outside-toplevel
    from labkit import JSONError

    # pylint: disable-next=import-outside-toplevel
    from policy_data import AMENDMENT_TEXT

    prompt = build_translation_prompt(AMENDMENT_TEXT if text is None else text)
    try:
        reply = llm.generate_json(prompt, CANDIDATE_SCHEMA, retries=2, cache=cache)
    except JSONError:
        return [], ["JSONError"]
    return parse_candidates(reply)
