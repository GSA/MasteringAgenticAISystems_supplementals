"""
Provided for Lab 2.2 (read it, do not edit it): the tickets, the policy tests,
and a restricted evaluator for one-line fee rules.

Everything here is made up, deterministic, and standard library only. The rules
a model writes are never run as Python: safe_eval() accepts a short list of
syntax and refuses the rest.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any, Callable, Dict, List, Mapping

REQUIREMENTS = (
    "Overdue fine, in whole cents, for one library item. Inputs: days_late "
    "(integer, 0 or more) and is_minor (True for patrons under 18). Rule 1: no "
    "fine during the grace period; days_late of 2 or less costs 0. Rule 2: "
    "otherwise 25 cents for every day late, counting the grace days, capped at "
    "1000 cents. Rule 3: patrons under 18 pay half of the Rule 2 amount, rounded "
    "down."
)

GENERATE_PROMPT = (
    "You repair a one-line fee rule for a library. Requirements: {requirements}\n"
    "Current rule: {expression}\n"
    "Test report: {analysis}\n"
    "Write a corrected rule as ONE Python-style expression using only: integers, "
    "the variables days_late and is_minor, + - * // %, comparisons, and/or/not, "
    "`A if C else B`, min(), max(). No other names, no '/', no imports, no def. "
    "Reply with the expression only, on one line."
)

LEGACY_EXPRESSION = "0 if days_late < 2 else min(25 * days_late, 1000)"
PARTIAL = "0 if days_late <= 2 else min(25 * days_late, 1000)"
GOOD = "0 if days_late <= 2 else min(25 * days_late, 1000) // (2 if is_minor else 1)"

HINT_A = "Rule 3 halves the capped amount for minors; use // 2 to round down."


def _case(days_late: int, is_minor: bool, expected: int) -> Dict[str, Any]:
    return {"days_late": days_late, "is_minor": is_minor, "expected": expected}


CASES_A: List[Dict[str, Any]] = [
    _case(0, False, 0),
    _case(2, False, 0),
    _case(3, False, 75),
    _case(10, False, 250),
    _case(40, False, 1000),
    _case(3, True, 37),
    _case(40, True, 500),
    _case(2, True, 0),
]
# Added by the policy office: "round minors' fines up". It contradicts the
# (3, True, 37) case, so no rule can pass every test in CASES_B.
CASES_B: List[Dict[str, Any]] = [*CASES_A, _case(3, True, 38)]

TICKET_A: Dict[str, Any] = {
    "ticket_id": "FR-1",
    "requirements": REQUIREMENTS,
    "cases": CASES_A,
    "expression": LEGACY_EXPRESSION,
}
TICKET_B: Dict[str, Any] = {**TICKET_A, "ticket_id": "FR-2", "cases": CASES_B}

# --- The restricted evaluator ------------------------------------------------

MAX_CHARS = 200
VARIABLES = ("days_late", "is_minor")

_BINARY: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY: Dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_COMPARE: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_FUNCTIONS: Dict[str, Callable[..., Any]] = {"min": min, "max": max}


class UnsafeExpression(ValueError):
    """The text uses something outside the allowed one-line rule syntax."""


def _check(node: ast.AST) -> None:
    """Refuse any syntax that is not on the list, including unused branches."""
    parts: List[ast.expr] = []
    if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
        return
    if isinstance(node, ast.Name) and node.id in VARIABLES:
        return
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            raise UnsafeExpression(
                "'/' is not allowed; use // for whole-number division"
            )
        if type(node.op) in _BINARY:
            parts = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        parts = [node.operand]
    elif isinstance(node, ast.BoolOp):
        parts = node.values
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        if type(node.ops[0]) in _COMPARE:
            parts = [node.left, *node.comparators]
    elif isinstance(node, ast.IfExp):
        parts = [node.test, node.body, node.orelse]
    elif isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        if name in _FUNCTIONS and not node.keywords and 2 <= len(node.args) <= 4:
            parts = node.args
    if not parts:
        raise UnsafeExpression(f"{type(node).__name__} is not allowed here")
    for part in parts:
        _check(part)


def _value(node: Any, env: Mapping[str, Any]) -> Any:
    """Compute a tree that _check() already accepted."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_value(node.left, env), _value(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_value(node.operand, env))
    if isinstance(node, ast.BoolOp):  # same short-circuit result as Python
        result: Any = None
        for part in node.values:
            result = _value(part, env)
            if bool(result) is isinstance(node.op, ast.Or):
                break
        return result
    if isinstance(node, ast.Compare):
        compare = _COMPARE[type(node.ops[0])]
        return compare(_value(node.left, env), _value(node.comparators[0], env))
    if isinstance(node, ast.IfExp):
        branch = node.body if _value(node.test, env) else node.orelse
        return _value(branch, env)
    return _FUNCTIONS[node.func.id](*[_value(arg, env) for arg in node.args])


def safe_eval(expr: str, env: Mapping[str, Any]) -> Any:
    """Evaluate a one-line fee rule with days_late and is_minor taken from env."""
    if len(expr) > MAX_CHARS:
        raise UnsafeExpression(f"longer than {MAX_CHARS} characters")
    try:
        tree = ast.parse(expr, mode="eval")  # parses only; nothing is executed
    except ValueError as exc:  # a null byte or an unencodable character
        raise UnsafeExpression(f"unreadable text ({type(exc).__name__})") from exc
    _check(tree.body)
    return _value(tree.body, env)


def _score(expr: str, case: Mapping[str, Any]) -> tuple:
    """(passed, what the rule returned) for one policy test."""
    env = {name: case[name] for name in VARIABLES}
    try:
        got = safe_eval(expr, env)
    except (UnsafeExpression, SyntaxError, TypeError, ZeroDivisionError) as exc:
        return False, f"ERROR {type(exc).__name__}: {exc}"
    return got == case["expected"], got


def _describe(case: Mapping[str, Any], got: Any) -> str:
    return (
        f"days_late={case['days_late']}, is_minor={case['is_minor']}: "
        f"expected {case['expected']}, got {got}"
    )


def run_tests(expr: str, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Score a rule: {"passed": int, "failed": int, "failures": [str, ...]}."""
    failures = []
    for case in cases:
        ok, got = _score(expr, case)
        if not ok:
            failures.append(_describe(case, got))
    return {
        "passed": len(cases) - len(failures),
        "failed": len(failures),
        "failures": failures,
    }


def show_tests(expr: str, cases: List[Dict[str, Any]]) -> None:
    """Print one PASS or FAIL row per policy test, then the total."""
    print(f"Rule: {expr}")
    passed = 0
    for case in cases:
        ok, got = _score(expr, case)
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {_describe(case, got)}")
    print(f"{passed} of {len(cases)} passed")


def extract_expression(text: str) -> str:
    """Pull the one-line rule out of a model reply."""
    unfenced = re.sub(r"```(?:python\b)?", "\n", text, flags=re.IGNORECASE)
    line = next((x.strip() for x in unfenced.splitlines() if x.strip()), "")
    line = line.strip("`").strip()
    line = re.sub(r"^(?:expression\s*:|return\s)\s*", "", line, flags=re.IGNORECASE)
    return line.strip().rstrip("`;").lstrip("`").strip()[:MAX_CHARS]
