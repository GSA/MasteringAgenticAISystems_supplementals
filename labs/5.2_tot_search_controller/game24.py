"""
Chapter 5.2 Lab: the Game of 24 (provided, read-only; no need to edit).

Rules: combine two numbers with +, -, * or / and put the result back, until one
number is left. Every starting number is used exactly once, no step may produce a
negative number, and the goal is exactly 24. All arithmetic uses Fraction, so
8 / (3 - 8 / 3) is exactly 24, not 23.999999.

Also here: an exact solver (the "answer key" for any state), the chapter's printed
proposals and ratings, and two rule-based raters that stand in for a model so that
every offline number in this lab is repeatable.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any, Optional, Sequence

TARGET = Fraction(24)

NUM = r"\(?\d+(?:\.\d+)?(?:/\d+)?\)?"
# The result may carry a minus sign so that "4 - 10 = -6" is read as a step and
# then rejected for being negative, not skipped as unreadable.
THOUGHT_RE = re.compile(rf"({NUM})\s*([+\-*/x×÷−])\s*({NUM})\s*=\s*([-−]?{NUM})")

_SYMBOLS = {"x": "*", "×": "*", "÷": "/", "−": "-"}
_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
_AST_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_MAX_NUMBER_CHARS = 12
_MAX_EXPRESSION_CHARS = 200


def fmt(value: Any) -> str:
    """A number as the lab prints it: "4", or "(8/3)" for a fraction."""
    x = Fraction(value)
    if x.denominator == 1:
        return str(x.numerator)
    return f"({x.numerator}/{x.denominator})"


@dataclass(frozen=True)
class State:
    """The numbers left (sorted) and the steps that produced them."""

    nums: tuple
    steps: tuple = ()

    @property
    def key(self) -> tuple:
        """Two states with the same numbers are the same state."""
        return self.nums

    @property
    def is_terminal(self) -> bool:
        return len(self.nums) == 1

    @property
    def is_goal(self) -> bool:
        return self.is_terminal and self.nums[0] == TARGET


def make_root(nums: Sequence) -> State:
    """The starting state of a puzzle."""
    return State(tuple(sorted(Fraction(n) for n in nums)))


def nums_text(state: State) -> str:
    """The numbers of a state separated by spaces, for example "4 4 10"."""
    return " ".join(fmt(x) for x in state.nums)


class IllegalThought(ValueError):
    """A proposed step that breaks the rules; the message says why."""


def _number(token: str) -> Fraction:
    text = token.strip("()").replace("−", "-")
    if len(text) > _MAX_NUMBER_CHARS:
        raise IllegalThought("a number is too long")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise IllegalThought(f"not a number: {text}") from exc


def apply_thought(state: State, text: str) -> State:
    """Check one proposed step "a op b = c" and return the new state."""
    match = THOUGHT_RE.search(text)
    if match is None:
        raise IllegalThought('no step in the form "a op b = c"')
    a, b, claimed = (_number(match.group(i)) for i in (1, 3, 4))
    symbol = match.group(2)
    op = _SYMBOLS.get(symbol, symbol)
    pool = list(state.nums)
    for value in (a, b):
        if value not in pool:
            raise IllegalThought(f"{fmt(value)} is not one of the available numbers")
        pool.remove(value)
    if op == "/" and b == 0:
        raise IllegalThought("division by zero")
    result = _OPS[op](a, b)
    if result < 0:
        raise IllegalThought("negative result")
    if result != claimed:
        raise IllegalThought(
            f"wrong arithmetic: {fmt(a)} {op} {fmt(b)} is {fmt(result)}"
        )
    step = f"{fmt(a)} {op} {fmt(b)} = {fmt(result)}"
    return State(tuple(sorted(pool + [result])), state.steps + (step,))


def legal_thoughts(state: State) -> list:
    """Every legal step from a state, in a fixed order."""
    found = []
    nums = state.nums
    for i, a in enumerate(nums):
        for b in nums[i + 1 :]:  # nums is sorted, so a <= b
            found.append(f"{fmt(a)} + {fmt(b)} = {fmt(a + b)}")
            found.append(f"{fmt(b)} - {fmt(a)} = {fmt(b - a)}")
            found.append(f"{fmt(a)} * {fmt(b)} = {fmt(a * b)}")
            if a != 0:
                found.append(f"{fmt(b)} / {fmt(a)} = {fmt(b / a)}")
            if b not in (0, a):
                found.append(f"{fmt(a)} / {fmt(b)} = {fmt(a / b)}")
    return found


@lru_cache(maxsize=None)
def _solvable_key(key: tuple) -> bool:
    if len(key) == 1:
        return bool(key[0] == TARGET)
    state = State(key)
    return any(
        _solvable_key(apply_thought(state, t).key) for t in legal_thoughts(state)
    )


def solvable(state: State) -> bool:
    """The exact answer: can these numbers still reach 24?"""
    return _solvable_key(state.key)


def brute_force(nums: Sequence) -> tuple:
    """Search every legal step with no model: (goal State or None, states made)."""
    frontier = [make_root(nums)]
    generated = 0
    while frontier:
        following: list = []
        seen: set = set()
        for state in frontier:
            for thought in legal_thoughts(state):
                child = apply_thought(state, thought)
                if child.key in seen:
                    continue
                seen.add(child.key)
                generated += 1
                if child.is_goal:
                    return child, generated
                if not child.is_terminal:
                    following.append(child)
        frontier = following
    return None, generated


def verify_path(nums: Sequence, steps: Sequence) -> bool:
    """Replay the steps from the start and confirm they end at exactly 24."""
    state = make_root(nums)
    try:
        for step in steps:
            state = apply_thought(state, step)
    except IllegalThought:
        return False
    return state.is_goal


def check_expression(expr: str, nums: Sequence) -> bool:
    """Is `expr` equal to 24 using each of `nums` once? Never runs the text."""
    if len(expr) > _MAX_EXPRESSION_CHARS:
        return False
    used: list = []

    def walk(node: ast.AST) -> Fraction:
        number = node.value if isinstance(node, ast.Constant) else None
        if isinstance(number, int) and not isinstance(number, bool):
            used.append(Fraction(number))
            return used[-1]
        if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
            return _AST_OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("only whole numbers and + - * / are allowed")

    try:
        value = walk(ast.parse(expr.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False
    return value == TARGET and sorted(used) == sorted(Fraction(n) for n in nums)


# ---------------------------------------------------------------------------
# Puzzles and the chapter's worked example
# ---------------------------------------------------------------------------

# The last puzzle cannot be solved: a search must be able to say so.
PUZZLES = [
    (4, 9, 10, 13),
    (1, 2, 3, 4),
    (2, 5, 7, 8),
    (3, 3, 3, 7),
    (3, 3, 8, 8),
    (1, 1, 1, 1),
]
LIVE_PUZZLE = (2, 4, 6, 9)

# What the chapter's worked example proposes for each state, copied as printed.
CHAPTER_PROPOSALS = {
    "4 9 10 13": [
        "13 - 9 = 4",
        "10 + 13 = 23",
        "4 * 9 = 36",
        "13 - 10 = 3",
        "9 + 4 = 13",
    ],
    "4 4 10": [
        "10 - 4 = 6",
        "4 + 4 = 8",
        "4 * 4 = 16",
        "10 / 4 = 2.5",
        "10 - 4 = 6",
    ],
    "4 9 23": ["23 - 9 = 14", "23 + 4 = 27", "9 - 4 = 5"],
    "3 4 9": ["4 * 9 = 36", "9 - 3 = 6", "3 + 4 = 7"],
    "4 6": ["4 * 6 = 24"],
}

# The chapter's 14 ratings, in the order it prints them.
CHAPTER_ROWS = [
    ((4, 4, 10), "sure"),
    ((4, 9, 23), "maybe"),
    ((10, 13, 36), "impossible"),
    ((3, 4, 9), "maybe"),
    ((10, 13, 13), "impossible"),
    ((4, 6), "sure"),
    ((8, 10), "impossible"),
    ((10, 16), "maybe"),
    ((4, 14), "impossible"),
    ((9, 27), "impossible"),
    ((5, 23), "maybe"),
    ((3, 36), "impossible"),
    ((4, 6), "sure"),
    ((7, 9), "impossible"),
]
CHAPTER_RATINGS = {nums_text(make_root(n)): label for n, label in CHAPTER_ROWS}


# ---------------------------------------------------------------------------
# Rule-based raters (stand-ins for a model in the offline steps)
# ---------------------------------------------------------------------------


def hasty_label(state: State) -> str:
    """A quick, biased rater: largest numbers first, never divides.

    It combines the two largest numbers, then folds in the rest, using only +,
    larger minus smaller, and *. "sure" if that hits 24, "maybe" if it lands
    within 4 of 24, otherwise "impossible".
    """
    ordered = sorted(state.nums, reverse=True)
    finals = [ordered[0]]
    for x in ordered[1:]:
        finals = [r for f in finals for r in (f + x, abs(f - x), f * x)]
    if TARGET in finals:
        return "sure"
    if any(abs(f - TARGET) <= 4 for f in finals):
        return "maybe"
    return "impossible"


def chapter_label(state: State) -> str:
    """The chapter's printed rating; the hasty rater for states it did not rate."""
    printed: Optional[str] = CHAPTER_RATINGS.get(nums_text(state))
    return printed or hasty_label(state)


def oracle_label(state: State) -> str:
    """A perfectly calibrated rater: it asks the exact solver."""
    return "sure" if solvable(state) else "impossible"


def hasty_pick(states: Sequence) -> int:
    """The hasty rater as a voter: the first state with its best rating."""
    rank = {"sure": 2, "maybe": 1, "impossible": 0}
    ranks = [rank[hasty_label(s)] for s in states]
    return ranks.index(max(ranks))
