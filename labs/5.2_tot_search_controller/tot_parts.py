"""
Chapter 5.2 Lab: the parts of a Tree-of-Thought search (provided, read-only).

A ToT search has four parts: a thought (one arithmetic step), a PROPOSER that
suggests steps from a state, an EVALUATOR that scores the states they lead to,
and a SEARCH that decides what to look at next. This file has the proposers, the
evaluators, a call meter, and one finished search, greedy_search. You write the
other two searches in starter.py.

Every model call (or simulated call) is charged to a CallMeter before it is made.
A meter with a budget raises BudgetExhausted instead of letting the call happen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence

from game24 import (
    THOUGHT_RE,
    IllegalThought,
    State,
    apply_thought,
    legal_thoughts,
    nums_text,
)

# Yao et al.'s published code uses these weights (it calls the middle label
# "likely"). One "sure" outweighs any number of "maybe" votes in an ensemble.
VALUE_MAP = {"sure": 20.0, "maybe": 1.0, "impossible": 0.001}

PROPOSE_PROMPT = (
    "Game of 24 step. Numbers: {nums}. Propose {k} different next steps. Each step "
    "combines exactly two of these numbers with +, -, * or / and must not produce "
    'a negative number. Write one step per line in the form "a op b = c" and '
    "nothing else."
)
VALUE_PROMPT = (
    "Can the numbers {nums} reach exactly 24 using each number once with +, -, * "
    "and /? Try a few combinations briefly. On the last line write exactly one "
    "word: sure, maybe, or impossible."
)
VOTE_PROMPT = (
    "Game of 24. Which of these number sets is most likely to reach exactly 24 "
    "(each number used once, + - * /)?\n{options}\n"
    'Think briefly, then end with a line "Best: <number>".'
)
SINGLE_PROMPT = (
    "Use the numbers {nums}, each exactly once, with +, -, * , / and parentheses "
    "to make 24. Put only the expression on the last line."
)


def score(labels: Sequence) -> float:
    """Add up the values of one state's ratings."""
    if not labels:
        raise ValueError("no ratings to score")
    total = 0.0
    for label in labels:
        clean = label.strip().lower()
        if clean not in VALUE_MAP:
            raise ValueError(f"unknown rating: {label!r}")
        total += VALUE_MAP[clean]
    return total


class BudgetExhausted(RuntimeError):
    """The next model call would exceed the meter's budget."""


class CallMeter:
    """Counts model calls by kind and enforces a per-query budget."""

    def __init__(self, budget: Optional[int] = None):
        self.budget = budget
        self.counts = {"propose": 0, "evaluate": 0}

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def charge(self, kind: str, n: int = 1) -> None:
        """Count `n` calls, or raise before counting if they would not fit."""
        if self.budget is not None and self.total + n > self.budget:
            raise BudgetExhausted(f"budget of {self.budget} calls reached")
        self.counts[kind] += n


class Proposer(Protocol):
    def propose(self, state: State, meter: CallMeter) -> list:
        """Thoughts (text) that might be good next steps."""


class Evaluator(Protocol):
    def score(self, states: list, meter: CallMeter) -> list:
        """One number per state; higher is more promising."""


# ---------------------------------------------------------------------------
# Proposers
# ---------------------------------------------------------------------------


class AllMovesProposer:
    """One call returns every legal step, as a thorough model would."""

    def propose(self, state: State, meter: CallMeter) -> list:
        """Charge one call and return every legal step."""
        meter.charge("propose")
        return legal_thoughts(state)


class ScriptedProposer:
    """Returns written-down thoughts, keyed by the state's numbers."""

    def __init__(self, table: dict, fallback: Optional[Proposer] = None):
        self.table = table
        self.fallback = fallback

    def propose(self, state: State, meter: CallMeter) -> list:
        """Charge one call and return the written thoughts, if any."""
        key = nums_text(state)
        if key not in self.table and self.fallback is not None:
            return self.fallback.propose(state, meter)
        meter.charge("propose")
        return list(self.table.get(key, []))


class LLMProposer:
    """Asks a model for `k` steps in one call. Its lines are NOT trusted."""

    def __init__(self, llm: Any, k: int = 3, cache: Optional[bool] = None):
        self.llm = llm
        self.k = k
        self.cache = cache
        self.returned = 0

    def propose(self, state: State, meter: CallMeter) -> list:
        """One model call; return up to k lines that look like a step."""
        meter.charge("propose")
        prompt = PROPOSE_PROMPT.format(nums=nums_text(state), k=self.k)
        reply = self.llm.generate(prompt, cache=self.cache)
        lines = [ln.strip() for ln in reply.splitlines() if THOUGHT_RE.search(ln)]
        self.returned += len(lines[: self.k])
        return lines[: self.k]


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------


class ValueEvaluator:
    """Rates each state on its own: sure, maybe, or impossible.

    n_samples > 1 asks several times and adds the values (an ensemble). With the
    cache on, a state seen before costs nothing. Every rating is kept in .log.
    """

    def __init__(
        self,
        label_fn: Callable[[State], str],
        n_samples: int = 1,
        cache: bool = True,
    ):
        self.label_fn = label_fn
        self.n_samples = n_samples
        self.cache: Optional[dict] = {} if cache else None
        self.hits = 0
        self.log: list = []

    @property
    def unparsed(self) -> int:
        """Model replies that held no rating word (LLMValue only)."""
        return int(getattr(self.label_fn, "unparsed", 0))

    def score(self, states: list, meter: CallMeter) -> list:
        """One score per state; each rating not served from cache is one call."""
        scores = []
        for state in states:
            if self.cache is not None and state.key in self.cache:
                self.hits += 1
                scores.append(self.cache[state.key])
                continue
            labels = []
            for _ in range(self.n_samples):
                meter.charge("evaluate")
                label = self.label_fn(state)
                labels.append(label)
                self.log.append((state, label))
            value = score(labels)
            if self.cache is not None:
                self.cache[state.key] = value
            scores.append(value)
        return scores


class LLMValue:
    """A label_fn that asks a model to rate one state (one call)."""

    def __init__(self, llm: Any, cache: Optional[bool] = None):
        self.llm = llm
        self.cache = cache
        self.unparsed = 0

    def __call__(self, state: State) -> str:
        prompt = VALUE_PROMPT.format(nums=nums_text(state))
        reply = self.llm.generate(prompt, cache=self.cache)
        words = re.findall(r"\b(sure|maybe|likely|impossible)\b", reply.lower())
        if not words:
            self.unparsed += 1
            return "maybe"  # keep the branch; the count shows how often
        return "maybe" if words[-1] == "likely" else str(words[-1])


class VoteEvaluator:
    """Shows all candidates at once and counts votes (use prune_below=None)."""

    def __init__(self, pick_fn: Callable[[list], int], n_votes: int = 1):
        self.pick_fn = pick_fn
        self.n_votes = n_votes

    def score(self, states: list, meter: CallMeter) -> list:
        """Each vote is one call over all the states; scores are vote counts."""
        votes = [0.0] * len(states)
        for _ in range(self.n_votes):
            meter.charge("evaluate")
            votes[self.pick_fn(states)] += 1
        return votes


def llm_vote_pick(llm: Any, cache: Optional[bool] = None) -> Callable[[list], int]:
    """A pick_fn that asks a model which state is best (one call)."""

    def pick(states: list) -> int:
        options = "\n".join(f"{i}. {nums_text(s)}" for i, s in enumerate(states, 1))
        reply = llm.generate(VOTE_PROMPT.format(options=options), cache=cache)
        found = re.findall(r"best\W{0,6}(\d{1,3})\b", reply.lower())
        if not found or not 1 <= int(found[-1]) <= len(states):
            raise ValueError(f"no usable 'Best: <number>' line in: {reply[-200:]!r}")
        return int(found[-1]) - 1

    return pick


# ---------------------------------------------------------------------------
# Search results and the finished greedy search
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """What a search did. Counters go up while it runs; finish() closes it."""

    solution: Optional[State] = None
    stopped: str = ""  # "found", "exhausted", "max_depth", or "budget"
    calls: dict = field(default_factory=dict)
    generated: int = 0  # distinct valid children
    illegal: int = 0  # thoughts that broke the rules
    duplicates: int = 0  # valid thoughts that led to a state already seen
    pruned: int = 0  # children dropped because of their score
    expanded: int = 0  # states the proposer was asked about
    backtracks: int = 0  # depth-first only: dead ends returned from

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    def finish(
        self, stopped: str, meter: CallMeter, solution: Optional[State] = None
    ) -> "SearchResult":
        """Record why the search stopped and what it spent; return self."""
        self.stopped = stopped
        self.solution = solution
        self.calls = dict(meter.counts)
        return self


def greedy_search(
    root: State,
    proposer: Proposer,
    evaluator: Evaluator,
    max_depth: int,
    meter: CallMeter,
    prune_below: Optional[float] = 1.0,
) -> SearchResult:
    """Follow only the best-rated child at each depth: a beam of width 1."""
    result = SearchResult()
    state = root
    try:
        for _ in range(max_depth):
            thoughts = proposer.propose(state, meter)
            result.expanded += 1
            seen: set = set()
            children = []
            for thought in thoughts:
                try:
                    child = apply_thought(state, thought)
                except IllegalThought:
                    result.illegal += 1
                    continue
                if child.key in seen:
                    result.duplicates += 1
                    continue
                seen.add(child.key)
                result.generated += 1
                if child.is_goal:
                    return result.finish("found", meter, child)
                if not child.is_terminal:  # a lone number that is not 24 is dead
                    children.append(child)
            values = evaluator.score(children, meter) if children else []
            survivors = [
                (child, value)
                for child, value in zip(children, values)
                if prune_below is None or value >= prune_below
            ]
            result.pruned += len(children) - len(survivors)
            if not survivors:
                return result.finish("exhausted", meter)
            state = max(survivors, key=lambda pair: pair[1])[0]  # first of ties
        return result.finish("max_depth", meter)
    except BudgetExhausted:
        return result.finish("budget", meter)
