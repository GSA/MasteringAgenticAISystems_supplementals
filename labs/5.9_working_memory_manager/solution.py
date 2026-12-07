"""
Chapter 5.9 Lab: working-memory manager (reference solution).

A budget planner, a context assembler with archive recall, a summary validator.
"""

from __future__ import annotations

import sys
from typing import Callable

from wm_env import (  # noqa: F401  # pylint: disable=unused-import
    TIER_SPLIT,
    Budget,
    BudgetError,
    Context,
    MemoryState,
    SummaryCheck,
    count_tokens,
    critical_terms,
    search_archive,
    walkthrough,
    wants_recall,
)


def plan_budget(  # pylint: disable=dangerous-default-value
    window: int,
    system_tokens: int,
    task_tokens: int,
    output_reserve: int,
    reserve_pct: int = 15,
    split: dict = TIER_SPLIT,
) -> Budget:
    """Reserve output and a safety margin first; split what is left for history."""
    counts = (window, system_tokens, task_tokens, output_reserve, *split.values())
    if min(counts) < 0 or not 0 <= reserve_pct <= 50:
        raise ValueError("counts must be >= 0 and reserve_pct within 0-50")
    if set(split) != {"ledger", "summaries", "page_in"} or sum(split.values()) >= 100:
        raise ValueError("split needs ledger, summaries, page_in summing below 100")
    safety = -(-window * reserve_pct // 100)  # integer ceiling
    history = window - system_tokens - task_tokens - output_reserve - safety
    if history <= 0:
        raise ValueError("nothing is left for history")
    ledger, notes, page_in = (history * split[k] // 100 for k in TIER_SPLIT)
    fixed = (window, system_tokens, task_tokens, output_reserve, safety, history)
    return Budget(*fixed, ledger, notes, page_in, history - ledger - notes - page_in)


def _newest(items: list, cap: int) -> tuple[list, list]:
    """(left out, kept): newest first, stopping at the first misfit."""
    start = len(items)
    while start and sum(count_tokens(s) for _, s in items[start - 1 :]) <= cap:
        start -= 1
    return items[:start], items[start:]


def _ranked(items: list, cap: int) -> tuple[list, list]:
    """(left out, kept): in the given order, skip what does not fit and go on."""
    kept: list = []
    left: list = []
    for item in items:
        fits = sum(count_tokens(s) for _, s in [*kept, item]) <= cap
        (kept if fits else left).append(item)
    return left, sorted(kept, key=lambda pair: pair[0])  # back to turn order


def assemble_hierarchical(
    mem: MemoryState, budget: Budget, search: Callable = search_archive
) -> Context:
    """Pinned facts, summaries, recalled turns, then recent turns, each capped."""
    query = mem.recent[-1].user
    best = sorted(mem.ledger, key=lambda e: (-e.score, e.turn))
    cut: dict = {}
    cut["ledger"], pins = _ranked(
        [(f"T{e.turn:02d}", e.text) for e in best], budget.ledger
    )
    cut["summary"], notes = _newest(
        [(s.block_id, s.text) for s in mem.summaries], budget.summaries
    )
    found: list = []
    if wants_recall(query):
        recent_turns = {turn.t for turn in mem.recent}
        hits = [t for t in search(mem.archive, query) if t not in recent_turns]
        found = [(f"T{t:02d}", mem.archive[t].text) for t in hits]
    cut["recall"], found = _ranked(found, budget.page_in)
    cut["recent"], turns = _newest(
        [(f"T{turn.t:02d}", turn.text) for turn in mem.recent], budget.recent
    )
    if not turns:
        raise BudgetError("the current turn alone exceeds the recent tier")
    sections = {"pinned": pins, "summaries": notes, "recalled": found, "recent": turns}
    tokens = sum(count_tokens(s) for items in sections.values() for _, s in items)
    evicted = [f"{kind}:{key}" for kind, items in cut.items() for key, _ in items]
    return Context(sections, tokens, evicted)


def validate_summary(
    source: str, summary: str, max_ratio: float = 0.35
) -> SummaryCheck:
    """What disappeared, what appeared from nowhere, and how long is it."""
    if not source.strip():
        raise ValueError("source is empty")
    critical = critical_terms(source)
    missing = [term for term in critical if term not in summary]
    unsupported = [term for term in critical_terms(summary) if term not in critical]
    coverage = round(1 - len(missing) / len(critical), 3) if critical else 1.0
    ratio = round(count_tokens(summary) / count_tokens(source), 3)
    ok = not missing and not unsupported and ratio <= max_ratio
    return SummaryCheck(coverage, missing, unsupported, ratio, ok)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
