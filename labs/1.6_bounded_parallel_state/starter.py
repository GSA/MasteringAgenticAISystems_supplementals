"""
Chapter 1.6 Lab: Bounded, Parallel Research State (starter)

You support TransitDesk's research assistant. Its history grows until it no
longer fits the model, and its searches wait for one another. Read lab.md first.

Your job: implement the three functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It prints the session and both comparison
tables, and names the TODOs that are not done yet.
"""

from __future__ import annotations

import asyncio  # noqa: F401  # pylint: disable=unused-import
import sys
from typing import Any, Awaitable, Callable

from research_env import (  # noqa: F401  # pylint: disable=unused-import
    CRITICAL_NOTES,
    NEXT_STEP_DEMO,
    add_reducer,
    branch_updates,
    build_context,
    demo_amnesia,
    extract_notes,
    merge_branches,
    print_growth_table,
    print_search_table,
    replace_reducer,
    run_session,
    show_session,
)


def keep_last_n(n: int) -> Callable[[list, list], list]:
    """A reducer that keeps the last n items of existing + new.

    Raise ValueError unless n is an int (not a bool) of at least 1. The reducer
    raises TypeError unless both arguments are lists, returns a new list, and
    changes neither argument.
    """
    raise NotImplementedError("TODO 1")


def compact(
    state: dict,
    keep_last: int,
    extract: Callable[[str], list[str]] = extract_notes,
) -> dict:
    """Keep the last keep_last messages; save the dropped messages' notes.

    Return a new state dict and change nothing in `state`. Validate keep_last as
    in TODO 1. For each dropped message, in order, add each note from
    extract(msg["text"]) to memory unless it is already there. Kept messages are
    not extracted. "pruned" grows by the number dropped.
    """
    raise NotImplementedError("TODO 2")


async def gather_searches(
    questions: list[str], search: Callable[[str], Awaitable[dict]]
) -> list[dict]:
    """Run search(q) for every question concurrently, results in input order.

    A search that raises an Exception becomes
    {"question": q, "error": "<ExceptionName>: <message>"} and the others are
    kept.
    """
    raise NotImplementedError("TODO 3")


def compare_growth(impl: Any = None) -> None:
    """Print the three state strategies side by side (TODO 1 and TODO 2)."""
    print_growth_table(impl if impl is not None else sys.modules[__name__])


def compare_search(impl: Any = None) -> None:
    """Print sequential versus parallel search timings (TODO 3)."""
    print_search_table(impl if impl is not None else sys.modules[__name__])


def main() -> None:
    """The session, then both tables; unfinished TODOs are named in the rows."""
    show_session()
    print()
    compare_growth()
    print()
    compare_search()


if __name__ == "__main__":
    main()
