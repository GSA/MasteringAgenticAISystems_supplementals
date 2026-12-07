"""Chapter 1.6 Lab: Bounded, Parallel Research State (reference solution).

Same public API as starter.py. `python3 solution.py` prints both tables.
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
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n must be an int of at least 1, got {n!r}")

    def reducer(existing: list, new: list) -> list:
        if not isinstance(existing, list) or not isinstance(new, list):
            raise TypeError("existing and new must both be lists")
        return (existing + new)[-n:]

    return reducer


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
    keep_last_n(keep_last)  # the same size check as TODO 1
    messages = state["messages"]
    dropped, kept = messages[:-keep_last], messages[-keep_last:]
    memory = list(state["memory"])
    for message in dropped:
        for note in extract(message["text"]):
            if note not in memory:
                memory.append(note)
    return {
        **state,
        "messages": kept,
        "memory": memory,
        "pruned": state["pruned"] + len(dropped),
    }


async def gather_searches(
    questions: list[str], search: Callable[[str], Awaitable[dict]]
) -> list[dict]:
    """Run search(q) for every question concurrently, results in input order.

    A search that raises an Exception becomes
    {"question": q, "error": "<ExceptionName>: <message>"} and the others are
    kept.
    """
    outcomes = await asyncio.gather(
        *(search(question) for question in questions), return_exceptions=True
    )
    entries = []
    for question, outcome in zip(questions, outcomes):
        if isinstance(outcome, Exception):
            error = f"{type(outcome).__name__}: {outcome}"
            entries.append({"question": question, "error": error})
        elif isinstance(outcome, BaseException):
            raise outcome  # a cancellation is not a search failure: never hide it
        else:
            entries.append(outcome)
    return entries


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
