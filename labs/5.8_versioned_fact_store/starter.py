"""
Chapter 5.8 Lab: DeskFacts, a versioned fact store (your starting point)

The IT service desk of fictional Cedar Ridge County has seven documents that
contradict each other. You will merge the facts extracted from them into a store
that keeps provenance and validity intervals, answers "what was true on this
day", and flags facts that need review.

Implement the three functions marked TODO. Everything else is provided (more of
it is in desk_tools.py). Run `python3 starter.py` for the offline walkthrough
and `python3 test_lab.py` to check your work.
"""

from __future__ import annotations

import sys
from datetime import date
from typing import Any, Optional

from desk_data import FACTS_PROMPT, QUESTIONS, SOURCES, TODAY, load_fixtures

# Some names are only passed through, so tests and notebook cells can use them.
from desk_tools import (  # noqa: F401  # pylint: disable=unused-import
    PROBE_FACT,
    Fact,
    FactRecord,
    FactStore,
    JSONError,
    check_answer,
    chunks_prompt,
    diff_from_recorded,
    extract_facts,
    naive_latest,
    naive_report,
    naive_rows,
    parse_value,
    print_sources,
    print_store,
    render_fact,
    resolve_subject,
    show_similarity,
    to_facts,
    walkthrough,
)

# ---------------------------------------------------------------------------
# TODO 1: merge one fact into the store
# ---------------------------------------------------------------------------


def upsert(store: FactStore, fact: Fact, sources: dict = SOURCES) -> str:
    """Merge a fact and return what happened to it.

    Returns "duplicate", "inserted", "corroborated", "rejected", "disputed", or
    "superseded". Raises ValueError for a claim that takes effect before the
    latest open record (and neither repeats nor corroborates it). The ordered
    rules are in lab.md, "TODO 1".
    """
    # Useful: store.history(), store.open_records(), store.add(FactRecord(...)),
    # and sources[sid]["reputation"].
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: what was true on a given day
# ---------------------------------------------------------------------------


def as_of(store: FactStore, subject: str, attribute: str, when: date) -> dict:
    """The answer for one (subject, attribute) on one day.

    Returns the keys status ("current", "superseded", "disputed", "unknown"),
    value, values, sources, valid_from, valid_to. See lab.md, "TODO 2".
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: which facts need review
# ---------------------------------------------------------------------------


def stale_facts(
    store: FactStore, today: date, max_age_days: int = 365, sources: dict = SOURCES
) -> list[tuple[str, str, int]]:
    """Current facts whose newest source is more than max_age_days old.

    Returns (subject, attribute, age_days), oldest first. Raises ValueError for a
    negative max_age_days.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# Provided: building the store, answering, and reporting
# ---------------------------------------------------------------------------


def build_store(
    extractions: dict, sources: dict = SOURCES, store: Optional[FactStore] = None
) -> tuple[FactStore, list[str], list[str]]:
    """Normalize every extraction, then upsert the facts in effective-date order.

    Returns (store, outcome per fact, problems).
    """
    store = FactStore() if store is None else store
    queued: list = []
    problems: list[str] = []
    for sid, extraction in extractions.items():
        facts, issues = to_facts(sid, extraction, sources)
        problems += issues
        published = sources[sid]["published"]
        queued += [((f.valid_from, published, sid, i), f) for i, f in enumerate(facts)]
    outcomes = [
        upsert(store, fact, sources)
        for _, fact in sorted(queued, key=lambda item: item[0])
    ]
    store.last_outcomes, store.last_problems = outcomes, problems
    store.last_diff = diff_from_recorded(extractions)
    return store, outcomes, problems


def run_pipeline(llm: Any, retries: int = 1) -> FactStore:
    """Extract all seven sources with the model and build a fresh store.

    At most 7 x (1 + retries) model calls.
    """
    upsert(FactStore(), PROBE_FACT)  # TODO 1 unfinished? Stop before any call.
    extractions: dict = {}
    failed: list[str] = []
    for sid in SOURCES:
        try:
            extractions[sid] = extract_facts(llm, sid, retries=retries)
        except JSONError:
            extractions[sid] = {"facts": []}
            failed.append(f"{sid}: no usable JSON from the model; nothing added")
        count = diff_from_recorded({sid: extractions[sid]}).get(sid, 0)
        print(f"{sid}: diff vs recorded extraction: {count} differences")
    store, _, problems = build_store(extractions)
    store.last_problems = failed + problems
    return store


def answer(llm: Any, qid: str, mode: str, store: FactStore) -> str:
    """One model call. mode "chunks" grounds on passages, "facts" on the store."""
    question = QUESTIONS[qid]
    if mode == "chunks":
        prompt = chunks_prompt(question["text"])
    elif mode == "facts":
        subject, attribute = question["subject"], question["attribute"]
        result = as_of(store, subject, attribute, question["when"])
        line = render_fact(subject, attribute, result, question["when"])
        prompt = FACTS_PROMPT.format(facts=line, question=question["text"])
    else:
        raise ValueError(f"mode must be 'chunks' or 'facts', not {mode!r}")
    return llm.generate(prompt).strip()


def compare_answers(llm: Any, store: FactStore) -> list[dict]:
    """Answer the four questions both ways (8 calls) and print PASS or FAIL."""
    if llm is None:
        print("SKIP: no model backend, so there are no answers to compare")
        return []
    as_of(store, "password_policy", "min_length_chars", TODAY)  # TODO 2 first
    for qid, question in QUESTIONS.items():
        print(f"{qid}: {question['text']} (expected {question['expected']})")
    print(f"\n{'Q':<4}{'grounding':<11}{'check':<7}start of the answer")
    rows = []
    for qid in QUESTIONS:
        for mode in ("chunks", "facts"):
            text = answer(llm, qid, mode, store)
            verdict = "PASS" if check_answer(qid, text) else "FAIL"
            rows.append({"qid": qid, "mode": mode, "check": verdict, "answer": text})
            print(f"{qid:<4}{mode:<11}{verdict:<7}{' '.join(text.split())[:150]}")
    return rows


def report(llm: Any = None) -> None:
    """The analyst summary: the store, its sources, stale facts, and answers."""
    if llm is None:
        print("SKIP: no model backend. This store comes from the hand-written")
        print("recorded extraction, not from a model.\n")
        store = build_store(load_fixtures())[0]
    else:
        store = run_pipeline(llm)
    print("\nThe store")
    print_store(store)
    print("\nSources")
    print_sources()
    print(f"\nCurrent facts with no source newer than 365 days (on {TODAY})")
    stale = stale_facts(store, TODAY)
    for subject, attribute, age in stale:
        print(f"  {subject}.{attribute}: {age} days")
    if not stale:
        print("  none")
    print("\nAnswers: passage grounding and fact grounding")
    compare_answers(llm, store)


def main() -> None:
    """We Do 1 and 3 offline, the TODO status, then one live extraction if able."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
