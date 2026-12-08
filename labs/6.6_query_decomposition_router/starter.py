"""
Chapter 6.6 Lab: Query Decomposer and Adaptive Retrieval Router (starter)

You support the help-desk assistant of the Commonwealth Compute Exchange. It
runs one search per question, so compound questions get half an answer. Read
lab.md first: it explains the scenario and walks you through the provided code
in desk_tools.py.

Your job: implement the two functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
says which TODOs are finished.
"""

from __future__ import annotations

import re  # noqa: F401  (TODO 2 uses it)  # pylint: disable=unused-import
from typing import Any, Sequence

from desk_kb import (
    ALWAYS_RETRIEVE,
    CHUNKS,
    DECOMP_REPLY,
    SUBQUERIES_W1,
    W1,
    WORKLOAD,
)
from desk_tools import (
    DEFAULT_VARIANTS,
    Route,
    SearchFn,
    adaptive_answer,
    answer_standard,
    ask_with_confidence,
    check_synthesis,
    coverage,
    decompose,
    estimate_ms,
    explain_blended,
    explain_parse,
    has_fact,
    is_multi_part,
    live_workload,
    naive_parse,
    parse_subqueries,
    retrieve_all,
    search,
    show_kb,
    single_evidence,
    strategy_table,
    synthesize,
    timing_demo,
    walkthrough,
)

__all__ = [
    "ALWAYS_RETRIEVE",
    "CHUNKS",
    "DECOMP_REPLY",
    "DEFAULT_VARIANTS",
    "SUBQUERIES_W1",
    "W1",
    "WORKLOAD",
    "Route",
    "answer_standard",
    "ask_with_confidence",
    "check_synthesis",
    "compare_strategies",
    "coverage",
    "decompose",
    "estimate_ms",
    "explain_blended",
    "explain_parse",
    "gather_evidence",
    "has_fact",
    "is_multi_part",
    "naive_parse",
    "parse_subqueries",
    "retrieve_all",
    "route",
    "run_adaptive",
    "run_workload_live",
    "search",
    "show_kb",
    "single_evidence",
    "synthesize",
    "timing_demo",
]


# ---------------------------------------------------------------------------
# TODO 1: gather evidence for a decomposed question
# ---------------------------------------------------------------------------


def gather_evidence(  # pylint: disable=too-many-locals
    question: str,
    subqueries: list[str],
    search_fn: SearchFn = search,
    k_per: int = 3,
    fallback_k: int = 5,
) -> dict[str, Any]:
    """Retrieve for each sub-query and number every hit "i.j".

    Raise ValueError for a blank question, k_per < 1, or fallback_k < 1.
    Clean the sub-queries: strip, drop empty strings, and drop case-insensitive
    duplicates (keep the first form). Search them with
    retrieve_all(clean, search_fn, k_per). If the cleaned list is empty or every
    sub-query returned nothing, make exactly one search_fn(question, fallback_k)
    call and use the question itself as the only sub-query.

    Return a dict with:
      subqueries    the sub-queries actually used
      refs          {"i.j": chunk_id} for every hit, i and j counted from 1
      chunk_ids     the distinct chunk ids, in first-seen order
      per_subquery  the number of hits for each sub-query
      empty         the 1-based indexes with no hits (an empty list on fallback)
      fallback      True if you fell back to the original question
      retrieved     the total number of hits
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: route a question
# ---------------------------------------------------------------------------


def route(
    question: str,
    confidence: float | None = None,
    threshold: float = 0.7,
    always_retrieve: Sequence[str] = ALWAYS_RETRIEVE,
) -> Route:
    """Pick decompose, retrieve, ask, or parametric: the first rule that applies.

    First raise ValueError if threshold, or a confidence that is not None, is
    outside 0 to 1. Then:
      1. is_multi_part(question) -> Route("decompose", "multi-part question")
      2. the first pattern found with re.search(..., re.IGNORECASE)
         -> Route("retrieve", "forced by pattern <pattern>")
      3. confidence is None -> Route("ask", "confidence needed")
      4. confidence >= threshold
         -> Route("parametric", "confidence 0.90 >= 0.70")  (both with :.2f)
      5. otherwise -> Route("retrieve", "confidence 0.60 < 0.70")
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# Provided: the runners, wired to your two functions
# ---------------------------------------------------------------------------


def run_adaptive(
    llm: Any,
    question: str,
    threshold: float = 0.7,
    always_retrieve: Sequence[str] = ALWAYS_RETRIEVE,
) -> dict[str, Any]:
    """Route one question and answer it (at most 2 model calls)."""
    return adaptive_answer(
        llm, question, gather_evidence, route, threshold, always_retrieve
    )


def compare_strategies(
    variants: Sequence[tuple[str, str, float, tuple[str, ...]]] = DEFAULT_VARIANTS,
) -> list[dict[str, Any]]:
    """Print coverage, latency, and calls per strategy. No model calls."""
    return strategy_table(gather_evidence, route, variants)


def run_workload_live(llm: Any) -> list[dict[str, Any]]:
    """Run the adaptive router over W1-W8 on your model (at most 12 calls)."""
    return live_workload(llm, gather_evidence, route)


def main() -> None:
    """Walk through We Do, then show which TODOs are finished."""
    walkthrough(gather_evidence, route)


if __name__ == "__main__":
    main()
