"""
Chapter 6.6 Lab: Query Decomposer and Adaptive Retrieval Router (solution)

The reference implementation of starter.py. Only the two TODO functions differ.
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

    Falls back to one search with the original question when there is no usable
    sub-query or none of them finds anything.
    """
    if not question.strip():
        raise ValueError("question is blank")
    if k_per < 1 or fallback_k < 1:
        raise ValueError("k_per and fallback_k must be at least 1")
    seen: set[str] = set()
    clean: list[str] = []
    for subquery in (item.strip() for item in subqueries):
        if subquery and subquery.lower() not in seen:
            seen.add(subquery.lower())
            clean.append(subquery)
    results = retrieve_all(clean, search_fn, k_per) if clean else []
    fallback = not any(results)
    if fallback:
        clean, results = [question], [search_fn(question, fallback_k)]
    refs: dict[str, str] = {}
    for i, hits in enumerate(results, start=1):
        for j, (chunk_id, _score) in enumerate(hits, start=1):
            refs[f"{i}.{j}"] = chunk_id
    counts = [len(hits) for hits in results]
    return {
        "subqueries": clean,
        "refs": refs,
        "chunk_ids": list(dict.fromkeys(refs.values())),
        "per_subquery": counts,
        "empty": [] if fallback else [i for i, n in enumerate(counts, 1) if not n],
        "fallback": fallback,
        "retrieved": len(refs),
    }


# ---------------------------------------------------------------------------
# TODO 2: route a question
# ---------------------------------------------------------------------------


def route(
    question: str,
    confidence: float | None = None,
    threshold: float = 0.7,
    always_retrieve: Sequence[str] = ALWAYS_RETRIEVE,
) -> Route:
    """Pick decompose, retrieve, ask, or parametric: the first rule that applies."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if confidence is not None and not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    if is_multi_part(question):
        return Route("decompose", "multi-part question")
    for pattern in always_retrieve:
        if re.search(pattern, question, re.IGNORECASE):
            return Route("retrieve", f"forced by pattern {pattern}")
    if confidence is None:
        return Route("ask", "confidence needed")
    if confidence >= threshold:
        return Route("parametric", f"confidence {confidence:.2f} >= {threshold:.2f}")
    return Route("retrieve", f"confidence {confidence:.2f} < {threshold:.2f}")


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
