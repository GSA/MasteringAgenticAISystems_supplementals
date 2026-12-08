"""
Chapter 6.5 Lab: RAG Readiness Scorecard (starter)

You run GrantDesk, a question-answering assistant for a fictional grant program.
In week 5 the dashboards stay green while applicants get last year's answers.
Read lab.md first: it explains the scenario and walks you through the provided
code in rag_env.py (data and helpers) and rag_pipeline.py (the pipeline).

Your job: implement the three functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
says which TODOs are finished.
"""

# pylint: disable=unused-import,unused-argument
from __future__ import annotations

import math  # noqa: F401  (you will need it in TODO 3)
from collections import Counter  # noqa: F401  (you will need it in TODO 3)
from dataclasses import dataclass
from typing import Any

from rag_env import (  # noqa: F401
    ANSWERS,
    CITE_RE,
    DIMENSION_OF,
    DIMENSIONS,
    KB,
    KB_ALL,
    LIVE_QUESTIONS,
    SLO,
    ResponseCache,
    fact_tokens,
    gold_labels,
    load_traces,
    mean_or_nan,
    percentile,
    query_cost,
    split_sentences,
    total_ms,
)
from rag_pipeline import (  # noqa: F401
    build_index,
    build_prompt,
    cache_demo,
    judge_claim,
    judge_verdict,
    print_scorecard,
    retrieve,
    run_query,
    show_trace,
    show_traces,
    we_do,
)


@dataclass
class ClaimCheck:
    """The verdict on one factual sentence of an answer."""

    sentence: str
    cited: list[str]
    facts: list[str]
    status: str  # supported, unsupported, invalid_citation or uncited


@dataclass
class Scorecard:
    """The readiness gate's result for one set of log records."""

    metrics: dict[str, float]
    dims: dict[str, bool]
    ready: bool
    failing: list[str]
    attribution: dict[str, int]


# ---------------------------------------------------------------------------
# TODO 1: citation accuracy
# ---------------------------------------------------------------------------


def check_citations(
    answer: str, retrieved_ids: list[str], kb: dict[str, str]
) -> list[ClaimCheck]:
    """Grade every sentence that states a number or a form code.

    Use split_sentences, and skip a sentence whose fact_tokens are empty.
    `cited` is the unique CITE_RE ids in order. The status is the first that fits:
    - "uncited": no ids;
    - "invalid_citation": any id is not in retrieved_ids (never raise KeyError);
    - "unsupported": any fact token is missing from the union of
      fact_tokens(kb[id]) over the cited ids;
    - "supported".
    Return one ClaimCheck(sentence, cited, facts, status) per graded sentence,
    in order.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: which layer failed
# ---------------------------------------------------------------------------


def attribute_failure(trace: dict, gold: dict, kb: dict[str, str]) -> str:
    """Label one log record with the first rule that applies.

    1. "error" if trace["status"] == "error".
    2. Out of scope (gold["relevant"] is empty): "ok" if trace["abstained"],
       else "ungrounded_answer".
    3. Abstained: "false_abstain" if recall == 1, else "retrieval_miss".
       Recall = |relevant and retrieved ids| / |relevant|.
    4. "retrieval_miss" if recall < 1.
    5. "unfaithful" if any check_citations status is not "supported".
    6. "incomplete" if the answer is blank, or any gold["answer_facts"] token is
       missing from fact_tokens(answer).
    7. "ok".
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: the four-dimension gate
# ---------------------------------------------------------------------------


def readiness_scorecard(  # pylint: disable=too-many-locals,dangerous-default-value
    traces: list[dict],
    golds: dict[str, dict],
    kb: dict[str, str],
    slo: dict[str, float] = SLO,
) -> Scorecard:
    """Measure the log, compare with the limits, and fail closed.

    Raise ValueError for an empty list, or a question_id that is not in golds.
    "Served" records have status != "error"; "in scope" means served and the gold
    has relevant sections.

    metrics (exactly these keys):
    - p50_ms, p95_ms, p99_ms: percentile() of total_ms(t) over served records;
    - context_recall, context_precision: means over in-scope records (precision
      is 0.0 for a record that retrieved nothing);
    - citation_accuracy: supported claims / graded claims over served records;
    - answer_accuracy: records labeled "ok" / served records;
    - cost_per_query (mean query_cost), error_rate, cache_hit_rate: over all.
    A metric with nothing to measure is math.nan (mean_or_nan does this for an
    empty list), never 1.0.

    For each key, limit in slo: the metric name is the key without "_max" or
    "_min". It passes only if the value is finite and within the limit (limits
    are inclusive).
    dims: for each of DIMENSIONS, True only if slo has at least one limit for it
    (see DIMENSION_OF) and every such metric passes.
    ready = every dimension passes; failing = failing metric names in slo order;
    attribution = {label: count} over all records.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# Provided: the weekly review and the walkthrough
# ---------------------------------------------------------------------------


def weekly_review(llm: Any = None) -> dict[str, Scorecard]:
    """Week 1 against week 5, then a live scorecard if a model is connected."""
    golds = gold_labels()
    try:
        cards = {
            name: readiness_scorecard(load_traces(week), golds, KB_ALL)
            for name, week in (("Week 1", "week1"), ("Week 5", "week5"))
        }
    except NotImplementedError as exc:
        print(f"{exc} not finished: weekly_review skipped (no model calls made)")
        return {}
    print_scorecard(cards)
    if llm is None:
        print("\nSKIP: no model given, so there is no live scorecard")
        return cards

    print("\nLive run (saved replies off, so each latency is a real call)")
    print(f"{'Question':<10}{'Label':<20}{'cache':>7}{'retrieve':>10}{'generate':>10}")
    index = build_index(KB)
    traces = []
    for qid in LIVE_QUESTIONS:
        trace = run_query(llm, qid, index=index, llm_cache=False)
        traces.append(trace)
        stages = "".join(
            f"{trace['stages_ms'].get(stage, '-'):>{width}}"
            for stage, width in (("cache", 7), ("retrieve", 10), ("generate", 10))
        )
        print(f"{qid:<10}{attribute_failure(trace, golds[qid], KB):<20}{stages}")
    live = readiness_scorecard(traces, golds, KB)
    print()
    print_scorecard({"Live": live})
    return {**cards, "Live": live}


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    we_do(llm)
    print()
    golds, sample = gold_labels(), load_traces("week1")
    done = True
    for name, check in (
        ("TODO 1", lambda: check_citations(ANSWERS["Q03"], ["GH-03"], KB)),
        ("TODO 2", lambda: attribute_failure(sample[0], golds["Q01"], KB)),
        ("TODO 3", lambda: readiness_scorecard(sample, golds, KB_ALL)),
    ):
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError as exc:
            done = False
            print(f"{name}: not finished ({exc} is still to do)")
    if done:
        print()
        weekly_review(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
