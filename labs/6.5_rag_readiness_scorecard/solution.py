"""
Chapter 6.5 Lab: RAG Readiness Scorecard (reference solution)

Try to get your own starter.py passing before you read this file.
"""

# pylint: disable=unused-import
from __future__ import annotations

import math
from collections import Counter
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
    """Grade every sentence that states a number or a form code."""
    checks = []
    for sentence in split_sentences(answer):
        facts = fact_tokens(sentence)
        if not facts:
            continue
        cited = list(dict.fromkeys(CITE_RE.findall(sentence)))
        if not cited:
            status = "uncited"
        elif any(doc not in retrieved_ids for doc in cited):
            status = "invalid_citation"
        else:
            support = set().union(*(fact_tokens(kb.get(doc, "")) for doc in cited))
            status = "supported" if set(facts) <= support else "unsupported"
        checks.append(ClaimCheck(sentence, cited, facts, status))
    return checks


# ---------------------------------------------------------------------------
# TODO 2: which layer failed
# ---------------------------------------------------------------------------


def attribute_failure(trace: dict, gold: dict, kb: dict[str, str]) -> str:
    """One label per log record; retrieval questions come before generation."""
    if trace["status"] == "error":
        return "error"
    relevant = set(gold["relevant"])
    if not relevant:
        return "ok" if trace["abstained"] else "ungrounded_answer"
    ids = [doc for doc, _ in trace["retrieved"]]
    recall = len(relevant & set(ids)) / len(relevant)
    if trace["abstained"]:
        return "false_abstain" if recall == 1 else "retrieval_miss"
    if recall < 1:
        return "retrieval_miss"
    checks = check_citations(trace["answer"], ids, kb)
    if any(check.status != "supported" for check in checks):
        return "unfaithful"
    stated = set(fact_tokens(trace["answer"]))
    if not trace["answer"].strip() or not set(gold["answer_facts"]) <= stated:
        return "incomplete"
    return "ok"


# ---------------------------------------------------------------------------
# TODO 3: the four-dimension gate
# ---------------------------------------------------------------------------


def readiness_scorecard(  # pylint: disable=too-many-locals,dangerous-default-value
    traces: list[dict],
    golds: dict[str, dict],
    kb: dict[str, str],
    slo: dict[str, float] = SLO,
) -> Scorecard:
    """Measure the log, compare with the limits, and fail closed."""
    if not traces:
        raise ValueError("empty evaluation set: there is nothing to score")
    unknown = {str(t.get("question_id")) for t in traces} - set(golds)
    if unknown:
        raise ValueError(f"no gold labels for question_id(s): {sorted(unknown)}")
    served = [t for t in traces if t["status"] != "error"]
    recall: list[float] = []
    precision: list[float] = []
    claims: list[bool] = []
    for trace in served:
        ids = [doc for doc, _ in trace["retrieved"]]
        checks = check_citations(trace["answer"], ids, kb)
        claims += [check.status == "supported" for check in checks]
        relevant = set(golds[trace["question_id"]]["relevant"])
        if relevant:
            found = len(relevant & set(ids))
            recall.append(found / len(relevant))
            precision.append(found / len(ids) if ids else 0.0)

    labels = [attribute_failure(t, golds[t["question_id"]], kb) for t in traces]
    totals = [total_ms(t) for t in served]
    metrics = {
        "p50_ms": percentile(totals, 50),
        "p95_ms": percentile(totals, 95),
        "p99_ms": percentile(totals, 99),
        "context_recall": mean_or_nan(recall),
        "context_precision": mean_or_nan(precision),
        "citation_accuracy": mean_or_nan(claims),
        "answer_accuracy": labels.count("ok") / len(served) if served else math.nan,
        "cost_per_query": mean_or_nan([query_cost(t) for t in traces]),
        "error_rate": (len(traces) - len(served)) / len(traces),
        "cache_hit_rate": mean_or_nan([bool(t["cache_hit"]) for t in traces]),
    }

    failing = []
    for key, limit in slo.items():
        value = metrics.get(key[:-4], math.nan)
        within = value <= limit if key.endswith("_max") else value >= limit
        if not (math.isfinite(value) and within):
            failing.append(key[:-4])
    dims = {}
    for dim in DIMENSIONS:
        checked = {key[:-4] for key in slo if DIMENSION_OF.get(key[:-4]) == dim}
        dims[dim] = bool(checked) and not checked & set(failing)
    return Scorecard(metrics, dims, all(dims.values()), failing, dict(Counter(labels)))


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
