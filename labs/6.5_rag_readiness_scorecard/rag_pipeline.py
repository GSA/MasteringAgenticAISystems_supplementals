"""
Chapter 6.5 Lab: the GrantDesk query pipeline and printing (provided, read-only).

Cache lookup, then retrieval, then generation, with one structured log record per
query: the record Chapter 6.5 asks a production service to keep. starter.py and
solution.py import everything here, so this code is the same for both.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from rag_env import (
    ABSTAIN,
    GROUNDING_PROMPT,
    JUDGE_PROMPT,
    JUDGE_SCHEMA,
    JUDGE_SET,
    KB,
    MAX_CONTEXT,
    MIN_SCORE,
    QUERY_LOG,
    QUESTIONS,
    RELATIVE_CUTOFF,
    SLO,
    ResponseCache,
    exact_key,
    fact_tokens,
    is_abstain,
    load_traces,
    normalized_key,
    replay_cache,
    request_id_key,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position,wrong-import-order
from labkit.errors import BackendError, JSONError  # noqa: E402
from labkit.text import TfidfIndex  # noqa: E402

# ---------------------------------------------------------------------------
# Retrieval and generation
# ---------------------------------------------------------------------------


def build_index(kb: Optional[dict[str, str]] = None) -> TfidfIndex:
    """A keyword index over the handbook sections (the live index by default)."""
    return TfidfIndex(KB if kb is None else kb)


def retrieve(index: TfidfIndex, text: str) -> list:
    """[[section, score], ...]; empty when nothing scores at least MIN_SCORE."""
    scored = [(doc, round(score, 2)) for doc, score in index.search(text, k=3)]
    if not scored or scored[0][1] < MIN_SCORE:
        return []
    cutoff = RELATIVE_CUTOFF * scored[0][1]
    return [[doc, score] for doc, score in scored if score >= cutoff][:MAX_CONTEXT]


def build_prompt(question: str, chunks: dict[str, str]) -> str:
    """The grounding rules, the retrieved sections, then the question."""
    sections = "\n".join(f"[{doc}] {text}" for doc, text in chunks.items())
    return f"{GROUNDING_PROMPT}\n\n{sections}\n\nQuestion: {question}"


def _ms(start: float, end: float) -> int:
    return round((end - start) * 1000)


def _token_counts(llm: Any, prompt: str, reply: str) -> tuple[int, int]:
    used = getattr(llm, "last_usage", None) or {}
    if "prompt_tokens" in used and "completion_tokens" in used:
        return int(used["prompt_tokens"]), int(used["completion_tokens"])
    return math.ceil(len(prompt) / 4), math.ceil(len(reply) / 4)


def run_query(  # pylint: disable=too-many-arguments,too-many-locals
    llm: Any,
    qid_or_text: str,
    *,
    index: Optional[TfidfIndex] = None,
    kb: Optional[dict[str, str]] = None,
    cache: Optional[ResponseCache] = None,
    clock: Callable[[], float] = time.perf_counter,
    llm_cache: Optional[bool] = None,
) -> dict:
    """Answer one query (at most one model call) and return its log record.

    `cache` is the service's own response cache (None means no caching).
    `llm_cache` goes to labkit's saved replies: False forces a real model call.
    A failed or empty model reply is recorded with status "error".
    """
    kb = KB if kb is None else kb
    index = index if index is not None else build_index(kb)
    known = QUESTIONS.get(qid_or_text)
    query = known["text"] if known else qid_or_text
    record: dict[str, Any] = {
        "qid": "live",
        "question_id": qid_or_text if known else None,
        "query": query,
        "status": "ok",
        "cache_hit": False,
        "abstained": False,
        "retrieved": [],
        "answer": "",
        "stages_ms": {},
        "tokens_in": 0,
        "tokens_out": 0,
    }
    key = normalized_key(0, query)

    started = clock()
    hit = cache.get(key) if cache is not None else None
    looked_up = clock()
    record["stages_ms"]["cache"] = _ms(started, looked_up)
    if hit is not None:
        record.update(cache_hit=True, answer=hit["answer"])
        record["retrieved"] = [list(h) for h in hit["retrieved"]]
        record["abstained"] = is_abstain(hit["answer"])
        return record

    record["retrieved"] = retrieve(index, query)
    retrieved_at = clock()
    record["stages_ms"]["retrieve"] = _ms(looked_up, retrieved_at)
    if not record["retrieved"]:
        record.update(answer=ABSTAIN, abstained=True)
        return record

    ids = [doc for doc, _ in record["retrieved"]]
    prompt = build_prompt(query, {doc: kb[doc] for doc in ids})
    try:
        reply = str(llm.generate(prompt, cache=llm_cache) or "").strip()
    except BackendError as exc:
        print(f"model call failed: {type(exc).__name__}")
        reply = ""
    record["stages_ms"]["generate"] = _ms(retrieved_at, clock())
    if not reply:
        record["status"] = "error"
        return record
    record["tokens_in"], record["tokens_out"] = _token_counts(llm, prompt, reply)
    record.update(answer=reply, abstained=is_abstain(reply))
    if cache is not None and not record["abstained"]:
        cache.put(key, reply, ids, record["retrieved"])
    return record


# ---------------------------------------------------------------------------
# The LLM judge, for claims that have no numbers or codes to compare
# ---------------------------------------------------------------------------


def judge_verdict(
    llm: Any, claim: str, chunk_text: str, *, llm_cache: Optional[bool] = None
) -> Optional[bool]:
    """True or False from the judge; None when no readable verdict came back.

    One call, plus one repair call if the first reply is not valid JSON.
    """
    prompt = JUDGE_PROMPT.format(chunk=chunk_text, claim=claim)
    try:
        reply = llm.generate_json(prompt, JUDGE_SCHEMA, retries=1, cache=llm_cache)
    except (JSONError, BackendError) as exc:
        print(f"judge: no readable verdict ({type(exc).__name__})")
        return None
    verdict = reply.get("supported") if isinstance(reply, dict) else None
    return verdict if isinstance(verdict, bool) else None


def judge_claim(
    llm: Any, claim: str, chunk_text: str, *, llm_cache: Optional[bool] = None
) -> bool:
    """Fail closed: only a readable "supported: true" counts as supported."""
    return judge_verdict(llm, claim, chunk_text, llm_cache=llm_cache) is True


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def show_trace(trace: dict) -> None:
    """One log record in readable form."""
    hits = ", ".join(f"{doc} {score:.2f}" for doc, score in trace["retrieved"])
    stages = ", ".join(f"{name} {ms}" for name, ms in trace["stages_ms"].items())
    print(f"{trace['qid']} {trace['question_id'] or '-'}: {trace['query']}")
    print(f"  retrieved: {hits or 'nothing'}")
    print(f"  answer:    {trace['answer'] or '(none)'}")
    print(
        f"  status {trace['status']}; cache hit {'yes' if trace['cache_hit'] else 'no'}"
        f"; abstained {'yes' if trace['abstained'] else 'no'}"
    )
    print(
        f"  stage ms: {stages}; tokens in {trace['tokens_in']}, "
        f"out {trace['tokens_out']}"
    )


def show_traces(week: str = "week5", n: int = 5) -> None:
    """The first n lines of an exported log."""
    for trace in load_traces(week)[:n]:
        show_trace(trace)


def cache_demo() -> dict:
    """Replay 40 queries under three cache keys, then invalidate one section."""
    limit = SLO["cost_per_query_max"]
    print(f"{len(QUERY_LOG)} queries replayed; cost limit ${limit:.4f} per query")
    print(f"{'Key':<14}{'Hit rate':>9}{'Entries':>9}{'Cost/query':>12}  Cost limit")
    results: dict[str, Any] = {}
    for name, key_fn in (
        ("request ID", request_id_key),
        ("exact string", exact_key),
        ("normalized", normalized_key),
    ):
        result = replay_cache(QUERY_LOG, key_fn)
        results[name] = result
        verdict = "PASS" if result["mean_cost"] <= limit else "FAIL"
        cost = f"${result['mean_cost']:.6f}"
        print(
            f"{name:<14}{result['hit_rate']:>9.0%}{result['entries']:>9}"
            f"{cost:>12}  {verdict}"
        )
    cache = results["normalized"]["cache"]
    before = len(cache)
    results["dropped"] = cache.invalidate_doc("GH-03")
    print(
        f"\nGH-03 is revised: invalidate_doc('GH-03') dropped {results['dropped']} "
        f"of {before} cached answers."
    )
    return results


def we_do(llm: Any = None) -> None:
    """The four We Do steps; steps 1 and 4 need a model (up to 6 calls)."""
    print("\nWe Do 1: three live queries")
    if llm is None:
        print("SKIP: no model backend, so We Do 1 is not run")
    else:
        for qid in ("Q03", "Q10", "Q12"):
            show_trace(run_query(llm, qid))
    print("\nWe Do 2: the first five lines of the week 5 log")
    show_traces("week5", 5)
    print("\nWe Do 3: cache keys")
    cache_demo()
    print("\nWe Do 4: claims with no numbers or codes")
    for item in JUDGE_SET[2:4]:
        claim = item["claim"]
        print(f"{item['id']}: {claim} fact_tokens = {fact_tokens(claim)}")
        if llm is not None:
            supported = judge_claim(llm, claim, KB[item["chunk_id"]])
            print(f"  judge says supported: {supported}")


def _show_value(metric: str, value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if metric.endswith("_ms"):
        return f"{value:,.0f}"
    return f"{value:.6f}" if metric == "cost_per_query" else f"{value:.3f}"


def print_scorecard(cards: dict[str, Any]) -> None:
    """Scorecards side by side. Every limit shows PASS or FAIL in words."""
    print(f"{'Metric':<20}{'Limit':>10}" + "".join(f"{n:>18}" for n in cards))
    for key, limit in SLO.items():
        metric = key[:-4]
        sign = "<=" if key.endswith("_max") else ">="
        row = f"{metric:<20}{sign + ' ' + format(limit, 'g'):>10}"
        for card in cards.values():
            shown = _show_value(metric, card.metrics.get(metric, math.nan))
            row += f"{shown + (' FAIL' if metric in card.failing else ' PASS'):>18}"
        print(row)
    row = f"{'cache_hit_rate':<20}{'(no limit)':>10}"
    for card in cards.values():
        row += f"{_show_value('cache_hit_rate', card.metrics['cache_hit_rate']):>18}"
    print(row)
    for dim in next(iter(cards.values())).dims:
        row = f"{'Dimension ' + dim:<30}"
        for card in cards.values():
            row += f"{'PASS' if card.dims[dim] else 'FAIL':>18}"
        print(row)
    row = f"{'Overall':<30}"
    for card in cards.values():
        row += f"{'READY' if card.ready else 'NOT READY':>18}"
    print(row)
    for name, card in cards.items():
        counts = ", ".join(f"{k} {v}" for k, v in sorted(card.attribution.items()))
        print(f"{name} failing: {', '.join(card.failing) or 'nothing'}")
        print(f"{name} attribution: {counts}")
