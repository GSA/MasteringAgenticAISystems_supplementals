"""
Provided code for lab 6.6 (read-only): retrieval, list parsing, prompts, checks,
the strategy runners, and the We Do demos. starter.py and solution.py both import
it, so the only difference between them is the two functions you write.

The runners at the bottom take your gather_evidence and route as arguments.
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from desk_kb import (
    ALWAYS_RETRIEVE,
    CHUNKS,
    CONF_SCORE,
    DECOMP_REPLY,
    LATENCY_MS,
    STOPWORDS,
    SUBQUERIES_W1,
    W1,
    WORKLOAD,
    Question,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# Model output is untrusted: cap how much of it can turn into searches.
MAX_SUBQUERIES = 4
MAX_SUBQUERY_CHARS = 200

SearchFn = Callable[[str, int], "list[tuple[str, float]]"]
GatherFn = Callable[..., "dict[str, Any]"]
RouteFn = Callable[..., "Route"]

NO_CONTEXT = "Unable to retrieve relevant context."


@dataclass
class Route:
    """A routing decision: decompose, retrieve, ask, or parametric, and why."""

    action: str
    reason: str


# ---------------------------------------------------------------------------
# Retrieval: a small BM25 over the 12 chunks
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase words (hyphenated words stay whole), without stopwords."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [word for word in words if word not in STOPWORDS]


_DOCS = {cid: Counter(tokenize(text)) for cid, (_title, text) in CHUNKS.items()}
_AVG_LEN = sum(sum(doc.values()) for doc in _DOCS.values()) / len(_DOCS)
_DOC_FREQ = Counter(word for doc in _DOCS.values() for word in doc)


def search(query: str, k: int) -> list[tuple[str, float]]:
    """Top-k (chunk_id, BM25 score); chunks that score zero are left out."""
    k1, b, n_docs = 1.5, 0.75, len(_DOCS)
    scored = []
    for cid, doc in _DOCS.items():
        length = sum(doc.values())
        score = 0.0
        for word in sorted(set(tokenize(query))):
            tf = doc[word]
            if tf:
                df = _DOC_FREQ[word]
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                norm = k1 * (1 - b + b * length / _AVG_LEN)
                score += idf * tf * (k1 + 1) / (tf + norm)
        if round(score, 6) > 0:
            scored.append((cid, round(score, 6)))
    scored.sort(key=lambda hit: (-hit[1], hit[0]))
    return scored[:k]


def coverage(chunk_ids: Iterable[str], needs: Sequence[frozenset[str]]) -> int:
    """How many information needs at least one of these chunks satisfies."""
    have = set(chunk_ids)
    return sum(1 for need in needs if need & have)


# ---------------------------------------------------------------------------
# Parsing a decomposition and retrieving for it
# ---------------------------------------------------------------------------


def naive_parse(decomposition_text: str) -> list[str]:
    """The chapter's parser (code_01, lines 65-73), kept as it is to show its bugs."""
    sub_queries = []
    for line in decomposition_text.strip().split("\n"):
        line = line.strip()
        # Match patterns like "1. query text" or "1) query text"
        if line and (line[0].isdigit() or line.startswith("-")):
            # Remove number prefix and clean
            query = line.split(".", 1)[-1].split(")", 1)[-1].strip()
            if query and not query.startswith("["):
                sub_queries.append(query)
    return sub_queries


def parse_subqueries(text: str, max_n: int = MAX_SUBQUERIES) -> list[str]:
    """Numbered or bulleted list items, deduplicated and capped at max_n.

    Anything else (preamble, prose, over-long lines) is ignored. An unreadable
    reply gives an empty list, which gather_evidence treats as a failure.
    """
    if max_n < 1:
        raise ValueError("max_n must be at least 1")
    found: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if len(line) > MAX_SUBQUERY_CHARS:
            continue
        match = re.match(r"(?:\d+[.)]|[-*•])\s+(.*\S)$", line)
        if not match:
            continue
        item = match.group(1).strip().strip("\"'`").strip()
        if not item or item.startswith("["):
            continue
        found.setdefault(item.lower(), item)
        if len(found) >= max_n:
            break
    return list(found.values())


def retrieve_all(
    subqueries: Sequence[str], search_fn: SearchFn, k: int, parallel: bool = True
) -> list[list[tuple[str, float]]]:
    """One search per sub-query, results in sub-query order."""
    if not parallel:
        return [search_fn(sub, k) for sub in subqueries]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda sub: search_fn(sub, k), subqueries))


# ---------------------------------------------------------------------------
# Routing helpers
# ---------------------------------------------------------------------------


def estimate_ms(action: str, n_sub: int = 1, parallel: bool = True) -> int:
    """Latency from the cost model in desk_kb.LATENCY_MS (not a measurement)."""
    ms = LATENCY_MS
    if action == "decompose":
        searches = ms["retrieval"] * (1 if parallel else max(n_sub, 1))
        return ms["decompose"] + searches + ms["synthesis"]
    totals = {
        "retrieve": ms["retrieval"] + ms["answer"],
        "retrieve-empty": ms["retrieval"],
        "ask>parametric": ms["confidence"],
        "ask>retrieve": ms["confidence"] + ms["retrieval"] + ms["answer"],
        "ask>fallback": ms["confidence"] + ms["retrieval"],
    }
    if action not in totals:
        raise ValueError(f"no latency for action {action!r}")
    return totals[action]


_MARKERS = (
    " vs ",
    " vs. ",
    "versus",
    "compare",
    "comparison",
    "difference between",
    "which is better",
    "which offers better",
)


def is_multi_part(question: str) -> bool:
    """A cheap test for compound questions. A bare "and" does not count."""
    padded = f" {question.lower()} "
    return any(mark in padded for mark in _MARKERS) or question.count("?") >= 2


# ---------------------------------------------------------------------------
# Prompts and model helpers (one user prompt each, so they run on colab_ai)
# ---------------------------------------------------------------------------

DECOMPOSE_PROMPT = """\
You are an expert at analyzing information needs and formulating precise search \
queries.

Analyze this user question and identify distinct information needs. For each \
distinct need, generate a focused search query that would retrieve relevant \
information.

User question: {question}

Requirements:
- Generate 1-4 sub-queries (only what's necessary)
- Each sub-query should target ONE specific piece of information
- Use concrete search terms, not abstract concepts
- If the question is simple and focused, return just the original query

Format your response as a numbered list:
1. [First sub-query]
2. [Second sub-query]"""

CONFIDENCE_PROMPT = """\
Answer this question concisely: {question}

After your answer, on a new line, rate your confidence that your answer is correct:
- HIGH: You are certain the answer is correct based on well-established facts
- MEDIUM: You believe the answer is likely correct but there may be nuances
- LOW: You are uncertain or the question requires specific context you lack

Format: 'Confidence: HIGH/MEDIUM/LOW'"""

SYNTHESIS_PROMPT = """\
Answer the user's question using the provided context from multiple focused \
searches. Each section contains context retrieved for one sub-question.

User's question: {question}

Retrieved context:
{context}

Instructions:
- Address every part of the question in one coherent answer
- Cite passages with their reference, like [1.1] or [2.3]
- If part of the question has no supporting context, say what is unavailable; \
do not guess numbers

Answer:"""

# [1.1], and also grouped forms such as [1.1, 2.2].
_CITATION = re.compile(r"\[\s*(\d+\.\d+(?:\s*[,;]\s*\d+\.\d+)*)\s*\]")
# "Confidence: HIGH" (bold allowed), but not the echoed "HIGH/MEDIUM/LOW".
_CONFIDENCE = re.compile(
    r"confidence\**\s*:\s*\**\s*(HIGH|MEDIUM|LOW)\b(?!\s*[/|])", re.IGNORECASE
)


def decompose(llm: Any, question: str) -> list[str]:
    """Ask the model for sub-queries (1 call). One level only: never recursive."""
    return parse_subqueries(llm.generate(DECOMPOSE_PROMPT.format(question=question)))


def single_evidence(question: str, k: int = 5) -> dict[str, Any]:
    """The evidence for standard retrieval: one search with the whole question."""
    hits = search(question, k)
    return {
        "subqueries": [question],
        "refs": {f"1.{j}": cid for j, (cid, _score) in enumerate(hits, start=1)},
        "chunk_ids": [cid for cid, _score in hits],
        "per_subquery": [len(hits)],
        "empty": [] if hits else [1],
        "fallback": False,
        "retrieved": len(hits),
    }


def build_synthesis_prompt(question: str, evidence: dict[str, Any]) -> str:
    """One section per sub-query; a passage seen before is only referred to."""
    first_ref: dict[str, str] = {}
    sections = []
    for i, subquery in enumerate(evidence["subqueries"], start=1):
        lines = [f"--- Context for Sub-Question {i}: {subquery} ---"]
        j = 1
        while f"{i}.{j}" in evidence["refs"]:
            ref, cid = f"{i}.{j}", evidence["refs"][f"{i}.{j}"]
            if cid in first_ref:
                lines.append(f"[{ref}] (same passage as [{first_ref[cid]}])")
            else:
                first_ref[cid] = ref
                lines.append(f"[{ref}] {CHUNKS[cid][1]}")
            j += 1
        if j == 1:
            lines.append("[No relevant information found]")
        sections.append("\n".join(lines))
    return SYNTHESIS_PROMPT.format(question=question, context="\n\n".join(sections))


def has_fact(text: str, fact: str) -> bool:
    """True if the answer states the fact, ignoring citation markers and case.

    A numeric fact must not be part of a longer number: "6.40" is not found in
    "$26.40", and "400" is not found in "1,400".
    """
    body = _CITATION.sub(" ", text).lower()
    if not fact[:1].isdigit():
        return fact.lower() in body
    pattern = rf"(?<!\d)(?<!\d[.,]){re.escape(fact)}(?![.,]?\d)"
    return re.search(pattern, body) is not None


def check_synthesis(
    answer: str, evidence: dict[str, Any], facts: Sequence[str] = ()
) -> dict[str, list[str]]:
    """Which facts the answer states, which references it cites, and which are fake."""
    cited: list[str] = []
    for group in _CITATION.findall(answer):
        cited += re.findall(r"\d+\.\d+", group)
    cited = list(dict.fromkeys(cited))
    return {
        "facts_found": [fact for fact in facts if has_fact(answer, fact)],
        "cited": cited,
        "invalid_refs": [ref for ref in cited if ref not in evidence["refs"]],
    }


def facts_for(question: str) -> tuple[str, ...]:
    """The facts a correct answer to a workload question must state."""
    return next((item.facts for item in WORKLOAD if item.query == question), ())


def synthesize(llm: Any, question: str, evidence: dict[str, Any]) -> dict[str, Any]:
    """Answer from the evidence (1 call) and check the answer."""
    answer = llm.generate(build_synthesis_prompt(question, evidence)).strip()
    checks = check_synthesis(answer, evidence, facts_for(question))
    return {"answer": answer, **checks}


def answer_standard(llm: Any, question: str) -> dict[str, Any]:
    """Standard RAG: one search, one answer (1 call)."""
    return synthesize(llm, question, single_evidence(question))


def ask_with_confidence(llm: Any, question: str) -> tuple[str, str | None, float]:
    """Answer from memory and self-rate (1 call): (answer, label, score).

    A reply without a readable rating, or with a rating and no answer, gets no
    label and the score 0.5, which is below the default threshold.
    """
    text = llm.generate(CONFIDENCE_PROMPT.format(question=question)).strip()
    ratings = list(_CONFIDENCE.finditer(text))
    if not ratings:
        return text, None, 0.5
    answer = text[: ratings[-1].start()].strip().rstrip("*").strip()
    if not answer:
        return "", None, 0.5
    label = ratings[-1].group(1).upper()
    return answer, label, CONF_SCORE[label]


# ---------------------------------------------------------------------------
# Runners: they call your gather_evidence and route
# ---------------------------------------------------------------------------


def adaptive_answer(  # pylint: disable=too-many-arguments,too-many-locals
    llm: Any,
    question: str,
    gather: GatherFn,
    router: RouteFn,
    threshold: float = 0.7,
    always_retrieve: Sequence[str] = ALWAYS_RETRIEVE,
) -> dict[str, Any]:
    """Route one question and answer it, using at most 2 model calls."""
    first = router(question, None, threshold, always_retrieve)
    action, reason, label = first.action, first.reason, None
    chunk_ids: list[str] = []
    if action == "decompose":
        evidence = gather(question, decompose(llm, question))
        answer = synthesize(llm, question, evidence)["answer"]
        chunk_ids, calls = evidence["chunk_ids"], 2
        ms = estimate_ms("decompose", len(evidence["subqueries"]))
    elif action == "retrieve":
        evidence = single_evidence(question)
        chunk_ids = evidence["chunk_ids"]
        calls = 1 if chunk_ids else 0
        answer = (
            synthesize(llm, question, evidence)["answer"] if chunk_ids else NO_CONTEXT
        )
        ms = estimate_ms("retrieve" if chunk_ids else "retrieve-empty")
    elif action == "ask":
        answer, label, score = ask_with_confidence(llm, question)
        second = router(question, score, threshold, always_retrieve)
        reason, calls = second.reason, 1
        if second.action == "parametric":
            action = "ask>parametric"
        else:
            evidence = single_evidence(question)
            chunk_ids = evidence["chunk_ids"]
            if chunk_ids:
                action, calls = "ask>retrieve", 2
                answer = synthesize(llm, question, evidence)["answer"]
            else:  # retrieval found nothing: keep the answer from memory
                action, answer = "ask>fallback", answer or NO_CONTEXT
        ms = estimate_ms(action)
    else:
        raise ValueError(f"unexpected first action {action!r}")
    return {
        "action": action,
        "reason": reason,
        "label": label,
        "answer": answer,
        "chunk_ids": chunk_ids,
        "llm_calls": calls,
        "est_ms": ms,
    }


class ReplayDesk:
    """Used by strategy_table only, and never as your model.

    It hands back the hand-written decomposition, confidence label, and memory
    answer from desk_kb, so the table is the same on every machine.
    """

    def __init__(self, item: Question):
        self.item = item

    def generate(self, prompt: str) -> str:
        """The hand-written reply that matches the kind of prompt."""
        item = self.item
        if prompt.startswith(DECOMPOSE_PROMPT[:40]):
            return DECOMP_REPLY if item.query == W1 else f"1. {item.query}"
        if prompt.startswith(CONFIDENCE_PROMPT[:30]):
            return f"{item.param_answer}\nConfidence: {item.label}"
        return "(offline replay: no answer is written)"


# (name, strategy, confidence threshold, always-retrieve patterns)
DEFAULT_VARIANTS: tuple[tuple[str, str, float, tuple[str, ...]], ...] = (
    ("standard top-5", "standard", 0.7, ALWAYS_RETRIEVE),
    ("always decompose", "always_decompose", 0.7, ALWAYS_RETRIEVE),
    ("adaptive t=0.70", "adaptive", 0.7, ALWAYS_RETRIEVE),
    ("adaptive t=0.95", "adaptive", 0.95, ALWAYS_RETRIEVE),
    (
        "adaptive t=0.70 + logs pattern",
        "adaptive",
        0.7,
        ALWAYS_RETRIEVE + (r"job logs?|retention",),
    ),
)


def _replay(
    item: Question,
    strategy: str,
    gather: GatherFn,
    router: RouteFn,
    threshold: float,
    patterns: Sequence[str],
) -> dict[str, Any]:
    if strategy == "standard":
        ids = single_evidence(item.query)["chunk_ids"]
        return {
            "action": "retrieve",
            "chunk_ids": ids,
            "llm_calls": 1,
            "est_ms": estimate_ms("retrieve"),
        }
    if strategy == "always_decompose":
        subs = list(SUBQUERIES_W1) if item.query == W1 else [item.query]
        ids = gather(item.query, subs)["chunk_ids"]
        return {
            "action": "decompose",
            "chunk_ids": ids,
            "llm_calls": 2,
            "est_ms": estimate_ms("decompose", len(subs)),
        }
    if strategy == "adaptive":
        return adaptive_answer(
            ReplayDesk(item), item.query, gather, router, threshold, patterns
        )
    raise ValueError(f"unknown strategy {strategy!r}")


def strategy_table(  # pylint: disable=too-many-locals
    gather: GatherFn,
    router: RouteFn,
    variants: Sequence[tuple[str, str, float, tuple[str, ...]]] = DEFAULT_VARIANTS,
) -> list[dict[str, Any]]:
    """Replay W1-W8 under each strategy, with no model calls, and print a table.

    unsupported counts answers given from memory that lack the required fact.
    """
    total_needs = sum(len(item.needs) for item in WORKLOAD)
    rows = []
    for name, strategy, threshold, patterns in variants:
        covered = total_ms = calls = chunks = unsupported = 0
        actions = []
        for item in WORKLOAD:
            run = _replay(item, strategy, gather, router, threshold, patterns)
            covered += coverage(run["chunk_ids"], item.needs)
            total_ms += run["est_ms"]
            calls += run["llm_calls"]
            chunks += len(run["chunk_ids"])
            actions.append(run["action"])
            if run["action"] in ("ask>parametric", "ask>fallback"):
                unsupported += not all(has_fact(run["answer"], f) for f in item.facts)
        rows.append(
            {
                "variant": name,
                "coverage": round(covered / total_needs, 3),
                "avg_ms": total_ms / len(WORKLOAD),
                "llm_calls": calls,
                "chunks_sent": chunks,
                "unsupported": unsupported,
                "actions": actions,
            }
        )
    _print_table(rows)
    return rows


def _print_table(rows: list[dict[str, Any]]) -> None:
    print("Offline replay of W1-W8: no model calls. Confidence labels and memory")
    print("answers are hand-written; latencies come from the cost model.\n")
    print(
        f"{'variant':<32}{'coverage':>9}{'avg_ms':>8}{'llm_calls':>11}"
        f"{'chunks_sent':>13}{'unsupported':>13}"
    )
    for row in rows:
        print(
            f"{row['variant']:<32}{row['coverage']:>9.3f}{row['avg_ms']:>8.1f}"
            f"{row['llm_calls']:>11}{row['chunks_sent']:>13}{row['unsupported']:>13}"
        )
    print("\nAction taken for W1 to W8:")
    for row in rows:
        print(f"  {row['variant']}: {', '.join(row['actions'])}")


def live_workload(llm: Any, gather: GatherFn, router: RouteFn) -> list[dict[str, Any]]:
    """Run the adaptive router over W1-W8 on your model (at most 12 calls)."""
    if llm is None:
        print("SKIP: no model backend, so the live workload was not run")
        return []
    print(f"{'id':<4}{'action':<16}{'label':<8}{'est_ms':>7}{'calls':>7}  fact stated")
    rows = []
    for item in WORKLOAD:
        run = adaptive_answer(llm, item.query, gather, router)
        if item.facts:
            ok = all(has_fact(run["answer"], fact) for fact in item.facts)
            stated = "yes" if ok else "no"
        else:
            stated = "-"
        print(
            f"{item.qid:<4}{run['action']:<16}{str(run['label'] or '-'):<8}"
            f"{run['est_ms']:>7}{run['llm_calls']:>7}  {stated}"
        )
        rows.append({"id": item.qid, "fact_stated": stated, **run})
    print(f"model calls for this table: {sum(r['llm_calls'] for r in rows)}")
    return rows


# ---------------------------------------------------------------------------
# We Do demos
# ---------------------------------------------------------------------------


def show_kb() -> None:
    """Print the 12 passages of the knowledge base."""
    for cid, (title, text) in CHUNKS.items():
        print(f"{cid}  {title}: {text}")


def explain_blended() -> None:
    """One search for the whole compound question, and where the facts rank."""
    needs = WORKLOAD[0].needs
    print(f"Question (W1): {W1}\n")
    print("Top 5 for the whole question:")
    top = search(W1, 5)
    for rank, (cid, score) in enumerate(top, start=1):
        wanted = "needed" if any(cid in need for need in needs) else "not needed"
        print(f"  {rank}. {cid} {score:>9.6f}  {CHUNKS[cid][0]} ({wanted})")
    found = coverage([cid for cid, _ in top], needs)
    print(f"Information needs covered: {found} of {len(needs)}")
    ranking = [cid for cid, _ in search(W1, len(CHUNKS))]
    print(f"\nRank of each needed passage ({len(ranking)} passages score above 0):")
    for need in needs:
        cid = next(iter(need))
        place = str(ranking.index(cid) + 1) if cid in ranking else "not found"
        print(f"  {cid} {CHUNKS[cid][0]}: {place}")


def explain_parse() -> None:
    """The chapter's parser next to the provided one, on the same reply."""
    print("A sample model reply (hand-written):\n" + DECOMP_REPLY)
    parsers = (("naive_parse", naive_parse), ("parse_subqueries", parse_subqueries))
    for name, parser in parsers:
        items = parser(DECOMP_REPLY)
        hits = retrieve_all(items, search, 3)
        print(f"\n{name}:")
        for item, found in zip(items, hits):
            got = ", ".join(cid for cid, _ in found) or "none"
            print(f"  {len(found)} hits ({got})  {item}")
        ids = [cid for found in hits for cid, _ in found]
        needs = WORKLOAD[0].needs
        print(f"  needs covered: {coverage(ids, needs)} of {len(needs)}")


def timing_demo(delay: float = 0.2) -> tuple[float, float]:
    """Time sequential against parallel retrieval, with a pretend slow index."""

    def slow_search(query: str, k: int) -> list[tuple[str, float]]:
        time.sleep(delay)
        return search(query, k)

    seconds = []
    for parallel in (False, True):
        start = time.perf_counter()
        retrieve_all(SUBQUERIES_W1, slow_search, 3, parallel=parallel)
        seconds.append(time.perf_counter() - start)
    print(f"4 searches, {delay:.1f} s each (a sleep stands in for a vector database)")
    print(f"  sequential: {seconds[0]:.2f} s")
    print(f"  parallel:   {seconds[1]:.2f} s")
    print("\nCost model for the whole answer (not measured):")
    print(f"  standard retrieval:            {estimate_ms('retrieve'):>5} ms")
    print(f"  decomposed, 4 parallel:        {estimate_ms('decompose', 4):>5} ms")
    print(
        "  decomposed, 4 sequential:      "
        f"{estimate_ms('decompose', 4, parallel=False):>5} ms"
    )
    return seconds[0], seconds[1]


def walkthrough(gather: GatherFn, router: RouteFn) -> None:
    """What `python3 starter.py` runs: We Do 1-4, then the TODO status."""
    import labkit  # pylint: disable=import-outside-toplevel

    print("We Do 1: one search for a compound question\n")
    show_kb()
    print()
    explain_blended()
    print("\nWe Do 2: parsing the model's list\n")
    explain_parse()
    print("\nWe Do 3: parallel retrieval and what it cannot hide\n")
    timing_demo()
    print("\nWe Do 4: a real model (2 calls)\n")
    llm = labkit.connect(needs={"text"}, call_budget=30, required=False)
    if llm is None:
        print("SKIP: We Do 4 needs a model backend (see Setup in lab.md)")
    else:
        print(f"Model sub-queries: {decompose(llm, W1)}")
        result = answer_standard(llm, W1)
        print(f"\nStandard answer:\n{result['answer']}")
        print(f"\nPrices stated: {result['facts_found'] or 'none'}")
    print()
    done = True
    checks: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("TODO 1", lambda: gather(W1, list(SUBQUERIES_W1))),
        ("TODO 2", lambda: router(W1)),
    )
    for name, check in checks:
        try:
            check()
            print(f"{name}: implemented (run test_lab.py to check it)")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done:
        print()
        strategy_table(gather, router)
    if llm is not None:
        labkit.report()
