"""
Chapter 6.1A Lab: Hybrid Retriever with Reciprocal Rank Fusion (reference solution)

The Riverbend County Permits help desk searches 15 passages two ways: a concept
"embedding" (a dense stand-in) and BM25 keyword search. This module fuses the
two rankings and measures recall@3 and MRR@3 on 8 labeled questions. The
retrievers are in `retrievers.py`. Run `python3 solution.py`.
"""

from __future__ import annotations

import sys
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Callable

from permit_kb import CONCEPTS, QUESTIONS
from retrievers import (
    BY_ID,
    BY_QID,
    Ranking,
    answer_with_context,
    bm25_search,
    check_answer,
    cited_ids,
    dense_search,
    embed,
    explain,
    show_kb,
    tokenize,
)

__all__ = [
    "QUESTIONS",
    "answer_with_context",
    "bm25_search",
    "check_answer",
    "cited_ids",
    "compare_table",
    "dense_search",
    "embed",
    "evaluate",
    "explain",
    "hybrid_search",
    "rrf_fuse",
    "show_kb",
    "tokenize",
]

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


# ---------------------------------------------------------------------------
# TODO 1: Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def rrf_fuse(
    dense_ids: list[str],
    sparse_ids: list[str],
    alpha: float = 0.5,
    k: int = 3,
    c: int = 60,
) -> Ranking:
    """Fuse two ranked ID lists into at most k (id, score) pairs.

    Ranks start at 1. Rank r in dense_ids adds alpha/(c+r); rank r in
    sparse_ids adds (1-alpha)/(c+r); an ID in both lists gets both. Round
    scores to 6 decimals, drop zero scores, sort by score (highest first) then
    ID. Raise ValueError if alpha is outside [0, 1], k < 1, or a list repeats an
    ID. Empty lists are allowed.
    """
    if not 0 <= alpha <= 1 or k < 1:
        raise ValueError("alpha must be in [0, 1] and k at least 1")
    scores: dict[str, float] = {}
    for weight, ids in ((alpha, dense_ids), (1 - alpha, sparse_ids)):
        if len(set(ids)) != len(ids):
            raise ValueError("a ranked list must not repeat an ID")
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (c + rank)
    rounded = [(d, round(v, 6)) for d, v in scores.items() if round(v, 6) > 0]
    return sorted(rounded, key=lambda pair: (-pair[1], pair[0]))[:k]


def hybrid_search(query: str, k: int = 3, alpha: float = 0.5) -> Ranking:
    """Provided: take 2k candidates from each retriever, then fuse them."""
    dense = [cid for cid, _ in dense_search(query, 2 * k)]
    sparse = [cid for cid, _ in bm25_search(query, 2 * k)]
    return rrf_fuse(dense, sparse, alpha, k)


# ---------------------------------------------------------------------------
# TODO 2: measure retrieval on labeled questions
# ---------------------------------------------------------------------------


def evaluate(search_fn: Callable, questions: list[dict], k: int = 3) -> dict:
    """recall@k and MRR@k of search_fn(text) -> [(id, score), ...].

    A question's rank is the 1-based place of its "gold" ID within the first k
    results, or 0 if it is not there. Return {"recall@k": hits/n, "mrr": mean of
    1/rank (0 for a miss), "ranks": {qid: rank}}, floats rounded to 6 decimals.
    Raise ValueError for an empty question list or k < 1.
    """
    if not questions or k < 1:
        raise ValueError("need at least one question and k at least 1")
    ranks = {}
    for q in questions:
        ids = [cid for cid, _ in search_fn(q["question"])][:k]
        ranks[q["qid"]] = ids.index(q["gold"]) + 1 if q["gold"] in ids else 0
    return {
        "recall@k": round(sum(r > 0 for r in ranks.values()) / len(questions), 6),
        "mrr": round(sum(1 / r for r in ranks.values() if r) / len(questions), 6),
        "ranks": ranks,
    }


# ---------------------------------------------------------------------------
# Provided: the comparison table and the walkthrough
# ---------------------------------------------------------------------------


def compare_table(k: int = 3, alphas: tuple = (0.25, 0.5, 0.75)) -> list[dict]:
    """Print and return recall@k, MRR@k, and hits per question kind."""
    searches: list[tuple[str, Callable]] = [
        ("dense (stand-in)", dense_search),
        ("bm25", bm25_search),
    ]
    searches += [(f"hybrid a={a:.2f}", partial(hybrid_search, alpha=a)) for a in alphas]
    try:
        from labkit.text import TfidfIndex  # pylint: disable=import-outside-toplevel
    except ImportError:
        print("(labkit.text not found: the TF-IDF reference row is skipped)")
    else:
        index = TfidfIndex({cid: chunk["text"] for cid, chunk in BY_ID.items()})
        searches.append(("labkit TF-IDF (reference)", index.search))
    totals = Counter(q["kind"] for q in QUESTIONS)
    rows = []
    for name, search in searches:
        result = evaluate(partial(search, k=k), QUESTIONS, k)
        hits = Counter(q["kind"] for q in QUESTIONS if result["ranks"][q["qid"]])
        rows.append({"row": name, **result, **{kind: hits[kind] for kind in totals}})
    heads = "".join(f"{f'{kind} /{n}':>15}" for kind, n in totals.items())
    print(f"{'Retriever':<27}{f'recall@{k}':>9}{f'MRR@{k}':>8}{heads}")
    for row in rows:
        cells = "".join(f"{row[kind]:>15}" for kind in totals)
        print(f"{row['row']:<27}{row['recall@k']:>9.3f}{row['mrr']:>8.3f}{cells}")
    return rows


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    show_kb()
    print()
    explain("Q2")
    explain("Q5")
    vector = embed(BY_QID["Q4"]["question"])
    print("Q4 vector:", {c: round(x, 6) for c, x in zip(CONCEPTS, vector) if x})
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=20, required=False)
    if llm is None:
        print("\nSKIP We Do 4: no model backend, so there are no answers to compare")
    else:
        for name, search in (("dense", dense_search), ("bm25", bm25_search)):
            ids = [cid for cid, _ in search(BY_QID["Q6"]["question"], 3)]
            try:
                print(f"\n{name} context: {answer_with_context(llm, 'Q6', ids)}")
            except labkit.errors.LabkitError as exc:
                print(f"\n{name} context: FAILED: {exc}")
    print()
    checks = (
        ("TODO 1", lambda: rrf_fuse([], [])),
        ("TODO 2", lambda: evaluate(dense_search, QUESTIONS)),
    )
    finished = []
    for name, check in checks:
        try:
            check()
            finished.append(name)
            print(f"{name}: done")
        except NotImplementedError:
            print(f"{name}: not finished")
    if len(finished) == len(checks):
        print()
        compare_table()
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
