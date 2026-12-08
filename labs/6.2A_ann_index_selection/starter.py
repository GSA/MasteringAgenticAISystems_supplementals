"""
Chapter 6.2A lab: your file. Complete TODO 1 to TODO 4.

Measure approximate (HNSW) search against exact search, then pick the index
settings from the numbers. Standard library only; no model is called.

Run `python3 starter.py` for the We Do steps and your TODO status, and
`python3 test_lab.py` to check your work. dot(a, b) and norm(a) are provided.
"""

from __future__ import annotations

import sys

import report_tools
from report_tools import demo_build_quality, demo_hnsw, show_corpus
from vectors_data import dot, norm

__all__ = [
    "exact_search",
    "recall_at_k",
    "sweep",
    "plan_index",
    "show_corpus",
    "demo_hnsw",
    "demo_build_quality",
    "metric_agreement",
    "scaling_table",
    "selection_report",
    "main",
    "dot",
    "norm",
]

METRICS = ("cosine", "dot", "l2")


def exact_search(vectors, query, k: int, metric: str = "cosine") -> list[int]:
    """TODO 1: indices of the k best vectors, best first; ties go to the lower one.

    metric is "cosine" (highest first), "dot" (highest first) or "l2" (Euclidean
    distance, lowest first). If k is larger than the collection, return them all.
    A zero-length vector scores 0.0 under cosine. Raise ValueError for an unknown
    metric, k < 1, or a vector whose size differs from the query's.
    """
    raise NotImplementedError("TODO 1")


def recall_at_k(approx_ids, exact_ids, k: int) -> float:
    """TODO 2: share of the exact top k that the approximate top k also found.

    Compare the first k of each list. A short approximate list counts the missing
    slots as misses; a repeated id counts once. Raise ValueError if k < 1 or
    exact_ids has fewer than k ids.
    """
    raise NotImplementedError("TODO 2")


def sweep(index, queries, truth, k: int, efs: list[int]) -> list[dict]:
    """TODO 3: one row of recall, cost and memory per ef value.

    Before any search, raise ValueError if queries and truth differ in length, if
    there are no queries, or if any ef is below k. Then, for each ef in order,
    call index.search(query, k, ef) -> (ids, dist_count) for every query. Row:
    {"M", "ef", "recall" (mean, 3 decimals), "dists_per_query" (mean, 1 decimal),
    "graph_bytes_per_vector" (index.graph_bytes() / len(index), 1 decimal)}.
    """
    raise NotImplementedError("TODO 3")


def plan_index(
    rows, classes, n_vectors: int, max_graph_bytes_per_vector: float | None = None
) -> dict:
    """TODO 4: flat or HNSW, one M, and the cheapest good ef for each class.

    classes maps a name to {"target", "share"}. See lab.md, "You Do", for the
    selection rules, the errors to raise and the two dictionaries to return.
    """
    raise NotImplementedError("TODO 4")


# ---- Provided: these run your four functions (details in report_tools.py) ----


def metric_agreement(docs, queries, k: int = 10) -> dict:
    """Dot and L2 overlap with the cosine top k, and the lengths each metric picks."""
    return report_tools.metric_agreement(sys.modules[__name__], docs, queries, k)


def scaling_table(sizes=(500, 1000, 2000)) -> list[dict]:
    """The same HNSW settings on growing slices of the collection."""
    return report_tools.scaling_table(sys.modules[__name__], sizes)


def selection_report() -> None:
    """Metrics, sweep, plan and growth, all measured by your four functions."""
    report_tools.selection_report(sys.modules[__name__])


def main() -> None:
    """The We Do steps, your TODO status, and the report."""
    report_tools.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
