"""
Chapter 6.2A lab: reference solution (same API as starter.py).

Measure approximate (HNSW) search against exact search, then pick the index
settings from the numbers. Standard library only; no model is called.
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
    """TODO 1: indices of the k best vectors, best first; ties go to the lower one."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric!r}")
    if k < 1:
        raise ValueError("k must be at least 1")
    query_length = norm(query)
    scored = []
    for i, vector in enumerate(vectors):
        if len(vector) != len(query):
            raise ValueError(f"vector {i} and the query differ in length")
        if metric == "l2":  # every metric becomes "lower is better"
            cost = norm([a - b for a, b in zip(vector, query)])
        elif metric == "dot":
            cost = -dot(vector, query)
        else:
            scale = norm(vector) * query_length
            cost = -dot(vector, query) / scale if scale else 0.0
        scored.append((round(cost, 9), i))
    return [i for _, i in sorted(scored)[:k]]


def recall_at_k(approx_ids, exact_ids, k: int) -> float:
    """TODO 2: share of the exact top k that the approximate top k also found."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if len(exact_ids) < k:
        raise ValueError("the exact list is shorter than k")
    return len(set(approx_ids[:k]) & set(exact_ids[:k])) / k


def sweep(index, queries, truth, k: int, efs: list[int]) -> list[dict]:
    """TODO 3: one row of recall, cost and memory per ef value."""
    if len(queries) != len(truth) or not queries:
        raise ValueError("need one truth list per query, and at least one query")
    if any(ef < k for ef in efs):
        raise ValueError(f"every ef must be at least k={k}")
    rows = []
    for ef in efs:
        recall_total, dist_total = 0.0, 0
        for query, exact_ids in zip(queries, truth):
            ids, dist_count = index.search(query, k, ef)
            recall_total += recall_at_k(ids, exact_ids, k)
            dist_total += dist_count
        rows.append(
            {
                "M": index.M,
                "ef": ef,
                "recall": round(recall_total / len(queries), 3),
                "dists_per_query": round(dist_total / len(queries), 1),
                "graph_bytes_per_vector": round(index.graph_bytes() / len(index), 1),
            }
        )
    return rows


def plan_index(
    rows, classes, n_vectors: int, max_graph_bytes_per_vector: float | None = None
) -> dict:
    """TODO 4: flat or HNSW, one M, and the cheapest good ef for each class."""
    if abs(sum(c["share"] for c in classes.values()) - 1.0) > 1e-9:
        raise ValueError("traffic shares must sum to 1")
    if any(not 0 < c["target"] <= 1 for c in classes.values()):
        raise ValueError("each recall target must be above 0 and at most 1")
    by_m: dict[int, list[dict]] = {}
    for row in rows:
        by_m.setdefault(row["M"], []).append(row)
    feasible = []
    for m, group in by_m.items():
        memory = group[0]["graph_bytes_per_vector"]
        if max_graph_bytes_per_vector is not None:
            if memory > max_graph_bytes_per_vector:
                continue
        efs, cost = {}, 0.0
        for name, need in classes.items():
            good = [r for r in group if r["recall"] >= need["target"]]
            if not good:
                break
            best = min(good, key=lambda r: (r["dists_per_query"], r["ef"]))
            efs[name] = best["ef"]
            cost += need["share"] * best["dists_per_query"]
        else:  # every class was met
            feasible.append((round(cost, 1), memory, m, efs))
    if feasible:
        cost, memory, m, efs = min(feasible, key=lambda f: f[:3])
        if cost < n_vectors:
            return {
                "index": "hnsw",
                "M": m,
                "ef": efs,
                "weighted_dists_per_query": cost,
                "graph_bytes_per_vector": memory,
                "reason": "lowest weighted cost among the feasible M values",
            }
    return {
        "index": "flat",
        "M": None,
        "ef": {},
        "weighted_dists_per_query": float(n_vectors),
        "graph_bytes_per_vector": 0.0,
        "reason": "flat is cheaper" if feasible else "no feasible M",
    }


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
