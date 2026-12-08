"""
Provided code for lab 6.2A: the We Do demos and the report (don't edit it).

Functions that take `lab` run YOUR exact_search, recall_at_k, sweep and
plan_index: `lab` is the starter (or solution) module that holds them.
"""

from __future__ import annotations

from functools import lru_cache
from statistics import fmean
from typing import Any

from hnsw_index import HNSWIndex
from vectors_data import (
    MEMORY_CAP_DEMO,
    N_DOCS,
    QUERY_CLASSES,
    load_truth,
    make_corpus,
    norm,
    normalized_corpus,
)

K = 10
M_VALUES = (4, 8, 16)
EFS = (10, 20, 40, 80, 160)
METRICS = ("cosine", "dot", "l2")


@lru_cache(maxsize=None)
def _build(m: int, ef_construction: int, n_docs: int) -> tuple[HNSWIndex, int]:
    index = HNSWIndex(M=m, ef_construction=ef_construction)
    index.build(normalized_corpus()[0][:n_docs])
    return index, index.dist_count


def built_index(
    m: int, ef_construction: int = 100, n_docs: int = N_DOCS
) -> tuple[HNSWIndex, int]:
    """(index over the first n_docs passages, distance computations to build it).

    Each combination is built once per session, then reused.
    """
    return _build(m, ef_construction, n_docs)


def show_corpus() -> None:
    """We Do 1: what is in the collection."""
    docs, queries = make_corpus()
    lengths = [norm(v) for v in docs]
    print(f"PolicyDesk sample: N={len(docs)} passages, D={len(docs[0])} numbers each")
    print(f"Test queries: {len(queries)}")
    print(
        f"Raw vector length: min {min(lengths):.4f}, mean {fmean(lengths):.3f}, "
        f"max {max(lengths):.4f}"
    )


def demo_hnsw() -> HNSWIndex:
    """We Do 2: build one index and run one query at two search depths."""
    index = built_index(8)[0]
    query, exact_ids = normalized_corpus()[1][0], load_truth()[0]
    print("HNSW M=8, efConstruction=100, on the normalized passages")
    print(f"  nodes on layers 0 to 4: {index.layer_sizes()}")
    print(f"  graph memory: {index.graph_bytes() / len(index):.1f} bytes per vector")
    for ef in (10, 40):
        ids, cost = index.search(query, K, ef)
        found = len(set(ids) & set(exact_ids))
        print(f"  query 0, ef={ef}: {cost} distance computations, found {found} of 10")
    print(f"  query 0, flat (exact) search: {len(index)} distance computations")
    return index


def _mean_recall_and_cost(index: HNSWIndex, ef: int) -> tuple[float, float]:
    hits = cost = 0
    queries = normalized_corpus()[1]
    for query, exact_ids in zip(queries, load_truth()):
        ids, used = index.search(query, K, ef)
        hits += len(set(ids) & set(exact_ids))
        cost += used
    return hits / (K * len(queries)), cost / len(queries)


def demo_build_quality() -> None:
    """We Do 3: pay more while building, and see what every query gets back."""
    print("M=8, searched at ef=40, built two ways")
    print("efConstruction | build distances | Recall@10 | distances/query")
    for ef_construction in (16, 100):
        index, build_cost = built_index(8, ef_construction)
        recall, cost = _mean_recall_and_cost(index, 40)
        print(
            f"{ef_construction:>14} | {build_cost:>15,} | {recall:>9.3f} | {cost:.1f}"
        )


def metric_agreement(lab: Any, docs, queries, k: int = K) -> dict[str, Any]:
    """How much the dot and L2 top k overlap the cosine top k, and who they pick."""
    tops = {m: [lab.exact_search(docs, q, k, m) for q in queries] for m in METRICS}
    lengths = [norm(v) for v in docs]
    return {
        "overlap": {
            m: fmean(lab.recall_at_k(a, b, k) for a, b in zip(tops[m], tops["cosine"]))
            for m in ("dot", "l2")
        },
        "mean_norm": {
            m: fmean(fmean(lengths[i] for i in top) for top in tops[m]) for m in METRICS
        },
    }


def scaling_table(lab: Any, sizes=(500, 1000, 2000)) -> list[dict]:
    """The same settings (M=8, ef=40) on growing slices of the collection."""
    docs, queries = normalized_corpus()
    table = []
    for n in sizes:
        truth = [lab.exact_search(docs[:n], q, K) for q in queries]
        row = lab.sweep(built_index(8, n_docs=n)[0], queries, truth, K, [40])[0]
        table.append({"n": n, **row})
    return table


def describe_plan(plan: dict, n_vectors: int) -> str:
    """One plan on one line."""
    if plan["index"] == "flat":
        return (
            f"FLAT ({plan['reason']}) | {n_vectors} distance computations/query | "
            "no graph memory"
        )
    efs = ", ".join(f"{name}={ef}" for name, ef in plan["ef"].items())
    return (
        f"HNSW M={plan['M']} | ef {efs} | {plan['weighted_dists_per_query']} distance "
        f"computations/query (flat: {n_vectors}) | "
        f"{plan['graph_bytes_per_vector']} graph bytes/vector"
    )


def _report_metrics(lab: Any) -> None:
    for label, data in (("raw", make_corpus()), ("normalized", normalized_corpus())):
        result = metric_agreement(lab, *data)
        overlap, length = result["overlap"], result["mean_norm"]
        print(f"  {label:<10} dot {overlap['dot']:.3f}   L2 {overlap['l2']:.3f}")
        print(
            f"  {'':<10} mean length of top 10: cosine {length['cosine']:.3f}, "
            f"dot {length['dot']:.3f}, L2 {length['l2']:.3f}"
        )


def _report_sweep(lab: Any) -> list[dict]:
    queries, truth = normalized_corpus()[1], load_truth()
    rows: list[dict] = []
    for m in M_VALUES:
        rows += lab.sweep(built_index(m)[0], queries, truth, K, list(EFS))
    print("  index    ef  recall  distances/query  graph bytes/vector")
    for r in rows:
        print(
            f"  M={r['M']:<4} {r['ef']:>4}  {r['recall']:.3f}  "
            f"{r['dists_per_query']:>15.1f}  {r['graph_bytes_per_vector']:>18.1f}"
        )
    print(f"  flat      -  1.000  {N_DOCS:>15.1f}  {0:>18.1f}")
    return rows


def _report_plan(lab: Any, rows: list[dict]) -> None:
    for name, need in QUERY_CLASSES.items():
        print(
            f"  {name}: Recall@10 >= {need['target']}, {need['share']:.0%} of traffic"
        )
    if not rows:
        print("  needs the sweep in (b) first")
        return
    for label, cap in (("no cap", None), ("40-byte cap", MEMORY_CAP_DEMO)):
        plan = lab.plan_index(rows, QUERY_CLASSES, N_DOCS, cap)
        print(f"  {label}: {describe_plan(plan, N_DOCS)}")


def _report_growth(lab: Any) -> None:
    for r in scaling_table(lab):
        print(
            f"  N={r['n']:<5} flat {r['n']:>5}   HNSW {r['dists_per_query']:>5.1f} "
            f"distances/query at recall {r['recall']:.3f}"
        )


def selection_report(lab: Any) -> None:
    """Metrics, sweep, plan and growth. Unfinished TODOs are named, not hidden."""
    rows: list[dict] = []
    print("(a) Share of the cosine top 10 that dot product and L2 also return")
    try:
        _report_metrics(lab)
    except NotImplementedError as exc:
        print(f"  waiting on {exc}")
    print("\n(b) HNSW sweep: efConstruction=100, Recall@10 over 50 queries")
    try:
        rows = _report_sweep(lab)
    except NotImplementedError as exc:
        print(f"  waiting on {exc}")
    print("\n(c) Index plan")
    try:
        _report_plan(lab, rows)
    except NotImplementedError as exc:
        print(f"  waiting on {exc}")
    print("\n(d) Growth: the same HNSW settings (M=8, ef=40) on more passages")
    try:
        _report_growth(lab)
    except NotImplementedError as exc:
        print(f"  waiting on {exc}")


def todo_status(lab: Any) -> None:
    """Call each of your four functions once on a tiny input."""
    tiny = HNSWIndex(M=4).build([[1.0, 0.0], [0.0, 1.0]])
    everyone = {"all": {"target": 0.9, "share": 1.0}}
    probes = (
        lambda: lab.exact_search([[1.0, 0.0]], [1.0, 0.0], 1),
        lambda: lab.recall_at_k([0], [0], 1),
        lambda: lab.sweep(tiny, [[1.0, 0.0]], [[0]], 1, [1]),
        lambda: lab.plan_index([], everyone, 2),
    )
    for number, probe in enumerate(probes, start=1):
        try:
            probe()
            print(f"TODO {number}: written (run test_lab.py to check it)")
        except NotImplementedError as exc:
            if str(exc) == f"TODO {number}":
                print(f"TODO {number}: not implemented yet")
            else:
                print(f"TODO {number}: cannot run until {exc} is done")


def main(lab: Any) -> None:
    """Run the We Do steps, show TODO status, then the report."""
    show_corpus()
    print()
    index = demo_hnsw()
    print()
    demo_build_quality()
    print()
    try:
        index.search(normalized_corpus()[1][0], k=10, ef=5)
    except ValueError as exc:
        print(f"search(k=10, ef=5) raised ValueError: {exc}")
    print()
    todo_status(lab)
    print()
    selection_report(lab)
