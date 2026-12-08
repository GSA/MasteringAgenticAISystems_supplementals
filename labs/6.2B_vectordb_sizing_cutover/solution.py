"""
Chapter 6.2B Lab: size a vector database cluster and gate an embedding-model
cutover behind an alias (reference solution). No model is called.
Provided: kb_env.py (data), vstore.py (store), walkthrough.py (We Do, reports).
"""

# "TODO n" is the worklist; starter and solution share their provided code.
# pylint: disable=fixme,unused-import,too-many-locals,duplicate-code

from __future__ import annotations

import math  # noqa: F401 - for TODO 2
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from gate_inputs import require_readable  # noqa: F401 - for TODO 3
from kb_env import LOADTEST_MS, MODELS, PROD, GoldenQuery, golden_set, p95
from vstore import Retriever, VectorStore
from walkthrough import (  # noqa: F401 - the notebook and tests use these names
    GIB,
    SCENARIOS,
    build_baseline,
    chapter_sizing_check,
    print_capacity,
    print_cutover,
    rehearse_demo,
    show_store,
    todo_status,
    wrong_model_demo,
)


@dataclass(frozen=True)
class GateResult:
    """The gate's answer: "SWAP" with no reasons, or "HOLD" with every reason."""

    decision: str
    reasons: list[str]


# --- You Do -------------------------------------------------------------------


def estimate_memory(
    n_vectors: int,
    dims: int,
    max_connections: int,
    *,
    replication_factor: int = 1,
    nodes: int = 1,
    bytes_per_dim: int = 4,
    bytes_per_connection: int = 10,
) -> dict[str, int]:
    """TODO 1: estimated bytes for a collection's vectors and HNSW links.

    Return integers: vector_bytes, graph_bytes, total_bytes (all replicas) and
    per_node_bytes (rounded up, shards spread evenly). Raise ValueError if
    n_vectors < 0, a size parameter <= 0, replication_factor < 1, nodes < 1,
    or replication_factor > nodes.
    """
    sizes = (dims, max_connections, bytes_per_dim, bytes_per_connection)
    if n_vectors < 0 or min(sizes) <= 0:
        raise ValueError("n_vectors must be >= 0 and every size parameter > 0")
    if replication_factor < 1 or nodes < 1 or replication_factor > nodes:
        raise ValueError("need 1 <= replication_factor <= nodes")
    vector = n_vectors * dims * bytes_per_dim
    graph = n_vectors * max_connections * bytes_per_connection
    total = (vector + graph) * replication_factor
    return {
        "vector_bytes": vector,
        "graph_bytes": graph,
        "total_bytes": total,
        "per_node_bytes": -(-total // nodes),
    }


def golden_recall(
    search: Callable[..., Sequence[str]], golden: Sequence[GoldenQuery], k: int = 10
) -> float:
    """TODO 2: mean recall@k of search(qid, latent, k) over the golden queries.

    One query scores |results[:k] and relevant| / min(k, |relevant|). Return the
    mean rounded to 4 decimals. Raise ValueError if golden is empty, k < 1, or a
    query has no relevant documents (name its qid).
    """
    if not golden or k < 1:
        raise ValueError("need at least one golden query and k >= 1")
    scores = []
    for query in golden:
        if not query.relevant:
            raise ValueError(f"golden query {query.qid} has no relevant documents")
        found = set(search(query.qid, query.latent, k)[:k]) & query.relevant
        scores.append(len(found) / min(k, len(query.relevant)))
    return round(math.fsum(scores) / len(scores), 4)


def cutover_gate(
    baseline: Mapping,
    candidate: Mapping,
    capacity: Mapping,
    *,
    max_recall_drop: float = 0.02,
    max_p95_ms: float = 200.0,
    max_mem_ratio: float = 0.90,
) -> GateResult:
    """TODO 3: "SWAP" only if every input can be read and no check trips.

    First call require_readable(...), then check max_mem_ratio is in (0, 1]
    (ValueError otherwise). Collect reasons in this order: MODEL_MISMATCH,
    MISSING_IDS, EXTRA_IDS, RECALL_DROP, P95_MS, MEMORY. Exact strings: lab.md.
    A value exactly at a limit passes.
    """
    require_readable(
        baseline,
        candidate,
        capacity,
        max_recall_drop=max_recall_drop,
        max_p95_ms=max_p95_ms,
    )
    if not 0 < max_mem_ratio <= 1:
        raise ValueError("max_mem_ratio must be in (0, 1]")
    reasons = []
    held, asked = candidate["collection_model"], candidate["query_model"]
    if held != asked:
        reasons.append(
            f"MODEL_MISMATCH: {candidate['collection']} holds {held} vectors "
            f"but queries use {asked}"
        )
    for code, key in (("MISSING_IDS", "missing_ids"), ("EXTRA_IDS", "extra_ids")):
        ids = sorted(set(candidate[key]))
        if ids:
            more = ", ..." if len(ids) > 3 else ""
            reasons.append(f"{code}: {len(ids)} ({', '.join(ids[:3])}{more})")
    before, after = baseline["recall"], candidate["recall"]
    drop = round(before - after, 4)
    if drop > max_recall_drop:
        reasons.append(
            f"RECALL_DROP: {before:.4f} -> {after:.4f} "
            f"(drop {drop:.4f} > {max_recall_drop})"
        )
    if candidate["p95_ms"] > max_p95_ms:
        reasons.append(f"P95_MS: {candidate['p95_ms']:.1f} > {max_p95_ms:.1f}")
    used, limit = capacity["dual_run_node_bytes"], capacity["node_limit_bytes"]
    if used > max_mem_ratio * limit:
        reasons.append(
            f"MEMORY: {used / GIB:.2f} GiB per node during dual-run > "
            f"{max_mem_ratio * limit / GIB:.2f} GiB "
            f"({max_mem_ratio * 100:g}% of {limit / GIB:.2f} GiB)"
        )
    return GateResult("HOLD" if reasons else "SWAP", reasons)


# --- Provided: gate inputs and reports ----------------------------------------


def candidate_metrics(store: VectorStore, source: str, scenario: Mapping) -> dict:
    """What the gate needs to know about the new collection (uses TODO 2)."""
    info = store.info(scenario["candidate"])
    live, held = store.ids(source), store.ids(info["name"])
    search = Retriever(store, info["name"], MODELS).search
    return {
        "collection": info["name"],
        "collection_model": info["model_id"],
        "query_model": info["model_id"],  # Retriever reads it from the collection
        "recall": golden_recall(search, golden_set(live)),
        "missing_ids": sorted(live - held),
        "extra_ids": sorted(held - live),
        "p95_ms": p95(LOADTEST_MS),  # synthetic load test, not a measurement
    }


def _node_bytes(collections: Sequence[tuple]) -> int:
    """Bytes per node with all these collections resident (uses TODO 1)."""
    total = 0
    for count, dims, links, replicas, nodes in collections:
        size = estimate_memory(
            count, dims, links, replication_factor=replicas, nodes=nodes
        )
        total += size["per_node_bytes"]  # rounded up per collection, then added
    return total


def capacity_for(nodes: int) -> dict:
    """Per-node memory while kb_v1 and kb_v2 are both resident in production."""
    count, links = PROD["n"], PROD["max_connections"]
    replicas = PROD["replication_factor"]
    both = [
        (count, PROD[dims], links, replicas, nodes) for dims in ("v1_dims", "v2_dims")
    ]
    return {
        "dual_run_node_bytes": _node_bytes(both),
        "node_limit_bytes": PROD["node_limit_bytes"],
    }


def capacity_report() -> None:
    """Print the six sizing cases."""
    print_capacity(_node_bytes)


def cutover_report() -> None:
    """Print the baseline and scenarios A, B and C."""
    print_cutover(golden_recall, candidate_metrics, cutover_gate, capacity_for)


def main() -> None:
    """Print We Do 1 and which TODOs are done; run the reports once all are."""
    chapter_sizing_check()
    print()
    if todo_status(estimate_memory, golden_recall, cutover_gate):
        print()
        capacity_report()
        print()
        cutover_report()


if __name__ == "__main__":
    main()
