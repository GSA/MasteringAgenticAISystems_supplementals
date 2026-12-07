"""Chapter 4.6 Lab: recommender (reference solution). All data is synthetic."""

from __future__ import annotations

# pylint: disable=fixme,unused-import
import json
import math  # noqa: F401
from dataclasses import dataclass
from pathlib import Path

from ledger_data import (  # noqa: F401  (some are for the TODOs)
    AVG_SEQ_LEN,
    GB,
    GPUS,
    KV_BYTES,
    KV_FRACTION,
    MIN_ARCH,
    MIN_KV_ARCH,
    MODELS,
    RESERVE_GB,
    SCENARIOS,
    W_BYTES,
    Need,
)
from ledger_views import (  # noqa: F401  (the notebook calls them from here)
    comparison_table,
    draft_memo,
    memo_names,
    show_ledger,
)

HERE = Path(__file__).resolve().parent


@dataclass
class Budget:
    """How one configuration uses the memory of one GPU."""

    weights_gb_per_gpu: float
    kv_pool_gb: float
    kv_bytes_per_token: int
    max_seqs_at_max_len: int
    concurrency: int
    verdict: str  # "fits", "oom" or "kv_insufficient"


@dataclass
class Recommendation:
    """The winner, every survivor in rank order, and why the others lost."""

    best: str | None
    ranked: list[str]
    rejections: dict[str, list[str]]


# ---------------------------------------------------------------------------
# Provided (the We Do section walks through these)
# ---------------------------------------------------------------------------


def load_ledger(path: str = "data/ledger.json") -> list[dict]:
    """Read the recorded ledger. A relative path starts at this lab folder."""
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def rec(record_id: str) -> dict:
    """One ledger record by its ID, for example rec("E04")."""
    return {r["id"]: r for r in load_ledger()}[record_id]


def weights_gb(params_b: float, precision: str, tp: int = 1) -> float:
    """Weight memory per GPU: parameters x bytes per weight / tensor parallelism."""
    if precision not in W_BYTES:
        raise ValueError(f"unknown precision: {precision!r}")
    return params_b * W_BYTES[precision] / tp


def deploy_blockers(record: dict, gpu_name: str) -> list[str]:
    """Why a benchmarked configuration cannot be used on this GPU type."""
    target = GPUS[gpu_name]["arch"]
    blockers = []
    if record["built_on_arch"] != target:
        blockers.append(
            f"built for {record['built_on_arch']}, cannot run on {target}; "
            "rebuild on the target GPU"
        )
    formats = ((record["precision"], MIN_ARCH), (record["kv_cache_dtype"], MIN_KV_ARCH))
    for name, minimum in formats:
        message = f"{name} needs sm{minimum[name]}+; target is {target}"
        if int(target[2:]) < minimum[name] and message not in blockers:
            blockers.append(message)
    return blockers


# ---------------------------------------------------------------------------
# TODO 1: the memory budget
# ---------------------------------------------------------------------------


def kv_bytes_per_token(model: dict, kv_dtype: str, tp: int = 1) -> int:
    """KV cache bytes that one token of one sequence takes on one GPU."""
    if kv_dtype not in KV_BYTES:
        raise ValueError(f"unknown KV cache dtype: {kv_dtype!r}")
    if model["kv_heads"] % tp:
        raise ValueError(f"tp={tp} does not divide {model['kv_heads']} KV heads")
    heads_here = model["kv_heads"] // tp
    return 2 * model["layers"] * heads_here * model["head_dim"] * KV_BYTES[kv_dtype]


def memory_budget(model: dict, cfg: dict, gpu: dict) -> Budget:
    """Weights, KV pool, capacity and verdict for one configuration on one GPU."""
    weights = weights_gb(model["params_b"], cfg["precision"], cfg["tp"])
    kv = kv_bytes_per_token(model, cfg["kv_cache_dtype"], cfg["tp"])
    free_gb = gpu["memory_gb"] - weights - RESERVE_GB
    if free_gb <= 0:
        return Budget(weights, 0.0, kv, 0, 0, "oom")
    pool_gb = KV_FRACTION * free_gb
    max_len = cfg["max_seq_len"]
    full = math.floor(pool_gb * GB / (kv * max_len))
    held = min(AVG_SEQ_LEN, max_len) if cfg["paged_kv"] else max_len
    concurrency = min(cfg["max_batch_size"], math.floor(pool_gb * GB / (kv * held)))
    verdict = "fits" if full else "kv_insufficient"
    return Budget(weights, pool_gb, kv, full, concurrency, verdict)


# ---------------------------------------------------------------------------
# TODO 2: the recommender
# ---------------------------------------------------------------------------


def recommend(ledger: list[dict], need: Need) -> Recommendation:
    """Rank the configurations that meet a workload's needs; explain the rest."""
    survivors = []
    rejections: dict[str, list[str]] = {}
    for record in ledger:
        if record["model"] != need.model:
            continue
        reasons = [f"blocked: {b}" for b in deploy_blockers(record, need.gpu)]
        if not reasons:
            budget = memory_budget(MODELS[record["model"]], record, GPUS[record["gpu"]])
            if budget.verdict != "fits":
                reasons = [f"memory: {budget.verdict}"]
        if not reasons:
            p95, bound = record["p95_itl_ms"], need.max_p95_itl_ms
            if bound is not None and p95 > bound:
                reasons.append(f"latency: p95 {p95} ms > {bound} ms")
            held, wanted = record["concurrency"], need.min_concurrency
            if held < wanted:
                reasons.append(f"capacity: {held} < {wanted} concurrent")
            drop, limit = record["acc_drop_prod_pp"], need.max_acc_drop_pp
            if drop > limit:
                reasons.append(f"accuracy: production-eval drop {drop} pp > {limit} pp")
        if reasons:
            rejections[record["id"]] = reasons
        else:
            survivors.append(record)
    survivors.sort(key=lambda r: (-r["tok_s_per_gpu"], r["tp"], r["id"]))
    ranked = [r["id"] for r in survivors]
    return Recommendation(ranked[0] if ranked else None, ranked, rejections)


# ---------------------------------------------------------------------------
# Provided: the report
# ---------------------------------------------------------------------------


def compare(ledger: list[dict] | None = None) -> str:
    """Print (and return) one recommendation row per workload."""
    records = load_ledger() if ledger is None else ledger
    table = comparison_table(records, SCENARIOS, recommend)
    print(table)
    return table


def main() -> None:
    """Walk through We Do, then show which TODOs are finished. No model calls."""
    records = load_ledger()
    show_ledger(records)
    print("\nWe Do 2: weight memory per GPU")
    for params_b, precision, tp in ((7, "fp32", 1), (70, "fp32", 1), (70, "fp16", 4)):
        size = weights_gb(params_b, precision, tp)
        print(f"  {params_b}B {precision} tp={tp}: {size:.1f} GB")
    print("\nWe Do 3: can a benchmarked row move to ampere-80?")
    for record_id in ("E04", "E09"):
        blockers = deploy_blockers(rec(record_id), "ampere-80")
        print(f"  {record_id}: {blockers or 'no blockers'}")
    print()
    try:
        budget = memory_budget(MODELS["helpdesk-8b"], rec("E01"), GPUS["ada-48"])
        print(f"TODO 1 check: E01 holds {budget.concurrency} concurrent sequences")
    except NotImplementedError as exc:
        print(f"{exc}: memory budget not finished yet")
    print()
    compare(records)


if __name__ == "__main__":
    main()
