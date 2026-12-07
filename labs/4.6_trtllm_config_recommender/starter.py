"""
Chapter 4.6 Lab: serving configuration recommender (starter).

Your team benchmarked 22 TensorRT-LLM serving configurations, and three
workloads need one each. Read lab.md first. Every number is synthetic.

Your job: implement TODO 1 (kv_bytes_per_token and memory_budget) and TODO 2
(recommend). Keep the names and signatures, because test_lab.py calls them.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
shows which TODOs are finished. It never calls a model.
"""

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
    raise NotImplementedError("TODO 1")


def memory_budget(model: dict, cfg: dict, gpu: dict) -> Budget:
    """Weights, KV pool, capacity and verdict for one configuration on one GPU."""
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: the recommender
# ---------------------------------------------------------------------------


def recommend(ledger: list[dict], need: Need) -> Recommendation:
    """Rank the configurations that meet a workload's needs; explain the rest."""
    raise NotImplementedError("TODO 2")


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
