"""
Chapter 4.6 Lab: printed tables and the optional model memo (provided, read only).

Nothing here decides anything. The tables show what the ledger and your functions
say, and the memo helpers only ask a model to put a finished table into words.
"""

from __future__ import annotations

import re
from typing import Any, Callable

REASON_KINDS = ("blocked", "memory", "latency", "capacity", "accuracy")

LEDGER_HEADER = (
    "id  model       gpu       weights/KV    tp batch   seq alloc calibrated  "
    "status                p95ms tok/s/GPU drop prod/generic"
)


def show_ledger(records: list[dict]) -> None:
    """Print one line per benchmark record. Failed runs have no metrics."""
    print("Benchmark ledger: SYNTHETIC, illustrative numbers, not measurements.")
    print(LEDGER_HEADER)
    for r in records:
        line = (
            f"{r['id']} {r['model']:<11} {r['gpu']:<9} "
            f"{r['precision'] + '/' + r['kv_cache_dtype']:<14}{r['tp']:>1} "
            f"{r['max_batch_size']:>5} {r['max_seq_len']:>5} "
            f"{'paged' if r['paged_kv'] else 'whole':<5} {r['calib_set']:<11} "
            f"{r['status']:<21}"
        )
        if r["status"] == "ok":
            line += (
                f"{r['p95_itl_ms']:>6.1f} {r['tok_s_per_gpu']:>9} "
                f"{r['acc_drop_prod_pp']:>5.1f}/{r['acc_drop_generic_pp']:.1f}"
            )
        else:
            line += f"{'-':>6} {'-':>9} {'-':>5}"
        print(line)


def describe_need(name: str, need: Any) -> str:
    """One line stating what a workload requires."""
    bound = need.max_p95_itl_ms
    latency = "no latency bound" if bound is None else f"p95 ITL <= {bound} ms"
    return (
        f"- {name}: {need.model} on {need.gpu}, {latency}, "
        f">= {need.min_concurrency} concurrent, "
        f"production drop <= {need.max_acc_drop_pp} pp"
    )


def rejection_counts(rejections: dict[str, list[str]]) -> str:
    """How many records each kind of reason rejected (a record can have several)."""
    counts = []
    for kind in REASON_KINDS:
        hits = sum(
            any(reason.startswith(kind + ":") for reason in reasons)
            for reasons in rejections.values()
        )
        if hits:
            counts.append(f"{kind} {hits}")
    return ", ".join(counts) or "none"


def comparison_table(
    records: list[dict], scenarios: dict[str, Any], recommend: Callable
) -> str:
    """One row per workload: the winner, its settings and why others lost."""
    by_id = {r["id"]: r for r in records}
    lines = ["Serving recommendations (SYNTHETIC ledger)", "Workload needs:"]
    lines += [describe_need(name, need) for name, need in scenarios.items()]
    lines += [
        "",
        f"{'workload':<21}{'winner':<7}{'weights/KV':<14}{'tp':>2}{'batch':>6}"
        f"{'p95ms':>7}{'tok/s/GPU':>10}{'prod drop':>10}  rejected by reason",
    ]
    for name, need in scenarios.items():
        try:
            result = recommend(records, need)
        except NotImplementedError as exc:
            lines.append(f"{name:<21}{exc}: not finished yet")
            continue
        rejected = rejection_counts(result.rejections)
        if result.best is None:
            lines.append(f"{name:<21}{'none':<56}  {rejected}")
            continue
        r = by_id[result.best]
        lines.append(
            f"{name:<21}{r['id']:<7}{r['precision'] + '/' + r['kv_cache_dtype']:<14}"
            f"{r['tp']:>2}{r['max_batch_size']:>6}{r['p95_itl_ms']:>7.1f}"
            f"{r['tok_s_per_gpu']:>10}{r['acc_drop_prod_pp']:>10.1f}  {rejected}"
        )
    return "\n".join(lines)


def memo_prompt(table_text: str) -> str:
    """The single user prompt for the decision memo (works on any backend)."""
    return (
        "You advise an engineering manager. The text below lists three inference "
        "workloads and the serving configuration a calculator picked for each. "
        "All numbers are synthetic.\n\n"
        "Write a decision memo of at most 120 words. Name every chosen "
        "configuration by its ID exactly as written in the winner column, give "
        "one reason for each from the table, and add no numbers that are not in "
        "the text.\n\n"
        f"{table_text}"
    )


def draft_memo(llm: Any, table_text: str) -> str:
    """Ask the model to word the decision. One call."""
    return llm.generate(memo_prompt(table_text))


def memo_names(memo: str, ids: list[str]) -> bool:
    """True when the memo names every configuration ID as a whole word."""
    return all(re.search(rf"\b{re.escape(i)}\b", memo, re.IGNORECASE) for i in ids)
