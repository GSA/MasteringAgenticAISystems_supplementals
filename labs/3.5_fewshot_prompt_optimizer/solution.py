"""
Chapter 3.5 Lab: Few-Shot Prompt Optimizer (reference solution)

The Harbor County message router keeps missing two unwritten routing rules. This
module curates a demonstration pool from logged decisions, picks examples that
resemble each new message, and chooses a prompt configuration on the dev split
before touching the test split once.

Run `python3 solution.py` for the walk-through, or call `run_study(llm)`.
"""

from __future__ import annotations

# Several imports below are for your TODOs or for the notebook to call.
# pylint: disable=unused-import
from collections import Counter  # noqa: F401  (handy for TODO 2)
from typing import Any, Callable, Optional

import router_reports
from router_data import LABELS  # noqa: F401  (used by TODO 1)
from router_reports import preview_prompt, show_data, winners_curse_demo  # noqa: F401
from router_tools import (  # noqa: F401  (re-exported: the lab's public API)
    CANDIDATES,
    FIELDS,
    REASONS,
    CallCap,
    CallCapReached,
    Config,
    Curation,
    Demo,
    EvalResult,
    SearchReport,
    bm25_scorer,
    build_pools,
    build_prompt,
    capped,
    curse_setup,
    fixed_demos,
    normalize,
    parse_label,
    to_sft_records,
    winners_curse_table,
    write_jsonl,
)


def make_evaluator(llm: Any, pools: dict, cache: bool = True) -> Callable:
    """Return evaluate(config, items): one model call per item."""

    def evaluate(config: Config, items: list[dict]) -> EvalResult:
        rows, sizes = [], []
        for item in items:
            demos: list[Demo] = []
            if config.demos == "fixed":
                demos = fixed_demos(pools["curated"])
            elif config.demos == "similar":
                demos = select_demos(item["text"], pools[config.pool], config.k)
            prompt = build_prompt(config, item["text"], demos)
            reply = llm.generate(prompt, cache=cache)
            sizes.append(len(prompt))
            rows.append((item["id"], item["label"], parse_label(reply), reply))
        correct = sum(gold == pred for _, gold, pred, _ in rows)
        return EvalResult(
            name=config.name,
            n=len(rows),
            correct=correct,
            accuracy=round(correct / len(rows), 4),
            mean_prompt_tokens=round(sum(sizes) / len(sizes) / 4, 1),
            parse_failures=sum(pred is None for _, _, pred, _ in rows),
            rows=rows,
        )

    return evaluate


# ---------------------------------------------------------------------------
# TODO 1: curate the demonstration pool
# ---------------------------------------------------------------------------


def curate_pool(logs: list[dict], held_out: list[dict]) -> Curation:
    """Keep only logged decisions that are safe to show a model as examples.

    Check each record first: a missing field (see FIELDS) raises
    ValueError("<id>: missing field '<f>'"); a label outside LABELS raises
    ValueError("<id>: unknown label '<x>'"). Then reject it under the FIRST
    reason that applies, in REASONS order:
      leak        its normalized text equals a held-out item's normalized text
      reassigned  reassigned_to is not None
      unresolved  resolved is false
      duplicate   same normalized text as a record already kept
    Everything else is kept as Demo(id, text, label). Never look at thumbs.

    Return Curation(pool, rejected, label_counts): pool in log order; rejected
    maps all four reasons to ids in log order; label_counts follows LABELS
    order. Do not change the input.
    """
    held = {normalize(item["text"]) for item in held_out}
    rejected: dict[str, list[str]] = {reason: [] for reason in REASONS}
    pool: list[Demo] = []
    seen: set[str] = set()
    for record in logs:
        for field in FIELDS:
            if field not in record:
                raise ValueError(f"{record.get('id', '?')}: missing field '{field}'")
        if record["label"] not in LABELS:
            raise ValueError(f"{record['id']}: unknown label '{record['label']}'")
        text = normalize(record["text"])
        if text in held:
            rejected["leak"].append(record["id"])
        elif record["reassigned_to"] is not None:
            rejected["reassigned"].append(record["id"])
        elif not record["resolved"]:
            rejected["unresolved"].append(record["id"])
        elif text in seen:
            rejected["duplicate"].append(record["id"])
        else:
            seen.add(text)
            pool.append(Demo(record["id"], record["text"], record["label"]))
    counts = {label: sum(demo.label == label for demo in pool) for label in LABELS}
    return Curation(pool, rejected, counts)


# ---------------------------------------------------------------------------
# TODO 2: choose demonstrations for one message
# ---------------------------------------------------------------------------


def select_demos(
    query: str,
    pool: list[Demo],
    k: int = 4,
    max_per_label: int = 2,
    scorer: Optional[Callable] = None,
) -> list[Demo]:
    """Up to k demos that resemble the query, the most similar one LAST.

    scorer(query, pool) returns (demo id, score) pairs in any order; the default
    is bm25_scorer. Raise ValueError if k or max_per_label is below 1. Walk the
    demos by highest score, then id. Skip a score of 0 or less, a demo whose
    normalized text equals the normalized query, and a label that already has
    max_per_label picks. Stop at k. Return the picks reversed. Fewer than k is
    fine; an empty pool gives [].
    """
    if k < 1 or max_per_label < 1:
        raise ValueError("k and max_per_label must be at least 1")
    by_id = {demo.id: demo for demo in pool}
    scores = (scorer or bm25_scorer)(query, pool)
    per_label: Counter = Counter()
    picks: list[Demo] = []
    for demo_id, score in sorted(scores, key=lambda pair: (-pair[1], pair[0])):
        demo = by_id[demo_id]
        if score <= 0 or normalize(demo.text) == normalize(query):
            continue
        if per_label[demo.label] >= max_per_label:
            continue
        picks.append(demo)
        per_label[demo.label] += 1
        if len(picks) == k:
            break
    return picks[::-1]


# ---------------------------------------------------------------------------
# TODO 3: search on dev, confirm once on test
# ---------------------------------------------------------------------------


def optimize(
    candidates: list[Config],
    dev: list[dict],
    test: list[dict],
    evaluate: Callable,
    baseline: str = "zero_shot",
    max_gap: float = 0.20,
) -> SearchReport:
    """Choose a configuration on dev, then look at test once.

    Before any evaluation: if a dev item shares an id or normalized text with a
    test item, raise ValueError("dev/test overlap: D1, D2") (those dev ids,
    sorted); if baseline is not a candidate name, raise
    ValueError("baseline '<b>' not among candidates").

    Call evaluate(config, dev) for every candidate, in order. The winner has the
    highest accuracy, then the fewest mean_prompt_tokens, then comes first. Only
    then call evaluate(config, test): for the baseline, then for the winner
    (once if they are the same).

    Return SearchReport(dev, test, winner, gain, optimism_gap, overfit_warning):
    dev and test map names to EvalResult; gain = winner minus baseline on test;
    optimism_gap = winner's dev minus its test; both rounded to 6 places;
    overfit_warning = optimism_gap > max_gap.
    """
    test_ids = {item["id"] for item in test}
    test_texts = {normalize(item["text"]) for item in test}
    overlap = sorted(
        item["id"]
        for item in dev
        if item["id"] in test_ids or normalize(item["text"]) in test_texts
    )
    if overlap:
        raise ValueError(f"dev/test overlap: {', '.join(overlap)}")
    by_name = {config.name: config for config in candidates}
    if baseline not in by_name:
        raise ValueError(f"baseline '{baseline}' not among candidates")

    on_dev = {config.name: evaluate(config, dev) for config in candidates}
    # min() keeps the first of equal keys, so the earlier candidate wins a full tie.
    winner = min(
        on_dev,
        key=lambda name: (-on_dev[name].accuracy, on_dev[name].mean_prompt_tokens),
    )
    on_test = {baseline: evaluate(by_name[baseline], test)}
    if winner != baseline:
        on_test[winner] = evaluate(by_name[winner], test)

    gain = round(on_test[winner].accuracy - on_test[baseline].accuracy, 6)
    gap = round(on_dev[winner].accuracy - on_test[winner].accuracy, 6)
    return SearchReport(on_dev, on_test, winner, gain, gap, gap > max_gap)


# ---------------------------------------------------------------------------
# Provided: the reports (the printing itself is in router_reports.py)
# ---------------------------------------------------------------------------


def unfinished() -> list[str]:
    """The TODOs that still raise NotImplementedError (checked offline)."""
    return router_reports.unfinished(curate_pool, select_demos, optimize)


def compare_zero_shot(llm: Any) -> dict:
    """We Do 2: zero_shot against zero_shot_rule on dev (12 calls, cached)."""
    return router_reports.compare_zero_shot(llm, make_evaluator)


def curation_report(path: str = "sft_router.jsonl") -> Optional[Curation]:
    """Print what curation kept and why, and export the pool as SFT records."""
    return router_reports.curation_report(curate_pool, path)


def show_selection(item_id: str = "D6") -> None:
    """Print BM25 scores and the chosen demos for one dev message."""
    router_reports.show_selection(curate_pool, select_demos, item_id)


def run_study(llm: Any) -> Optional[SearchReport]:
    """Search the five configurations: dev for all, test for at most two."""
    return router_reports.run_study(
        llm, unfinished(), curate_pool, make_evaluator, optimize
    )


def main() -> None:
    """Show the data and the simulation, list the TODOs, then run We Do 2."""
    show_data()
    print()
    winners_curse_demo()
    print()
    missing = unfinished()
    for name in ("TODO 1", "TODO 2", "TODO 3"):
        print(f"{name}: {'not finished' if name in missing else 'done'}")
    print()
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    compare_zero_shot(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
