"""
Chapter 3.5 Lab: the printed tables. You do not need to edit this file.

starter.py and solution.py call these and pass in their own functions, so every
table reflects the code you wrote.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Optional

from router_data import DEV, LOGS, QUEUE_LINES, TEST
from router_tools import (
    CANDIDATES,
    CallCapReached,
    Curation,
    Demo,
    SearchReport,
    bm25_scorer,
    build_pools,
    build_prompt,
    curse_setup,
    fixed_demos,
    to_sft_records,
    winners_curse_table,
    write_jsonl,
)

# ---------------------------------------------------------------------------
# We Do 1, 3 and 4: no model and none of your code needed
# ---------------------------------------------------------------------------


def show_data() -> None:
    """Print the queues, both splits, and a summary of the logs."""
    print("Queues, exactly as the router's instruction describes them:")
    for line in QUEUE_LINES:
        print(f"  {line}")
    for name, split in (("Dev (chooses)", DEV), ("Test (confirms once)", TEST)):
        print(f"\n{name}")
        print(f"{'Item':<6}{'Rule':<6}{'Gold':<10}Message")
        for item in split:
            print(f"{item['id']:<6}{item['rule']:<6}{item['label']:<10}{item['text']}")
    moved = sum(r["reassigned_to"] is not None for r in LOGS)
    unresolved = sum(not r["resolved"] for r in LOGS)
    thumbs = Counter(r["thumbs"] or "none" for r in LOGS)
    print(
        f"\nLogs: {len(LOGS)} routed messages; {moved} later reassigned by staff; "
        f"{unresolved} never resolved"
    )
    print(
        f"Ratings: {thumbs['up']} thumbs up, {thumbs['down']} thumbs down, "
        f"{thumbs['none']} not rated"
    )


def preview_prompt(item_id: str = "D3") -> None:
    """Print the fixed_4 prompt for one dev message."""
    query = next(item["text"] for item in DEV if item["id"] == item_id)
    # The first log of each queue survives curation, so these are fixed_4's demos.
    raw = [Demo(r["id"], r["text"], r["label"]) for r in LOGS]
    print(build_prompt(CANDIDATES[2], query, fixed_demos(raw)))


def winners_curse_demo() -> None:
    """Pick the best of 20 equal variants on a small and a larger dev set."""
    print("20 prompt variants, every one with the same true accuracy (70%).")
    print("Pick the best on dev, then measure it on 200 test items. V01 = baseline.")
    print(
        f"{'Dev items':<11}{'Winner':<8}{'Dev':>7}{'Test':>8}{'Gap':>11}"
        f"{'V01 dev':>10}{'V01 test':>10}{'Mean dev':>10}"
    )
    for n_dev in (6, 60):
        rows = winners_curse_table(n_dev)
        name, dev, test = max(rows, key=lambda row: row[1])  # first of the best
        mean_dev = sum(row[1] for row in rows) / len(rows)
        print(
            f"{n_dev:<11}{name:<8}{dev:>7.1%}{test:>8.1%}"
            f"{(dev - test) * 100:>7.1f} pts{rows[0][1]:>10.1%}{rows[0][2]:>10.1%}"
            f"{mean_dev:>10.1%}"
        )


# ---------------------------------------------------------------------------
# Tables built from your code
# ---------------------------------------------------------------------------


def unfinished(
    curate_pool: Callable, select_demos: Callable, optimize: Callable
) -> list[str]:
    """The TODOs that still raise NotImplementedError. No model calls."""
    candidates, dev, test, evaluate = curse_setup(6)
    checks = [
        ("TODO 1", lambda: curate_pool([], [])),
        ("TODO 2", lambda: select_demos("x", [])),
        ("TODO 3", lambda: optimize(candidates, dev, test, evaluate, "V01")),
    ]
    missing = []
    for name, check in checks:
        try:
            check()
        except NotImplementedError:
            missing.append(name)
    return missing


def compare_zero_shot(llm: Any, make_evaluator: Callable) -> dict:
    """zero_shot against zero_shot_rule on dev, PASS or FAIL per message."""
    if llm is None:
        print("SKIP: no model backend, so there is nothing to compare")
        return {}
    evaluate = make_evaluator(llm, {})
    results = {config.name: evaluate(config, DEV) for config in CANDIDATES[:2]}
    print(f"{'Item':<6}{'Rule':<6}{'Gold':<10}{'zero_shot':<16}zero_shot_rule")
    for i, item in enumerate(DEV):
        cells = []
        for result in results.values():
            _, gold, pred, _ = result.rows[i]
            cells.append(f"{'PASS' if pred == gold else 'FAIL'} {pred or 'no label'}")
        print(
            f"{item['id']:<6}{item['rule']:<6}{item['label']:<10}"
            f"{cells[0]:<16}{cells[1]}"
        )
    totals = [f"{r.name} {r.correct}/{r.n}" for r in results.values()]
    print("Correct on dev: " + ", ".join(totals))
    return results


def curation_report(curate_pool: Callable, path: str) -> Optional[Curation]:
    """Curate the logs, print the counts, and export the pool as SFT records."""
    try:
        curation = curate_pool(LOGS, DEV + TEST)
    except NotImplementedError as exc:
        print(f"{exc} is not finished: no curation report yet")
        return None
    print(f"kept {len(curation.pool)} of {len(LOGS)}")
    print(", ".join(f"{r} {len(ids)}" for r, ids in curation.rejected.items()))
    print(", ".join(f"{q} {n}" for q, n in curation.label_counts.items()))
    ratings = Counter(r["thumbs"] for r in LOGS if r["reassigned_to"])
    print(f"Wrong routes with a thumbs up: {ratings['up']} of {sum(ratings.values())}")
    write_jsonl(to_sft_records(curation.pool), path)
    print(f"Wrote {len(curation.pool)} SFT records to {path}")
    return curation


def show_selection(curate_pool: Callable, select_demos: Callable, item_id: str) -> None:
    """BM25 scores and the chosen demos for one DEV message."""
    item = next((d for d in DEV if d["id"] == item_id), None)
    if item is None:
        raise ValueError("use a dev id: looking at test while tuning is peeking")
    try:
        pool = curate_pool(LOGS, DEV + TEST).pool
        picks = select_demos(item["text"], pool)
    except NotImplementedError as exc:
        print(f"{exc} is not finished: no selection to show yet")
        return
    by_id = {demo.id: demo for demo in pool}
    slots = {demo.id: i for i, demo in enumerate(picks, 1)}
    print(f"{item_id} ({item['label']}): {item['text']}")
    print(f"{'Demo':<6}{'BM25':>6}  {'Label':<10}{'In prompt':<11}Text")
    for demo_id, score in bm25_scorer(item["text"], pool)[:8]:
        demo = by_id[demo_id]
        slot = f"#{slots[demo_id]}" if demo_id in slots else "-"
        print(f"{demo_id:<6}{score:>6.2f}  {demo.label:<10}{slot:<11}{demo.text}")
    order = ", ".join(f"{d.id} {d.label}" for d in picks)
    print(f"Prompt order, most similar last: {order}")


def run_study(
    llm: Any,
    missing: list[str],
    curate_pool: Callable,
    make_evaluator: Callable,
    optimize: Callable,
) -> Optional[SearchReport]:
    """Search the five configurations and print the dev and test tables."""
    if llm is None:
        print("SKIP: no model backend, so the study cannot run")
        return None
    if missing:
        print(f"{', '.join(missing)} not finished: no model calls made")
        return None
    pools = build_pools(curate_pool(LOGS, DEV + TEST))
    try:
        report = optimize(CANDIDATES, DEV, TEST, make_evaluator(llm, pools))
    except CallCapReached as exc:
        print(f"Study stopped: {exc}. Restart the runtime to reset the count.")
        return None
    print("Dev split (chooses the configuration)")
    print(f"{'Config':<17}{'Accuracy':>9}{'Correct':>9}{'Tokens':>8}  Parse failures")
    for r in report.dev.values():
        print(
            f"{r.name:<17}{r.accuracy:>9.1%}{f'{r.correct}/{r.n}':>9}"
            f"{r.mean_prompt_tokens:>8.1f}  {r.parse_failures}"
        )
    print(f"Winner on dev: {report.winner}")
    print("\nTest split (touched once)")
    for r in report.test.values():
        misses = [f"{i} said {p or 'no label'}" for i, g, p, _ in r.rows if g != p]
        print(
            f"{r.name:<17}{r.accuracy:>9.1%}{f'{r.correct}/{r.n}':>9}  "
            f"misses: {', '.join(misses) or 'none'}"
        )
    verdict = "OVERFIT WARNING" if report.overfit_warning else "OK"
    print(f"Gain over zero_shot on test: {report.gain * 100:+.1f} points")
    print(f"Gap, dev minus test: {report.optimism_gap * 100:.1f} points  {verdict}")
    return report
