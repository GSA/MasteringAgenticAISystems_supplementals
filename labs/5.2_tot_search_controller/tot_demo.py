"""
Chapter 5.2 Lab: the We Do steps, live cells, and reports (provided, read-only).

starter.py and solution.py re-export these, so call them as `starter.we_do_replay()`
and so on. The functions that need your searches take them as arguments.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from game24 import (
    CHAPTER_PROPOSALS,
    CHAPTER_ROWS,
    LIVE_PUZZLE,
    PUZZLES,
    IllegalThought,
    apply_thought,
    brute_force,
    chapter_label,
    check_expression,
    hasty_label,
    hasty_pick,
    legal_thoughts,
    make_root,
    nums_text,
    oracle_label,
    solvable,
    verify_path,
)
from tot_parts import (
    SINGLE_PROMPT,
    AllMovesProposer,
    CallMeter,
    LLMProposer,
    LLMValue,
    ScriptedProposer,
    SearchResult,
    ValueEvaluator,
    VoteEvaluator,
    greedy_search,
    llm_vote_pick,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

WORKED = (4, 9, 10, 13)  # the chapter's worked example


def _verdict(state: Any) -> str:
    return "solvable" if solvable(state) else "unsolvable"


def _percent(rate: Optional[float]) -> str:
    return "n/a (no such rating)" if rate is None else f"{rate:.0%}"


# ---------------------------------------------------------------------------
# We Do
# ---------------------------------------------------------------------------


def show_rules(out: Callable[[str], Any] = print) -> None:
    """We Do 1: a thought is one operation, so code can check it."""
    out("Rules: combine two numbers with + - * /, never go negative, use every")
    out("number once, and finish with exactly 24.\n")
    thoughts = legal_thoughts(make_root(WORKED))
    out(f"{len(thoughts)} legal first thoughts for 4, 9, 10, 13:")
    for i in range(0, len(thoughts), 5):
        out("  " + " ".join(f"{t:<17}" for t in thoughts[i : i + 5]).rstrip())
    out("\nChecking proposed thoughts against the numbers 4, 4, 10:")
    state = make_root((4, 4, 10))
    for thought in ("10 / 4 = 2.5", "10 + 4 = 15", "9 + 4 = 13"):
        try:
            child = apply_thought(state, thought)
            out(f'  ACCEPTED "{thought}" -> numbers {nums_text(child)}')
        except IllegalThought as exc:
            out(f'  REJECTED "{thought}": {exc}')


def show_tree_size(out: Callable[[str], Any] = print) -> None:
    """We Do 2: how big the tree is, and what code alone can do."""
    level = [make_root(WORKED)]
    sizes = []
    for _ in range(3):
        level = [apply_thought(s, t) for s in level for t in legal_thoughts(s)]
        sizes.append(len(level))
    found, generated = brute_force(WORKED)
    out(f"Full tree: {sizes[0]} first moves, {sizes[2]:,} three-step sequences.")
    out(f"Brute force (merging repeated states) made {generated} states to find:")
    out("  " + " -> ".join(found.steps))


def describe(name: str, result: SearchResult, out: Callable[[str], Any]) -> None:
    """One search in two lines."""
    path = " -> ".join(result.solution.steps) if result.solution else "no path"
    out(f"{name}: {result.stopped}; {path}")
    out(
        f"  calls {result.total_calls} (propose {result.calls['propose']}, evaluate "
        f"{result.calls['evaluate']}); children {result.generated}, merged "
        f"{result.duplicates}, pruned {result.pruned}, illegal {result.illegal}"
    )


def chapter_parts() -> tuple:
    """The chapter's proposals and ratings as a proposer and an evaluator."""
    proposer = ScriptedProposer(CHAPTER_PROPOSALS, fallback=AllMovesProposer())
    return proposer, ValueEvaluator(chapter_label)


def we_do_replay(out: Callable[[str], Any] = print) -> tuple:
    """We Do 3: greedy search on the chapter's ratings, then on a biased rater."""
    proposer, evaluator = chapter_parts()
    replay = greedy_search(make_root(WORKED), proposer, evaluator, 3, CallMeter())
    describe("Greedy, chapter proposals and ratings, 4 9 10 13", replay, out)
    biased = greedy_search(
        make_root((2, 5, 7, 8)),
        AllMovesProposer(),
        ValueEvaluator(hasty_label),
        3,
        CallMeter(),
    )
    describe("Greedy, hasty rater, 2 5 7 8", biased, out)
    kept = [make_root(n) for n, label in CHAPTER_ROWS if label != "impossible"]
    dead = [nums_text(s) for s in kept if not solvable(s)]
    out(
        f"Check on the chapter's own ratings: it keeps {len(kept)} states and "
        f"{len(dead)} of them are dead ends ({'; '.join(dead)})."
    )
    return replay, biased


# ---------------------------------------------------------------------------
# Live cells (a real model)
# ---------------------------------------------------------------------------


def single_pass(llm: Any, nums: tuple, cache: Optional[bool] = None) -> tuple:
    """Ask once for the whole answer: (verified by code, expression or None)."""
    reply = llm.generate(
        SINGLE_PROMPT.format(nums=nums_text(make_root(nums))), cache=cache
    )
    lines = [ln for ln in reply.splitlines() if re.search(r"\d", ln)]
    if not lines:
        return False, None
    expr = lines[-1].split(":")[-1].strip("`*$ .")
    expr = re.sub(r"^24\s*=|=\s*\**\s*24$", "", expr).strip("`*$ .")
    # Other ways of writing the same operators, so a right answer is not failed.
    plain = re.sub(r"\\times|\\cdot|×|(?<=[\d) ])x(?=[\d( ])", "*", expr)
    plain = re.sub(r"\\div|÷", "/", plain).replace("−", "-")
    return check_expression(plain, nums), expr


def live_peek(llm: Any, out: Callable[[str], Any] = print) -> None:
    """We Do 4: one proposal, three ratings, one single pass (5 calls)."""
    root = make_root(LIVE_PUZZLE)
    out(f"Puzzle: {nums_text(root)}\nThe model proposes three steps:")
    meter = CallMeter(budget=4)
    children = []
    thoughts = LLMProposer(llm, k=3).propose(root, meter)
    for thought in thoughts:
        try:
            children.append(apply_thought(root, thought))
            out(f"  ACCEPTED {thought}")
        except IllegalThought as exc:
            out(f"  REJECTED {thought}  ({exc})")
    if not thoughts:
        out("  no line was in the form 'a op b = c'")
    children += [apply_thought(root, t) for t in legal_thoughts(root)]
    distinct = list({c.key: c for c in children}.values())[:3]
    out("The model rates three of the resulting states:")
    value = LLMValue(llm)
    for child in distinct:
        meter.charge("evaluate")
        before = value.unparsed
        label = value(child)
        note = " (no rating word found)" if value.unparsed > before else ""
        out(
            f"  {nums_text(child):<10} model says {label}{note}; "
            f"exact solver says {_verdict(child)}"
        )
    ok, expr = single_pass(llm, LIVE_PUZZLE)
    out(f"Single pass: {expr} -> {'CORRECT' if ok else 'NOT CORRECT'}")


def run_live_tot(
    llm: Any,
    search: Callable[..., SearchResult],
    nums: tuple,
    breadth: int,
    k: int,
    max_depth: int,
    budget: int,
    cache: Optional[bool],
) -> tuple:
    """A breadth-first search with the model as proposer and rater."""
    proposer = LLMProposer(llm, k=k, cache=cache)
    evaluator = ValueEvaluator(LLMValue(llm, cache=cache))
    meter = CallMeter(budget=budget)
    result = search(make_root(nums), proposer, evaluator, breadth, max_depth, meter)
    return result, evaluator, proposer


def live_vote(
    llm: Any, cache: Optional[bool] = None, out: Callable[[str], Any] = print
) -> Optional[int]:
    """One vote over the chapter's five first-step states: the index, or None."""
    root = make_root(WORKED)
    states = [apply_thought(root, t) for t in CHAPTER_PROPOSALS[nums_text(root)]]
    try:
        index = llm_vote_pick(llm, cache=cache)(states)
    except ValueError as exc:
        out(f"The vote reply could not be read: {exc}")
        return None
    chosen = states[index]
    out(
        f"Vote over 5 states: the model picks {nums_text(chosen)} "
        f"(exact solver: {_verdict(chosen)})"
    )
    return index


def live_report(
    llm: Any,
    live_tot: Callable[..., tuple],
    calibrate: Callable[[list], dict],
    out: Callable[[str], Any] = print,
) -> None:
    """The live comparison: single pass, ToT, the rater's calibration, one vote."""
    try:
        result, evaluator, proposer = live_tot(llm)
    except NotImplementedError as exc:
        out(f"Live ToT needs your search first ({exc} is not finished).")
        return
    ok, expr = single_pass(llm, LIVE_PUZZLE)
    found = result.solution is not None
    checked = found and verify_path(LIVE_PUZZLE, result.solution.steps)
    out(f"\nPuzzle {nums_text(make_root(LIVE_PUZZLE))}")
    out(f"{'Method':<22}{'Calls':>6}  {'Answer':<8}{'Verified by code'}")
    for method, calls, answered, verified in (
        ("Single pass", 1, expr is not None, ok),
        ("ToT, BFS b=2 k=3", result.total_calls, found, checked),
    ):
        out(
            f"{method:<22}{calls:>6}  {'yes' if answered else 'no':<8}"
            f"{'yes' if verified else 'no'}"
        )
    out(f"Single-pass expression checked: {expr}")
    out(
        f"ToT stopped: {result.stopped}. Readable proposals {proposer.returned}, "
        f"of them illegal {result.illegal}; ratings with no rating word "
        f"{evaluator.unparsed}."
    )
    _print_calibration(calibrate, evaluator.log, out)
    live_vote(llm, out=out)


def _print_calibration(
    calibrate: Callable[[list], dict], log: list, out: Callable[[str], Any]
) -> None:
    try:
        report = calibrate(log)
    except NotImplementedError as exc:
        out(f"Rater calibration: {exc} is not finished.")
        return
    out(
        f"Rater calibration on {report['n']} live ratings: "
        f"false-prune rate {_percent(report['false_prune_rate'])}, "
        f"wasted-keep rate {_percent(report['wasted_keep_rate'])}"
    )
    out(f"  rated {report['counts']}; of those solvable {report['solvable']}")


# ---------------------------------------------------------------------------
# The offline comparison
# ---------------------------------------------------------------------------


def _strategies(bfs: Callable, dfs: Callable) -> list:
    """(name, evaluator factory, search) for every row of the table."""

    def hasty() -> ValueEvaluator:
        return ValueEvaluator(hasty_label)

    def beam(width: int, prune: Optional[float] = 1.0) -> Callable:
        return lambda root, p, e, m: bfs(root, p, e, width, 3, m, prune_below=prune)

    def deep(threshold: float) -> Callable:
        return lambda root, p, e, m: dfs(root, p, e, 3, m, threshold=threshold)

    def greedy(root: Any, p: Any, e: Any, m: Any) -> SearchResult:
        return greedy_search(root, p, e, 3, m)

    return [
        ("Greedy (b=1)", hasty, greedy),
        ("BFS b=3", hasty, beam(3)),
        ("BFS b=5", hasty, beam(5)),
        ("BFS b=3, 3 samples", lambda: ValueEvaluator(hasty_label, 3), beam(3)),
        ("BFS b=3, vote, no pruning", lambda: VoteEvaluator(hasty_pick), beam(3, None)),
        ("DFS threshold 1.0", hasty, deep(1.0)),
        ("DFS threshold 0.0", hasty, deep(0.0)),
        ("Greedy, calibrated rater", lambda: ValueEvaluator(oracle_label), greedy),
    ]


def _run_strategy(name: str, make_evaluator: Callable, search: Callable) -> dict:
    """Totals for one strategy over the six puzzles, a fresh cache for each."""
    row: dict = {"strategy": name, "solved": 0, "calls": 0, "propose": 0}
    row.update(evaluate=0, hits=0)
    for nums in PUZZLES:
        evaluator = make_evaluator()
        result = search(make_root(nums), AllMovesProposer(), evaluator, CallMeter())
        row["solved"] += result.solution is not None
        row["calls"] += result.total_calls
        row["propose"] += result.calls["propose"]
        row["evaluate"] += result.calls["evaluate"]
        row["hits"] += getattr(evaluator, "hits", 0)
    return row


def compare(bfs: Callable, dfs: Callable, out: Callable[[str], Any] = print) -> list:
    """Run every strategy on the six puzzles and print one row each."""
    out("Offline comparison: 6 puzzles (5 solvable), every legal step proposed,")
    out("rule-based raters instead of a model. 'Calls' = simulated model calls.\n")
    out(
        f"{'Strategy':<27}{'Solved':>7}{'Calls':>7}{'Propose':>9}{'Evaluate':>10}"
        f"{'Cache hits':>12}{'Calls/solve':>13}"
    )
    rows = []
    for name, make_evaluator, search in _strategies(bfs, dfs):
        try:
            row = _run_strategy(name, make_evaluator, search)
        except NotImplementedError as exc:
            out(f"{name:<27}  {exc} is not finished")
            continue
        per = f"{row['calls'] / row['solved']:.1f}" if row["solved"] else "-"
        out(
            f"{name:<27}{row['solved']:>7}{row['calls']:>7}{row['propose']:>9}"
            f"{row['evaluate']:>10}{row['hits']:>12}{per:>13}"
        )
        rows.append(row)
    solved, states = 0, 0
    for nums in PUZZLES:
        found, generated = brute_force(nums)
        solved += found is not None
        states += generated
    out(f"{'Brute force, no model':<27}{solved:>7}{0:>7}  ({states:,} states in code)")
    out("\nA vote call is one call but carries up to 39 states, and it cannot prune.")
    return rows


# ---------------------------------------------------------------------------
# python3 starter.py / solution.py
# ---------------------------------------------------------------------------


def main(impl: Any) -> None:
    """The offline steps, which TODOs are done, then the live parts if possible."""
    print("We Do 1: thoughts\n")
    show_rules()
    print("\nWe Do 2: the size of the tree\n")
    show_tree_size()
    print("\nWe Do 3: greedy search\n")
    we_do_replay()
    print()
    proposer, evaluator = chapter_parts()
    root = make_root(WORKED)
    checks = [
        (
            "TODO 1",
            lambda: impl.bfs_search(root, proposer, evaluator, 1, 1, CallMeter()),
        ),
        ("TODO 2", lambda: impl.dfs_search(root, proposer, evaluator, 1, CallMeter())),
        ("TODO 3", lambda: impl.calibration_report([])),
    ]
    for name, check in checks:
        try:
            check()
            print(f"{name}: implemented (python3 test_lab.py checks it)")
        except NotImplementedError:
            print(f"{name}: not finished")
    print()
    impl.compare()

    import labkit  # pylint: disable=import-outside-toplevel,import-error

    print("\nLive parts\n")
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    if llm is None:
        print("SKIP: We Do 4 and the live ToT run need a model backend.")
        return
    impl.live_peek(llm)
    impl.live_report(llm)
    labkit.report()
