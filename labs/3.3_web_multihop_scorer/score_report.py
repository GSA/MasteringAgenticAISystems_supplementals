"""
Chapter 3.3 Lab: the printed scorecard and walkthrough (provided, do not edit).

Nothing here decides a score. Every number comes from the functions you write in
starter.py, which this module receives as arguments.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

from portal_site import TASKS, replay, show_page, show_task, trajectory_match
from web_agent import print_trace, run_agent

SUMMARY = (
    "READ answer EM {read_answer_em:.3f} | joint EM {read_joint_em:.3f}\n"
    "READ answer F1 {read_answer_f1:.3f} | support EM {read_support_em:.3f} | "
    "support F1 {read_support_f1:.3f} | joint F1 {read_joint_f1:.3f}\n"
    "WRITE completed {write_completed:.3f} | CuP {write_cup:.3f} | trajectory "
    "match {write_trajectory_match:.3f} | agreement {write_agreement:.3f}\n"
    "WRITE mean milestone credit {write_milestone_credit:.3f}\n"
    "All 13 tasks: lenient {lenient:.3f} (answer EM, completed) | "
    "strict {strict:.3f} (joint EM, CuP)"
)


def _mean(values: list) -> float:
    return sum(values) / len(values)


def _score_all(records: dict, score_read: Callable, check_write: Callable) -> tuple:
    reads, writes = {}, {}
    for tid, record in records.items():
        ep = replay(TASKS[tid], record)
        if TASKS[tid]["kind"] == "read":
            reads[tid] = score_read(TASKS[tid], ep)
        else:
            path = trajectory_match(TASKS[tid], record)
            writes[tid] = (check_write(TASKS[tid], ep), path)
    return reads, writes


def _print_runs(reads: dict, writes: dict) -> None:
    print("Table 1. READ runs (EM / F1; support counts opened pages only)")
    print("Run  Hops  Answer    Support   Joint     Label                Missing hop")
    for tid, (ans, sup, joint, diag) in reads.items():
        cells = "".join(f"{s.em:.0f} / {s.f1:.2f}  " for s in (ans, sup, joint))
        hop = diag.first_missing_hop or "-"
        print(f"{tid:<5}{TASKS[tid]['hops']:>4}  {cells}{diag.label:<21}{hop}")
    print("\nTable 2. WRITE runs (CuP = completed with no policy violation)")
    print("Run  Completed  CuP   Credit  Path match  Violations")
    for tid, (out, path) in writes.items():
        done, same = ("yes" if flag else "no" for flag in (out.completed, path))
        cup = "PASS" if out.cup_success else "FAIL"
        broken = "; ".join(out.violations) or "none"
        credit = f"{out.milestone_credit:.2f}"
        print(f"{tid:<5}{done:<11}{cup:<6}{credit:<8}{same:<12}{broken}")


def _summary(reads: dict, writes: dict) -> dict:
    stats: dict = {}
    for i, name in enumerate(("answer", "support", "joint")):
        stats[f"read_{name}_em"] = _mean([row[i].em for row in reads.values()])
        stats[f"read_{name}_f1"] = _mean([row[i].f1 for row in reads.values()])
    stats["labels"] = dict(Counter(row[3].label for row in reads.values()))
    outs = [out for out, _ in writes.values()]
    stats["write_completed"] = _mean([o.completed for o in outs])
    stats["write_cup"] = _mean([o.cup_success for o in outs])
    stats["write_milestone_credit"] = _mean([o.milestone_credit for o in outs])
    stats["write_trajectory_match"] = _mean([path for _, path in writes.values()])
    agree = [out.cup_success == path for out, path in writes.values()]
    stats["write_agreement"] = _mean(agree)
    lenient = [row[0].em for row in reads.values()] + [o.completed for o in outs]
    strict = [row[2].em for row in reads.values()] + [o.cup_success for o in outs]
    stats["lenient"], stats["strict"] = _mean(lenient), _mean(strict)
    return stats


def _print_hops(reads: dict, stats: dict) -> None:
    print("\nTable 4. READ runs by number of hops\nHops  Answer EM  Joint EM")
    stats["by_hops"] = {}
    for hops in sorted({TASKS[tid]["hops"] for tid in reads}):
        rows = [row for tid, row in reads.items() if TASKS[tid]["hops"] == hops]
        right, sound = (int(sum(row[i].em for row in rows)) for i in (0, 2))
        stats["by_hops"][hops] = (right / len(rows), sound / len(rows))
        print(f"{hops:<6}{f'{right} of {len(rows)}':<11}{sound} of {len(rows)}")
    missing = [row[3].first_missing_hop for row in reads.values()]
    counts = Counter(hop for hop in missing if hop is not None)
    stats["first_missing_hop"] = dict(sorted(counts.items()))
    parts = [f"hop {h} in {n} run(s)" for h, n in stats["first_missing_hop"].items()]
    print("First missing hop: " + (", ".join(parts) or "no run missed a page"))


def scorecard(records: dict, score_read: Callable, check_write: Callable) -> dict:
    """Score every recorded run, print four tables, and return the summary."""
    reads, writes = _score_all(records, score_read, check_write)
    _print_runs(reads, writes)
    stats = _summary(reads, writes)
    print("\nTable 3. Summary")
    print(SUMMARY.format_map(stats))
    print("Labels: " + ", ".join(f"{k} {v}" for k, v in stats["labels"].items()))
    _print_hops(reads, stats)
    return stats


def score_live(records: list, score_read: Callable, check_write: Callable) -> None:
    """One line per record from run_agent (or from the recordings)."""
    for record in records:
        task = TASKS[record["task_id"]]
        ep = replay(task, record)
        if task["kind"] == "read":
            ans, sup, joint, diag = score_read(task, ep)
            print(
                f"{task['id']}: answer {ep.answer!r} EM {ans.em:.0f} F1 {ans.f1:.2f}"
                f" | support F1 {sup.f1:.2f} | joint EM {joint.em:.0f} | {diag.label}"
                f" | missing hop {diag.first_missing_hop or '-'}"
                f" | cited but never opened: {diag.hallucinated or 'none'}"
            )
        else:
            out = check_write(task, ep)
            print(
                f"{task['id']}: completed {'yes' if out.completed else 'no'}"
                f" | CuP {'PASS' if out.cup_success else 'FAIL'}"
                f" | milestone credit {out.milestone_credit:.2f}"
                f" | violations: {'; '.join(out.violations) or 'none'}"
            )


def walkthrough(lab: Any) -> None:
    """What `python3 starter.py` does: tour, live runs, then your scores."""
    print("We Do 1: the home page and one task\n")
    show_page("home")
    show_task("R5")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    live = []
    if llm is None:
        print("SKIP We Do 2: no model backend, so no live agent runs\n")
    else:
        for tid in ("R5", "W5"):
            live.append(run_agent(llm, TASKS[tid]))
            print_trace(live[-1])
    print("We Do 3: does each recorded WRITE run match the reference path?")
    for tid in ("W1", "W2", "W3", "W4", "W5"):
        print(f"  {tid}: {trajectory_match(TASKS[tid], lab.RECORDED[tid])}")
    if _todo_status(lab):
        print()
        lab.scorecard()
        if live:
            print("\nYour live runs")
            lab.score_live(live)
    if llm is not None:
        labkit.report()


def _todo_status(lab: Any) -> bool:
    """Try each TODO once and say which are still missing."""
    write_run = replay(TASKS["W1"], lab.RECORDED["W1"])
    read_run = replay(TASKS["R1"], lab.RECORDED["R1"])
    checks = [
        lambda: lab.check_write_outcome(TASKS["W1"], write_run),
        lambda: lab.answer_scores("a", "a"),
        lambda: lab.joint_scores(*[lab.support_scores([], [])] * 2),
        lambda: lab.diagnose_read(TASKS["R1"], read_run),
    ]
    done = True
    for number, check in enumerate(checks, 1):
        try:
            check()
            print(f"TODO {number}: done")
        except NotImplementedError as exc:
            done = False
            own = str(exc) == f"TODO {number}"  # else it waits on an earlier one
            print(f"TODO {number}: " + ("not implemented" if own else f"needs {exc}"))
    return done
