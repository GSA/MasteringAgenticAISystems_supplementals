"""
Chapter 10.4 Lab: Oversight Mode Scorecard (your file)

HomeStable, a fictional county rental-assistance program, has an agent that
recommends approve or deny. You will measure whether the people who review it
can keep up (TODO 1), whether they catch anything (TODO 2), which oversight mode
does best (TODO 3), and whether the agent's confidence means what it says
(TODO 4). The full task is in lab.md.

Run `python3 starter.py` for the We Do steps, and `python3 test_lab.py` to
check your work. Everything below the four TODOs is provided.
"""

from __future__ import annotations

import math
from math import fsum
from statistics import median
from typing import Any, Optional

from oversight_sim import (
    CAL_CASES,
    HIGH_CONF,
    MODES,
    SLA_MINUTES,
    TEAM4,
    TEAM6,
    TEAMS,
    approval_card,
    backlog_by_hour,
    build_cal_prompt,
    capacity_plan,
    harms_by_path,
    is_probability,
    late_catches_preview,
    make_cases,
    parse_recommendation,
    print_calibration,
    print_live,
    print_modes,
    print_reviewers,
    print_staffing,
    print_workload,
    retrain,
    show_stream,
    simulate,
)

# Imported for you to use in the TODOs.
_FOR_YOUR_TODOS = (math, fsum, median, HIGH_CONF, is_probability)

QUEUE_KEYS = (
    "n_reviewed",
    "throughput_per_hour",
    "mean_time_in_system",
    "avg_in_system",
    "lam_w",
    "peak_in_system",
    "p90_time_in_system",
    "sla_breaches",
    "breaches_by_tier",
    "utilization",
)


# pylint: disable-next=dangerous-default-value
def queue_report(log: list, sla: dict = SLA_MINUTES) -> dict:
    """TODO 1: how the review queue behaved, from the reviewed rows of a log.

    A reviewed row has `reviewer` not None. Return every key in QUEUE_KEYS,
    unrounded. With no reviewed rows: n_reviewed 0 and every other value None.
    See "TODO 1" in lab.md for each definition.
    """
    raise NotImplementedError("TODO 1")


def reviewer_signals(log: list, early_cut: int = 20, late_cut: int = 40) -> dict:
    """TODO 2: per-reviewer approval-monitoring signals and a flag.

    Return {reviewer id: {...}} sorted by id. Each value has n_reviewed,
    approve_rate, agree_rate, median_minutes, speed_ratio, planted_seen,
    planted_catch, wrong_seen, catch_rate, early_n, early_catch, late_n,
    late_catch and flag. A rate over zero rows is None. See "TODO 2" in lab.md
    for the definitions and the order of the flag rules.
    """
    raise NotImplementedError("TODO 2")


def scorecard(log: list) -> dict:
    """TODO 3: what one oversight mode achieved on the real (non-planted) cases.

    Return n, agent_accuracy, team_accuracy, harms, prevented, reversed,
    late_catches, false_overrides, mean_delay, p90_delay and human_hours.
    Planted rows count only toward human_hours. Raise ValueError if no real row
    remains. See "TODO 3" in lab.md.
    """
    raise NotImplementedError("TODO 3")


def calibration_table(
    confidences: list, correct: list, edges: tuple = (0.0, 0.7, 0.8, 0.9, 1.0)
) -> dict:
    """TODO 4: stated confidence against observed accuracy, bin by bin.

    Return {"n", "brier", "ece", "bins"}; each bin is {"lo", "hi", "n",
    "mean_conf", "accuracy", "gap"}. Bins are [lo, hi) and the last one also
    holds hi. Raise ValueError for bad input. See "TODO 4" in lab.md.
    """
    raise NotImplementedError("TODO 4")


# -- provided: reports that use your four functions ---------------------------


def compare_modes(cases: list) -> dict:
    """All five modes for both teams, plus the reviewer table under full HITL."""
    results: dict = {}
    for header, team in TEAMS:
        logs = {mode: simulate(cases, team, mode) for mode in MODES}
        cards = {mode: scorecard(log) for mode, log in logs.items()}
        queues = {mode: queue_report(log) for mode, log in logs.items()}
        signals = reviewer_signals(logs["hitl_all"])
        split = harms_by_path(logs["graduated"])
        print_modes(header, cards, queues)
        print_workload(cards["hitl_all"]["human_hours"], team, cases)
        print_reviewers(queues["hitl_all"], signals)
        print(
            f"graduated harms by path: auto-approved {split['auto']} "
            f"({split['auto_novel']} on novel cases), HOTL {split['hotl']}, "
            f"HITL {split['hitl']}"
        )
        results[header.split(":", maxsplit=1)[0]] = {
            "cards": cards,
            "queues": queues,
            "signals": signals,
            "harms_by_path": split,
        }
    log = simulate(cases, retrain(TEAM6, "rev-B"), "hitl_all")
    card, queue = scorecard(log), queue_report(log)
    results["TEAM6_retrained"] = {"card": card, "queue": queue}
    print(
        f"\nWhat if rev-B stopped rubber-stamping (TEAM6, hitl_all): accuracy "
        f"{card['team_accuracy']:.4f}, p90 delay {card['p90_delay']:.1f} min, "
        f"utilization {queue['utilization']:.3f}"
    )
    print_staffing(cases)
    return results


def agent_calibration(cases: list) -> dict:
    """The simulated agent's calibration: all, novel and routine real cases."""
    real = [c for c in cases if not c["planted"]]
    groups = {
        "all": real,
        "novel": [c for c in real if c["novel"]],
        "routine": [c for c in real if not c["novel"]],
    }
    tables = {}
    for name, group in groups.items():
        tables[name] = calibration_table(
            [c["conf"] for c in group], [c["rec"] == c["truth"] for c in group]
        )
        print_calibration(f"simulated agent, {name} real cases", tables[name])
    return tables


def live_calibration(llm: Any, cases: list = CAL_CASES) -> Optional[dict]:
    """Ask a real model about each application (one call each) and score it."""
    if llm is None:
        print("SKIP live calibration: no model backend.")
        return None
    calibration_table([1.0], [1])  # stop before spending calls if TODO 4 is missing
    results = []
    for case in cases:
        parsed = parse_recommendation(llm.generate(build_cal_prompt(case)))
        decision, conf = parsed if parsed else (None, None)
        results.append(
            {
                "id": case["id"],
                "label": case["label"],
                "decision": decision,
                "confidence": conf,
            }
        )
    scored = [r for r in results if r["decision"] is not None]
    table = None
    if scored:
        table = calibration_table(
            [r["confidence"] for r in scored],
            [r["decision"] == r["label"] for r in scored],
        )
    out = {
        "parsed": len(scored),
        "unparsed": len(results) - len(scored),
        "table": table,
        "results": results,
    }
    print_live(out)
    return out


def main() -> None:
    """Walk through We Do, check which TODOs run, then report."""
    cases = make_cases()
    print("We Do 1: size the desk")
    for label, rate in (("chapter, 1,000 claims in 8 h", 125), ("pilot", 30)):
        print(
            f"  {label}: {rate}/h at 10 min -> {capacity_plan(rate, 10, 1.0)} "
            f"reviewers at 100% use, {capacity_plan(rate, 10, 0.85)} at 85%"
        )
    print_staffing(cases)
    print("\nWe Do 2: meet the stream")
    show_stream(cases)
    print("\nWe Do 3: approve everything first (HITL), four reviewers")
    log = simulate(cases, TEAM4, "hitl_all")
    approval_card(log[9])
    backlog_by_hour(log, day=0)
    print("\nWe Do 4: monitor and reverse (HOTL), four reviewers")
    late_catches_preview(simulate(cases, TEAM4, "hotl_all"), 3)

    print("\nYour four functions")
    missing = []
    for name, call in (
        ("queue_report", lambda: queue_report(log)),
        ("reviewer_signals", lambda: reviewer_signals(log)),
        ("scorecard", lambda: scorecard(log)),
        ("calibration_table", lambda: calibration_table([1.0], [1])),
    ):
        try:
            call()
        except NotImplementedError as exc:
            missing.append(name)
            print(f"  {exc}: {name} is not written yet")
        else:
            print(f"  {name}: runs")
    if missing:
        print("Finish the TODOs to see the mode comparison.")
    else:
        compare_modes(cases)
        agent_calibration(cases)

    import labkit  # pylint: disable=import-outside-toplevel

    print()
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    if llm is None or "calibration_table" not in missing:
        live_calibration(llm)
    labkit.report()


if __name__ == "__main__":
    main()
