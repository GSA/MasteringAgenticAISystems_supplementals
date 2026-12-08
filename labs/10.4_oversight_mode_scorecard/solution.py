"""
Chapter 10.4 Lab: Oversight Mode Scorecard (reference solution)

HomeStable, a fictional county rental-assistance program, has an agent that
recommends approve or deny. This module measures whether the people who review
it can keep up (queue_report), whether they catch anything (reviewer_signals),
which oversight mode does best (scorecard), and whether the agent's confidence
means what it says (calibration_table).

Run `python3 solution.py` to walk through the lab.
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


# pylint: disable-next=dangerous-default-value,too-many-locals
def queue_report(log: list, sla: dict = SLA_MINUTES) -> dict:
    """TODO 1: how the review queue behaved, from the reviewed rows of a log."""
    rows = [r for r in log if r["reviewer"] is not None]
    if not rows:
        return {**dict.fromkeys(QUEUE_KEYS), "n_reviewed": 0}
    span, area, peak = 0.0, 0.0, 0
    for day in sorted({r["day"] for r in rows}):
        today = [r for r in rows if r["day"] == day]
        events = sorted(
            [(r["arrival"], 1) for r in today] + [(r["finish"], -1) for r in today]
        )
        first = last = events[0][0]
        in_system = 0
        for time, delta in events:
            area += in_system * (time - last)
            last = time
            in_system += delta
            peak = max(peak, in_system)
        span += last - first
    waits = sorted(r["finish"] - r["arrival"] for r in rows)
    rate = len(rows) / span
    mean_wait = fsum(waits) / len(rows)
    breaches = dict.fromkeys(sla, 0)
    for r in rows:
        # The clock has two decimals: round so float noise cannot make a breach.
        breaches[r["tier"]] += round(r["finish"] - r["arrival"], 2) > sla[r["tier"]]
    reviewers = len({r["reviewer"] for r in rows})
    return {
        "n_reviewed": len(rows),
        "throughput_per_hour": rate * 60,
        "mean_time_in_system": mean_wait,
        "avg_in_system": area / span,
        "lam_w": rate * mean_wait,
        "peak_in_system": peak,
        "p90_time_in_system": waits[math.ceil(9 * len(waits) / 10) - 1],
        "sla_breaches": sum(breaches.values()),
        "breaches_by_tier": breaches,
        "utilization": fsum(r["minutes"] for r in rows) / (reviewers * span),
    }


def _catch_rate(rows: list) -> Optional[float]:
    """Share of rows where the reviewer changed the agent's answer."""
    return sum(r["human"] != r["rec"] for r in rows) / len(rows) if rows else None


def _flag(s: dict) -> str:
    if s["planted_seen"] < 5 or s["wrong_seen"] < 8 or s["speed_ratio"] is None:
        return "insufficient_data"
    if s["planted_catch"] < 0.5 and round(s["speed_ratio"], 9) < 0.7:
        return "automation_bias"
    if (
        s["early_n"] >= 5
        and s["late_n"] >= 5
        and round(s["early_catch"] - s["late_catch"], 9) >= 0.30
    ):
        return "fatigue"
    if s["planted_catch"] < 0.5:
        return "low_catch"
    return "ok"


def reviewer_signals(log: list, early_cut: int = 20, late_cut: int = 40) -> dict:
    """TODO 2: per-reviewer approval-monitoring signals and a flag."""
    reviewed = [r for r in log if r["reviewer"] is not None]
    team_high = [r["minutes"] for r in reviewed if r["conf"] >= HIGH_CONF]
    out = {}
    for rid in sorted({r["reviewer"] for r in reviewed}):
        rows = [r for r in reviewed if r["reviewer"] == rid]
        wrong = [r for r in rows if r["rec"] != r["truth"]]
        planted = [r for r in rows if r["planted"]]
        early = [r for r in wrong if r["position"] < early_cut]
        late = [r for r in wrong if r["position"] >= late_cut]
        high = [r["minutes"] for r in rows if r["conf"] >= HIGH_CONF]
        signals = {
            "n_reviewed": len(rows),
            "approve_rate": sum(r["human"] == "approve" for r in rows) / len(rows),
            "agree_rate": sum(r["human"] == r["rec"] for r in rows) / len(rows),
            "median_minutes": median(r["minutes"] for r in rows),
            "speed_ratio": median(high) / median(team_high) if high else None,
            "planted_seen": len(planted),
            "planted_catch": _catch_rate(planted),
            "wrong_seen": len(wrong),
            "catch_rate": _catch_rate(wrong),
            "early_n": len(early),
            "early_catch": _catch_rate(early),
            "late_n": len(late),
            "late_catch": _catch_rate(late),
        }
        signals["flag"] = _flag(signals)
        out[rid] = signals
    return out


def scorecard(log: list) -> dict:
    """TODO 3: what one oversight mode achieved on the real (non-planted) cases."""
    real = [r for r in log if not r["planted"]]
    if not real:
        raise ValueError("no real (non-planted) rows to score")
    n = len(real)
    wrong = [r for r in real if r["rec"] != r["truth"]]
    harms = sum(r["final"] != r["truth"] for r in real)
    delays = sorted(r["executed_at"] - r["arrival"] for r in real)
    return {
        "n": n,
        "agent_accuracy": (n - len(wrong)) / n,
        "team_accuracy": (n - harms) / n,
        "harms": harms,
        "prevented": sum(
            r["path"] == "hitl" and r["final"] == r["truth"] for r in wrong
        ),
        "reversed": sum(r["reversed"] for r in wrong),
        "late_catches": sum(
            r["path"] == "hotl" and r["human"] == r["truth"] and not r["reversed"]
            for r in wrong
        ),
        "false_overrides": sum(
            r["human"] is not None and r["rec"] == r["truth"] != r["human"]
            for r in real
        ),
        "mean_delay": fsum(delays) / n,
        "p90_delay": delays[math.ceil(9 * n / 10) - 1],
        "human_hours": fsum(r["minutes"] for r in log) / 60,
    }


def calibration_table(
    confidences: list, correct: list, edges: tuple = (0.0, 0.7, 0.8, 0.9, 1.0)
) -> dict:
    """TODO 4: stated confidence against observed accuracy, bin by bin."""
    if len(confidences) != len(correct) or not confidences:
        raise ValueError("need two non-empty lists of the same length")
    if not all(is_probability(c) for c in confidences):
        raise ValueError("every confidence must be a number from 0 to 1")
    if not all(y in (0, 1) for y in correct):
        raise ValueError("every `correct` value must be 0, 1, False or True")
    n = len(confidences)
    pairs = list(zip(confidences, correct))
    bins = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        last = i == len(edges) - 2
        inside = [(c, y) for c, y in pairs if lo <= c < hi or (last and c == hi)]
        row: dict = {"lo": lo, "hi": hi, "n": len(inside)}
        row.update(mean_conf=None, accuracy=None, gap=None)
        if inside:
            mean_conf = fsum(c for c, _ in inside) / len(inside)
            accuracy = sum(y for _, y in inside) / len(inside)
            row.update(mean_conf=mean_conf, accuracy=accuracy)
            row["gap"] = mean_conf - accuracy
        bins.append(row)
    return {
        "n": n,
        "brier": fsum((c - y) ** 2 for c, y in pairs) / n,
        "ece": fsum(b["n"] / n * abs(b["gap"]) for b in bins if b["n"]),
        "bins": bins,
    }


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
