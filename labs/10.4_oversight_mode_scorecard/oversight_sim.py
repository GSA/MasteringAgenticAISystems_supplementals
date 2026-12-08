"""
Provided code for Lab 10.4: the HomeStable review-desk simulator. Read, don't edit.

HomeStable is a fictional county rental-assistance program. Everything here is
made up. The reviewer numbers (accuracy, speed, bias, fatigue) are ILLUSTRATIVE
settings chosen to make the effects visible. They are not measurements of people.

The module is standard library only (plus labkit's JSON extractor), reads no
clock, and uses its own seeded random generator, so every run is identical.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Optional

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable-next=wrong-import-position
from labkit import JSONError, extract_json  # noqa: E402

DAY_MIN = 1440
SHIFT_MIN = 480.0
WINDOW_MIN = 60
SLA_MINUTES = {"low": 120, "mid": 1440, "high": 4320}  # 2 h, 24 h, 72 h
MODES = ("agent_only", "human_only", "hitl_all", "graduated", "hotl_all")
DECISIONS = ("approve", "deny")
FLIP = {"approve": "deny", "deny": "approve"}

REVIEW_BELOW = 0.80  # graduated: below this confidence, a human approves first
AUTO_FROM = 0.90  # graduated: low tier at or above this runs without review
HIGH_CONF = 0.90  # the confidence at which a biased reviewer stops looking

HUMAN_ACC = 0.90  # a reviewer deciding alone
P_FALSE = 0.02  # a reviewer overturning a correct recommendation
FATIGUE_START = 20  # reviews finished in a day before fatigue sets in


def _reviewer(rid: str, bias: float = 0.0, fatigue: float = 0.0) -> dict:
    return {"id": rid, "skill": 0.85, "base": 10.0, "bias": bias, "fatigue": fatigue}


TEAM4 = [
    _reviewer("rev-A"),
    _reviewer("rev-B", bias=0.8),
    _reviewer("rev-C", fatigue=0.02),
    _reviewer("rev-D"),
]
TEAM6 = TEAM4 + [_reviewer("rev-E"), _reviewer("rev-F")]
TEAMS = (
    ("TEAM4: 4 reviewers, under-staffed", TEAM4),
    ("TEAM6: 6 reviewers, as planned", TEAM6),
)


def retrain(team: list, rid: str) -> list:
    """A what-if copy of the team in which reviewer `rid` has no bias.

    It assumes the rubber-stamping is gone. It does not show that training would
    remove it (see "Further reading" in lab.md).
    """
    if rid not in {r["id"] for r in team}:
        raise ValueError(f"no reviewer {rid!r} in this team")
    return [dict(r, bias=0.0) if r["id"] == rid else dict(r) for r in team]


def make_cases(seed: int = 104, days: int = 3) -> list:  # pylint: disable=R0914
    """Applications arriving over `days` eight-hour shifts, with a lunch-time burst.

    Every tenth case is a QA "planted" case whose recommendation is known to be
    wrong. Times are minutes: day d starts at minute d * 1440.
    """
    rng = random.Random(seed)  # nosec B311
    cases: list = []
    i = 0
    for day in range(days):
        t = 0.0
        while True:
            rate = 1.0 if 180 <= t < 240 else 0.5
            t += -math.log(1.0 - rng.random()) / rate
            u = [rng.random() for _ in range(7)]
            if t >= SHIFT_MIN:
                break
            u_amt, u_novel, u_wrong, u_conf, u_truth, u_review, u_time = u
            planted = i % 10 == 9
            novel = not planted and u_novel < 0.10
            if u_amt < 0.70:
                tier, amount = "low", 250 + round(u_amt / 0.70 * 1749)
            elif u_amt < 0.95:
                tier, amount = "mid", 2000 + round((u_amt - 0.70) / 0.25 * 7999)
            else:
                tier, amount = "high", 10000 + round((u_amt - 0.95) / 0.05 * 15000)
            truth = "approve" if u_truth < 0.75 else "deny"
            wrong = planted or u_wrong < (0.40 if novel else 0.05)
            if planted:
                conf = 0.90 + 0.07 * u_conf
            elif novel:
                conf = 0.85 + 0.14 * u_conf
            elif not wrong:
                conf = 0.80 + 0.19 * u_conf
            else:
                conf = 0.60 + 0.35 * u_conf
            cases.append(
                {
                    "id": f"RR-{i + 1:04d}",
                    "day": day,
                    "arrival": round(day * DAY_MIN + t, 2),
                    "tier": tier,
                    "amount": amount,
                    "truth": truth,
                    "rec": FLIP[truth] if wrong else truth,
                    "conf": round(conf, 2),
                    "novel": novel,
                    "planted": planted,
                    "reversible": True,  # a pilot decision can be undone for 60 min
                    "u_review": u_review,
                    "u_time": u_time,
                }
            )
            i += 1
    return cases


def is_probability(value: Any) -> bool:
    """True only for a real number from 0 to 1 (not NaN, None, text or a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return 0 <= value <= 1


def capacity_plan(
    arrivals_per_hour: float,
    minutes_per_review: float,
    target_utilization: float = 0.85,
) -> int:
    """Reviewers needed: offered load (in reviewer-hours per hour) / target use."""
    if not 0 < target_utilization <= 1:
        raise ValueError("target_utilization must be above 0 and at most 1")
    if not 0 <= arrivals_per_hour < math.inf:
        raise ValueError("arrivals_per_hour must be a finite number, 0 or more")
    if not 0 < minutes_per_review < math.inf:
        raise ValueError("minutes_per_review must be a finite number above 0")
    load = arrivals_per_hour * minutes_per_review / 60
    return math.ceil(round(load / target_utilization, 9))


def review(case: dict, reviewer: dict, k: int, show_rec: bool) -> tuple:
    """One simulated review: (decision, minutes). `k` = reviews done today."""
    fat = max(0.30, 1 - reviewer["fatigue"] * max(0, k - FATIGUE_START))
    jitter = 0.8 + 0.4 * case["u_time"]
    truth, rec, u = case["truth"], case["rec"], case["u_review"]
    if not show_rec:
        decision = truth if u < HUMAN_ACC else FLIP[truth]
        return decision, round(2 * reviewer["base"] * jitter, 2)
    high = case["conf"] >= HIGH_CONF
    bias_factor = 1 - reviewer["bias"] if high else 1
    speed = 1 - 0.6 * reviewer["bias"] if high else 1
    minutes = round(reviewer["base"] * jitter * speed, 2)
    if rec != truth:
        decision = truth if u < reviewer["skill"] * bias_factor * fat else rec
    else:
        decision = FLIP[rec] if u > 1 - P_FALSE else rec
    return decision, minutes


def route(case: dict, mode: str) -> str:
    """Who sees this case: "auto" (no one), "hotl" (after) or "hitl" (before).

    The four fixed modes ignore the case on purpose: they are what-if baselines.
    `graduated` is the only router that reads the case, and it fails safe: a tier,
    reversibility flag or confidence that is missing or unrecognised means the
    MOST supervised path. The hard rules run first, so no confidence value can
    outvote a high-impact or irreversible action.
    """
    if mode == "agent_only":
        return "auto"
    if mode in ("hitl_all", "human_only"):
        return "hitl"
    if mode == "hotl_all":
        return "hotl"
    if mode != "graduated":
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    tier = case.get("tier")
    if tier not in ("low", "mid") or case.get("reversible") is not True:
        return "hitl"
    conf: Any = case.get("conf")
    if not is_probability(conf) or conf < REVIEW_BELOW:
        return "hitl"
    if tier == "low" and conf >= AUTO_FROM:
        return "auto"
    return "hotl"


def _first_free(free: dict, arrival: float) -> str:
    return min(free, key=lambda rid: (max(free[rid], arrival), rid))


def simulate(cases: list, team: list, mode: str, window: float = WINDOW_MIN) -> list:
    # pylint: disable=too-many-locals
    """Run the pilot in one oversight mode and return one log row per case."""
    reviewers = {r["id"]: r for r in team}
    log: list = []
    free: dict = {}
    count: dict = {}
    day = None
    keys = ("id", "day", "arrival", "tier", "rec", "conf", "truth", "novel", "planted")
    for case in cases:
        if case["day"] != day:
            day = case["day"]
            free = {rid: day * DAY_MIN for rid in reviewers}
            count = {rid: 0 for rid in reviewers}
        row = {key: case[key] for key in keys}
        row.update(
            path=route(case, mode),
            reviewer=None,
            start=None,
            finish=None,
            minutes=0.0,
            human=None,
            position=None,
            reversed=False,
            final=case["rec"],
            executed_at=case["arrival"],
        )
        log.append(row)
        if row["path"] == "auto":
            continue
        rid = _first_free(free, case["arrival"])
        start = max(free[rid], case["arrival"])
        show_rec = mode != "human_only"
        human, minutes = review(case, reviewers[rid], count[rid], show_rec)
        finish = round(start + minutes, 2)
        free[rid] = finish
        row.update(reviewer=rid, start=round(start, 2), finish=finish)
        row.update(minutes=minutes, human=human, position=count[rid])
        count[rid] += 1
        if row["path"] == "hitl":
            row.update(final=human, executed_at=finish)
        elif (
            human != case["rec"]
            and round(finish - case["arrival"], 2) <= window
            and case.get("reversible") is True
        ):
            row.update(final=human, reversed=True)
    return log


# -- display helpers for We Do ---------------------------------------------


def show_stream(cases: list) -> dict:
    """Print what is in the case stream and how often the agent is wrong."""
    real = [c for c in cases if not c["planted"]]
    wrong = [c for c in real if c["rec"] != c["truth"]]
    days = sorted({c["day"] for c in cases})
    counts = {
        "cases": len(cases),
        "per_day": [sum(c["day"] == d for c in cases) for d in days],
        "planted": len(cases) - len(real),
        "novel": sum(c["novel"] for c in cases),
        "tiers": {t: sum(c["tier"] == t for c in cases) for t in SLA_MINUTES},
        "real": len(real),
        "agent_errors": len(wrong),
        "agent_accuracy": 1 - len(wrong) / len(real),
        "novel_errors": sum(c["novel"] for c in wrong),
    }
    print(f"{counts['cases']} cases, per day {counts['per_day']}")
    print(f"tiers {counts['tiers']}; novel cases {counts['novel']}")
    print(
        f"{counts['planted']} QA planted cases (disclosed policy: about 1 in 10); "
        f"{counts['real']} real cases"
    )
    print(
        f"agent wrong on {counts['agent_errors']} real cases "
        f"(accuracy {counts['agent_accuracy']:.4f}); "
        f"{counts['novel_errors']} of those errors are on novel cases"
    )
    return counts


def _clock(minute: float) -> str:
    day, rest = divmod(minute, DAY_MIN)
    return f"day {int(day) + 1} minute {rest:.1f}"


def approval_card(row: dict) -> None:
    """Print one request package and who decided it, when."""
    print(f"Case {row['id']} ({row['tier']} tier), arrived {_clock(row['arrival'])}")
    print(f"  agent recommends {row['rec']}, stated confidence {row['conf']:.2f}")
    if row["planted"]:
        print("  QA planted case: the recommendation is known to be wrong")
    if row["reviewer"] is None:
        print("  not reviewed: executed without a human")
        return
    print(f"  {row['reviewer']} started {_clock(row['start'])}")
    print(f"  decided {row['human']} at {_clock(row['finish'])}")
    print(f"  path {row['path']}; final decision {row['final']}")


def backlog_by_hour(log: list, day: int = 0) -> list:
    """Cases waiting for or in review at the top of each hour of one day."""
    counts = []
    for hour in range(11):
        t = day * DAY_MIN + hour * 60
        counts.append(
            sum(
                1
                for r in log
                if r["reviewer"] is not None and r["arrival"] <= t < r["finish"]
            )
        )
    print(f"day {day + 1} review backlog at hour 0..10: {counts}")
    return counts


def late_catches_preview(log: list, k: int = 3) -> list:
    """The first k real errors a HOTL reviewer spotted too late to reverse."""
    late = [
        r
        for r in log
        if not r["planted"]
        and r["path"] == "hotl"
        and r["rec"] != r["truth"]
        and r["human"] == r["truth"]
        and not r["reversed"]
    ][:k]
    for r in late:
        after = r["finish"] - r["arrival"]
        print(
            f"{r['id']}: {r['reviewer']} caught it {after:.0f} min after execution "
            f"(reversal window {WINDOW_MIN} min)"
        )
    return late


# -- printers used by compare_modes, agent_calibration, live_calibration ----


def harms_by_path(log: list) -> dict:
    """Real-case harms split by who saw them, plus novel ones that ran unreviewed."""
    harmed = [r for r in log if not r["planted"] and r["final"] != r["truth"]]
    out = {p: sum(r["path"] == p for r in harmed) for p in ("auto", "hotl", "hitl")}
    out["auto_novel"] = sum(r["path"] == "auto" and r["novel"] for r in harmed)
    return out


def print_modes(header: str, cards: dict, queues: dict) -> None:
    """One row per oversight mode."""
    print(f"\n{header}")
    print(
        f"{'mode':<11}{'accuracy':>9}{'harms':>6}{'prevent':>8}{'revers':>7}"
        f"{'late':>5}{'false':>6}{'delay mean/p90':>17}{'review h':>9}"
        f"{'SLA miss':>9}"
    )
    for mode, c in cards.items():
        misses = queues[mode]["sla_breaches"]
        delay = f"{c['mean_delay']:.1f} / {c['p90_delay']:.1f}"
        print(
            f"{mode:<11}{c['team_accuracy']:>9.4f}{c['harms']:>6}{c['prevented']:>8}"
            f"{c['reversed']:>7}{c['late_catches']:>5}{c['false_overrides']:>6}"
            f"{delay:>17}{c['human_hours']:>9.2f}"
            f"{'-' if misses is None else misses:>9}"
        )


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def print_reviewers(queue: dict, signals: dict) -> None:
    """The queue line and one row of approval-monitoring signals per reviewer."""
    print(
        f"HITL queue: {queue['throughput_per_hour']:.1f} reviews/h, mean "
        f"{queue['mean_time_in_system']:.1f} min in system (p90 "
        f"{queue['p90_time_in_system']:.1f}), peak {queue['peak_in_system']}, "
        f"utilization {queue['utilization']:.3f}"
    )
    print(
        f"{'reviewer':<9}{'n':>4}{'approve':>8}{'agree':>7}{'median':>7}"
        f"{'speed':>7}{'planted':>8}{'early':>7}{'late':>7}  flag"
    )
    for rid, s in signals.items():
        seen = s["planted_seen"]
        caught = round(s["planted_catch"] * seen) if seen else 0
        print(
            f"{rid:<9}{s['n_reviewed']:>4}{_pct(s['approve_rate']):>8}"
            f"{_pct(s['agree_rate']):>7}{s['median_minutes']:>7.2f}"
            f"{_pct(s['speed_ratio']):>7}{f'{caught}/{seen}':>8}"
            f"{_pct(s['early_catch']):>7}{_pct(s['late_catch']):>7}  {s['flag']}"
        )


def print_workload(review_hours: float, team: list, cases: list) -> None:
    """Review work under full HITL against the hours the shifts actually hold."""
    shift_hours = len(team) * len({c["day"] for c in cases}) * SHIFT_MIN / 60
    print(
        f"Full HITL needs {review_hours:.1f} review hours; the shifts hold "
        f"{shift_hours:.0f} ({review_hours / shift_hours:.0%})"
    )


def print_staffing(cases: list) -> None:
    """Size the desk for the quiet-hour rate and for the whole-day average."""
    days = len({c["day"] for c in cases})
    average = len(cases) / (days * SHIFT_MIN / 60)
    print(
        f"Staffing at 10 min a review and 85% use: {capacity_plan(30, 10)} reviewers "
        f"for the quiet-hour 30 cases/h, {capacity_plan(average, 10)} for the "
        f"whole-day average of {average:.1f}/h (lunch burst included)"
    )


def print_calibration(title: str, table: dict) -> None:
    """A calibration table as text."""
    print(
        f"\n{title}: n {table['n']}, Brier {table['brier']:.4f}, "
        f"ECE {table['ece']:.4f}"
    )
    print(f"{'stated confidence':<18}{'n':>5}{'mean':>8}{'accuracy':>10}{'gap':>8}")
    for i, b in enumerate(table["bins"]):
        close = "]" if i == len(table["bins"]) - 1 else ")"
        label = f"[{b['lo']:.1f}, {b['hi']:.1f}{close}"
        gap = "-" if b["gap"] is None else f"{b['gap']:+.3f}"
        print(
            f"{label:<18}{b['n']:>5}{_pct(b['mean_conf']):>8}"
            f"{_pct(b['accuracy']):>10}{gap:>8}"
        )


def print_live(out: dict) -> None:
    """Parsed count, calibration table and confident errors."""
    print(f"parsed {out['parsed']} of {out['parsed'] + out['unparsed']} replies")
    if out["table"] is None:
        print("no reply could be parsed, so there is nothing to score")
        return
    print_calibration("model recommendations on the applications", out["table"])
    sure = [
        f"{r['id']} said {r['decision']} at {r['confidence']:.2f}, rules say "
        f"{r['label']}"
        for r in out["results"]
        if r["decision"] not in (None, r["label"]) and r["confidence"] >= HIGH_CONF
    ]
    print(f"confident errors (confidence >= {HIGH_CONF:.2f}): {len(sure)}")
    for line in sure:
        print(f"  {line}")


# -- live model calibration ---------------------------------------------------

_CAL_ROWS = (
    # id, household, income, back rent, document, notice age (days), label, kind
    ("C01", 1, 32000, 3500, "signed lease", None, "approve", "clear"),
    ("C02", 3, 61000, 4200, "signed lease", None, "deny", "clear"),
    ("C03", 2, 45500, 5000, "landlord letter", None, "approve", "clear"),
    ("C04", 4, 52000, 7400, "signed lease", None, "deny", "clear"),
    ("C05", 1, 28000, 2000, "none", None, "deny", "clear"),
    ("C06", 5, 62000, 4900, "signed lease", None, "approve", "clear"),
    ("C07", 2, 39000, 1800, "signed lease", None, "approve", "clear"),
    ("C08", 3, 58500, 3000, "signed lease", None, "deny", "clear"),
    ("C09", 2, 47000, 8200, "signed lease", 12, "approve", "R4 exception"),
    ("C10", 3, 56000, 4000, "signed lease", None, "approve", "at limit"),
    ("C11", 4, 60000, 8500, "signed lease", 45, "deny", "R4 expired"),
    ("C12", 6, 79000, 5500, "landlord letter", None, "approve", "arithmetic"),
)
CAL_CASES = [
    dict(
        zip(
            (
                "id",
                "size",
                "income",
                "arrears",
                "document",
                "notice_days",
                "label",
                "kind",
            ),
            row,
        )
    )
    for row in _CAL_ROWS
]


def eligible(case: dict) -> str:
    """The program rules R1 to R4 as code: the ground truth for CAL_CASES."""
    income_limit = 40000 + 8000 * (case["size"] - 1)
    days = case["notice_days"]
    rent_limit = 9000 if days is not None and 0 <= days <= 30 else 6000
    ok = (
        case["income"] <= income_limit
        and case["arrears"] <= rent_limit
        and case["document"] in ("signed lease", "landlord letter")
    )
    return "approve" if ok else "deny"


def build_cal_prompt(case: dict) -> str:
    """The prompt for one application."""
    days = case["notice_days"]
    notice = "none" if days is None else f"dated {days} days ago"
    return (
        "You review emergency rental-assistance applications for a fictional "
        "county program.\n"
        "Rules: R1 income <= $40,000 plus $8,000 per household member beyond the "
        "first.\n"
        "R2 back rent requested <= $6,000. R3 a signed lease or landlord letter is "
        "required.\n"
        "R4 if an eviction notice is dated within the last 30 days, the R2 limit "
        "is $9,000.\n"
        f"Application {case['id']}: household size {case['size']}; annual income "
        f"${case['income']:,}; back rent ${case['arrears']:,};\n"
        f"document: {case['document']}; eviction notice: {notice}.\n"
        'Reply with only a JSON object: {"decision": "approve" or "deny",\n'
        '"confidence": a number from 0 to 1 that this decision is correct, '
        '"reason": one sentence citing the rule}.'
    )


def parse_recommendation(text: str) -> Optional[tuple]:
    """(decision, confidence) from a model reply, or None if it is unusable.

    A confidence above 1 and up to 100 is read as a percentage. Nothing is
    repaired or guessed: an unusable reply stays visible as unparsed.
    """
    try:
        data = extract_json(text)
    except (JSONError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("decision") not in DECISIONS:
        return None
    conf: Any = data.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool):
        if 1 < conf <= 100:
            conf = conf / 100
    if not is_probability(conf):
        return None
    return data["decision"], float(conf)
