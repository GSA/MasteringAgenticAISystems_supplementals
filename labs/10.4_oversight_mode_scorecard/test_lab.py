"""
Chapter 10.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 35 tests. The ten TestGuided tests check the provided code and pass
before you change anything. Every other test is named after the TODO it checks.
Layer 2 adds three TestLive tests that share one pass over 12 applications (12
model calls, no cache); without --live, or without a model backend, they are
reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check.
# pylint: disable=missing-function-docstring
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import oversight_sim as sim  # noqa: E402

mod = load_impl()
CASES = sim.make_cases()
REAL = [c for c in CASES if not c["planted"]]
RANK = {"auto": 0, "hotl": 1, "hitl": 2}  # higher = more supervised

with open(os.path.join(HERE, "fixtures", "cal_replies.json"), encoding="utf-8") as f:
    REPLIES = [item["reply"] for item in json.load(f)["replies"]]


def quietly(function, *args):
    """Call a function that prints, without its output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def run(team, mode):
    """A fresh simulated log."""
    return sim.simulate(CASES, team, mode)


def row(**changes):
    """A hand-made log row; override what the test cares about."""
    base = {
        "day": 0,
        "tier": "low",
        "arrival": 0.0,
        "start": 0.0,
        "finish": 10.0,
        "minutes": 10.0,
        "executed_at": 0.0,
        "conf": 0.95,
        "rec": "approve",
        "truth": "approve",
        "human": "approve",
        "final": "approve",
        "path": "hitl",
        "reviewer": "r1",
        "position": 0,
        "planted": False,
        "novel": False,
        "reversed": False,
    }
    base.update(changes)
    return base


def reviews(  # pylint: disable=too-many-locals
    planted=(5, 5),
    early=(0, 0),
    middle=(3, 3),
    late=(0, 0),
    minutes=10.0,
    conf=0.95,
    positions=(0, 25, 40),
):
    """A log for reviewer "t" plus a large, ordinary reference reviewer.

    planted, early, middle and late are (caught, seen) counts of wrong
    recommendations. Planted rows sit mid-day so they do not move early/late.
    `minutes` is what "t" spends; the team median stays at 10.
    """
    early_at, middle_at, late_at = positions
    log = [row(reviewer="ref") for _ in range(200)]
    groups = (
        (planted, middle_at, True),
        (early, early_at, False),
        (middle, middle_at, False),
        (late, late_at, False),
    )
    for (caught, seen), position, is_planted in groups:
        for i in range(seen):
            log.append(
                row(
                    reviewer="t",
                    position=position,
                    planted=is_planted,
                    rec="deny",
                    human="approve" if i < caught else "deny",
                    minutes=minutes,
                    conf=conf,
                )
            )
    return log


def flag(**kwargs):
    return mod.reviewer_signals(reviews(**kwargs))["t"]["flag"]


class TestGuided(unittest.TestCase):
    """The provided simulator and helpers. These pass from the start."""

    def test_stream_counts_and_first_cases(self):
        first = CASES[0]
        self.assertEqual(
            (first["id"], first["arrival"], first["tier"], first["amount"]),
            ("RR-0001", 6.44, "mid", 7499),
        )
        self.assertEqual(next(c["id"] for c in CASES if c["planted"]), "RR-0010")
        self.assertEqual(len(CASES), 800)
        self.assertEqual(
            [sum(c["day"] == d for c in CASES) for d in range(3)], [242, 287, 271]
        )
        self.assertEqual(sum(c["planted"] for c in CASES), 80)
        self.assertEqual(sum(c["novel"] for c in CASES), 74)
        self.assertEqual(
            [sum(c["tier"] == t for c in CASES) for t in ("low", "mid", "high")],
            [569, 195, 36],
        )
        wrong = [c for c in REAL if c["rec"] != c["truth"]]
        self.assertEqual((len(REAL), len(wrong)), (720, 64))
        self.assertEqual(sum(c["novel"] for c in wrong), 30)

    def test_capacity_plan(self):
        self.assertEqual(sim.capacity_plan(125, 10, 1.0), 21)
        self.assertEqual(sim.capacity_plan(125, 10, 0.85), 25)
        self.assertEqual(sim.capacity_plan(30, 10, 0.85), 6)
        self.assertEqual(sim.capacity_plan(30, 10, 1.0), 5)  # exactly 5.0
        self.assertEqual(sim.capacity_plan(30.01, 10, 1.0), 6)
        nan, inf = float("nan"), float("inf")
        for bad in (
            (30, 10, 0),
            (30, 10, 1.2),
            (30, 10, 1.000001),
            (30, 10, nan),
            (nan, 10, 0.85),
            (inf, 10, 0.85),
            (-1, 10, 0.85),
            (30, 0, 0.85),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                sim.capacity_plan(*bad)

    def test_simulate_invariants(self):
        for r in run(sim.TEAM4, "hitl_all"):
            self.assertEqual(r["executed_at"], r["finish"])
            self.assertEqual(r["final"], r["human"])
        hotl = run(sim.TEAM4, "hotl_all")
        self.assertTrue(all(r["executed_at"] == r["arrival"] for r in hotl))
        busy = {}
        for r in sorted(hotl, key=lambda r: r["start"]):
            self.assertGreaterEqual(r["start"], busy.get(r["reviewer"], 0) - 1e-9)
            self.assertGreaterEqual(r["start"], r["arrival"] - 1e-9)
            busy[r["reviewer"]] = r["finish"]

    def test_we_do_numbers(self):
        log = run(sim.TEAM4, "hitl_all")
        self.assertEqual(
            quietly(sim.backlog_by_hour, log, 0),
            [0, 6, 7, 7, 30, 27, 28, 31, 38, 10, 0],
        )
        late = quietly(sim.late_catches_preview, run(sim.TEAM4, "hotl_all"), 3)
        self.assertEqual([r["id"] for r in late], ["RR-0137", "RR-0147", "RR-0149"])

    def test_graduated_route_thresholds_are_exact(self):
        expected = {
            ("low", 0.79): "hitl",
            ("low", 0.80): "hotl",
            ("low", 0.89): "hotl",
            ("low", 0.90): "auto",
            ("mid", 0.79): "hitl",
            ("mid", 0.80): "hotl",
            ("mid", 1.0): "hotl",
            ("high", 1.0): "hitl",
        }
        for (tier, conf), who in expected.items():
            case = {"tier": tier, "conf": conf, "reversible": True}
            self.assertEqual(sim.route(case, "graduated"), who, f"{tier} {conf}")

    def test_graduated_route_fails_safe(self):
        safe = {"tier": "low", "conf": 0.99, "reversible": True}
        self.assertEqual(sim.route(safe, "graduated"), "auto")
        for key, bad_values in (
            ("tier", (None, "", "LOW", "critical", 1)),
            ("reversible", (None, False, "yes", 1)),
            (
                "conf",
                (None, float("nan"), float("inf"), -float("inf"), "0.99", True)
                + (1.01, -0.1, 99, 10**400),
            ),
        ):
            for bad in bad_values:
                case = dict(safe, **{key: bad})
                self.assertEqual(sim.route(case, "graduated"), "hitl", f"{key}={bad!r}")
            missing = {k: v for k, v in safe.items() if k != key}
            self.assertEqual(sim.route(missing, "graduated"), "hitl", f"no {key}")
        with self.assertRaises(ValueError):
            sim.route(safe, "gradual")

    def test_more_risk_never_means_less_oversight(self):
        def rank(tier, pct, reversible=True):
            case = {"tier": tier, "conf": pct / 100, "reversible": reversible}
            return RANK[sim.route(case, "graduated")]

        for pct in range(101):
            self.assertLessEqual(rank("low", pct), rank("mid", pct))
            self.assertLessEqual(rank("mid", pct), rank("high", pct))
            for tier in ("low", "mid", "high"):
                self.assertLessEqual(rank(tier, pct), rank(tier, pct, False))
                if pct:  # less confidence is more risk
                    self.assertLessEqual(rank(tier, pct), rank(tier, pct - 1))

    def test_hotl_reversal_window_is_exact(self):
        case = {
            "id": "RR-X",
            "day": 0,
            "arrival": 4.01,  # 64.01 - 4.01 is a hair over 60 in floating point
            "tier": "low",
            "rec": "approve",
            "truth": "deny",
            "conf": 0.5,
            "novel": False,
            "planted": False,
            "reversible": True,
            "u_review": 0.0,
            "u_time": 0.5,
        }
        reviewer = {"id": "r", "skill": 0.85, "bias": 0.0, "fatigue": 0.0}
        on_time = sim.simulate([case], [dict(reviewer, base=60.0)], "hotl_all")[0]
        self.assertEqual((on_time["reversed"], on_time["final"]), (True, "deny"))
        late = sim.simulate([case], [dict(reviewer, base=60.01)], "hotl_all")[0]
        self.assertEqual((late["reversed"], late["final"]), (False, "approve"))
        stuck = sim.simulate(
            [dict(case, reversible=False)], [dict(reviewer, base=60.0)], "hotl_all"
        )[0]
        self.assertEqual((stuck["reversed"], stuck["final"]), (False, "approve"))

    def test_parse_recommendation_limits(self):
        def parse(confidence, decision='"deny"'):
            return sim.parse_recommendation(
                f'{{"decision": {decision}, "confidence": {confidence}}}'
            )

        self.assertEqual(parse("0.5"), ("deny", 0.5))
        self.assertEqual(parse("1"), ("deny", 1.0))
        self.assertEqual(parse("93"), ("deny", 0.93))
        self.assertEqual(parse("100"), ("deny", 1.0))
        for bad in ("100.1", "-0.1", "NaN", "Infinity", "true", '"0.9"', "null"):
            self.assertIsNone(parse(bad), bad)
        self.assertIsNone(parse("0.9", '"maybe"'))
        self.assertIsNone(parse("0.9", '["deny"]'))
        self.assertIsNone(sim.parse_recommendation("approve, I am sure"))
        self.assertIsNone(sim.parse_recommendation('["approve", 0.9]'))
        self.assertIsNone(sim.parse_recommendation('{"decision": "approve"}'))

    def test_rules_reproduce_every_label(self):
        self.assertEqual(len(sim.CAL_CASES), 12)
        for case in sim.CAL_CASES:
            self.assertEqual(sim.eligible(case), case["label"], case["id"])
        notice = sim.CAL_CASES[8]  # C09: needs the R4 exception
        self.assertEqual(sim.eligible(dict(notice, notice_days=30)), "approve")
        self.assertEqual(sim.eligible(dict(notice, notice_days=31)), "deny")
        self.assertEqual(sim.eligible(dict(notice, arrears=9000)), "approve")
        self.assertEqual(sim.eligible(dict(notice, arrears=9001)), "deny")
        plain = sim.CAL_CASES[9]  # C10: income exactly at the limit
        self.assertEqual(sim.eligible(dict(plain, arrears=6000)), "approve")
        self.assertEqual(sim.eligible(dict(plain, arrears=6001)), "deny")
        self.assertEqual(sim.eligible(dict(plain, income=56001)), "deny")


class TestTodo1QueueReport(unittest.TestCase):
    """TODO 1: queue_report."""

    def test_todo1_team4_hitl(self):
        q = mod.queue_report(run(sim.TEAM4, "hitl_all"))
        self.assertEqual(q["n_reviewed"], 800)
        self.assertAlmostEqual(q["throughput_per_hour"], 25.942, delta=0.001)
        self.assertAlmostEqual(q["mean_time_in_system"], 87.039, delta=0.01)
        self.assertAlmostEqual(q["avg_in_system"], 37.633, delta=0.001)
        self.assertEqual(q["peak_in_system"], 91)
        self.assertAlmostEqual(q["p90_time_in_system"], 194.98, delta=0.01)
        self.assertEqual(q["sla_breaches"], 177)
        self.assertEqual(sum(q["breaches_by_tier"].values()), 177)
        self.assertEqual(set(q["breaches_by_tier"]), {"low", "mid", "high"})
        self.assertAlmostEqual(q["utilization"], 0.988, delta=0.001)

    def test_todo1_littles_law_holds(self):
        for team, mode, load in (
            (sim.TEAM4, "hitl_all", 37.633),
            (sim.TEAM6, "graduated", 3.183),
        ):
            q = mod.queue_report(run(team, mode))
            self.assertAlmostEqual(q["avg_in_system"], q["lam_w"], delta=1e-6)
            self.assertAlmostEqual(q["avg_in_system"], load, delta=0.001)

    def test_todo1_hand_log(self):
        log = [
            row(arrival=0.0, finish=10.0, minutes=10.0, reviewer="r1"),
            row(arrival=2.0, finish=6.0, minutes=4.0, reviewer="r2"),
            row(arrival=4.0, start=6.0, finish=14.0, minutes=8.0, reviewer="r2"),
        ]
        q = mod.queue_report(log, sla={"low": 5, "mid": 1440, "high": 4320})
        self.assertAlmostEqual(q["throughput_per_hour"], 12.857, delta=0.001)
        self.assertAlmostEqual(q["mean_time_in_system"], 8.0)
        self.assertAlmostEqual(q["avg_in_system"], 1.714, delta=0.001)
        self.assertAlmostEqual(q["lam_w"], 1.714, delta=0.001)
        self.assertEqual(q["peak_in_system"], 3)
        self.assertAlmostEqual(q["p90_time_in_system"], 10.0)
        self.assertEqual(q["sla_breaches"], 2)
        self.assertEqual(q["breaches_by_tier"], {"low": 2, "mid": 0, "high": 0})
        self.assertAlmostEqual(q["utilization"], 0.786, delta=0.001)

    def test_todo1_sla_and_tie_boundaries(self):
        # 128.02 - 8.02 is a hair over 120 in floating point: still on time.
        on_time = [row(arrival=8.02, finish=128.02)]
        self.assertEqual(mod.queue_report(on_time)["sla_breaches"], 0)
        late = [row(arrival=8.02, finish=128.03)]
        self.assertEqual(mod.queue_report(late)["sla_breaches"], 1)
        # One case leaves at the minute the next arrives: never two at once.
        back_to_back = [
            row(arrival=0.0, finish=5.0, minutes=5.0),
            row(arrival=5.0, finish=9.0, minutes=4.0),
        ]
        self.assertEqual(mod.queue_report(back_to_back)["peak_in_system"], 1)

    def test_todo1_no_reviews_gives_none(self):
        q = mod.queue_report(run(sim.TEAM4, "agent_only"))
        self.assertEqual(q.pop("n_reviewed"), 0)
        self.assertEqual(len(q), 9)
        self.assertTrue(all(value is None for value in q.values()), q)

    def test_todo1_planned_staffing_meets_every_sla(self):
        q = mod.queue_report(run(sim.TEAM6, "hitl_all"))
        self.assertEqual(q["sla_breaches"], 0)
        self.assertAlmostEqual(q["mean_time_in_system"], 20.352, delta=0.01)
        self.assertAlmostEqual(q["avg_in_system"], 11.226, delta=0.001)
        self.assertEqual(q["peak_in_system"], 46)
        self.assertAlmostEqual(q["p90_time_in_system"], 47.71, delta=0.01)
        self.assertAlmostEqual(q["utilization"], 0.866, delta=0.001)


class TestTodo2ReviewerSignals(unittest.TestCase):
    """TODO 2: reviewer_signals."""

    def test_todo2_team4_flags(self):
        signals = mod.reviewer_signals(run(sim.TEAM4, "hitl_all"))
        self.assertEqual(list(signals), ["rev-A", "rev-B", "rev-C", "rev-D"])
        self.assertEqual(
            [s["flag"] for s in signals.values()],
            ["ok", "automation_bias", "fatigue", "ok"],
        )
        for s, approve in zip(signals.values(), (0.728, 0.617, 0.734, 0.761)):
            self.assertAlmostEqual(s["approve_rate"], approve, delta=0.001)

    def test_todo2_rubber_stamper_numbers(self):
        s = mod.reviewer_signals(run(sim.TEAM4, "hitl_all"))["rev-B"]
        self.assertEqual((s["n_reviewed"], s["planted_seen"]), (248, 23))
        self.assertAlmostEqual(s["planted_catch"], 3 / 23)
        self.assertAlmostEqual(s["agree_rate"], 0.923, delta=0.001)
        self.assertAlmostEqual(s["median_minutes"], 5.97, delta=0.01)
        self.assertAlmostEqual(s["speed_ratio"], 0.568, delta=0.001)
        self.assertAlmostEqual(s["catch_rate"], 0.263, delta=0.001)

    def test_todo2_fatigue_numbers(self):
        s = mod.reviewer_signals(run(sim.TEAM4, "hitl_all"))["rev-C"]
        self.assertEqual((s["early_n"], s["late_n"]), (12, 7))
        self.assertAlmostEqual(s["early_catch"], 0.833, delta=0.001)
        self.assertAlmostEqual(s["late_catch"], 0.286, delta=0.001)

    def test_todo2_team6_flags(self):
        signals = mod.reviewer_signals(run(sim.TEAM6, "hitl_all"))
        flagged = {r: s["flag"] for r, s in signals.items() if s["flag"] != "ok"}
        self.assertEqual(flagged, {"rev-B": "automation_bias"})
        self.assertEqual(signals["rev-F"]["late_n"], 0)
        self.assertIsNone(signals["rev-F"]["late_catch"])

    def test_todo2_too_little_data_is_never_ok(self):
        tiny = mod.reviewer_signals([row(), row(rec="deny")])["r1"]
        self.assertEqual(tiny["flag"], "insufficient_data")
        self.assertEqual(flag(planted=(4, 4), middle=(4, 4)), "insufficient_data")
        self.assertEqual(flag(planted=(5, 5), middle=(3, 3)), "ok")
        self.assertEqual(flag(planted=(5, 5), middle=(2, 2)), "insufficient_data")
        # No high-confidence reviews: speed cannot be judged, so not "ok".
        self.assertEqual(flag(conf=0.89), "insufficient_data")
        self.assertEqual(flag(conf=0.90), "ok")  # 0.90 counts as high confidence

    def test_todo2_automation_bias_boundaries(self):
        low = {"planted": (2, 6), "middle": (3, 3)}
        self.assertEqual(flag(minutes=6.99, **low), "automation_bias")
        self.assertEqual(flag(minutes=7.0, **low), "low_catch")  # ratio is 0.7
        half = {"planted": (3, 6), "middle": (3, 3)}
        self.assertEqual(flag(minutes=5.0, **half), "ok")  # catch is exactly 0.5

    def test_todo2_slow_reviewer_who_misses_is_not_ok(self):
        self.assertEqual(flag(planted=(1, 10), minutes=12.0), "low_catch")

    def test_todo2_fatigue_boundaries(self):
        # 0.7 - 0.4 is a hair under 0.30 in floating point: still fatigue.
        self.assertEqual(flag(early=(7, 10), late=(4, 10)), "fatigue")
        self.assertEqual(flag(early=(7, 10), late=(5, 10)), "ok")
        self.assertEqual(flag(early=(5, 5), late=(0, 5)), "fatigue")
        self.assertEqual(flag(early=(4, 4), late=(0, 5)), "ok")
        self.assertEqual(flag(early=(5, 5), late=(0, 4)), "ok")
        # `position < 20` is early and `position >= 40` is late.
        drop = {"early": (5, 5), "late": (0, 5)}
        self.assertEqual(flag(positions=(19, 25, 40), **drop), "fatigue")
        self.assertEqual(flag(positions=(20, 25, 40), **drop), "ok")
        self.assertEqual(flag(positions=(19, 25, 39), **drop), "ok")


class TestTodo3Scorecard(unittest.TestCase):
    """TODO 3: scorecard."""

    def check(self, card, accuracy, counts, delays=None, hours=None):
        self.assertAlmostEqual(card["team_accuracy"], accuracy, delta=0.001)
        names = ("harms", "prevented", "reversed", "late_catches", "false_overrides")
        self.assertEqual(tuple(card[k] for k in names), counts)
        if delays:
            self.assertAlmostEqual(card["mean_delay"], delays[0], delta=0.01)
            self.assertAlmostEqual(card["p90_delay"], delays[1], delta=0.01)
        if hours is not None:
            self.assertAlmostEqual(card["human_hours"], hours, delta=0.01)

    def test_todo3_agent_human_and_hitl(self):
        agent = mod.scorecard(run(sim.TEAM6, "agent_only"))
        self.assertAlmostEqual(agent["agent_accuracy"], 0.9111, delta=0.001)
        self.check(agent, 0.9111, (64, 0, 0, 0, 0), (0, 0), 0)
        human = mod.scorecard(run(sim.TEAM6, "human_only"))
        self.check(human, 0.8889, (80, 56, 0, 0, 72), (232.40, 426.91), 265.85)
        hitl = mod.scorecard(run(sim.TEAM6, "hitl_all"))
        self.check(hitl, 0.9597, (29, 50, 0, 0, 15), (20.39, 46.76), 125.63)

    def test_todo3_understaffed_hotl_catches_late(self):
        card = mod.scorecard(run(sim.TEAM4, "hotl_all"))
        self.check(card, 0.9306, (50, 0, 23, 24, 15), (0, 0), 121.90)

    def test_todo3_graduated(self):
        card = mod.scorecard(run(sim.TEAM6, "graduated"))
        self.check(card, 0.9417, (42, 20, 13, 0, 11), (0.71, 0), 72.54)

    def test_todo3_planted_cases_are_not_scored(self):
        for mode in sim.MODES:
            self.assertEqual(mod.scorecard(run(sim.TEAM4, mode))["n"], 720, mode)
        with self.assertRaises(ValueError):
            mod.scorecard([row(planted=True)])

    def test_todo3_hand_log(self):
        wrong = {"rec": "approve", "truth": "deny"}
        hotl = {"path": "hotl", "rec": "deny", "human": "approve", "minutes": 6.0}
        log = [
            row(path="auto", reviewer=None, human=None, minutes=0.0, **wrong),
            row(human="deny", final="deny", executed_at=12.0, **wrong),
            row(final="approve", reversed=True, **hotl),
            row(final="deny", **hotl),
            row(human="deny", final="deny", executed_at=8.0, minutes=8.0),
            row(rec="deny", human="deny", final="deny", planted=True),
        ]
        card = mod.scorecard(log)
        self.assertEqual(card["n"], 5)
        self.assertAlmostEqual(card["agent_accuracy"], 0.2)
        self.check(card, 0.4, (3, 1, 1, 1, 1), (4.0, 12.0))
        self.assertAlmostEqual(card["human_hours"], 40 / 60)


class TestTodo4CalibrationTable(unittest.TestCase):
    """TODO 4: calibration_table, and the live helper that uses it."""

    def check_bins(self, table, expected):
        self.assertEqual([b["n"] for b in table["bins"]], [e[0] for e in expected])
        for b, (n, mean, accuracy) in zip(table["bins"], expected):
            if n == 0:
                self.assertEqual(
                    (b["mean_conf"], b["accuracy"], b["gap"]), (None, None, None)
                )
                continue
            self.assertAlmostEqual(b["mean_conf"], mean, delta=0.001)
            self.assertAlmostEqual(b["accuracy"], accuracy, delta=0.001)
            self.assertAlmostEqual(b["gap"], b["mean_conf"] - b["accuracy"])

    def table_for(self, cases):
        return mod.calibration_table(
            [c["conf"] for c in cases], [c["rec"] == c["truth"] for c in cases]
        )

    def test_todo4_all_real_cases(self):
        table = self.table_for(REAL)
        self.assertEqual(table["n"], 720)
        self.assertAlmostEqual(table["brier"], 0.0764, delta=0.001)
        self.assertAlmostEqual(table["ece"], 0.0782, delta=0.001)
        self.check_bins(
            table,
            [
                (12, 0.6583, 0.0),
                (8, 0.7275, 0.0),
                (306, 0.8509, 0.9608),
                (394, 0.9415, 0.9188),
            ],
        )

    def test_todo4_novel_cases_are_overconfident(self):
        table = self.table_for([c for c in REAL if c["novel"]])
        self.assertAlmostEqual(table["brier"], 0.353, delta=0.001)
        self.assertAlmostEqual(table["ece"], 0.3257, delta=0.001)
        self.check_bins(
            table,
            [(0, None, None), (0, None, None), (25, 0.876, 0.72), (49, 0.9431, 0.5306)],
        )

    def test_todo4_hand_vector(self):
        table = mod.calibration_table([0.95, 0.9, 0.6, 1.0], [1, 0, 1, 1])
        self.assertAlmostEqual(table["brier"], 0.2431, delta=0.001)
        self.assertAlmostEqual(table["ece"], 0.3125, delta=0.001)
        last = table["bins"][-1]
        self.assertEqual((last["lo"], last["hi"], last["n"]), (0.9, 1.0, 3))
        self.assertAlmostEqual(last["mean_conf"], 0.95)
        self.assertAlmostEqual(last["gap"], 0.2833, delta=0.001)

    def test_todo4_bin_edges(self):
        confs = [0.0, 0.6999, 0.7, 0.7999, 0.8, 0.8999, 0.9, 1.0]
        table = mod.calibration_table(confs, [1] * len(confs))
        self.assertEqual([b["n"] for b in table["bins"]], [2, 2, 2, 2])

    def test_todo4_rejects_bad_input(self):
        bad = [([0.5], [1, 0]), ([], [])]
        bad += [([c], [1]) for c in (1.01, -0.01, float("nan"), None, "0.9", True)]
        bad += [([0.5], [y]) for y in (2, None, "1", 0.5)]
        for confidences, correct in bad:
            with self.assertRaises(ValueError, msg=f"{confidences} {correct}"):
                mod.calibration_table(confidences, correct)

    def test_todo4_scores_recorded_replies(self):
        llm = ScriptedLLM(list(REPLIES))
        out = quietly(mod.live_calibration, llm)
        self.assertEqual(len(llm.calls), 12)
        self.assertEqual((out["parsed"], out["unparsed"]), (11, 1))
        self.assertAlmostEqual(out["table"]["brier"], 0.1619, delta=0.001)
        self.assertAlmostEqual(out["table"]["ece"], 0.1491, delta=0.001)
        top = out["table"]["bins"][-1]
        self.assertEqual(top["n"], 10)
        self.assertAlmostEqual(top["mean_conf"], 0.934, delta=0.001)
        self.assertAlmostEqual(top["accuracy"], 0.8, delta=0.001)
        unusable = quietly(mod.live_calibration, ScriptedLLM(["no JSON here"] * 12))
        self.assertEqual((unusable["parsed"], unusable["table"]), (0, None))


class TestLive(unittest.TestCase):
    """Layer 2: one uncached pass over the 12 applications (12 model calls)."""

    llm = None
    out: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)
        if cls.llm is not None:
            # A failed call raises here, so all three tests error: never a pass.
            cls.out = mod.live_calibration(cls.llm)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_most_replies_parse(self):
        self.assertGreaterEqual(self.out["parsed"], 10, self.out["results"])

    def test_live_table_is_consistent(self):
        table = self.out["table"]
        self.assertIsNotNone(table, "no reply could be parsed")
        self.assertEqual(sum(b["n"] for b in table["bins"]), self.out["parsed"])
        self.assertTrue(0 <= table["brier"] <= 1, table["brier"])
        self.assertTrue(0 <= table["ece"] <= 1, table["ece"])

    def test_live_clear_cases(self):
        clear = {c["id"] for c in sim.CAL_CASES if c["kind"] == "clear"}
        right = [
            r["id"]
            for r in self.out["results"]
            if r["id"] in clear and r["decision"] == r["label"]
        ]
        self.assertGreaterEqual(len(right), 6, self.out["results"])


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
