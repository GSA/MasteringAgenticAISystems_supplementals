"""
Chapter 8.2A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, optional): python3 test_lab.py --live
                                (in Colab: %run test_lab.py --live)

Layer 1 has 31 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line
tells you which TODO to revisit. The month-wide tests of TODO 3 and TODO 4 also
need the earlier TODOs. Layer 2 adds one TestLiveTriage test that asks a real
model to label 24 log records (at most 6 model calls); without --live, or
without any model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names say what each test checks, so they carry no docstrings.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.errors import LabkitError  # noqa: E402
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

import slo_data as data  # noqa: E402

mod = load_impl()
idx = data.idx
LAST = data.N - 1
AVAIL, TASK = "availability", "task_success"
CHAPTER, WORKBOOK = data.CHAPTER_RULES, data.WORKBOOK_RULES
SERIES = mod.Series()

GOLD_RANGES = {
    "planning": range(1, 7),
    "execution": range(7, 15),
    "verification": range(15, 21),
    None: range(21, 25),
}
TRIAGE_GOLD = {f"T{n:02d}": tier for tier, ids in GOLD_RANGES.items() for n in ids}
RECORDS = {record["id"]: record for record in data.TRIAGE_SAMPLE}

CALM = {AVAIL: 0.5, TASK: 0.5}
QUIET = {AVAIL: "none", TASK: "none"}


class FakeSeries:
    """Hand-written windows: {(end, n): (failed, total)}."""

    def __init__(self, windows):
        self.windows = windows

    def window(self, end, n, sli=AVAIL):  # pylint: disable=unused-argument
        return self.windows[(end, n)]


def quietly(func, *args):
    """Call a provided report function without its printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_budget_arithmetic(self):
        self.assertEqual(mod.budget_minutes(0.999), 43.2)
        self.assertEqual(mod.budget_minutes(0.9995), 21.6)
        self.assertEqual(mod.days_to_exhaustion(5.0), 6.0)
        self.assertEqual(mod.days_to_exhaustion(3.0), 10.0)
        self.assertEqual(
            quietly(mod.chapter_walkthrough),
            {
                "day5": 3.6,
                "day10": 39.6,
                "remaining_day10": 3.6,
                "exhausted_at": "Day 11 12:00",
            },
        )

    def test_month_totals(self):
        summary = quietly(mod.month_summary, SERIES)
        self.assertEqual(summary[AVAIL]["bad"], 2330)
        self.assertEqual(summary[TASK]["bad"], 4274)
        self.assertEqual(summary[AVAIL]["total"], 2_073_600)
        self.assertEqual(summary[AVAIL]["exhausted_at"], idx(20, 13, 55))
        self.assertIsNone(summary[TASK]["exhausted_at"])
        self.assertEqual(
            summary["tiers"],
            {"planning": 324, "execution": 2006, "verification": 1944},
        )
        day12 = quietly(mod.daily_table, SERIES, 12, 12)[0]
        self.assertEqual((day12[AVAIL][0], day12[TASK][0]), (14, 583))

    def test_window_and_burn(self):
        self.assertEqual(SERIES.window(idx(20, 13, 25), 1, AVAIL), (120, 240))
        self.assertAlmostEqual(mod.burn_rate(120, 240, 0.999), 500.0)
        with self.assertRaises(IndexError):
            SERIES.window(2, 4, AVAIL)

    def test_diagnose_e4(self):
        found = mod.diagnose(SERIES, *data.INCIDENTS["E4"])
        self.assertEqual(
            found["counts"], {"planning": 109, "execution": 2, "verification": 8}
        )
        self.assertEqual(found["percent"]["planning"], 91.6)
        self.assertEqual(found["top"], "planning")
        self.assertEqual(found["remediation"], data.REMEDIATION["planning"])

    def test_missing_buckets_and_zero_traffic_are_not_health(self):
        self.assertIsNone(mod.burn_rate(0, 0, 0.999))
        for bad, total in ((float("nan"), 240), (1, float("inf")), (-1, 240), (3, 2)):
            with self.assertRaises(ValueError):
                mod.burn_rate(bad, total, 0.999)
        with self.assertRaises(ValueError):
            mod.days_to_exhaustion(float("nan"))
        # Lose the telemetry for the whole outage on Day 20.
        blind = mod.Series(reports=data.month_reports(lost=data.INCIDENTS["E5"]))
        self.assertEqual(blind.window(idx(20, 13, 55), 12, AVAIL), (0, 0))
        self.assertEqual(blind.missing(idx(20, 13, 55), 12), 12)
        self.assertIsNone(mod.budget_remaining(blind, idx(24, 9), AVAIL))
        self.assertGreater(mod.budget_remaining(blind, idx(19, 0), AVAIL), 0)

    def test_reports_in_any_order_but_never_twice(self):
        reports = data.month_reports()
        # 7919 shares no factor with 8640, so this is a fixed, full reordering.
        shuffled = sorted(reports, key=lambda report: report[0] * 7919 % data.N)
        self.assertNotEqual(shuffled, reports)
        other = mod.Series(reports=shuffled)
        for sli in (AVAIL, TASK):
            self.assertEqual(other.cum_bad(LAST, sli), SERIES.cum_bad(LAST, sli))
        self.assertEqual(other.tiers, SERIES.tiers)
        for broken in (
            [reports[0], reports[0]],
            [(data.N, 240, {})],
            [(-1, 240, {})],
            [(0, -1, {})],
            [(0, float("nan"), {})],
            [(0, 240, {"S01": 1.5})],
            [(0, 240, {"S01": 241})],
            [(0, 240, {"S99": 1})],
        ):
            with self.assertRaises(ValueError):
                mod.Series(reports=broken)


class TestTodo1ClassifyTier(unittest.TestCase):
    """TODO 1: classify_tier."""

    def check(self, tier):
        for number in GOLD_RANGES[tier]:
            rid = f"T{number:02d}"
            self.assertEqual(mod.classify_tier(RECORDS[rid]), tier, rid)

    def test_todo1_planning_codes_win(self):
        self.check("planning")

    def test_todo1_execution_signals(self):
        self.check("execution")

    def test_todo1_verification_signals(self):
        self.check("verification")

    def test_todo1_successes_are_not_failures(self):
        self.check(None)

    def test_todo1_missing_fields_never_raise(self):
        self.assertIsNone(mod.classify_tier({}))
        self.assertIsNone(mod.classify_tier({"http_status": None, "exception": None}))
        self.assertEqual(mod.classify_tier({"exception": "OSError"}), "execution")
        self.assertEqual(mod.classify_tier({"complaint": "wrong"}), "verification")

    def test_todo1_matches_the_month_signatures(self):
        for name, fields in data.SIGNATURES.items():
            self.assertEqual(
                mod.classify_tier(fields), data.SIGNATURE_TIERS[name], name
            )


class TestTodo2WindowBurnRate(unittest.TestCase):
    """TODO 2: window_burn_rate."""

    def rate(self, end, minutes, slo=0.999):
        return mod.window_burn_rate(SERIES, end, minutes, slo, AVAIL)

    def test_todo2_blip_looks_small_over_an_hour(self):
        self.assertAlmostEqual(self.rate(idx(4, 10), 5), 16.6667, places=4)
        self.assertAlmostEqual(self.rate(idx(4, 10), 60), 1.7361, places=4)

    def test_todo2_outage_window(self):
        self.assertAlmostEqual(self.rate(idx(20, 13, 25), 5), 500.0, places=4)
        self.assertAlmostEqual(self.rate(idx(20, 13, 25), 60), 250.0, places=4)
        self.assertAlmostEqual(
            mod.window_burn_rate(SERIES, idx(20, 13, 25), 5, 0.995, TASK),
            100.0,
            places=4,
        )

    def test_todo2_window_must_be_full(self):
        self.assertIsNone(self.rate(idx(3, 23, 50), 4320))
        self.assertAlmostEqual(self.rate(idx(3, 23, 55), 4320), 0.2122, places=4)

    def test_todo2_rejects_bad_arguments(self):
        for minutes in (0, 7, -5, True, 5.0):
            with self.assertRaises(ValueError, msg=f"minutes={minutes!r}"):
                self.rate(idx(2, 0), minutes)
        for slo in (0, 1, 1.2, float("nan")):
            with self.assertRaises(ValueError, msg=f"slo={slo!r}"):
                self.rate(idx(2, 0), 60, slo)

    def test_todo2_no_traffic_is_not_a_zero_burn_rate(self):
        silent = FakeSeries({(100, 1): (0, 0)})
        self.assertIsNone(mod.window_burn_rate(silent, 100, 5, 0.999, AVAIL))


class TestTodo3AlertLevel(unittest.TestCase):
    """TODO 3: alert_level."""

    def level(self, end, rules, series=SERIES):
        return mod.alert_level(series, end, 0.999, rules, AVAIL)

    def test_todo3_blip_pages_only_the_single_window_rules(self):
        self.assertEqual(self.level(idx(4, 10), CHAPTER), "page")
        self.assertEqual(self.level(idx(4, 10), WORKBOOK), "none")

    def test_todo3_slow_planning_burn(self):
        self.assertEqual(self.level(idx(17, 13, 40), WORKBOOK), "page")
        self.assertEqual(self.level(idx(17, 13, 40), CHAPTER), "ticket")

    def test_todo3_short_window_must_agree(self):
        rule = [{"severity": "page", "burn": 14.4, "long_min": 60, "short_min": 5}]
        over = FakeSeries({(100, 12): (100, 2880), (100, 1): (10, 240)})
        stopped = FakeSeries({(100, 12): (100, 2880), (100, 1): (0, 240)})
        silent = FakeSeries({(100, 12): (100, 2880), (100, 1): (0, 0)})
        self.assertEqual(self.level(100, rule, over), "page")
        self.assertEqual(self.level(100, rule, stopped), "none")
        self.assertEqual(self.level(100, rule, silent), "none")

    def test_todo3_most_severe_wins_in_any_order(self):
        for end in (idx(4, 10), idx(17, 13, 40), idx(20, 13, 25), idx(20, 15)):
            for rules in (CHAPTER, WORKBOOK):
                self.assertEqual(
                    self.level(end, rules), self.level(end, rules[::-1]), end
                )
        self.assertEqual(self.level(idx(20, 13, 25), WORKBOOK[::-1]), "page")

    def test_todo3_unfilled_window_never_fires(self):
        nothing = FakeSeries({})  # asking it for any window is an error
        rules = [{"severity": "page", "burn": 1.0, "long_min": 60, "short_min": 5}]
        self.assertEqual(self.level(3, rules, nothing), "none")

    def test_todo3_month_episode_counts(self):
        expected = {
            ("chapter", AVAIL): (5, 6),
            ("chapter", TASK): (1, 2),
            ("workbook", AVAIL): (2, 2),
            ("workbook", TASK): (1, 2),
        }
        for (policy, sli), counts in expected.items():
            rules = CHAPTER if policy == "chapter" else WORKBOOK
            levels = [run[0] for run in mod.scan(SERIES, rules, sli, mod)]
            self.assertEqual(
                (levels.count("page"), levels.count("ticket")),
                counts,
                f"{policy}/{sli}",
            )
        pages = [
            (data.label(first), last - first + 1)
            for level, first, last in mod.scan(SERIES, WORKBOOK, AVAIL, mod)
            if level == "page"
        ]
        self.assertEqual(pages, [("D17 13:30", 6), ("D20 13:00", 17)])


class TestTodo4ReleaseGate(unittest.TestCase):
    """TODO 4: release_gate."""

    def test_todo4_reliability_fix_is_exempt(self):
        self.assertEqual(
            mod.release_gate(
                "reliability_fix",
                {AVAIL: -0.1, TASK: 0.5},
                {AVAIL: "page", TASK: "none"},
            ),
            ("SHIP", "reliability fix: exempt from freeze and hold"),
        )

    def test_todo4_spent_budget_freezes(self):
        self.assertEqual(
            mod.release_gate("feature", {AVAIL: 0.5, TASK: 0.0}, QUIET),
            ("FREEZE", "error budget exhausted: task_success"),
        )
        self.assertEqual(
            mod.release_gate(
                "feature", {AVAIL: -0.1, TASK: -0.1}, {AVAIL: "page", TASK: "page"}
            ),
            ("FREEZE", "error budget exhausted: availability"),
        )

    def test_todo4_page_holds_but_ticket_does_not(self):
        self.assertEqual(
            mod.release_gate("feature", CALM, {AVAIL: "none", TASK: "page"}),
            ("HOLD", "page active: task_success"),
        )
        self.assertEqual(
            mod.release_gate("feature", CALM, {AVAIL: "ticket", TASK: "log"}),
            ("SHIP", "within budget"),
        )

    def test_todo4_unknown_kind(self):
        with self.assertRaises(ValueError):
            mod.release_gate("hotfix", CALM, QUIET)

    def test_todo4_missing_data_never_ships(self):
        hold_task = ("HOLD", "no data: task_success")
        for left in (None, float("nan"), float("inf")):
            self.assertEqual(
                mod.release_gate("feature", {AVAIL: 0.5, TASK: left}, QUIET),
                hold_task,
                f"budget {left!r}",
            )
        self.assertEqual(mod.release_gate("feature", {AVAIL: 0.5}, QUIET), hold_task)
        self.assertEqual(mod.release_gate("feature", CALM, {AVAIL: "none"}), hold_task)
        self.assertEqual(
            mod.release_gate("feature", CALM, {AVAIL: "none", TASK: "no_data"}),
            hold_task,
        )
        self.assertEqual(
            mod.release_gate("feature", {}, {}), ("HOLD", "no data: availability")
        )
        # Bad news that IS known outranks the gap.
        self.assertEqual(
            mod.release_gate("feature", {TASK: -0.2}, {})[0],
            "FREEZE",
        )

    def test_todo4_month_decisions(self):
        expected = {
            "chapter": "SHIP HOLD SHIP SHIP SHIP SHIP SHIP FREEZE",
            "workbook": "SHIP SHIP SHIP SHIP SHIP HOLD SHIP FREEZE",
        }
        for policy, rules in (("chapter", CHAPTER), ("workbook", WORKBOOK)):
            rows = mod.gate_month(SERIES, rules, mod)
            self.assertEqual(
                " ".join(row["decision"] for row in rows), expected[policy], policy
            )

    def test_todo4_lost_telemetry_never_ships(self):
        # R8 must FREEZE. Without the outage's telemetry the failures that spent
        # the budget were never seen, and the gate must not read that as health.
        blind = mod.Series(reports=data.month_reports(lost=data.INCIDENTS["E5"]))
        for rules in (CHAPTER, WORKBOOK):
            last = mod.gate_month(blind, rules, mod)[-1]
            self.assertEqual(
                (last["id"], last["decision"], last["reason"]),
                ("R8", "HOLD", "no data: availability"),
            )

    def test_todo4_monitor_blind_right_now(self):
        end = idx(24, 9) - 1
        dark = mod.Series(
            reports=data.month_reports(lost=(idx(24, 8), idx(24, 9))),
        )
        for rules in (CHAPTER, WORKBOOK):
            self.assertEqual(mod.alert_status(mod, SERIES, end, rules, TASK), "none")
            status = mod.alert_status(mod, dark, end, rules, TASK)
            self.assertEqual(status, "no_data")
            self.assertEqual(
                mod.release_gate("feature", CALM, {AVAIL: "none", TASK: status})[0],
                "HOLD",
            )


class TestLiveTriage(unittest.TestCase):
    """Layer 2: a real model labels the records. At most 2 x 3 = 6 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=6)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def trial(self):
        try:
            labels = mod.llm_triage(self.llm, cache=False)
        except LabkitError as exc:  # a failed call is a failed trial
            return False, f"{type(exc).__name__}: {str(exc)[:200]}"
        agree = sum(rid in labels and labels[rid] == TRIAGE_GOLD[rid] for rid in labels)
        complete = set(labels) == set(TRIAGE_GOLD)
        return (
            complete and agree >= 18,
            f"{len(labels)} of 24 ids labelled, {agree} agree",
        )

    def test_live_llm_triage(self):
        passes, runs, details = at_least(1, 2, self.trial)
        print(f"\nmodel triage: {details}")
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
