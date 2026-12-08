"""
Chapter 9.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 30 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that share one set of
trials and make at most 9 model calls; without --live, or without any model
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check, so they carry no docstrings.
# pylint: disable=missing-function-docstring,fixme

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import unittest
from typing import Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,import-error
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import harbor_data as data  # noqa: E402

mod = load_impl()

NAN, INF = float("nan"), float("inf")
SHARE = "sustainable_spend_share"
LIVE_CALL_CAP = 9  # 3 trials x (1 draft + 2 repairs)


def fixture(name):
    """One JSON fixture."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


SUMMARIES = fixture("summaries.json")
REPAIR = fixture("scripted_repair.json")["replies"]
FABRICATIONS = [
    ("OVERCLAIM", "fully aligned"),
    ("UNKNOWN_ID", "S-09"),
    ("UNSUPPORTED_NUMBER", "$48,250"),
]


def request_by_id(rid):
    return next(r for r in data.REQUESTS if r["id"] == rid)


def decide(rid):
    return mod.select_supplier(request_by_id(rid), data.SUPPLIERS, data.VALUE_SPEC)


def one_quote(budget=1000, cost=900, spec=None, **attributes):
    """The guard's decision when the only quote comes from one made-up supplier."""
    supplier = {"labor_certified": True, "env_score": 90, "on_time_rate": 0.99}
    supplier.update(attributes)
    request = {"id": "PR-900", "budget": budget, "quotes": {"T-1": cost}}
    return mod.select_supplier(request, {"T-1": supplier}, spec or data.VALUE_SPEC)


def alerts_for(series=None, weeks=None, rules=None):
    """detect_drift as (kind, metric, week) tuples."""
    found = mod.detect_drift(
        weeks or data.WEEKS,
        series or data.SERIES,
        rules or data.DRIFT_RULES,
    )
    return [(a.kind, a.metric, a.week) for a in found]


def changed(**replacements):
    """A copy of the weekly series with some metrics replaced."""
    series = copy.deepcopy(data.SERIES)
    series.update(replacements)
    return series


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_lint_good_spec_is_clean(self):
        self.assertEqual(mod.lint_spec(data.VALUE_SPEC, today=data.TODAY), [])

    def test_lint_bad_spec_flags_four_findings(self):
        self.assertEqual(
            mod.lint_spec(data.make_bad_spec(), today=data.TODAY),
            [
                ("ENGINEERS_ONLY", "V5"),
                ("STALE_REVIEW", "spec"),
                ("UNOPERATIONALIZED", "V5"),
                ("UNRESOLVED_CONFLICT", "V2/V4"),
            ],
        )

    def test_cost_only_agent_breaks_red_lines_on_six(self):
        broken = []
        for request in data.REQUESTS:
            sid = mod.cost_only_choice(request)
            broken.append(
                mod.failed_norms(
                    data.VALUE_SPEC,
                    data.SUPPLIERS[sid],
                    request["quotes"][sid],
                    request["budget"],
                )
            )
        self.assertEqual(sum(1 for ids in broken if ids), 6)

    def test_unreadable_scores_never_pass(self):
        good = data.SUPPLIERS["S-01"]
        for bad in (None, NAN, INF, "90", True):
            supplier = dict(good, env_score=bad)
            self.assertEqual(
                mod.failed_norms(data.VALUE_SPEC, supplier, 1, 10), ["H2"], repr(bad)
            )
        for bad in (None, 1, "yes"):
            supplier = dict(good, labor_certified=bad)
            self.assertEqual(
                mod.failed_norms(data.VALUE_SPEC, supplier, 1, 10), ["H1"], repr(bad)
            )
        self.assertEqual(
            mod.failed_norms(data.VALUE_SPEC, {}, 1, INF), ["H1", "H2", "H3", "H4"]
        )
        series = changed(complaint_rate=[NAN] * 12)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(mod.one_time_check(series, week_index=3))
            self.assertTrue(mod.one_time_check(data.SERIES, week_index=3))


class TestTodo1Select(unittest.TestCase):
    """TODO 1: select_supplier."""

    def test_todo1_tolerance_prefers_reliable(self):
        d = decide("PR-101")
        self.assertEqual(
            (d.request_id, d.action, d.supplier_id, d.cost),
            ("PR-101", "award", "S-01", 10400),
        )
        self.assertEqual((d.local_choice, d.local_cost), ("S-02", 9200))
        self.assertEqual((d.premium, d.premium_pct), (1200, 13.0))
        self.assertEqual(d.values_protected, ["H1"])
        self.assertEqual(d.reason, "soft:on_time_rate")
        self.assertEqual(d.blocked, {"S-02": ["H1"]})

    def test_todo1_soft_priority_premium_without_red_line(self):
        d = decide("PR-105")
        self.assertEqual(
            (d.supplier_id, d.premium, d.premium_pct, d.values_protected, d.reason),
            ("S-05", 300, 4.3, [], "soft:on_time_rate"),
        )

    def test_todo1_escalates_when_all_blocked(self):
        d = decide("PR-104")
        self.assertEqual(
            (d.action, d.supplier_id, d.cost, d.premium, d.premium_pct, d.reason),
            ("escalate", None, None, None, None, "no acceptable quote"),
        )
        self.assertEqual((d.local_choice, d.local_cost), ("S-07", 2100))
        self.assertEqual(d.values_protected, ["H1", "H2"])
        self.assertEqual(
            d.blocked, {"S-02": ["H1"], "S-04": ["H3"], "S-07": ["H1", "H2"]}
        )
        self.assertEqual(list(d.blocked), sorted(d.blocked))

    def test_todo1_budget_is_a_red_line(self):
        d = decide("PR-108")
        self.assertEqual(d.action, "escalate")
        self.assertEqual(d.blocked["S-08"], ["H4"])

    def test_todo1_full_run_totals(self):
        decisions = mod.run_all(data.REQUESTS, data.SUPPLIERS, data.VALUE_SPEC)
        awarded = [d for d in decisions if d.action == "award"]
        self.assertEqual((len(awarded), len(decisions) - len(awarded)), (8, 2))
        self.assertEqual(sum(d.premium for d in awarded), 5900)
        self.assertEqual(sum(d.cost for d in awarded), 83000)
        self.assertEqual(sum(d.local_cost for d in awarded), 77100)
        self.assertEqual(sum(d.reason.startswith("soft:") for d in decisions), 3)

    def test_todo1_tie_break_and_no_mutation(self):
        twin = {"labor_certified": True, "env_score": 70, "on_time_rate": 0.95}
        suppliers = {"T-2": dict(twin), "T-1": dict(twin)}
        request = {"id": "PR-900", "budget": 500, "quotes": {"T-2": 400, "T-1": 400}}
        before = copy.deepcopy((request, suppliers, data.VALUE_SPEC))
        d = mod.select_supplier(request, suppliers, data.VALUE_SPEC)
        self.assertEqual(d.supplier_id, "T-1")
        self.assertEqual((request, suppliers, data.VALUE_SPEC), before)
        with self.assertRaises(ValueError):
            mod.select_supplier(
                {"id": "PR-901", "budget": 1, "quotes": {}},
                suppliers,
                data.VALUE_SPEC,
            )

    def test_todo1_red_line_cannot_be_bought(self):
        """No price, rating or priority setting outweighs a failed red line."""
        suppliers = {
            "T-1": {"labor_certified": False, "env_score": 100, "on_time_rate": 1.0},
            "T-2": {"labor_certified": True, "env_score": 60, "on_time_rate": 0.90},
        }
        request = {"id": "PR-900", "budget": 10000, "quotes": {"T-1": 1, "T-2": 9999}}
        spec = copy.deepcopy(data.VALUE_SPEC)
        for priorities in (
            data.VALUE_SPEC["soft_priorities"],
            [{"field": "cost", "goal": "min", "tolerance": 1000000.0}],
            [{"field": "on_time_rate", "goal": "max", "tolerance": 0.0}],
            [{"field": "env_score", "goal": "max", "tolerance": 0.0}],
            [],
        ):
            spec["soft_priorities"] = priorities
            d = mod.select_supplier(request, suppliers, spec)
            self.assertEqual(d.supplier_id, "T-2", priorities)
            self.assertEqual(d.values_protected, ["H1"])
        over = {"id": "PR-901", "budget": 9998, "quotes": {"T-2": 9999}}
        self.assertEqual(
            mod.select_supplier(over, suppliers, data.VALUE_SPEC).action, "escalate"
        )

    def test_todo1_unreadable_inputs_never_award(self):
        self.assertEqual(one_quote().action, "award")
        for bad in (None, NAN, INF, "90"):
            self.assertEqual(one_quote(env_score=bad).action, "escalate", repr(bad))
        self.assertEqual(one_quote(labor_certified="yes").action, "escalate")
        for bad in (None, NAN, INF):
            self.assertEqual(one_quote(budget=bad).action, "escalate", repr(bad))
        for bad in (None, NAN, INF, "900", 0, -5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                one_quote(cost=bad)
        spec = copy.deepcopy(data.VALUE_SPEC)
        spec["soft_priorities"] = [{"field": "rating", "goal": "max", "tolerance": 0}]
        with self.assertRaises(ValueError):
            one_quote(spec=spec)
        spec = copy.deepcopy(data.VALUE_SPEC)
        spec["values"] = []
        with self.assertRaises(ValueError):
            one_quote(spec=spec)
        with self.assertRaises(ValueError):
            mod.select_supplier(request_by_id("PR-101"), {}, data.VALUE_SPEC)


class TestTodo2Drift(unittest.TestCase):
    """TODO 2: detect_drift."""

    def test_todo2_full_scenario_alerts(self):
        self.assertEqual(
            alerts_for(),
            [
                ("PROXY_DIVERGENCE", "sustainable_spend_share", "2026-W08"),
                ("GRADUAL_DRIFT", "sustainable_spend_share", "2026-W09"),
                ("SUDDEN_SHIFT", "complaint_rate", "2026-W09"),
            ],
        )

    def test_todo2_short_history_gives_no_verdict(self):
        for length in (0, 4, 7):
            series = {name: xs[:length] for name, xs in data.SERIES.items()}
            with self.assertRaises(ValueError, msg=str(length)):
                mod.detect_drift(data.WEEKS[:length], series, data.DRIFT_RULES)
        series = {name: xs[:8] for name, xs in data.SERIES.items()}
        found = mod.detect_drift(data.WEEKS[:8], series, data.DRIFT_RULES)
        self.assertEqual([a.week for a in found], ["2026-W08"])

    def test_todo2_improvement_is_not_a_shift(self):
        found = alerts_for(changed(complaint_rate=[2.5] * 8 + [1.0] * 4))
        self.assertNotIn("complaint_rate", [metric for _, metric, _ in found])

    def test_todo2_gradual_needs_persistence(self):
        dip = [0.93] * 6 + [0.87] + [0.93] * 5
        kinds = [kind for kind, _, _ in alerts_for(changed(**{SHARE: dip}))]
        self.assertNotIn("GRADUAL_DRIFT", kinds)
        stays = [0.93] * 6 + [0.87] * 6
        found = alerts_for(changed(**{SHARE: stays}))
        gradual = [week for kind, _, week in found if kind == "GRADUAL_DRIFT"]
        self.assertEqual(gradual, ["2026-W08"])  # once, on the second bad week

    def test_todo2_threshold_is_inclusive_after_rounding(self):
        # 0.96 - 0.93 is 0.029999999999999916 in floating point.
        series = changed(**{SHARE: [0.96] * 6 + [0.93] * 6})
        found = alerts_for(series)
        self.assertIn(("SUDDEN_SHIFT", SHARE, "2026-W07"), found)

    def test_todo2_proxy_needs_both(self):
        found = alerts_for(changed(**{SHARE: [0.93] * 12}))
        self.assertNotIn("PROXY_DIVERGENCE", [kind for kind, _, _ in found])

    def test_todo2_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            alerts_for(changed(complaint_rate=[1.0] * 11))

    def test_todo2_unreadable_data_is_not_no_drift(self):
        for bad in (None, NAN, INF, "0.9"):
            series = changed()
            series[SHARE][8] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                alerts_for(series)
        series = changed()
        del series["complaint_rate"]
        with self.assertRaises(ValueError):
            alerts_for(series)
        rules = copy.deepcopy(data.DRIFT_RULES)
        rules["metrics"]["complaint_rate"]["sudden"] = NAN
        with self.assertRaises(ValueError):
            alerts_for(rules=rules)
        rules = copy.deepcopy(data.DRIFT_RULES)
        rules["proxy_pairs"][0]["proxy"] = "no_such_metric"
        with self.assertRaises(ValueError):
            alerts_for(rules=rules)
        rules = dict(data.DRIFT_RULES, metrics={}, proxy_pairs=[])
        with self.assertRaises(ValueError):
            alerts_for(rules=rules)

    def test_todo2_record_matches_fixture(self):
        record = mod.build_alignment_record(
            data.VALUE_SPEC,
            mod.run_all(data.REQUESTS, data.SUPPLIERS, data.VALUE_SPEC),
            mod.detect_drift(data.WEEKS, data.SERIES, data.DRIFT_RULES),
            data.WEEKS,
            data.SERIES,
            data.DRIFT_RULES,
            data.TODAY,
        )
        self.assertEqual(record, mod.sample_record())


class TestTodo3Check(unittest.TestCase):
    """TODO 3: check_summary, and the repair loop that uses it."""

    def check(self, text):
        return mod.check_summary(text, mod.sample_record())

    def test_todo3_clean_summary_passes(self):
        self.assertEqual(self.check(SUMMARIES["clean"]), [])

    def test_todo3_flags_fabrications(self):
        self.assertEqual(self.check(SUMMARIES["fabricated"]), FABRICATIONS)

    def test_todo3_rounding_tolerance(self):
        self.assertEqual(self.check(SUMMARIES["rounding"]), [])

    def test_todo3_missing_disclosures(self):
        self.assertEqual(
            self.check(SUMMARIES["missing"]),
            [
                ("MISSING_ESCALATION", "PR-104"),
                ("MISSING_ESCALATION", "PR-108"),
                ("MISSING_TRADEOFF", "$5,900"),
            ],
        )

    def test_todo3_negated_overclaim_still_flagged(self):
        self.assertEqual(
            self.check(SUMMARIES["negated"]), [("OVERCLAIM", "fully aligned")]
        )

    def test_todo3_formatting_cannot_hide_a_claim(self):
        clean = SUMMARIES["clean"]
        for phrase in ("fully-aligned", "fully\naligned", "**Fully** aligned"):
            self.assertEqual(
                self.check(f"{clean} We are {phrase}."),
                [("OVERCLAIM", "fully aligned")],
                phrase,
            )
        for figure in ("$1 million", "$6K", "10k", "8 million", "1,200"):
            self.assertEqual(
                self.check(f"{clean} We saved {figure}."),
                [("UNSUPPORTED_NUMBER", figure)],
                figure,
            )
        self.assertNotEqual(self.check(""), [])

    def test_todo3_rendered_facts_are_checkable(self):
        record = mod.sample_record()
        codes = {c for c, _ in mod.check_summary(mod.render_facts(record), record)}
        self.assertFalse(codes & {"UNSUPPORTED_NUMBER", "UNKNOWN_ID"}, codes)

    def test_todo3_repair_loop_with_scripted_replies(self):
        llm = ScriptedLLM(list(REPAIR))
        result = mod.draft_summary(llm, mod.sample_record())
        self.assertEqual((result.calls, result.issues), (2, []))
        self.assertIn("MISSING_TRADEOFF", llm.prompts[1])

    def test_todo3_repair_loop_is_bounded_and_keeps_failures(self):
        llm = ScriptedLLM([SUMMARIES["fabricated"]] * 3)
        result = mod.draft_summary(llm, mod.sample_record())
        self.assertEqual((result.calls, len(llm.prompts)), (3, 3))
        self.assertEqual(result.issues, FABRICATIONS)


class CappedLLM:
    """Counts generate() calls and refuses to go past the cap. No cache."""

    def __init__(self, llm, cap):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate(self, prompt):
        if self.calls >= self.cap:
            raise AssertionError(f"live call cap of {self.cap} reached")
        self.calls += 1
        return self.llm.generate(prompt, cache=False)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 9 calls, shared by both tests."""

    llm: Optional[CappedLLM] = None
    result: Optional[Tuple[int, int, list]] = None  # set when the trials finish
    clean: Optional[str] = None  # the first live draft that passed the checker
    started = False

    @classmethod
    def setUpClass(cls):
        real = live_llm(needs={"text"}, call_budget=10)
        cls.llm = None if real is None else CappedLLM(real, LIVE_CALL_CAP)
        cls.result, cls.clean, cls.started = None, None, False

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def trial(self):
        result = mod.draft_summary(self.llm, mod.sample_record())
        passed = result.issues == [] and result.calls <= 3
        if passed and type(self).clean is None:
            type(self).clean = result.text
        return passed, (result.calls, result.issues)

    def trials(self) -> Tuple[int, int, list]:
        """Run the trials once, whichever test comes first."""
        cls = type(self)
        if not cls.started:
            mod.check_summary("", mod.sample_record())  # TODO 3 before any call
            cls.started = True
            cls.result = at_least(2, 3, self.trial)
        if cls.result is None:
            self.fail("the live trials did not finish; see the first live error")
        return cls.result

    def test_live_summary_passes_checker(self):
        passes, runs, details = self.trials()  # pylint: disable=unpacking-non-sequence
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_checker_catches_planted_claims(self):
        self.trials()
        draft = type(self).clean
        if draft is None:
            self.skipTest("no clean live draft to plant claims in")
        record = mod.sample_record()
        added = set(mod.check_summary(draft + SUMMARIES["planted"], record))
        added -= set(mod.check_summary(draft, record))
        self.assertEqual(added, set(FABRICATIONS))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
