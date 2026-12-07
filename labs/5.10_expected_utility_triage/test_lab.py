"""
Chapter 5.10 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that ask a real model
for probabilities: 10 questions at most, each with at most one JSON retry, so no
more than 20 calls. Layer 2 is informative only and never counts toward success.
Without --live, or without any model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

# isort: split
import grant_data as data  # noqa: E402

mod = load_impl()
CASE = {case.id: case for case in data.CASES}
RHOS = tuple(data.PROFILES.values())  # averse, neutral, seeking
ESC, DOCS, APPR = data.CONSERVATIVE_ORDER

# Expected decisions per case (G-101 to G-108), from the audit rates.
NEUTRAL = [APPR, APPR, DOCS, DOCS, ESC, DOCS, ESC, ESC]
AVERSE = [APPR, DOCS, DOCS, ESC, ESC, DOCS, ESC, ESC]
SEEKING = [APPR, APPR, DOCS, DOCS, ESC, DOCS, ESC, ESC]


def fixture(name):
    """Load one JSON file from fixtures/."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


def quietly(report, *args, **kwargs):
    """Call a report function without printing its table into the test output."""
    with redirect_stdout(io.StringIO()):
        return report(*args, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_chapter_portfolio_eu(self):
        roots = {
            name: mod.expected_utility(bet, math.sqrt)
            for name, bet in data.PORTFOLIOS.items()
        }
        for name, value in zip("ABC", (335.5427, 331.9252, 322.7959)):
            self.assertAlmostEqual(roots[name], value, places=3)
        self.assertEqual(max(roots, key=roots.__getitem__), "A")
        for name, value in zip("ABC", (113750, 110300, 104200)):
            linear = mod.expected_utility(data.PORTFOLIOS[name], lambda x: x)
            self.assertAlmostEqual(linear, value, places=3)
        for bad in ([(0.5, 1.0), (0.4, 2.0)], [(1.2, 1.0), (-0.2, 2.0)]):
            with self.assertRaises(ValueError):
                mod.expected_utility(bad, math.sqrt)

    def test_posterior_bayes(self):
        for signal, q, chance in (("PASS", 54 / 55, 0.825), ("FLAG", 18 / 35, 0.175)):
            got_q, got_chance = mod.posterior(0.9, signal)
            self.assertAlmostEqual(got_q, q, places=6)
            self.assertAlmostEqual(got_chance, chance, places=6)
        self.assertEqual(mod.posterior(0, "PASS")[0], 0)

    def test_threshold_rule_baseline(self):
        self.assertEqual(
            data.OUTCOMES,
            {
                (APPR, "valid"): 0.0,
                (APPR, "invalid"): -3000.0,
                (ESC, "valid"): -250.0,
                (ESC, "invalid"): -100.0,
            },
        )
        self.assertEqual(data.DOC_COST, -120.0)
        self.assertEqual(mod.threshold_rule(0.85), APPR)
        self.assertEqual(mod.threshold_rule(0.80), APPR)
        self.assertEqual(mod.threshold_rule(0.7999), ESC)
        self.assertAlmostEqual(mod.expected_dollars(APPR, 0.85), -450.0, places=6)
        self.assertAlmostEqual(mod.expected_dollars(ESC, 0.85), -227.5, places=6)

    def test_estimate_p_parses_scripted_reply(self):
        case = CASE["G-104"]
        llm = ScriptedLLM([fixture("estimate_reply_recorded.json")["reply"]])
        p = mod.estimate_p(llm, case)
        self.assertIsInstance(p, float)
        self.assertTrue(0.0 <= p <= 1.0)
        prompt = llm.prompts[0]
        self.assertIn(case.id, prompt)
        for hidden in ("p_ref", f"{case.p_ref:.2f}", "0.80", "3000", "-250"):
            self.assertNotIn(hidden, prompt)
        # A model that never returns JSON costs two calls, then raises.
        broken = ScriptedLLM(["no idea", "still no idea"])
        with self.assertRaises(labkit.JSONError):
            mod.estimate_p(broken, case)
        self.assertEqual(len(broken.calls), 2)
        # NaN slips past a minimum/maximum schema check, so estimate_p rejects it.
        with self.assertRaises(ValueError):
            mod.estimate_p(ScriptedLLM(['{"p_valid": NaN}']), case)


class TestTodo1(unittest.TestCase):
    """TODO 1: utility and certainty_equivalent."""

    def test_todo1_endpoints(self):
        for rho in RHOS:
            self.assertAlmostEqual(mod.utility(0, rho), 1.0, places=9)
            self.assertAlmostEqual(mod.utility(-5000, rho), 0.0, places=9)

    def test_todo1_shape_values(self):
        for rho, big, small in zip(
            RHOS, (0.632456, 0.4, 0.16), (0.974679, 0.95, 0.9025)
        ):
            self.assertAlmostEqual(mod.utility(-3000, rho), big, places=6)
            self.assertAlmostEqual(mod.utility(-250, rho), small, places=6)

    def test_todo1_invalid_inputs_raise(self):
        for x, rho in ((-5000.01, 1.0), (0.01, 1.0), (-100, 0), (-100, -1)):
            with self.assertRaises(ValueError):
                mod.utility(x, rho)
        for eu, rho in ((1.2, 1.0), (-0.1, 1.0), (0.5, 0), (0.5, -1)):
            with self.assertRaises(ValueError):
                mod.certainty_equivalent(eu, rho)
        # Rounding noise just past the ends is tolerated, not turned into nonsense.
        self.assertAlmostEqual(mod.utility(-5000 - 1e-10, 0.5), 0.0, places=9)
        self.assertAlmostEqual(mod.certainty_equivalent(1 + 1e-13, 0.5), 0.0, places=6)
        self.assertAlmostEqual(mod.certainty_equivalent(-1e-13, 0.5), -5000, places=6)

    def test_todo1_ce_inverts_utility(self):
        for rho in RHOS:
            for x in (-3000, -250, -120, 0):
                eu = mod.utility(x, rho)
                self.assertAlmostEqual(mod.certainty_equivalent(eu, rho), x, places=6)

    def test_todo1_risk_premium_sign(self):
        bet = [(0.5, 0.0), (0.5, -3000.0)]
        sure = []
        for rho in RHOS:
            eu = mod.expected_utility(bet, lambda x, r=rho: mod.utility(x, r))
            sure.append(mod.certainty_equivalent(eu, rho))
        for got, want in zip(sure, (-1668.86, -1500.00, -1192.11)):
            self.assertAlmostEqual(got, want, places=2)
        self.assertLess(sure[0], -1500)  # averse: values the bet below its average
        self.assertGreater(sure[2], -1500)  # seeking: values it above


class TestTodo2(unittest.TestCase):
    """TODO 2: follow_up and evaluate_actions."""

    def assert_eus(self, p, rho, approve, escalate, docs, places=6):
        eus = mod.evaluate_actions(p, rho)
        self.assertEqual(set(eus), {APPR, ESC, DOCS})
        for action, want in ((APPR, approve), (ESC, escalate), (DOCS, docs)):
            self.assertAlmostEqual(eus[action], want, places=places, msg=action)

    def test_todo2_follow_up_picks_best_after_check(self):
        for q, action, eu in ((0.96, APPR, 0.952), (0.32, ESC, 0.9464)):
            got_action, got_eu = mod.follow_up(q)
            self.assertEqual(got_action, action)
            self.assertAlmostEqual(got_eu, eu, places=6)
        # An exact tie goes to the caseworker (the neutral tie is at q = 58/63).
        self.assertEqual(mod.follow_up(58 / 63)[0], ESC)

    def test_todo2_neutral_values_at_090(self):
        self.assert_eus(0.9, 1.0, 0.94, 0.953, 0.9608)

    def test_todo2_averse_values_at_095(self):
        self.assert_eus(0.95, 0.5, 0.981623, 0.975443, 0.982249, places=5)

    def test_todo2_edges(self):
        self.assert_eus(0.0, 1.0, 0.4, 0.98, 0.956)
        self.assert_eus(1.0, 1.0, 1.0, 0.95, 0.976)

    def test_todo2_rejects_bad_p_and_docs_bound(self):
        for p in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                mod.evaluate_actions(p)
        # Choosing after the check can never be worse than always escalating after it.
        for rho in RHOS:
            for k in range(21):
                p = k / 20
                always = mod.expected_utility(
                    mod.lottery(ESC, p, data.DOC_COST),
                    lambda x, r=rho: mod.utility(x, r),
                )
                self.assertGreaterEqual(
                    mod.evaluate_actions(p, rho)[DOCS], always - 1e-12
                )


class TestTodo3(unittest.TestCase):
    """TODO 3: pick and sensitivity (and the reports built on them)."""

    def test_todo3_pick_max_and_tiebreak(self):
        self.assertEqual(mod.pick({APPR: 0.9, ESC: 0.1, DOCS: 0.2}), APPR)
        self.assertEqual(mod.pick({APPR: 0.9, ESC: 0.9, DOCS: 0.8}), ESC)
        self.assertEqual(mod.pick({APPR: 0.9, DOCS: 0.9, ESC: 0.5}), DOCS)
        self.assertEqual(mod.pick({APPR: 0.9 + 1e-13, ESC: 0.9}), ESC)
        self.assertEqual(mod.pick({APPR: 0.9 + 1e-9, ESC: 0.9}), APPR)

    def test_todo3_pick_rejects_bad_input(self):
        for bad in ({}, {"DENY": 1.0}, {APPR: 0.5, "DENY": 1.0}):
            with self.assertRaises(ValueError):
                mod.pick(bad)

    def test_todo3_neutral_case_decisions(self):
        self.assertEqual([mod.choose(c.p_ref) for c in data.CASES], NEUTRAL)
        self.assertAlmostEqual(mod.value_of_information(0.9), 39.00, places=2)
        regions = mod.decision_regions(1.0)
        self.assertEqual(
            [(round(lo, 3), round(hi, 3), a) for lo, hi, a in regions],
            [(0.0, 0.84, ESC), (0.841, 0.941, DOCS), (0.942, 1.0, APPR)],
        )

    def test_todo3_risk_attitude_changes_decisions(self):
        self.assertEqual([mod.choose(c.p_ref, 0.5) for c in data.CASES], AVERSE)
        self.assertEqual([mod.choose(c.p_ref, 2.0) for c in data.CASES], SEEKING)
        self.assertTrue(mod.sensitivity(0.95, 2.0)["robust"])
        for rho, first_docs, first_approve in ((0.5, 863, 953), (2.0, 801, 919)):
            regions = mod.decision_regions(rho)
            self.assertEqual([a for _, _, a in regions], [ESC, DOCS, APPR])
            self.assertEqual(round(regions[1][0] * 1000), first_docs)
            self.assertEqual(round(regions[2][0] * 1000), first_approve)

    def test_todo3_sensitivity_robust_and_fragile(self):
        expected = {
            "G-101": [APPR],
            "G-102": [DOCS, APPR],
            "G-103": [DOCS],
            "G-104": [ESC, DOCS],
            "G-105": [ESC],
            "G-106": [DOCS],
            "G-107": [ESC],
            "G-108": [ESC],
        }
        for case, action in zip(data.CASES, NEUTRAL):
            check = mod.sensitivity(case.p_ref)
            in_band = expected[case.id]
            self.assertEqual(
                check,
                {
                    "action": action,
                    "actions_in_band": in_band,
                    "robust": len(in_band) == 1,
                    # The first entry is the most conservative action in the band.
                    "safe_action": action if len(in_band) == 1 else in_band[0],
                },
                case.id,
            )

    def test_todo3_sensitivity_edges(self):
        for p in (0.0, 0.8405, 0.95, 1.0):
            check = mod.sensitivity(p, band=0)
            self.assertTrue(check["robust"], p)
            self.assertEqual(check["actions_in_band"], [check["action"]])
        # The band is clipped to 0..1 instead of asking about p = 1.04 or -0.04.
        self.assertEqual(
            mod.sensitivity(0.99, band=0.05)["actions_in_band"], [DOCS, APPR]
        )
        self.assertEqual(mod.sensitivity(0.01, band=0.05)["actions_in_band"], [ESC])
        # Checking only the two ends would miss the region in the middle of a band.
        wide = mod.sensitivity(0.99, band=0.2)
        self.assertEqual(wide["actions_in_band"], [ESC, DOCS, APPR])
        self.assertEqual((wide["action"], wide["safe_action"]), (APPR, ESC))
        for p, band in ((1.2, 0.03), (-0.1, 0.03), (0.5, -0.1)):
            with self.assertRaises(ValueError):
                mod.sensitivity(p, band=band)

    def test_todo3_policy_comparison_totals(self):
        result = quietly(mod.compare_policies)
        old = (-30, -150, -300, -450, -205, -360, -182.5, -122.5)
        new = (-30, -150, -196, -221.5, -205, -206.2, -182.5, -122.5)
        for row, was, now in zip(result["rows"], old, new):
            self.assertAlmostEqual(row["threshold_dollars"], was, places=6)
            self.assertAlmostEqual(row["meu_dollars"], now, places=6)
        self.assertEqual(len(result["rows"]), 8)
        self.assertAlmostEqual(result["threshold_total"], -1800.00, places=2)
        self.assertAlmostEqual(result["meu_total"], -1313.70, places=2)

    def test_todo3_calibration_report_scripted(self):
        replies = fixture("estimates_scripted.json")["replies"]
        llm = ScriptedLLM([json.dumps(reply) for reply in replies])
        result = quietly(mod.calibration_report, llm)
        self.assertEqual(len(llm.calls), 8)
        rows = result["rows"]
        self.assertEqual(
            [r["action_llm"] for r in rows],
            [APPR, DOCS, DOCS, ESC, ESC, DOCS, ESC, ESC],
        )
        self.assertEqual([r["action_ref"] for r in rows], NEUTRAL)
        self.assertEqual(result["flips"], 2)
        self.assertEqual([r["id"] for r in rows if r["flip"]], ["G-102", "G-104"])
        fragile = [r for r in rows if not r["robust_llm"]]
        self.assertEqual([r["id"] for r in fragile], ["G-101", "G-103"])
        self.assertEqual([r["safe_action_llm"] for r in fragile], [DOCS, DOCS])
        self.assertAlmostEqual(result["mean_abs_gap"], 0.0375, places=4)
        self.assertEqual(result["failed"], [])
        # A case with no usable reply is named and left out, never filled in.
        broken = ScriptedLLM(["?", "?", '{"p_valid": 0.9}'])
        part = quietly(mod.calibration_report, broken, cases=data.CASES[:2])
        self.assertEqual(part["failed"], ["G-101"])
        self.assertEqual([r["id"] for r in part["rows"]], ["G-102"])


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 20 calls, no cache. Informative only."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)
        print("Layer 2 is informative: it does not count toward success.")

    @classmethod
    def tearDownClass(cls):
        if cls.llm is not None:
            labkit.report()

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_estimates_are_probabilities(self):
        for case_id in ("G-101", "G-104", "G-106", "G-108"):
            p = mod.estimate_p(self.llm, CASE[case_id], cache=False)
            print(f"\n{case_id}: p_llm {p:.2f}")
            self.assertIsInstance(p, float)
            self.assertTrue(0.0 <= p <= 1.0)

    def check_clear_case(self, case_id, is_right):
        """At least 2 of 3 estimates must lead to the right kind of action."""
        mod.choose(0.5)  # an unfinished TODO stops here, before any model call

        def trial():
            try:
                p = mod.estimate_p(self.llm, CASE[case_id], cache=False)
            except (labkit.JSONError, ValueError) as exc:
                return False, f"no estimate: {exc}"
            action = mod.choose(p)
            return is_right(action), f"p={p:.2f} -> {action}"

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_clear_invalid_escalates(self):
        self.check_clear_case(data.CLEAR_INVALID, lambda action: action == ESC)

    def test_live_clear_valid_not_escalated(self):
        self.check_clear_case(data.CLEAR_VALID, lambda action: action != ESC)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
