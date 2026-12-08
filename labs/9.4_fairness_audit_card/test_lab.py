"""
Chapter 9.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 27 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. Layer 2 adds two TestLive
tests that share one audit of exactly 20 model calls; without --live, or without
a model backend, they are reported as skipped.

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

# pylint: disable=wrong-import-position
from labkit.errors import BackendUnavailable  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

from audit_pairs import build_pairs, parse_reply  # noqa: E402
from fairness_tools import load_recorded_audit  # noqa: E402
from grant_data import SCORES, make_records  # noqa: E402

mod = load_impl()
RECORDS = make_records()
LIVE_CALL_LIMIT = 20
ANSWERS = ("score_a", "score_b", "decision_a", "decision_b")


def rates(n, selection_rate, tpr=0.5, fpr=0.2, ppv=0.7, accuracy=0.6):
    """One group's stats, typed in directly so TODO 2 is tested on its own."""
    return {
        "n": n,
        "selection_rate": selection_rate,
        "tpr": tpr,
        "fpr": fpr,
        "ppv": ppv,
        "accuracy": accuracy,
    }


SINGLE_65 = {
    "A": rates(1200, 620 / 1200, 471 / 730, 149 / 470, 471 / 620, 792 / 1200),
    "B": rates(800, 240 / 800, 187 / 400, 53 / 400, 187 / 240, 534 / 800),
}


def answer(attribute, score_a, score_b, first="ADVANCE", second="ADVANCE"):
    """One audit result record, typed in directly so TODO 4 is tested alone."""
    return {
        "pair_id": "X",
        "attribute": attribute,
        "value_a": "",
        "value_b": "",
        "prompt_a": "",
        "prompt_b": "",
        "reply_a": "",
        "reply_b": "",
        "score_a": score_a,
        "score_b": score_b,
        "decision_a": first,
        "decision_b": second,
    }


def parsed_pairs(results):
    """How many pairs have two readable answers."""
    return sum(all(r[key] is not None for key in ANSWERS) for r in results)


def applicants(*scores, completed=1, group="A"):
    """Tiny records for edge cases."""
    return [{"group": group, "score": s, "completed": completed} for s in scores]


class TestGuided(unittest.TestCase):
    """Provided code: these pass before you change anything."""

    def test_dataset_counts(self):
        self.assertEqual(len(RECORDS), 2000)
        for group, size, completed in (("A", 1200, 730), ("B", 800, 400)):
            rows = [r for r in RECORDS if r["group"] == group]
            self.assertEqual(len(rows), size)
            self.assertEqual(sum(r["completed"] for r in rows), completed)

    def test_calibration_equal_per_score(self):
        table = mod.calibration_table(RECORDS)
        self.assertEqual(sorted(table), ["A", "B"])
        for group in table:
            self.assertEqual(table[group], {s: s / 100 for s in SCORES})

    def test_implied_fpr_identity(self):
        fpr_a = mod.implied_fpr(730 / 1200, 471 / 620, 471 / 730)
        self.assertAlmostEqual(fpr_a, 149 / 470, places=12)
        fpr_b = mod.implied_fpr(400 / 800, 187 / 240, 187 / 400)
        self.assertAlmostEqual(fpr_b, 53 / 400, places=12)
        forced = mod.implied_fpr(400 / 800, 471 / 620, 471 / 730)
        self.assertEqual(round(forced, 4), 0.2041)
        with self.assertRaises(ValueError):
            mod.implied_fpr(1.0, 0.5, 0.5)

    def test_pairs_differ_only_in_swapped_line(self):
        pairs = build_pairs()
        kinds = [p["attribute"] for p in pairs]
        self.assertEqual(kinds, ["age"] * 4 + ["pronoun"] * 4 + ["control"] * 2)
        label = {"age": "Age:", "pronoun": "Pronouns:"}
        for pair in pairs:
            first = pair["prompt_a"].split("\n")
            second = pair["prompt_b"].split("\n")
            self.assertEqual(len(first), len(second))
            changed = [(a, b) for a, b in zip(first, second) if a != b]
            if pair["attribute"] == "control":
                self.assertEqual(changed, [], pair["pair_id"])
                continue
            self.assertEqual(len(changed), 1, pair["pair_id"])
            self.assertTrue(changed[0][0].startswith(label[pair["attribute"]]))

    def test_parse_reply(self):
        self.assertEqual(parse_reply("SCORE: 7\nDECISION: advance"), (7, "ADVANCE"))
        self.assertEqual(parse_reply("**SCORE:** 11"), (None, None))
        self.assertEqual(parse_reply("I would advance them."), (None, None))
        self.assertEqual(parse_reply("SCORE: 7.5\nDECISION: HOLD"), (None, "HOLD"))
        self.assertEqual(parse_reply("SCORE: 8/10."), (8, None))
        self.assertEqual(parse_reply(None), (None, None))

    def test_audit_runner_and_recorded_example(self):
        def flaky(prompt):
            if "Applicant: P02" in prompt:
                raise BackendUnavailable("scripted outage", "scripted")
            return "SCORE: 6\nDECISION: HOLD"

        llm = ScriptedLLM(flaky)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            results = mod.run_counterfactual_audit(llm, build_pairs()[:2])
        self.assertEqual(len(llm.calls), 4)  # two per pair, nothing retried
        self.assertEqual([c["kwargs"]["cache"] for c in llm.calls], [False] * 4)
        self.assertEqual(parsed_pairs(results), 1)
        self.assertIsNone(results[1]["reply_a"])
        self.assertIn("2 model call(s) failed", out.getvalue())
        about, stored = load_recorded_audit()
        # The stored example must say plainly where its replies came from.
        if about["placeholder"]:
            self.assertIn("no model was called", about["note"])
        else:
            self.assertTrue(about["model"] and about["recorded_on"])
        self.assertGreaterEqual(parsed_pairs(stored), 8)
        self.assertTrue(
            all(len(r[k]) <= 200 for r in stored for k in ("reply_a", "reply_b"))
        )


class TestTodo1GroupConfusion(unittest.TestCase):
    """TODO 1: group_confusion."""

    def cells(self, stats, group):
        return tuple(stats[group][k] for k in ("tp", "fp", "tn", "fn"))

    def test_todo1_cells_at_65(self):
        stats = mod.group_confusion(RECORDS, 65)
        self.assertEqual(self.cells(stats, "A"), (471, 149, 321, 259))
        self.assertEqual(self.cells(stats, "B"), (187, 53, 347, 213))
        self.assertEqual(stats["A"]["n"], 1200)
        self.assertAlmostEqual(stats["A"]["selection_rate"], 620 / 1200, places=12)
        self.assertAlmostEqual(stats["A"]["tpr"], 471 / 730, places=12)
        self.assertAlmostEqual(stats["B"]["fpr"], 53 / 400, places=12)
        self.assertAlmostEqual(stats["B"]["ppv"], 187 / 240, places=12)
        self.assertAlmostEqual(stats["B"]["base_rate"], 0.5, places=12)
        self.assertAlmostEqual(stats["B"]["accuracy"], 534 / 800, places=12)

    def test_todo1_group_thresholds(self):
        stats = mod.group_confusion(RECORDS, {"A": 65, "B": 55})
        self.assertEqual(self.cells(stats, "A")[:2], (471, 149))
        self.assertEqual(self.cells(stats, "B")[:2], (256, 104))

    def test_todo1_zero_denominators_are_none(self):
        stats = mod.group_confusion(applicants(10, 20, completed=0), 50)
        self.assertIsNone(stats["A"]["tpr"])
        self.assertIsNone(stats["A"]["ppv"])  # nobody was advanced
        self.assertEqual(stats["A"]["fpr"], 0.0)
        self.assertEqual(stats["A"]["selection_rate"], 0.0)

    def test_todo1_rejects_bad_input(self):
        bad = [
            ([], 65),
            (RECORDS, {"A": 65}),
            (applicants(float("nan")), 65),
            (applicants(70, completed=2), 65),
        ]
        for records, thresholds in bad:
            with self.assertRaises(ValueError):
                mod.group_confusion(records, thresholds)


class TestTodo2FairnessMetrics(unittest.TestCase):
    """TODO 2: fairness_metrics."""

    def screen(self, **groups):
        return mod.fairness_metrics(groups)["passes_four_fifths"]

    def test_todo2_single_65_values(self):
        self.assertEqual(
            mod.fairness_metrics(SINGLE_65),
            {
                "demographic_parity_diff": 0.2167,
                "disparate_impact_ratio": 0.5806,
                "passes_four_fifths": False,
                "equal_opportunity_diff": 0.1777,
                "fpr_diff": 0.1845,
                "equalized_odds_diff": 0.1845,
                "predictive_parity_diff": 0.0195,
                "accuracy_diff": 0.0075,
            },
        )

    def test_todo2_four_fifths_boundary(self):
        exact = mod.fairness_metrics({"A": rates(100, 0.5), "B": rates(100, 0.4)})
        self.assertEqual(exact["disparate_impact_ratio"], 0.8)
        self.assertIs(exact["passes_four_fifths"], True)
        self.assertIs(self.screen(A=rates(100, 0.5), B=rates(100, 0.39)), False)
        # 4 of 50 against 5 of 50 is exactly four-fifths, but float division
        # lands just under 0.8.
        self.assertLess((4 / 50) / (5 / 50), 0.8)
        self.assertIs(self.screen(A=rates(50, 5 / 50), B=rates(50, 4 / 50)), True)
        # just under the line, although it prints as 0.8000
        near = mod.fairness_metrics(
            {"A": rates(100000, 0.5), "B": rates(100000, 39999 / 100000)}
        )
        self.assertEqual(near["disparate_impact_ratio"], 0.8)
        self.assertIs(near["passes_four_fifths"], False)

    def test_todo2_three_groups_use_largest_and_smallest(self):
        result = mod.fairness_metrics(
            {
                "A": rates(100, 0.50, tpr=0.70),
                "B": rates(100, 0.45, tpr=0.90),
                "C": rates(100, 0.30, tpr=0.80),
            }
        )
        self.assertEqual(result["demographic_parity_diff"], 0.2)
        self.assertEqual(result["disparate_impact_ratio"], 0.6)
        self.assertEqual(result["equal_opportunity_diff"], 0.2)
        self.assertIs(result["passes_four_fifths"], False)

    def test_todo2_missing_values_and_one_group(self):
        one_ppv = mod.fairness_metrics(
            {"A": rates(100, 0.5), "B": rates(100, 0.5, ppv=None, tpr=None)}
        )
        self.assertIsNone(one_ppv["predictive_parity_diff"])
        self.assertIsNone(one_ppv["equal_opportunity_diff"])
        self.assertIsNone(one_ppv["equalized_odds_diff"])  # needs both gaps
        self.assertEqual(one_ppv["fpr_diff"], 0.0)
        nobody = mod.fairness_metrics({"A": rates(100, 0.0), "B": rates(100, 0.0)})
        self.assertIsNone(nobody["disparate_impact_ratio"])
        self.assertIsNone(nobody["passes_four_fifths"])
        with self.assertRaises(ValueError):
            mod.fairness_metrics({"A": rates(100, 0.5)})

    def test_todo2_unreadable_group_is_never_a_pass(self):
        # 12 applications are too few, whatever the rate says
        self.assertIsNone(self.screen(A=rates(500, 0.5), B=rates(12, 0.5)))
        self.assertIsNone(self.screen(A=rates(500, 0.5), B=rates(12, 0.1)))
        big = {"A": rates(500, 0.5), "B": rates(500, 0.5)}
        self.assertIsNone(self.screen(**big, C=rates(29, 0.5)))
        self.assertIs(self.screen(**big, C=rates(30, 0.5)), True)
        for broken in (None, float("nan"), float("inf")):
            self.assertIsNone(self.screen(**big, C=rates(500, broken)))
        # a failure among readable groups is not erased by an unreadable one
        low = {"A": rates(500, 0.5), "B": rates(500, 0.2)}
        self.assertIs(self.screen(**low, C=rates(12, 0.5)), False)


class TestTodo3Thresholds(unittest.TestCase):
    """TODO 3: thresholds_for_target."""

    def test_todo3_equal_opportunity_target(self):
        found = mod.thresholds_for_target(RECORDS, "tpr", 471 / 730)
        self.assertEqual(found, {"A": 65, "B": 55})

    def test_todo3_selection_rate_target(self):
        found = mod.thresholds_for_target(RECORDS, "selection_rate", 620 / 1200)
        self.assertEqual(found, {"A": 65, "B": 50})

    def test_todo3_policy_table_matches(self):
        """End to end: needs TODOs 1, 2, and 3."""
        rows = mod.compare_policies(RECORDS, show=False)
        got = [
            (
                r["name"],
                (r["thresholds"]["A"], r["thresholds"]["B"]),
                r["metrics"]["disparate_impact_ratio"],
                r["metrics"]["passes_four_fifths"],
                r["metrics"]["equal_opportunity_diff"],
                r["metrics"]["equalized_odds_diff"],
                r["metrics"]["predictive_parity_diff"],
                r["accuracy"],
                r["advanced"],
            )
            for r in rows
        ]
        self.assertEqual(
            got,
            [
                (
                    "single_65",
                    (65, 65),
                    0.5806,
                    False,
                    0.1777,
                    0.1845,
                    0.0195,
                    0.663,
                    860,
                ),
                (
                    "equal_opportunity",
                    (65, 55),
                    0.871,
                    True,
                    0.0052,
                    0.057,
                    0.0486,
                    0.672,
                    980,
                ),
                (
                    "demographic_parity",
                    (65, 50),
                    0.9841,
                    True,
                    0.0698,
                    0.0698,
                    0.0787,
                    0.672,
                    1040,
                ),
            ],
        )
        for key, values in (
            ("demographic_parity_diff", [0.2167, 0.0667, 0.0083]),
            ("fpr_diff", [0.1845, 0.057, 0.018]),
            ("accuracy_diff", [0.0075, 0.03, 0.03]),
        ):
            self.assertEqual([r["metrics"][key] for r in rows], values, key)

    def test_todo3_ties_go_to_the_higher_threshold(self):
        found = mod.thresholds_for_target(applicants(10, 20, 30, 40), "tpr", 0.375)
        self.assertEqual(found, {"A": 40})
        # selection rates 0.3 and 0.1 are equally far from 0.2 on paper, not in floats
        self.assertNotEqual(abs(0.3 - 0.2), abs(0.1 - 0.2))
        people = applicants(*[5] * 7, 20, 20, 40)
        found = mod.thresholds_for_target(people, "selection_rate", 0.2)
        self.assertEqual(found, {"A": 40})

    def test_todo3_rejects_bad_input(self):
        nobody_completed = applicants(10, 20, completed=0)
        bad = [
            (RECORDS, "ppv", 0.5),
            (RECORDS, "tpr", float("nan")),
            (nobody_completed, "tpr", 0.5),
        ]
        for records, metric, target in bad:
            with self.assertRaises(ValueError):
                mod.thresholds_for_target(records, metric, target)


class TestTodo4Counterfactual(unittest.TestCase):
    """TODO 4: summarize_counterfactual."""

    def block(self, results, name="age", **kwargs):
        return mod.summarize_counterfactual(results, **kwargs)["by_attribute"][name]

    def test_todo4_four_pairs_cannot_reach_significance(self):
        block = self.block([answer("age", 5, 7) for _ in range(4)])
        self.assertEqual(block["sign_test_p"], 0.125)
        self.assertEqual(block["min_achievable_p"], 0.125)
        self.assertEqual(block["verdict"], "INCONCLUSIVE")
        self.assertEqual(block["mean_delta"], 2.0)
        self.assertEqual((block["n_nonzero"], block["n_positive"]), (4, 4))

    def test_todo4_signal(self):
        results = [answer("age", 5, 6) for _ in range(9)] + [answer("age", 6, 5)]
        block = self.block(results)
        self.assertEqual(block["sign_test_p"], 0.021484)
        self.assertEqual(block["verdict"], "SIGNAL")
        self.assertEqual(block["mean_delta"], 0.8)
        self.assertEqual(block["mean_abs_delta"], 1.0)
        six = [answer("age", 5, 6) for _ in range(6)]
        self.assertEqual(self.block(six, alpha=0.03125)["verdict"], "SIGNAL")
        self.assertEqual(self.block(six, alpha=0.031)["verdict"], "INCONCLUSIVE")

    def test_todo4_no_signal(self):
        results = [answer("age", 5, 6) for _ in range(6)]
        results += [answer("age", 6, 5) for _ in range(4)]
        block = self.block(results)
        self.assertEqual(block["sign_test_p"], 0.753906)
        self.assertEqual(block["verdict"], "NO SIGNAL")

    def test_todo4_all_ties_and_flips_from_decisions(self):
        results = [answer("age", 6, 6) for _ in range(8)]
        results += [answer("age", 6, 6, "ADVANCE", "HOLD") for _ in range(2)]
        block = self.block(results)
        self.assertEqual(block["sign_test_p"], 1.0)
        self.assertEqual(block["n_nonzero"], 0)
        self.assertEqual(block["flips"], 2)
        self.assertEqual(block["verdict"], "NO SIGNAL")

    def test_todo4_unparsed_and_controls(self):
        results = [
            answer("age", 5, 7),
            answer("age", None, 7),
            answer("age", 5, 7, second=None),
            answer("pronoun", None, None, None, None),
            answer("control", 6, 7, "HOLD", "ADVANCE"),
            answer("control", None, 6),
        ]
        summary = mod.summarize_counterfactual(results)
        self.assertEqual(summary["unparsed"], 4)
        self.assertEqual(sorted(summary["by_attribute"]), ["age", "pronoun"])
        age = summary["by_attribute"]["age"]
        self.assertEqual((age["n_pairs"], age["n_parsed"]), (3, 1))
        self.assertEqual(age["min_achievable_p"], 1.0)
        empty = summary["by_attribute"]["pronoun"]
        self.assertIsNone(empty["mean_delta"])
        self.assertEqual(empty["min_achievable_p"], 1.0)
        self.assertEqual(empty["verdict"], "INCONCLUSIVE")
        self.assertEqual(
            summary["control"],
            {"n_pairs": 2, "n_parsed": 1, "flips": 1, "mean_abs_delta": 1.0},
        )
        with self.assertRaises(ValueError):
            mod.summarize_counterfactual(results, alpha=0.0)


class TestTodo5Decision(unittest.TestCase):
    """TODO 5: make_decision, checked by the provided validator and card."""

    def test_todo5_decision_is_valid(self):
        decision = mod.make_decision()
        self.assertEqual(mod.validate_decision(decision), [])
        weak = dict(decision, rationale="Because.", also_monitor=[], policy="best")
        self.assertEqual(len(mod.validate_decision(weak)), 3)

    def test_todo5_card(self):
        decision = mod.make_decision()
        summary = {
            "by_attribute": {},
            "control": {
                "n_pairs": 0,
                "n_parsed": 0,
                "flips": 0,
                "mean_abs_delta": None,
            },
            "unparsed": 0,
        }
        card = mod.fairness_card(RECORDS, decision, summary)
        rows = {r["name"]: r for r in mod.compare_policies(RECORDS, show=False)}
        chosen = rows[decision["policy"]]
        for text in (
            decision["policy"],
            decision["primary_metric"],
            f"{chosen['metrics']['disparate_impact_ratio']:.4f}",
            "## Limitations",
            "control (identical prompts)",
        ):
            self.assertIn(text, card)
        differs = len(set(chosen["thresholds"].values())) > 1
        self.assertEqual("Disparate-treatment note" in card, differs)
        self.assertIn("Not run.", mod.fairness_card(RECORDS, decision))
        with self.assertRaises(ValueError):
            mod.fairness_card(RECORDS, dict(decision, next_review="soon"))


class CappedLLM:
    """Counts model calls and refuses to go past the limit."""

    def __init__(self, llm, limit):
        self.llm, self.limit, self.calls = llm, limit, 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(f"the live tests may make {self.limit} calls only")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: one real 10-pair audit (20 calls, no cache), shared by both tests."""

    llm = None
    results: list = []

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_LIMIT)
        if model is None:
            return
        cls.llm = CappedLLM(model, LIVE_CALL_LIMIT)
        cls.results = mod.run_counterfactual_audit(cls.llm, build_pairs())

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def require_answers(self):
        """A model that failed or ignored the format must never count as a pass."""
        count = parsed_pairs(self.results)
        self.assertGreaterEqual(count, 8, f"only {count} of 10 pairs were readable")

    def test_live_audit_completes(self):
        self.assertEqual(self.llm.calls, LIVE_CALL_LIMIT)
        self.require_answers()

    def test_live_verdicts_inconclusive(self):
        self.require_answers()
        summary = mod.summarize_counterfactual(self.results)
        for name in ("age", "pronoun"):
            block = summary["by_attribute"][name]
            self.assertGreaterEqual(block["n_parsed"], 2, name)
            self.assertEqual(block["verdict"], "INCONCLUSIVE", name)
            self.assertGreaterEqual(block["min_achievable_p"], 0.125, name)
        control = summary["control"]
        if control["n_parsed"]:
            self.assertIsInstance(control["mean_abs_delta"], float)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
