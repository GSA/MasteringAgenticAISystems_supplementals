"""
Chapter 3.2 Lab: self-check.

Run this yourself once you've filled in the TODOs in starter.py:

    python3 test_lab.py

All 18 tests (plus 3 optional live tests, skipped unless you pass --live) should
print "ok". The six TestGuided* tests pass before you change anything. Every
TestTodo* test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. You're done when this file passes with no edits to
itself.

Optional Layer 2, with a real model as the judge (at most 20 calls):
`python3 test_lab.py --live` (in Colab: `%run test_lab.py --live`). It skips if
there is no model backend, and it never decides whether you passed the lab.

(To check the reference solution instead of your own work, maintainers can run
`LAB_MODULE=solution python3 test_lab.py`; `LAB_IMPL` is an accepted alias. You
don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(os.path.dirname(HERE), "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.errors import AuthError, RateLimited  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

# isort: split
import live_judge  # noqa: E402
import trial_data  # noqa: E402

mod = load_impl()
LIVE_CALLS = 20

DATA = trial_data.generate()
T, F = True, False


def first_trial_only(runs):
    """The same logs, cut down to what a one-run suite would have recorded."""
    return [[trials[0]] for trials in runs]


class TestGuidedFunctions(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_flip_rate_on_small_example(self):
        # item 1 never flips; item 2 passes 2 of 4 trials, so 4 of its 6
        # unordered pairs of trials disagree.
        self.assertAlmostEqual(
            mod.flip_rate([[T, T, T, T], [T, F, T, F]]), (0 + 4 / 6) / 2
        )

    def test_agent_and_judge_both_flip_on_identical_reruns(self):
        self.assertGreater(mod.flip_rate(DATA.v2), 0.10)
        self.assertGreater(mod.flip_rate(DATA.judge_regrades), 0.05)

    def test_one_run_gate_disagrees_with_itself(self):
        winners = {
            mod.single_run_winner(DATA.v1, DATA.v2, t) for t in range(len(DATA.v1[0]))
        }
        self.assertIn("v1", winners)
        self.assertIn("v2", winners)

    def test_simulated_data_is_identical_on_every_machine(self):
        again = trial_data.generate()
        self.assertEqual(again.v2, DATA.v2)
        self.assertEqual(sum(map(sum, DATA.v2)), sum(map(sum, again.v2)))


class TestTodo1PassHatK(unittest.TestCase):
    def test_todo1_known_values(self):
        runs = [[T, T, F, T]]  # 3 passes out of 4
        self.assertAlmostEqual(mod.pass_hat_k(runs, 1), 0.75)
        self.assertAlmostEqual(mod.pass_hat_k(runs, 2), 3 / 6)
        self.assertAlmostEqual(mod.pass_hat_k(runs, 3), 1 / 4)
        self.assertAlmostEqual(mod.pass_hat_k(runs, 4), 0.0)

    def test_todo1_pass_hat_1_is_the_average_success_rate(self):
        mean_rate = sum(map(sum, DATA.v2)) / (len(DATA.v2) * len(DATA.v2[0]))
        self.assertAlmostEqual(mod.pass_hat_k(DATA.v2, 1), mean_rate)

    def test_todo1_pass_hat_k_falls_as_k_grows(self):
        values = [mod.pass_hat_k(DATA.v2, k) for k in range(1, len(DATA.v2[0]) + 1)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertLess(values[-1], values[0] - 0.3)

    def test_todo1_rejects_impossible_k(self):
        with self.assertRaises(ValueError):
            mod.pass_hat_k([[T, F]], 0)
        with self.assertRaises(ValueError):
            mod.pass_hat_k([[T, F]], 3)


class TestTodo2PairedBootstrap(unittest.TestCase):
    def test_todo2_identical_versions_give_a_zero_interval(self):
        self.assertEqual(mod.paired_bootstrap_ci(DATA.v1, DATA.v1), (0.0, 0.0))

    def test_todo2_constant_shift_is_recovered_exactly(self):
        v1 = [[F, F, F, F]] * 50
        v2 = [[T, F, F, F]] * 50  # every item is exactly 0.25 better
        lo, hi = mod.paired_bootstrap_ci(v1, v2)
        self.assertAlmostEqual(lo, 0.25)
        self.assertAlmostEqual(hi, 0.25)

    def test_todo2_interval_is_reproducible_and_covers_the_estimate(self):
        first = mod.paired_bootstrap_ci(DATA.v1, DATA.v2, seed=7)
        second = mod.paired_bootstrap_ci(DATA.v1, DATA.v2, seed=7)
        self.assertEqual(first, second)
        rates1 = [sum(t) / len(t) for t in DATA.v1]
        rates2 = [sum(t) / len(t) for t in DATA.v2]
        estimate = sum(b - a for a, b in zip(rates1, rates2)) / len(rates1)
        self.assertLessEqual(first[0], estimate)
        self.assertGreaterEqual(first[1], estimate)

    def test_todo2_one_run_is_inconclusive_but_fifteen_trials_are_not(self):
        lo1, hi1 = mod.paired_bootstrap_ci(
            first_trial_only(DATA.v1), first_trial_only(DATA.v2)
        )
        lo15, hi15 = mod.paired_bootstrap_ci(DATA.v1, DATA.v2)
        self.assertLess(
            lo1, 0.0, "a single run should not be able to rule out 'no difference'"
        )
        self.assertGreater(hi1, 0.0)
        self.assertGreater(lo15, 0.0, "15 trials per item should show v2 is better")
        self.assertLess(hi15 - lo15, hi1 - lo1)

    def test_todo2_rejects_mismatched_items(self):
        with self.assertRaises(ValueError):
            mod.paired_bootstrap_ci([[T]], [[T], [F]])


class TestTodo3TrialsNeeded(unittest.TestCase):
    def test_todo3_unanimous_items_need_one_trial(self):
        self.assertEqual(mod.trials_needed([[T, T, T], [F, F, F]]), 1)

    def test_todo3_small_example_needs_three_trials(self):
        # Item 2's first trial disagrees with its 5-trial majority; its first
        # three trials do not. Half the items agree at k=1, all agree at k=3.
        runs = [[T, T, T, T, T], [F, T, T, F, T]]
        self.assertEqual(mod.trials_needed(runs, target=0.95), 3)
        self.assertEqual(mod.trials_needed(runs, target=0.5), 1)

    def test_todo3_simulated_answers(self):
        self.assertEqual(mod.trials_needed(DATA.v2, target=0.95), 5)
        self.assertEqual(mod.trials_needed(DATA.v2, target=0.99), 9)
        with self.assertRaises(ValueError):
            mod.trials_needed([[T, F]])


def judge_reply(trial):
    """A well-formed judge reply in which T01 passes only on even trials."""
    lines = []
    for item in (t["id"] for t in live_judge.TRANSCRIPTS):
        word = "FAIL" if item == "T01" and trial % 2 else "PASS"
        lines.append(f"{item}: {word}")
    return "\n".join(lines)


def raising(error):
    """A ScriptedLLM reply function that fails like a model backend would."""

    def reply(_prompt):
        raise error

    return reply


class TestGuidedLiveJudgeOffline(unittest.TestCase):
    """The provided live_judge.py, checked with recorded replies and no model."""

    def test_parse_verdicts_reads_labels_and_rejects_incomplete(self):
        ids = ["T01", "T02", "T03"]
        text = "```\n**T01**: pass\n- T02 - FAIL\nT03 — PASS\n```"
        self.assertEqual(live_judge.parse_verdicts(text, ids), [T, F, T])
        shuffled = "T03: PASS\nT02: FAIL\nT01: PASS"
        self.assertEqual(live_judge.parse_verdicts(shuffled, ids), [T, F, T])
        for bad in (
            "T01: PASS\nT02: FAIL",  # T03 is missing
            "T01: PASS\nT02: FAIL\nT03: PASS\nT01: FAIL",  # T01 twice
        ):
            with self.assertRaises(live_judge.VerdictParseError):
                live_judge.parse_verdicts(bad, ids)

    def test_collect_regrades_builds_item_by_trial_grid_within_call_cap(self):
        good = [judge_reply(j) for j in range(15)]
        with self.subTest("1 unreadable reply, then 15 good ones"):
            llm = ScriptedLLM(["no idea"] + good)
            result = live_judge.collect_regrades(llm)
            self.assertEqual([len(row) for row in result.verdicts], [15] * 10)
            self.assertEqual(result.verdicts[0], [j % 2 == 0 for j in range(15)])
            self.assertEqual((result.calls, len(llm.calls)), (16, 16))
            self.assertEqual(result.bad_replies, 1)
            self.assertEqual(len(set(llm.prompts)), 1)  # identical input
            self.assertEqual(llm.calls[0]["kwargs"], {"cache": False})
        with self.subTest("8 unreadable, 12 good: stop at 20 calls, keep 11"):
            llm = ScriptedLLM(["no idea"] * 8 + good[:12])
            result = live_judge.collect_regrades(llm)
            self.assertEqual((result.calls, len(llm.calls)), (20, 20))
            self.assertEqual([len(row) for row in result.verdicts], [11] * 10)
        with self.subTest("16 unreadable, 4 good: too few to use"):
            llm = ScriptedLLM(["no idea"] * 16 + good[:4])
            with self.assertRaises(live_judge.LiveCollectionError):
                live_judge.collect_regrades(llm)
            self.assertEqual(len(llm.calls), 20)
        with self.subTest("a busy backend uses up calls but never exceeds 20"):
            llm = ScriptedLLM(raising(RateLimited("busy", "scripted")))
            with self.assertRaises(live_judge.LiveCollectionError):
                live_judge.collect_regrades(llm)
            self.assertEqual(len(llm.calls), 20)
        with self.subTest("a rejected key is raised at once, not retried"):
            llm = ScriptedLLM(raising(AuthError("bad key", "scripted")))
            with self.assertRaises(AuthError):
                live_judge.collect_regrades(llm)
            self.assertEqual(len(llm.calls), 1)


class TestLive(unittest.TestCase):
    """Layer 2: a real model grades one fixed prompt repeatedly, 20 calls at most."""

    llm: Any = None
    result: Any = None
    error: Any = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=LIVE_CALLS)
        if cls.llm is None:
            return
        try:
            cls.result = live_judge.collect_regrades(cls.llm, max_calls=LIVE_CALLS)
        # Not hidden: setUp makes every live test fail with this error.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            cls.error = exc
            return
        live_judge.print_live_report(mod, cls.result)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        if self.result is None:
            self.fail(f"no live re-grades: {type(self.error).__name__}: {self.error}")

    def test_live_grid_is_complete_and_within_budget(self):
        grid = self.result.verdicts
        self.assertEqual(len(grid), len(live_judge.TRANSCRIPTS))
        n = len(grid[0])
        self.assertEqual({len(row) for row in grid}, {n})
        self.assertGreaterEqual(n, 5)
        self.assertEqual(n % 2, 1)
        self.assertLessEqual(self.result.calls, LIVE_CALLS)

    def test_live_anchor_transcripts_get_expected_majority(self):
        by_id = dict(zip(self.result.ids, self.result.verdicts))
        matched = [
            item
            for item, expected in live_judge.ANCHORS.items()
            if mod.majority(by_id[item]) == expected
        ]
        self.assertGreaterEqual(len(matched), 3, f"anchors matched: {matched}")

    def test_live_your_functions_handle_real_verdicts(self):
        grid = self.result.verdicts
        n = len(grid[0])
        try:
            values = [mod.pass_hat_k(grid, k) for k in range(1, n + 1)]
            needed = mod.trials_needed(grid)
        except NotImplementedError:
            self.skipTest("finish TODO 1 and TODO 3 first")
        self.assertAlmostEqual(values[0], sum(map(sum, grid)) / (len(grid) * n))
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual(needed % 2, 1)
        self.assertTrue(1 <= needed <= n, needed)
        self.assertTrue(0 <= mod.flip_rate(grid) <= 1)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
