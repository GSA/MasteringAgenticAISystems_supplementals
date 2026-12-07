"""
Chapter 4.2 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, optional): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that ask a real model
the same four questions with both prompts (8 calls, at most 16). Without --live,
or without any model backend, they are skipped. Layer 2 is not graded.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from dataclasses import astuple, fields, replace

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

# isort: split
import rollout_env as env  # noqa: E402

mod = load_impl()

CONCISE = env.RELEASES["v2.4-concise"]
TOOLFIRST = env.RELEASES["v2.4-toolfirst"]
SHORTCUT = env.RELEASES["v2.4-shortcut"]

TOOLFIRST_REASONS = [
    "success_rate -12.9 pp (limit 3.0 pp, z=3.13)",
    "p95_latency +3.09 s (limit 2.00 s)",
]
PAIRED_WAITING = [
    "success_rate: waiting n=4/100",
    "p95_latency: waiting n=4/100",
    "quality: waiting judged=4/20",
]
# (success, latency in seconds, judged, quality)
TOY = [
    (True, 2.0, True, 0.9),
    (False, 3.5, False, None),
    (True, 1.0, True, 0.6),
    (True, 9.0, False, None),
    (False, 4.0, True, 0.75),
]
LIVE_CALL_CAP = 16  # 8 for the first sample, 8 more only if the property fails


def toy_records(rows):
    return [env.Record(f"T{i}", 0.0, "canary", *row) for i, row in enumerate(rows, 1)]


def arm(records, name):
    return [r for r in records if r.version == name]


def stats(n=1000, successes=780, p95_s=4.5, judged=100, quality=0.85):
    """A hand-built WindowStats; the defaults look like a healthy stable arm."""
    return mod.WindowStats(n, successes, successes / n, p95_s, judged, quality)


def outcome(result):
    return (
        result.status,
        result.end_minute,
        result.final_pct,
        result.canary_exposure,
    )


def paired_fixture():
    fixture = os.path.join(HERE, "fixtures", "paired_rows.json")
    with open(fixture, encoding="utf-8") as handle:
        return json.load(handle)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_bucket_deterministic_and_sticky(self):
        self.assertEqual(env.bucket("PP-000000"), 47)
        self.assertEqual(env.bucket("PP-000001"), 97)
        for k in range(1000):
            cid = f"PP-{k:06d}"
            if env.is_canary(cid, 5):
                self.assertTrue(env.is_canary(cid, 25) and env.is_canary(cid, 50))

    def test_window_canary_counts(self):
        for pct, expected in ((5, 54), (25, 236), (50, 470)):
            records = env.serve_window(0, pct, CONCISE)
            self.assertEqual(len(records), 1000)
            self.assertEqual(len(arm(records, "canary")), expected)
        self.assertEqual(
            env.serve_window(0, 5, CONCISE), env.serve_window(0, 5, CONCISE)
        )

    def test_two_proportion_z(self):
        z = env.two_proportion_z
        self.assertAlmostEqual(z(780, 1000, 700, 1000), 4.0782, places=4)
        self.assertAlmostEqual(z(780, 1000, 72, 100), 1.369, places=3)
        self.assertEqual(z(0, 0, 5, 10), 0.0)
        self.assertEqual(z(5, 10, 0, 0), 0.0)

    def test_minutes_to_evidence(self):
        for daily, expected in ((5000, [1170, 240, 120]), (48000, [120, 30, 30])):
            got = [
                env.minutes_to_evidence(daily, pct, 0.10, 20, 100)
                for pct in (5, 25, 50)
            ]
            self.assertEqual(got, expected, daily)

    def test_paired_fixture_scoring(self):
        rows = paired_fixture()
        facts = {q["qid"]: q["facts"] for q in env.PAIRED_QUESTIONS}
        for row in rows:
            self.assertEqual(
                env.fact_coverage(row["reply"], facts[row["qid"]]), row["coverage"]
            )
            self.assertEqual(env.word_count(row["reply"]), row["words"])
        stable, canary = mod.paired_records(rows)
        self.assertEqual((len(stable), len(canary)), (4, 4))
        self.assertEqual({r.version for r in stable}, {"stable"})
        self.assertEqual({r.version for r in canary}, {"canary"})
        self.assertEqual(sum(r.success for r in canary), 3)
        self.assertAlmostEqual(sum(r.quality for r in canary) / 4, 0.917, places=3)


class TestTodo1Summarize(unittest.TestCase):
    """TODO 1: p95 and summarize."""

    def assert_stats(self, got, expected):
        for field, value, want in zip(fields(got), astuple(got), expected):
            if want is None:
                self.assertIsNone(value, field.name)
            else:
                self.assertIsNotNone(value, field.name)
                self.assertAlmostEqual(value, want, places=4, msg=field.name)

    def test_todo1_p95_is_nearest_rank(self):
        self.assertEqual(mod.p95([float(v) for v in range(20, 0, -1)]), 19.0)
        self.assertEqual(mod.p95([float(v) for v in range(1, 101)]), 95.0)
        self.assertEqual(mod.p95([7.0]), 7.0)
        self.assertIsNone(mod.p95([]))

    def test_todo1_toy_records(self):
        self.assert_stats(mod.summarize(toy_records(TOY)), (5, 3, 0.6, 9.0, 3, 0.75))

    def test_todo1_empty_input(self):
        self.assert_stats(mod.summarize([]), (0, 0, 0.0, None, 0, None))

    def test_todo1_unjudged_quality_is_ignored(self):
        rows = TOY + [(True, 1.0, False, 0.1)]
        got = mod.summarize(toy_records(rows))
        self.assertEqual((got.n, got.n_judged), (6, 3))
        self.assertAlmostEqual(got.mean_quality, 0.75)
        self.assertIsNone(mod.summarize(toy_records(TOY[1:2])).mean_quality)

    def test_todo1_concise_window0_canary(self):
        canary = arm(env.serve_window(0, 5, CONCISE), "canary")
        self.assert_stats(mod.summarize(canary), (54, 38, 0.7037, 6.28, 8, 0.88525))


class TestTodo2Verdict(unittest.TestCase):
    """TODO 2: canary_verdict."""

    def check(self, stable, canary, policy, action, reasons):
        got = mod.canary_verdict(stable, canary, policy)
        self.assertEqual((got.action, list(got.reasons)), (action, reasons))

    def test_todo2_pass_within_limits(self):
        self.check(stats(), stats(200, 156, judged=20), env.GATED, "PASS", [])
        # A drop of exactly 3.0 points is not a breach (0.78 - 0.75 > 0.03 in
        # floating point, so round the difference before comparing).
        strict_z = replace(env.GATED, z_crit=None)
        self.check(stats(), stats(successes=750), strict_z, "PASS", [])
        self.check(stats(), stats(quality=0.75), env.GATED, "PASS", [])

    def test_todo2_p95_boundary(self):
        self.check(stats(), stats(p95_s=6.5), env.GATED, "PASS", [])
        self.check(
            stats(),
            stats(p95_s=6.51),
            env.GATED,
            "ROLLBACK",
            ["p95_latency +2.01 s (limit 2.00 s)"],
        )

    def test_todo2_success_drop_needs_significance(self):
        small = stats(100, 72)
        self.check(stats(), small, env.GATED, "PASS", [])
        self.check(
            stats(),
            small,
            replace(env.GATED, z_crit=None),
            "ROLLBACK",
            ["success_rate -6.0 pp (limit 3.0 pp, z=1.37)"],
        )
        self.check(
            stats(10000, 7800),
            stats(2000, 1400),
            env.GATED,
            "ROLLBACK",
            ["success_rate -8.0 pp (limit 3.0 pp, z=7.72)"],
        )

    def test_todo2_too_few_requests_waits(self):
        waiting = ["success_rate: waiting n=60/100", "p95_latency: waiting n=60/100"]
        self.check(
            stats(), stats(60, 30, p95_s=9.5, judged=20), env.GATED, "WAIT", waiting
        )
        # n is the smaller of the two arms, whichever one that is.
        self.check(stats(60, 47, judged=20), stats(), env.GATED, "WAIT", waiting)

    def test_todo2_quality_needs_twenty_judged(self):
        self.check(
            stats(),
            stats(judged=19, quality=0.74),
            env.GATED,
            "WAIT",
            ["quality: waiting judged=19/20"],
        )
        self.check(
            stats(),
            stats(judged=20, quality=0.74),
            env.GATED,
            "ROLLBACK",
            ["quality -0.110 (limit 0.100)"],
        )

    def test_todo2_ops_only_ignores_quality(self):
        self.check(stats(), stats(quality=0.5), env.OPS_ONLY, "PASS", [])
        self.check(stats(), stats(judged=0, quality=None), env.OPS_ONLY, "PASS", [])

    def test_todo2_three_breaches_in_order(self):
        bad = stats(successes=700, p95_s=8.0, quality=0.70)
        success = "success_rate -8.0 pp (limit 3.0 pp, z=4.08)"
        latency = "p95_latency +3.50 s (limit 2.00 s)"
        self.check(
            stats(),
            bad,
            env.GATED,
            "ROLLBACK",
            [success, latency, "quality -0.150 (limit 0.100)"],
        )
        # A breach wins over a check that is still waiting, and only the
        # breaches are reported.
        thin = replace(bad, n_judged=5)
        self.check(stats(), thin, env.GATED, "ROLLBACK", [success, latency])


class TestTodo3Rollout(unittest.TestCase):
    """TODO 3: run_rollout."""

    def actions(self, result):
        return [row.action for row in result.timeline]

    def test_todo3_good_release_promoted(self):
        result = mod.run_rollout(CONCISE, env.GATED)
        self.assertEqual((result.release, result.policy), ("v2.4-concise", "gated"))
        self.assertEqual(outcome(result), ("PROMOTED", 150, 100, 889))
        self.assertEqual(list(result.reasons), [])
        self.assertEqual(self.actions(result), ["WAIT", "WAIT", "PASS", "PASS", "PASS"])
        self.assertEqual([r.pct for r in result.timeline], [5, 5, 5, 25, 50])
        self.assertEqual(
            [r.canary_n for r in result.timeline], [54, 109, 162, 402, 889]
        )
        self.assertEqual(
            [r.canary_judged for r in result.timeline], [8, 16, 21, 52, 103]
        )
        for stages in ((), (25, 5), (5, 5, 25), (0, 50), (50, 100)):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                mod.run_rollout(CONCISE, replace(env.GATED, stages=stages))

    def test_todo3_ops_regression_rolled_back(self):
        for policy in (env.GATED, env.OPS_ONLY):
            result = mod.run_rollout(TOOLFIRST, policy)
            name = policy.name
            self.assertEqual(outcome(result), ("ROLLED_BACK", 60, 5, 109), name)
            self.assertEqual(list(result.reasons), TOOLFIRST_REASONS, name)
            self.assertEqual(self.actions(result), ["WAIT", "ROLLBACK"], name)

    def test_todo3_quality_regression_needs_quality_gate(self):
        gated = mod.run_rollout(SHORTCUT, env.GATED)
        self.assertEqual(outcome(gated), ("ROLLED_BACK", 90, 5, 162))
        self.assertEqual(list(gated.reasons), ["quality -0.164 (limit 0.100)"])
        self.assertEqual(self.actions(gated), ["WAIT", "WAIT", "ROLLBACK"])
        ops = mod.run_rollout(SHORTCUT, env.OPS_ONLY)
        self.assertEqual(outcome(ops), ("PROMOTED", 120, 100, 845))
        self.assertEqual(list(ops.reasons), [])

    def test_todo3_paused_when_evidence_never_arrives(self):
        strict = replace(
            env.GATED, name="strict", min_judged=200, max_windows_per_stage=3
        )
        result = mod.run_rollout(CONCISE, strict)
        self.assertEqual(outcome(result), ("PAUSED", 90, 5, 162))
        self.assertEqual(self.actions(result), ["WAIT", "WAIT", "WAIT"])
        self.assertEqual(list(result.reasons), ["quality: waiting judged=21/200"])

    def test_todo3_cumulative_evidence(self):
        result = mod.run_rollout(CONCISE, env.GATED)
        served = judged = 0
        for index, row in enumerate(result.timeline):
            canary = arm(env.serve_window(index, row.pct, CONCISE), "canary")
            served += len(canary)
            judged += sum(r.judged for r in canary)
            self.assertEqual((row.window, row.end_minute), (index, 30 * (index + 1)))
            self.assertEqual((row.canary_n, row.canary_judged), (served, judged))
        self.assertEqual(result.canary_exposure, served)
        # The seed argument must reach the traffic: this seed ends differently.
        other = mod.run_rollout(CONCISE, env.GATED, seed=18)
        self.assertEqual(other.status, "ROLLED_BACK")

    def test_todo3_significance_prevents_false_rollback(self):
        no_test = replace(env.GATED, name="no-significance", z_crit=None)
        result = mod.run_rollout(CONCISE, no_test)
        self.assertEqual(outcome(result), ("ROLLED_BACK", 60, 5, 109))
        self.assertEqual(
            list(result.reasons), ["success_rate -6.5 pp (limit 3.0 pp, z=1.58)"]
        )
        naive = mod.run_rollout(CONCISE, env.NAIVE)
        self.assertEqual(outcome(naive), ("ROLLED_BACK", 30, 5, 54))
        self.assertEqual(mod.run_rollout(CONCISE, env.GATED).status, "PROMOTED")


class CappedLLM:
    """Refuses model call number LIVE_CALL_CAP + 1, whatever the backend does."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.left = cap

    def generate(self, prompt, **kwargs):
        if self.left <= 0:
            raise AssertionError(f"Layer 2 is capped at {LIVE_CALL_CAP} model calls")
        self.left -= 1
        return self.llm.generate(prompt, **kwargs)


def concise_is_shorter_and_complete(rows):
    """(passed, detail) for one paired sample of eight replies."""
    old = [r for r in rows if r["version"] == "v2.3"]
    new = [r for r in rows if r["version"] == "v2.4"]
    answered = len(old) == len(new) == 4 and all(r["reply"].strip() for r in rows)
    if not answered:
        return False, "a reply is missing or empty"
    old_words = sum(r["words"] for r in old) / 4
    new_words = sum(r["words"] for r in new) / 4
    coverage = sum(r["coverage"] for r in new) / 4
    detail = (
        f"mean words v2.4 {new_words:.1f} vs v2.3 {old_words:.1f}; "
        f"v2.4 mean coverage {coverage:.3f}"
    )
    return new_words < old_words and coverage >= 0.75, detail


class TestLive(unittest.TestCase):
    """Layer 2: a real model, 8 calls (16 if the first sample misses), no cache."""

    llm = None
    rows: list = []

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if llm is None:
            raise unittest.SkipTest(
                "no backend; graded result is complete without Layer 2"
            )
        cls.llm = CappedLLM(llm, LIVE_CALL_CAP)
        # A failed call raises here, so every live test errors instead of passing.
        cls.rows = mod.paired_sample(cls.llm, cache=False)

    def test_live_paired_sample_feeds_gate(self):
        self.assertEqual(len(self.rows), 8)
        for row in self.rows:
            self.assertTrue(row["reply"].strip(), f"{row['qid']} {row['version']}")
        print()
        mod.print_paired(self.rows)
        stable, canary = mod.paired_records(self.rows)
        verdict = mod.canary_verdict(
            mod.summarize(stable), mod.summarize(canary), env.GATED
        )
        self.assertEqual(
            (verdict.action, list(verdict.reasons)), ("WAIT", PAIRED_WAITING)
        )

    def test_live_concise_prompt_shorter_and_complete(self):
        first = [self.rows]  # trial 1 reuses the sample from setUpClass

        def trial():
            rows = first.pop() if first else mod.paired_sample(self.llm, cache=False)
            return concise_is_shorter_and_complete(rows)

        passes, runs, details = at_least(1, 2, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
