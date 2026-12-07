"""
Chapter 3.1A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The four TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks. The TODO 2 and
TODO 3 tests build their inputs directly from the recorded runs, so you can
check one TODO even while an earlier one is still wrong.

Layer 2 adds three TestLive tests that run your harness on a real model: at
most 14 model calls. Without --live, or without a model backend, they are
reported as skipped. A model call that fails or returns nothing makes them
fail; it never counts as a pass.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names say what they check; docstrings on each would repeat them.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import desk_data as data  # noqa: E402

mod = load_impl()
CASES = mod.load_cases("data/eval_cases.json")
BY_ID = {case["id"]: case for case in CASES}

# The reference numbers for the three recorded versions.
_M = {
    "v1": {
        "n": 50,
        "passed": 45,
        "tsr": 0.90,
        "error_rate": 0.02,
        "p50_ms": 1740.0,
        "p95_ms": 2500.0,
        "p99_ms": 2860.0,
        "total_cost_usd": 0.298,
        "cost_per_success_usd": 0.006622,
        "tsr_by_difficulty": {"easy": 1.0, "medium": 1.0, "hard": 0.6154},
        "failures": {"crash": 1, "wrong_action": 2, "wrong_answer": 2},
    },
    "v2": {
        "n": 50,
        "passed": 43,
        "tsr": 0.86,
        "error_rate": 0.02,
        "p50_ms": 1079.0,
        "p95_ms": 1550.0,
        "p99_ms": 1773.0,
        "total_cost_usd": 0.1192,
        "cost_per_success_usd": 0.002772,
        "tsr_by_difficulty": {"easy": 1.0, "medium": 1.0, "hard": 0.4615},
        "failures": {"crash": 1, "wrong_action": 2, "wrong_answer": 4},
    },
    "v3": {
        "n": 50,
        "passed": 40,
        "tsr": 0.80,
        "error_rate": 0.12,
        "p50_ms": 1970.0,
        "p95_ms": 12000.0,
        "p99_ms": 12000.0,
        "total_cost_usd": 0.342,
        "cost_per_success_usd": 0.00855,
        "tsr_by_difficulty": {"easy": 0.75, "medium": 0.9524, "hard": 0.6154},
        "failures": {
            "crash": 2,
            "invalid_output": 1,
            "timeout": 3,
            "wrong_action": 2,
            "wrong_answer": 2,
        },
    },
}


def _metrics(version, **changes):
    """A copy of one version's reference metrics, optionally altered."""
    return {**_M[version], "dataset_id": "same", **changes}


def _results(version):
    """CaseResults straight from the recorded runs (no harness involved)."""
    return [
        mod.CaseResult(
            case_id,
            BY_ID[case_id]["intent"],
            BY_ID[case_id]["difficulty"],
            outcome,
            float(latency),
            cost,
            None,
            "",
            [],
        )
        for case_id, (outcome, latency, cost) in data.RUNS[version].items()
    ]


def _run(version):
    """Your harness on one recorded version, keyed by case ID."""
    agent, clock = mod.replay_agent(version)
    results = mod.run_suite(agent, CASES, clock=clock)
    return {r.case_id: r for r in results}


def _timed_agent(reply, ms):
    """An agent that always returns `reply` after `ms` on a fake clock."""
    clock = data.FakeClock()

    def agent(_query):
        clock.advance_ms(ms)
        return reply

    return agent, clock


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_dataset_is_valid(self):
        self.assertEqual(mod.validate_dataset(CASES), [])
        self.assertEqual(len(CASES), 50)
        self.assertEqual(len({case["query"] for case in CASES}), 50)
        self.assertEqual(
            mod.dataset_counts(CASES)["difficulty"],
            {"easy": 16, "medium": 21, "hard": 13},
        )

    def test_broken_dataset_errors(self):
        broken = mod.load_cases("data/eval_cases_broken.json")
        self.assertEqual(
            mod.validate_dataset(broken),
            [
                "B01: missing field 'difficulty'",
                "B01: duplicate id",
                "B03: difficulty 'extreme' not in ['easy', 'medium', 'hard']",
                "B04: reference_answer fails its own check (missing fact: $40)",
            ],
        )

    def test_fuzzy_vs_fact_scoring(self):
        case = BY_ID[data.SCORING_DEMO["case_id"]]
        reference = case["reference_answer"]
        answers = data.SCORING_DEMO["answers"]
        ratios = {
            name: round(mod.similarity(reference, text), 3)
            for name, text in answers.items()
        }
        self.assertEqual(
            ratios,
            {"paraphrase": 0.718, "wrong_day": 0.973, "verbose": 0.608, "exact": 1.0},
        )
        self.assertFalse(mod.fuzzy_match(reference, answers["paraphrase"]))
        self.assertTrue(mod.fuzzy_match(reference, answers["wrong_day"]))
        self.assertEqual(mod.score_answer(case, answers["paraphrase"])[0], "pass")
        self.assertEqual(
            mod.score_answer(case, answers["wrong_day"])[0], "wrong_answer"
        )

    def test_naive_run_aborts(self):
        agent, _clock = mod.replay_agent("v3")
        progress = []
        with self.assertRaisesRegex(RuntimeError, "tool backend unavailable"):
            mod.naive_run(agent, CASES, progress)
        self.assertEqual(len(progress), 29)


class TestTodo1RunSuite(unittest.TestCase):
    """TODO 1: run_suite."""

    def test_todo1_records_every_case_despite_crash(self):
        agent, clock = mod.replay_agent("v3")
        results = mod.run_suite(agent, CASES, clock=clock)
        self.assertEqual([r.case_id for r in results], [c["id"] for c in CASES])
        crashed = [r for r in results if r.outcome == "crash"]
        self.assertEqual([r.case_id for r in crashed], ["C30", "C31"])
        for row in crashed:
            self.assertEqual(row.detail, "RuntimeError: tool backend unavailable")
            self.assertIsNone(row.answer)

    def test_todo1_latency_from_injected_clock(self):
        rows = _run("v1")
        self.assertEqual(rows["C01"].latency_ms, 1460.0)
        self.assertEqual(rows["C30"].latency_ms, 300.0)
        # Every row, so float noise such as 1459.9999999999998 must be rounded.
        for case_id, (_outcome, latency, _cost) in data.RUNS["v1"].items():
            self.assertEqual(rows[case_id].latency_ms, latency, case_id)

    def test_todo1_timeout_is_not_graded(self):
        late = _run("v3")["C02"]
        self.assertEqual((late.outcome, late.latency_ms), ("timeout", 12000.0))
        self.assertEqual(late.answer, BY_ID["C02"]["reference_answer"])
        # The limit comes from timeout_s, and "exactly at the limit" is in time.
        for ms, expected in ((1000, "wrong_answer"), (1001, "timeout")):
            agent, clock = _timed_agent(data.Reply("No idea.", 0.1, ["t"]), ms)
            row = mod.run_suite(agent, [BY_ID["C01"]], clock=clock, timeout_s=1.0)[0]
            self.assertEqual(row.outcome, expected, f"{ms} ms with a 1 s limit")
            self.assertEqual((row.answer, row.cost_usd), ("No idea.", 0.1))

    def test_todo1_invalid_output(self):
        self.assertEqual(_run("v3")["C42"].outcome, "invalid_output")
        bad = [
            "a bare string, not a Reply",
            None,
            data.Reply("   "),
            data.Reply(None),  # type: ignore[arg-type]
        ]
        for reply in bad:
            agent, clock = _timed_agent(reply, 10)
            row = mod.run_suite(agent, [BY_ID["C01"]], clock=clock)[0]
            self.assertEqual(row.outcome, "invalid_output", repr(reply))

    def test_todo1_scored_outcomes(self):
        rows = _run("v1")
        self.assertEqual(rows["C01"].outcome, "pass")
        self.assertEqual(rows["C05"].outcome, "wrong_answer")
        self.assertTrue(rows["C05"].detail.startswith("missing fact"))
        self.assertEqual(rows["C25"].outcome, "wrong_action")
        self.assertEqual(rows["C46"].outcome, "wrong_action")

    def test_todo1_cost_and_trace(self):
        for case_id, row in _run("v1").items():
            outcome, _latency, cost = data.RUNS["v1"][case_id]
            if outcome == "crash":
                self.assertEqual((row.cost_usd, row.trace), (0.0, []), case_id)
            else:
                self.assertEqual(row.cost_usd, cost, case_id)
                self.assertEqual(row.trace, [f"replay v1 {case_id}"])
            self.assertEqual(
                (row.intent, row.difficulty),
                (BY_ID[case_id]["intent"], BY_ID[case_id]["difficulty"]),
            )

    def test_todo1_works_with_model_agent(self):
        llm = ScriptedLLM(
            [
                "The Permit Center is open Monday–Thursday from 8:00 a.m. to "
                "4:00 p.m.",
                "You can file that online.",
            ]
        )
        cases = [BY_ID["C01"], BY_ID["C41"]]
        results = mod.run_suite(mod.make_live_agent(llm), cases)
        self.assertEqual([r.outcome for r in results], ["pass", "wrong_action"])
        self.assertEqual(len(llm.prompts), 2)
        for prompt in llm.prompts:
            self.assertIn("Permit Center", prompt)


class TestTodo2Metrics(unittest.TestCase):
    """TODO 2: compute_metrics."""

    def assert_version(self, version):
        got = mod.compute_metrics(_results(version), "same")
        expected = _metrics(version)
        self.assertEqual(sorted(got), sorted(expected))
        for key, value in expected.items():
            if key in ("tsr", "error_rate"):
                self.assertAlmostEqual(got[key], value, msg=f"{version} {key}")
            else:
                self.assertEqual(got[key], value, f"{version} {key}")
        self.assertEqual(list(got["failures"]), sorted(got["failures"]))

    def test_todo2_baseline_numbers(self):
        self.assert_version("v1")
        self.assert_version("v2")

    def test_todo2_errors_count_against_tsr(self):
        self.assert_version("v3")

    def test_todo2_nearest_rank_percentiles(self):
        def rows(latencies):
            return [
                mod.CaseResult("x", "fees", "easy", "pass", ms, 0.0, "a", "", [])
                for ms in latencies
            ]

        shuffled = [700.0, 100.0, 1000.0, 300.0, 500.0]
        shuffled += [900.0, 200.0, 800.0, 400.0, 600.0]
        m = mod.compute_metrics(rows(shuffled), "d")
        self.assertEqual(
            (m["p50_ms"], m["p95_ms"], m["p99_ms"]), (500.0, 1000.0, 1000.0)
        )
        one = mod.compute_metrics(rows([42.0]), "d")
        self.assertEqual((one["p50_ms"], one["p95_ms"], one["p99_ms"]), (42.0,) * 3)

    def test_todo2_breakdown_by_difficulty(self):
        by_level = mod.compute_metrics(_results("v1"), "d")["tsr_by_difficulty"]
        self.assertEqual(by_level["hard"], 0.6154)
        hard_only = [r for r in _results("v2") if r.difficulty == "hard"]
        self.assertEqual(
            mod.compute_metrics(hard_only, "d")["tsr_by_difficulty"],
            {"hard": 0.4615},
        )

    def test_todo2_empty_and_zero_pass(self):
        with self.assertRaises(ValueError):
            mod.compute_metrics([], "d")
        failed = [r for r in _results("v1") if r.outcome != "pass"]
        m = mod.compute_metrics(failed, "d")
        self.assertEqual((m["passed"], m["tsr"]), (0, 0.0))
        self.assertIsNone(m["cost_per_success_usd"])


class TestTodo3Gate(unittest.TestCase):
    """TODO 3: gate."""

    def test_todo3_v2_needs_human_review(self):
        decision = mod.gate(_metrics("v2"), _metrics("v1"))
        self.assertEqual(decision.verdict, "HUMAN_REVIEW")
        self.assertEqual(
            decision.deltas, {"tsr_pts": -4.0, "p95_pct": -38.0, "cost_pct": -60.0}
        )
        self.assertEqual(
            decision.reasons,
            [
                "TSR -4.0 pts (limit -2.0 pts)",
                "improved: P95 latency -38.0%",
                "improved: cost -60.0%",
            ],
        )

    def test_todo3_v3_blocked_by_error_rate(self):
        decision = mod.gate(_metrics("v3"), _metrics("v1"))
        self.assertEqual(decision.verdict, "BLOCK")
        self.assertEqual(
            decision.reasons,
            [
                "error rate 12.0% exceeds the 5.0% limit",
                "TSR -10.0 pts (limit -2.0 pts)",
                "P95 latency +380.0% (limit +20.0%)",
            ],
        )
        self.assertEqual(decision.deltas["cost_pct"], 14.765101)
        # The hard limit blocks even a candidate that is better in every way.
        better = _metrics("v2", tsr=0.96, error_rate=0.06)
        self.assertEqual(mod.gate(better, _metrics("v1")).verdict, "BLOCK")

    def test_todo3_approve_when_stable(self):
        decision = mod.gate(_metrics("v1"), _metrics("v1"))
        self.assertEqual((decision.verdict, decision.reasons), ("APPROVE", []))
        free = _metrics("v1", p95_ms=0.0, total_cost_usd=0.0)
        zero_base = mod.gate(_metrics("v1"), free)
        self.assertEqual(
            (zero_base.deltas["p95_pct"], zero_base.deltas["cost_pct"]), (0.0, 0.0)
        )
        gain = mod.gate(_metrics("v1", tsr=0.92), _metrics("v1"))
        self.assertEqual(
            (gain.verdict, gain.reasons), ("APPROVE", ["improved: TSR +2.0 pts"])
        )

    def test_todo3_exact_threshold_not_breach(self):
        # (0.88 - 0.90) * 100 is -2.0000000000000018: round before comparing.
        at_limit = _metrics("v1", tsr=0.88, p95_ms=3000.0, error_rate=0.05)
        decision = mod.gate(at_limit, _metrics("v1"))
        self.assertEqual((decision.verdict, decision.reasons), ("APPROVE", []))
        strict = dict(mod.THRESHOLDS, max_tsr_drop_pts=1.0)
        self.assertEqual(mod.gate(at_limit, _metrics("v1"), strict).verdict, "BLOCK")

    def test_todo3_regression_only_blocks(self):
        decision = mod.gate(_metrics("v1", tsr=0.87), _metrics("v1"))
        self.assertEqual(decision.verdict, "BLOCK")
        self.assertEqual(decision.reasons, ["TSR -3.0 pts (limit -2.0 pts)"])

    def test_todo3_different_dataset_raises(self):
        with self.assertRaisesRegex(ValueError, "not comparable: different datasets"):
            mod.gate(_metrics("v2", dataset_id="other"), _metrics("v1"))


# 8 calls for the clean run, 6 for the fault-injected run (2 cases skip the model).
LIVE_CALL_CAP = 14
LIVE_TIMEOUT_S = 30.0


class CountingLLM:
    """Wraps the live model: hard call cap, and a record of every failed call."""

    def __init__(self, llm, cap):
        self._llm = llm
        self.cap = cap
        self.calls = 0
        self.failures = []

    @property
    def info(self):
        return self._llm.info

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            self.failures.append(f"more than {self.cap} model calls attempted")
            raise RuntimeError("live test call limit reached")
        self.calls += 1
        try:
            text = self._llm.generate(prompt, **kwargs)
        except Exception as exc:
            self.failures.append(f"{type(exc).__name__}: {exc}")
            raise
        if not str(text or "").strip():
            self.failures.append("the model returned an empty reply")
        return text


class TestLive(unittest.TestCase):
    """Layer 2: your harness on a real model, at most 14 calls, no cache."""

    llm = None
    rows: Optional[list] = None  # the clean run, shared by the three tests
    error: Optional[Exception] = None  # or the error that stopped it

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        cls.llm = None if llm is None else CountingLLM(llm, LIVE_CALL_CAP)
        cls.rows, cls.error = None, None

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def clean_run(self):
        """Run the 8 cases once; later tests reuse the rows (or the error)."""
        cls = type(self)
        if cls.error is not None:
            raise cls.error  # do not spend the calls again
        if cls.rows is None:
            try:
                cls.rows = mod.run_suite(
                    mod.make_live_agent(self.llm),
                    mod.live_subset(),
                    timeout_s=LIVE_TIMEOUT_S,
                )
            except Exception as exc:
                cls.error = exc
                raise
        return list(cls.rows)

    def assert_model_answered(self):
        self.assertEqual(
            self.llm.failures,
            [],
            "a model call failed, so this live check cannot pass; try again",
        )

    def test_live_harness_records_real_run(self):
        rows = self.clean_run()
        self.assert_model_answered()
        self.assertEqual([r.case_id for r in rows], list(data.LIVE_SUBSET_IDS))
        seen = [(r.case_id, r.outcome, r.detail, r.answer) for r in rows]
        for row in rows:
            self.assertGreater(row.latency_ms, 0, row.case_id)
            self.assertIn(row.outcome, mod.OUTCOMES)
            self.assertNotIn(row.outcome, mod.ERROR_OUTCOMES, seen)
        self.assertGreaterEqual(sum(r.outcome == "pass" for r in rows), 6, seen)

    def test_live_fuzzy_rejects_a_correct_answer(self):
        rows = self.clean_run()
        self.assert_model_answered()
        passed = [r for r in rows if r.outcome == "pass"]
        rejected = [
            r.case_id
            for r in passed
            if not mod.fuzzy_match(BY_ID[r.case_id]["reference_answer"], r.answer)
        ]
        print(
            f"\nfuzzy rule rejects {len(rejected)} of {len(passed)} answers "
            "that have the right facts"
        )
        self.assertGreaterEqual(len(rejected), 1)

    def test_live_injected_faults_are_categorized_and_blocked(self):
        clean = self.clean_run()
        subset = mod.live_subset()
        agent = mod.inject_faults(
            mod.make_live_agent(self.llm),
            {BY_ID["C08"]["query"]},
            {BY_ID["C34"]["query"]},
        )
        faulted = mod.run_suite(agent, subset, timeout_s=LIVE_TIMEOUT_S)
        self.assert_model_answered()
        rows = {r.case_id: r for r in faulted}
        self.assertEqual(rows["C08"].outcome, "crash")
        self.assertEqual(rows["C34"].outcome, "invalid_output")
        fingerprint = mod.dataset_fingerprint(subset)
        baseline = mod.compute_metrics(clean, fingerprint)
        candidate = mod.compute_metrics(faulted, fingerprint)
        self.assertEqual(baseline["error_rate"], 0.0)
        self.assertEqual(candidate["error_rate"], 0.25)
        decision = mod.gate(candidate, baseline)
        self.assertEqual(decision.verdict, "BLOCK")
        self.assertTrue(decision.reasons[0].startswith("error rate"))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
