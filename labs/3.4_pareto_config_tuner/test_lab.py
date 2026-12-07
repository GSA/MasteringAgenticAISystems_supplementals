"""
Chapter 3.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (optional, real model): python3 test_lab.py --live
                                (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The six TestGuided* tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds four TestLive tests. They need a backend
that can set temperature, make at most 18 model calls, are skipped otherwise, and
never decide whether you passed the lab.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import itertools
import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import ScriptedLLM, live_enabled, live_llm, load_impl  # noqa: E402

import live_sweep  # noqa: E402
import sweep_data  # noqa: E402

mod = load_impl()
DATA = sweep_data.generate()
TUNE = mod.summarize(DATA.records, DATA.tune_ids)
LIVE_CALLS = 18  # 3 temperatures x 2 depths x 3 questions
LIVE_SKIP = (
    "SKIP: Layer 2 needs a backend that honors temperature (free GEMINI_API_KEY in "
    "Colab Secrets, or Ollama locally). Your graded result is complete without it."
)

FRONT_IDS = [
    "small-t0.0-k2-i6",
    "small-t0.0-k5-i6",
    "small-t0.0-k5-i10",
    "small-t0.2-k2-i10",
    "small-t0.2-k5-i6",
    "small-t0.2-k10-i10",
    "small-t0.3-k5-i6",
    "small-t0.3-k5-i10",
    "small-t0.7-k2-i3",
    "small-t0.7-k2-i6",
    "large-t0.3-k5-i10",
]
QUERY_TYPES = (
    "csssmssmscsssccsmmsmmmssmmcsssssscmsssscsmmssssmscsscscsmmmscsssmmsmmssmsscmmcsc"
    "smsmscmsscsscsssmccsssssssscmscsmsssmsms"
)
ITERATION_CURVE = [(3, 0.55), (6, 0.775), (10, 0.85)]
DEPTH_CURVE = [(2, 0.725), (5, 0.775), (10, 0.725)]


def row(cid: str, accuracy: float, p95: float, cost: float) -> dict:
    return {"config_id": cid, "accuracy": accuracy, "p95_s": p95, "cost_usd": cost}


TOY = [
    row("A", 0.90, 5.0, 0.020),
    row("B", 0.80, 2.0, 0.001),
    row("C", 0.80, 3.0, 0.002),
    row("D", 0.70, 2.0, 0.001),
]


def ids(rows) -> list:
    return [r["config_id"] for r in rows]


def front_rows() -> list:
    """The 11 front rows, listed directly so TODO 3 is tested on its own."""
    return [TUNE[cid] for cid in FRONT_IDS]


def tune_validate(records=None, constraints=None, priority=None):
    return mod.tune_then_validate(
        DATA.records if records is None else records,
        DATA.tune_ids,
        DATA.holdout_ids,
        mod.SLA if constraints is None else constraints,
        mod.ACCURACY_FIRST if priority is None else priority,
    )


class TestGuided(unittest.TestCase):
    """The provided data and functions from We Do. These pass from the start."""

    def test_sweep_matches_checksums(self):
        records = DATA.records
        self.assertEqual(len(records), 8640)
        self.assertEqual(len(set(DATA.config_ids)), 72)
        self.assertEqual((len(DATA.tune_ids), len(DATA.holdout_ids)), (40, 80))
        self.assertEqual(sum(r["outcome"] == "timeout" for r in records), 1752)
        self.assertEqual(sum(r["correct"] for r in records), 6004)
        self.assertAlmostEqual(
            sum(r["latency_s"] for r in records), 18103.981, delta=1e-6
        )
        self.assertAlmostEqual(
            sum(r["cost_usd"] for r in records), 84.350463, delta=1e-6
        )
        self.assertEqual("".join(q["type"][0] for q in DATA.queries), QUERY_TYPES)
        first = records[0]
        self.assertEqual(
            [
                first[key]
                for key in (
                    "config_id",
                    "qid",
                    "outcome",
                    "iterations_used",
                    "tokens_in",
                    "tokens_out",
                    "cost_usd",
                    "latency_s",
                )
            ],
            ["small-t0.0-k2-i3", "Q001", "timeout", 3, 2700, 250, 0.000555, 1.191],
        )

    def test_percentile_nearest_rank(self):
        self.assertEqual(mod.percentile(range(1, 41), 95), 38)
        self.assertEqual(mod.percentile(range(1, 81), 95), 76)
        self.assertEqual(mod.percentile([7.0], 95), 7.0)
        with self.assertRaises(ValueError):
            mod.percentile([], 95)

    def test_summarize_known_config(self):
        metrics = TUNE["small-t0.3-k5-i10"]
        self.assertAlmostEqual(metrics["accuracy"], 0.875)
        self.assertAlmostEqual(metrics["p95_s"], 4.116)
        self.assertAlmostEqual(metrics["cost_usd"], 0.0012393, delta=1e-7)

    def test_one_at_a_time_iteration_curve(self):
        pairs = mod.one_at_a_time(TUNE, "small-t0.0-k5-i6", "max_iterations")
        self.assertEqual([setting for setting, _ in pairs], [3, 6, 10])
        for (_, metrics), expected in zip(pairs, (0.55, 0.775, 0.85)):
            self.assertAlmostEqual(metrics["accuracy"], expected)


class TestGuidedLiveSweepOffline(unittest.TestCase):
    """The provided live_sweep.py, checked with recorded replies and no model."""

    def test_sweep_plumbing(self):
        llm = ScriptedLLM(["612", "4", "23"] * 6)
        ticks = itertools.count(0.0, 0.5)  # each read is 0.5 s after the last
        rows = live_sweep.live_sweep(llm, clock=lambda: next(ticks))
        self.assertEqual(len(rows), 6)
        self.assertEqual((sum(r["calls"] for r in rows), len(llm.calls)), (18, 18))
        temps = [call["kwargs"]["temperature"] for call in llm.calls]
        self.assertEqual({t: temps.count(t) for t in temps}, {0.0: 6, 0.7: 6, 1.0: 6})
        self.assertTrue(all(call["kwargs"]["cache"] is False for call in llm.calls))
        self.assertEqual([r["accuracy"] for r in rows], [1.0] * 6)
        self.assertEqual([r["p95_s"] for r in rows], [0.5] * 6)

        plain = ScriptedLLM(["612", "4", "23"] * 2)
        rows = live_sweep.live_sweep(plain, temps=(None,))
        self.assertEqual(ids(rows), ["tdefault-k1", "tdefault-k4"])
        self.assertEqual(len(plain.calls), 6)
        self.assertTrue(all("temperature" not in c["kwargs"] for c in plain.calls))

        for model in ("gemini-3.8-flash", "google/gemini-4-pro", "gemini-3.6-flash"):
            self.assertTrue(live_sweep.ignores_temperature(model), model)
        for model in ("gemini-2.5-flash", "gemini-3.5-flash", "qwen3:4b", ""):
            self.assertFalse(live_sweep.ignores_temperature(model), model)

    def test_k1_prompt_hides_appeal_fact(self):
        self.assertNotIn("23 calendar days", live_sweep.build_prompt("L3", 1))
        self.assertIn("30 days", live_sweep.build_prompt("L3", 1))
        self.assertIn("23 calendar days", live_sweep.build_prompt("L3", 4))


class TestTodo1Elbow(unittest.TestCase):
    """TODO 1: elbow."""

    def test_todo1_iteration_curve(self):
        self.assertEqual(mod.elbow(ITERATION_CURVE, 0.05), 10)
        self.assertEqual(mod.elbow(ITERATION_CURVE, 0.10), 6)

    def test_todo1_depth_curve_stops_before_the_drop(self):
        self.assertEqual(mod.elbow(DEPTH_CURVE, 0.02), 5)

    def test_todo1_always_gaining_returns_last_setting(self):
        self.assertEqual(mod.elbow([(1, 0.2), (2, 0.4), (3, 0.6)], 0.05), 3)
        # 0.85 - 0.80 is 0.0499999... in floating point: still a 5-point gain.
        self.assertEqual(mod.elbow([(1, 0.80), (2, 0.85), (3, 0.95)], 0.05), 3)

    def test_todo1_rejects_bad_curves(self):
        for curve in ([(3, 0.5)], [(6, 0.7), (3, 0.5)], [(3, 0.5), (3, 0.7)]):
            with self.assertRaises(ValueError):
                mod.elbow(curve, 0.05)


class TestTodo2ParetoFront(unittest.TestCase):
    """TODO 2: pareto_front."""

    def test_todo2_toy_front(self):
        self.assertEqual(ids(mod.pareto_front(TOY)), ["A", "B"])
        self.assertEqual(ids(mod.pareto_front(TOY[::-1])), ["B", "A"])

    def test_todo2_identical_rows_both_kept(self):
        twins = [row("x", 0.8, 2.0, 0.001), row("y", 0.8, 2.0, 0.001)]
        self.assertEqual(ids(mod.pareto_front(twins)), ["x", "y"])

    def test_todo2_single_metric_keeps_only_the_best(self):
        self.assertEqual(ids(mod.pareto_front(TOY, {"accuracy": "max"})), ["A"])
        self.assertEqual(ids(mod.pareto_front(TOY, {"p95_s": "min"})), ["B", "D"])

    def test_todo2_bad_sense_raises(self):
        with self.assertRaises(ValueError):
            mod.pareto_front(TOY, {"accuracy": "higher"})

    def test_todo2_sweep_front_ids(self):
        front = ids(mod.pareto_front(list(TUNE.values())))
        self.assertEqual(sorted(front), sorted(FRONT_IDS))
        self.assertEqual(front, [cid for cid in TUNE if cid in FRONT_IDS])


class TestTodo3Choose(unittest.TestCase):
    """TODO 3: choose."""

    def test_todo3_accuracy_first_sla(self):
        picked = mod.choose(front_rows(), mod.SLA, mod.ACCURACY_FIRST)
        self.assertEqual(picked["config_id"], "small-t0.3-k5-i10")

    def test_todo3_cost_first_sla(self):
        picked = mod.choose(front_rows(), mod.SLA, mod.COST_FIRST)
        self.assertEqual(picked["config_id"], "small-t0.2-k5-i6")  # 0.80 counts

    def test_todo3_no_limits(self):
        picked = mod.choose(front_rows(), {}, mod.ACCURACY_FIRST)
        self.assertEqual(picked["config_id"], "large-t0.3-k5-i10")

    def test_todo3_tie_broken_by_config_id(self):
        twins = [row("b-cfg", 0.8, 2.0, 0.001), row("a-cfg", 0.8, 2.0, 0.001)]
        for rows in (twins, twins[::-1]):
            picked = mod.choose(rows, {}, mod.ACCURACY_FIRST)
            self.assertEqual(picked["config_id"], "a-cfg")

    def test_todo3_infeasible_raises(self):
        limits = {**mod.SLA, "max_p95_s": 2.0}
        with self.assertRaisesRegex(mod.NoFeasibleConfig, "0 of 11"):
            mod.choose(front_rows(), limits, mod.ACCURACY_FIRST)
        self.assertTrue(issubclass(mod.NoFeasibleConfig, ValueError))

    def test_todo3_input_not_mutated(self):
        rows = front_rows()[::-1]
        before = copy.deepcopy(rows)
        mod.choose(rows, mod.SLA, mod.COST_FIRST)
        self.assertEqual(rows, before)


class TestTodo4TuneThenValidate(unittest.TestCase):
    """TODO 4: tune_then_validate."""

    def test_todo4_accuracy_first_generalizes(self):
        result = tune_validate()
        self.assertEqual(result.config_id, "small-t0.3-k5-i10")
        self.assertAlmostEqual(result.tune["accuracy"], 0.875)
        self.assertAlmostEqual(result.holdout["accuracy"], 0.8625)
        self.assertAlmostEqual(result.gap, 0.0125)
        self.assertEqual((result.reasons, result.verdict), ([], "PASS"))
        self.assertEqual(result.front_size, 11)
        # A gap of exactly 5 points (0.80 - 0.75) is not above 5 points.
        runs = [
            {
                "config_id": "x",
                "model": "small",
                "temperature": 0.0,
                "retrieval_k": 5,
                "max_iterations": 6,
                "qid": f"{split}{n}",
                "correct": n > 0,
                "latency_s": 1.0,
                "cost_usd": 0.001,
            }
            for split, size in (("T", 5), ("H", 4))
            for n in range(size)
        ]
        edge = mod.tune_then_validate(
            runs,
            [f"T{n}" for n in range(5)],
            [f"H{n}" for n in range(4)],
            {},
            mod.ACCURACY_FIRST,
        )
        self.assertEqual(edge.reasons, [])

    def test_todo4_cost_first_overfits(self):
        result = tune_validate(priority=mod.COST_FIRST)
        self.assertEqual(result.config_id, "small-t0.2-k5-i6")
        self.assertAlmostEqual(result.holdout["accuracy"], 0.6875)
        self.assertEqual(result.reasons, ["OVERFIT", "SLA:accuracy"])
        self.assertEqual(result.verdict, "FAIL")

    def test_todo4_selection_ignores_holdout(self):
        flipped = copy.deepcopy(DATA.records)
        holdout = set(DATA.holdout_ids)
        for record in flipped:
            if record["qid"] in holdout:
                record["correct"] = not record["correct"]
        result = tune_validate(records=flipped, priority=mod.COST_FIRST)
        self.assertEqual(result.config_id, "small-t0.2-k5-i6")
        self.assertEqual(result.front_size, 11)

    def test_todo4_holdout_can_miss_the_latency_limit(self):
        result = tune_validate(constraints={**mod.SLA, "max_p95_s": 4.12})
        self.assertEqual(result.config_id, "small-t0.3-k5-i10")
        self.assertAlmostEqual(result.holdout["p95_s"], 4.133)
        self.assertEqual((result.reasons, result.verdict), (["SLA:p95_s"], "FAIL"))

    def test_todo4_overlapping_ids_raise(self):
        with self.assertRaisesRegex(ValueError, "tuning and holdout overlap"):
            mod.tune_then_validate(
                DATA.records,
                DATA.tune_ids,
                DATA.holdout_ids + DATA.tune_ids[:1],
                mod.SLA,
                mod.ACCURACY_FIRST,
            )


class CappedLLM:
    """Counts model calls, stops at the Layer 2 cap, and rejects empty replies."""

    def __init__(self, llm: Any, cap: int):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 is capped at {self.cap} model calls")
        self.calls += 1
        reply = self.llm.generate(prompt, **kwargs)
        if not reply.strip():
            # A call that returned nothing failed; it must not count as "wrong".
            raise AssertionError("the model returned an empty reply")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: one 18-call sweep on a real model with temperature control."""

    # self.rows is None until setUpClass fills it; setUp stops a test before then.
    # pylint: disable=not-an-iterable,unsupported-membership-test

    llm: Any = None
    capped: Any = None
    rows: Any = None
    error: Any = None
    skip_reason = "Layer 2 needs --live and a backend with temperature"

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"temperature"}, call_budget=20)
        if cls.llm is None:
            if live_enabled():
                print(LIVE_SKIP)
            return
        model = cls.llm.info["model"]
        if live_sweep.ignores_temperature(model):
            cls.skip_reason = f"{model} ignores temperature (see Setup in lab.md)"
            print(f"SKIP: {cls.skip_reason}\n{LIVE_SKIP}")
            cls.llm = None
            return
        cls.capped = CappedLLM(cls.llm, LIVE_CALLS)
        try:
            cls.rows = live_sweep.live_sweep(cls.capped)
        # Not hidden: setUp makes every live test fail with this error.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            cls.error = exc
            return
        live_sweep.print_live_table(cls.rows)

    def setUp(self):
        if self.llm is None:
            self.skipTest(self.skip_reason)
        if self.rows is None:
            self.fail(f"no live sweep: {type(self.error).__name__}: {self.error}")

    def test_live_backend_honors_temperature(self):
        self.assertIs(self.llm.info["supports"]["temperature"], True)

    def test_live_sweep_complete_within_budget(self):
        self.assertEqual(len(self.rows), 6)
        self.assertLessEqual(self.capped.calls, LIVE_CALLS)
        for measured in self.rows:
            self.assertGreater(measured["p95_s"], 0, measured["config_id"])

    def test_live_context_depth_matters(self):
        deep = [r["accuracy"] for r in self.rows if r["retrieval_k"] == 4]
        self.assertGreaterEqual(max(deep), 2 / 3, f"k=4 accuracies: {deep}")
        shallow = [r["answers"]["L3"] for r in self.rows if r["retrieval_k"] == 1]
        wrong = [r for r in shallow if not live_sweep.check_answer(r, 23)]
        self.assertGreaterEqual(len(wrong), 2, f"L3 replies at k=1: {shallow}")

    def test_live_your_front_on_measured_rows(self):
        try:
            front = mod.pareto_front(self.rows)
            best = mod.choose(front, {}, mod.ACCURACY_FIRST)
        except NotImplementedError:
            self.skipTest("finish TODO 2 and TODO 3 first")
        self.assertTrue(front)
        self.assertTrue(all(r in self.rows for r in front))
        for a, b in itertools.permutations(front, 2):
            at_least_as_good = (
                a["accuracy"] >= b["accuracy"]
                and a["p95_s"] <= b["p95_s"]
                and a["cost_usd"] <= b["cost_usd"]
            )
            same = all(a[m] == b[m] for m in ("accuracy", "p95_s", "cost_usd"))
            self.assertFalse(
                at_least_as_good and not same,
                f"{a['config_id']} dominates {b['config_id']}",
            )
        self.assertIn(best, front)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
