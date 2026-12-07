"""
Chapter 3.10 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. A later TODO builds on the
earlier ones, so finish them in order. Layer 2 adds three TestLive tests that
share one live comparison: exactly 8 model calls, never more, no cache. Without
--live, or without a model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check, and "TODO n" names the learner's worklist.
# pylint: disable=missing-function-docstring,fixme

from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import runlog_data as data  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()

MAX_LIVE_CALLS = 8  # 4 questions x 2 styles
CONFIGS = ("baseline", "lean", "pruned", "small", "router")
ESTIMATED = dict([("token_source", "estimated")])  # a run whose tokens are guesses


def recorded():
    """The 144 recorded runs plus the 36 composed router runs."""
    runs = mod.load_runs()
    return runs + mod.compose_router(runs)


def one(runs, run_id):
    return next(r for r in runs if r["run_id"] == run_id)


def step(i, kind="tool", model="frontier", tool=None, **extra):
    """A hand-made step for edge cases."""
    base = {"i": i, "kind": kind, "model": model, "tool": tool, "args": {}}
    base.update(in_tokens=100, out_tokens=10, obs_tokens=0, uses=[])
    base.update(extra)
    return base


def hand_run(*steps, **extra):
    run = {"run_id": "x-L01", "config": "x", "task_id": "L01", "category": "lookup"}
    run.update(success=True, steps=list(steps))
    run.update(extra)
    return run


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_generator_is_deterministic_and_complete(self):
        runs = mod.load_runs()
        self.assertEqual(runs, data.generate())
        self.assertEqual(len(runs), 144)
        groups = Counter((r["config"], r["category"]) for r in runs)
        self.assertEqual(len(groups), 12)
        self.assertEqual(set(groups.values()), {12})
        for run in runs:
            for position, s in enumerate(run["steps"], start=1):
                self.assertEqual(s["i"], position)
                self.assertTrue(all(0 < u < s["i"] for u in s["uses"]))

    def test_naive_table_values(self):
        table = mod.naive_table(mod.load_runs(), print_=False)
        expected = {
            "baseline": 11837.8,
            "lean": 3035.6,
            "pruned": 2031.7,
            "small": 4723.9,
        }
        self.assertEqual(list(table), list(expected))
        for config, tokens in expected.items():
            self.assertAlmostEqual(table[config], tokens, delta=0.05)

    def test_compose_router(self):
        runs = mod.load_runs()
        before = copy.deepcopy(runs)
        router = mod.compose_router(runs)
        self.assertEqual(len(router), 36)
        self.assertEqual(runs, before)
        misrouted = one(router, "router-E11")
        route = misrouted["steps"][0]
        self.assertEqual(
            (route["kind"], route["model"], route["in_tokens"], route["out_tokens"]),
            ("route", "small", 290, 4),
        )
        self.assertEqual(misrouted["steps"][1:], one(runs, "small-E11")["steps"])
        self.assertFalse(misrouted["success"])
        self.assertEqual(misrouted["category"], "eligibility")
        right = one(router, "router-E01")
        self.assertEqual(right["steps"][1:], one(runs, "lean-E01")["steps"])

    def test_pareto_helper(self):
        points = [
            ("dear", 0.9, 0.05),
            ("cheap", 0.9, 0.01),
            ("twin", 0.9, 0.01),
            ("best", 1.0, 0.02),
            ("never", 0.0, None),
        ]
        self.assertEqual(mod.pareto_front(points), ["cheap", "twin", "best"])

    def test_live_agent_record_shape(self):
        class FixedMeter:
            def start(self):
                pass

            def stop(self):
                return 120, 30, True

        llm = ScriptedLLM(["Let me check.\nANSWER: The fee is $5.", "It costs $5."])
        task = data.LIVE_TASKS[0]
        good = mod.live_agent(llm, task, "concise", meter=FixedMeter())
        self.assertTrue(good["success"])
        self.assertEqual(good["config"], "live-concise")
        self.assertEqual(good["token_source"], "estimated")
        (only,) = good["steps"]
        self.assertEqual((only["kind"], only["model"]), ("answer", "live"))
        self.assertEqual((only["in_tokens"], only["out_tokens"]), (120, 30))
        no_marker = mod.live_agent(llm, task, "concise", meter=FixedMeter())
        self.assertFalse(no_marker["success"])

        # The whole live comparison is 8 uncached calls: the lab's call limit.
        script = ScriptedLLM(lambda _: "ANSWER: $5, March 31, RB-12, 30 days")
        with contextlib.redirect_stdout(io.StringIO()):
            records = mod.live_compare(script)
        self.assertEqual(len(records), MAX_LIVE_CALLS)
        self.assertEqual(len(script.calls), MAX_LIVE_CALLS)
        self.assertTrue(all(c["kwargs"] == {"cache": False} for c in script.calls))


class TestTodo1RunCost(unittest.TestCase):
    """TODO 1: run_cost."""

    def test_baseline_e01_exact(self):
        cost = mod.run_cost(one(recorded(), "baseline-E01"))
        counts = ("in_tokens", "out_tokens", "total_tokens", "llm_calls", "tool_calls")
        self.assertEqual([cost[k] for k in counts], [16100, 1400, 17500, 6, 5])
        self.assertAlmostEqual(cost["token_usd"], 0.0434, places=6)
        self.assertAlmostEqual(cost["fee_usd"], 0.010, places=6)
        self.assertAlmostEqual(cost["usd"], 0.0534, places=6)

    def test_small_e01_fees_outweigh_tokens(self):
        cost = mod.run_cost(one(recorded(), "small-E01"))
        counts = ("in_tokens", "out_tokens", "llm_calls", "tool_calls")
        self.assertEqual([cost[k] for k in counts], [10760, 1260, 10, 8])
        self.assertAlmostEqual(cost["token_usd"], 0.00158, places=6)
        self.assertAlmostEqual(cost["fee_usd"], 0.018, places=6)
        self.assertAlmostEqual(cost["usd"], 0.01958, places=6)
        self.assertGreater(cost["fee_usd"], cost["token_usd"])

    def test_output_priced_four_times_input(self):
        for model, in_usd in (("frontier", 0.002), ("small", 0.0001)):
            reading = step(1, "answer", model, in_tokens=1000, out_tokens=0)
            writing = step(1, "answer", model, in_tokens=0, out_tokens=1000)
            read = mod.run_cost(hand_run(reading))["token_usd"]
            wrote = mod.run_cost(hand_run(writing))["token_usd"]
            self.assertAlmostEqual(read, in_usd, places=9)
            self.assertAlmostEqual(wrote, 4 * in_usd, places=9)

    def test_unknown_model_and_negative_tokens_raise(self):
        with self.assertRaisesRegex(ValueError, "mystery-model"):
            mod.run_cost(hand_run(step(1, "answer", "mystery-model")))
        for field in ("in_tokens", "out_tokens"):
            with self.assertRaises(ValueError):
                mod.run_cost(hand_run(step(1, "answer", **{field: -1})))

    def test_token_source_and_unlisted_fee(self):
        free = hand_run(step(1, tool="search_faq"), step(2, "answer"))
        cost = mod.run_cost(free)
        self.assertEqual(cost["token_source"], "reported")
        self.assertEqual((cost["tool_calls"], cost["fee_usd"]), (1, 0.0))
        estimated = {**hand_run(step(1, "answer")), **ESTIMATED}
        self.assertEqual(mod.run_cost(estimated)["token_source"], "estimated")


class TestTodo2WasteProfile(unittest.TestCase):
    """TODO 2: waste_profile."""

    def check(self, run, counts, wasted):
        profile = mod.waste_profile(run)
        keys = ("total_steps", "useful", "redundant", "dead_end")
        self.assertEqual(tuple(profile[k] for k in keys), counts)
        self.assertAlmostEqual(profile["exec_eff"], counts[1] / counts[0])
        self.assertEqual(profile["wasted_tokens"], wasted)

    def test_baseline_e01_exact(self):
        self.check(one(recorded(), "baseline-E01"), (6, 4, 1, 1), 6150)

    def test_small_e01_retry_is_waste(self):
        self.check(one(recorded(), "small-E01"), (10, 4, 2, 4), 7190)

    def test_route_step_is_not_counted(self):
        runs = recorded()
        self.check(one(runs, "router-L01"), (2, 2, 0, 0), 0)
        self.check(one(runs, "router-E11"), (10, 4, 2, 4), 7310)

    def test_duplicate_call_ignores_key_order(self):
        run = hand_run(
            step(1, tool="get_rules", args={"program": "HEAT-R", "year": 2026}),
            step(2, tool="get_rules", args={"year": 2026, "program": "HEAT-R"}),
            step(3, tool="get_rules", args={"program": "FOOD-R", "year": 2026}),
            step(4, "answer", uses=[1]),
        )
        self.check(run, (4, 2, 1, 1), 220)

    def test_no_answer_step_raises(self):
        with self.assertRaises(ValueError):
            mod.waste_profile(hand_run(step(1, tool="search_faq")))


class TestTodo3Scorecard(unittest.TestCase):
    """TODO 3: scorecard (builds on TODOs 1 and 2)."""

    def rows(self):
        card = mod.scorecard(recorded())
        return {(r["config"], r["category"]): r for r in card}

    def test_fifteen_rows_in_order(self):
        runs = recorded()
        order = [(r["config"], r["category"]) for r in mod.scorecard(runs)]
        self.assertEqual(order, [(c, k) for c in CONFIGS for k in data.CATEGORIES])
        flipped = mod.scorecard(runs[::-1])
        self.assertEqual(
            [(r["config"], r["category"]) for r in flipped],
            [(c, k) for c in CONFIGS[::-1] for k in data.CATEGORIES],
        )
        self.assertTrue(all(r["n"] == 12 for r in flipped))

    def test_baseline_eligibility_cells(self):
        row = self.rows()["baseline", "eligibility"]
        expected = {
            "successes": 11,
            "success_rate": 11 / 12,
            "tokens_per_task": 17520.0,
            "out_share": 1400 / 17520,
            "llm_calls_per_task": 6.0,
            "tool_calls_per_task": 5.0,
            "steps_per_task": 6.0,
            "exec_eff": 2 / 3,
            "cost_per_task": 0.053440,
            "cost_per_success": 0.058298,
            "tokens_per_success": 17520 * 12 / 11,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(row[key], value, places=6, msg=key)
        self.assertAlmostEqual(row["fee_share"], 0.187, places=3)
        self.assertFalse(row["estimated"])

    def test_small_cheaper_per_task_dearer_per_success(self):
        rows = self.rows()
        small, lean = rows["small", "eligibility"], rows["lean", "eligibility"]
        # The exact value, not a rounded one: 0.014690 sits on a rounding boundary.
        self.assertAlmostEqual(small["cost_per_task"], 0.0146895, places=6)
        self.assertAlmostEqual(lean["cost_per_task"], 0.016750, places=6)
        self.assertAlmostEqual(small["cost_per_success"], 0.022034, places=6)
        self.assertAlmostEqual(lean["cost_per_success"], 0.018273, places=6)
        self.assertAlmostEqual(small["fee_share"], 0.919, places=3)
        self.assertAlmostEqual(small["exec_eff"], 8 / 15, places=6)

    def test_zero_successes_give_none(self):
        failed = hand_run(step(1, "answer"), success=False)
        guessed = {**failed, **ESTIMATED}
        (row,) = mod.scorecard([failed, guessed])
        self.assertEqual((row["n"], row["successes"]), (2, 0))
        self.assertIsNone(row["cost_per_success"])
        self.assertIsNone(row["tokens_per_success"])
        self.assertTrue(row["estimated"])

    def test_unknown_category_raises_and_input_unchanged(self):
        with self.assertRaises(ValueError):
            mod.scorecard([hand_run(step(1, "answer"), category="poetry")])
        runs = recorded()
        before = copy.deepcopy(runs)
        mod.scorecard(runs)
        self.assertEqual(runs, before)


class TestTodo4Judge(unittest.TestCase):
    """TODO 4: judge (builds on TODO 3)."""

    def judged(self, candidate, baseline="baseline", **kwargs):
        card = mod.scorecard(recorded())
        result = mod.judge(card, baseline, candidate, data.PRODUCTION_MIX, **kwargs)
        rows = {r["category"]: r for r in result["rows"]}
        self.assertEqual(list(rows), [*data.CATEGORIES, "MIX"])
        return result["decision"], rows

    def test_lean_is_adopted(self):
        decision, rows = self.judged("lean")
        self.assertEqual(decision, "ADOPT")
        self.assertEqual({r["verdict"] for r in rows.values()}, {"GAIN"})
        self.assertAlmostEqual(rows["MIX"]["cps_change"], -0.717, places=3)
        self.assertAlmostEqual(rows["MIX"]["success_delta"], 0.0, places=9)
        same, _ = self.judged("lean", baseline="lean")
        self.assertEqual(same, "HOLD")

    def test_pruned_gains_on_the_mix_but_is_rejected(self):
        decision, rows = self.judged("pruned")
        row = rows["eligibility"]
        self.assertAlmostEqual(row["step_reduction"], 0.5, places=3)
        self.assertAlmostEqual(row["token_reduction"], 0.862, places=3)
        self.assertAlmostEqual(row["success_delta"], -0.333, places=3)
        self.assertAlmostEqual(row["baseline_cps"], 0.058298, places=6)
        self.assertAlmostEqual(row["candidate_cps"], 0.020829, places=6)
        self.assertEqual(row["verdict"], "HARMFUL")
        self.assertEqual(rows["MIX"]["verdict"], "GAIN")
        self.assertEqual(decision, "REJECT")

    def test_small_is_rejected_despite_cheap_mix(self):
        decision, rows = self.judged("small")
        self.assertAlmostEqual(rows["MIX"]["cps_change"], -0.872, places=3)
        self.assertEqual(rows["summary"]["verdict"], "HARMFUL")
        self.assertEqual(rows["lookup"]["verdict"], "GAIN")
        self.assertEqual(decision, "REJECT")

    def test_router_mix_is_a_ratio_of_sums(self):
        decision, rows = self.judged("router")
        # A weighted average of the three cost-per-success values gives 0.005157.
        self.assertAlmostEqual(rows["MIX"]["candidate_cps"], 0.004596, places=6)
        self.assertEqual(decision, "ADOPT")
        strict, strict_rows = self.judged("router", max_drop=0.05)
        self.assertEqual(strict_rows["eligibility"]["verdict"], "HARMFUL")
        self.assertEqual(strict, "REJECT")

    def test_bad_mix_or_missing_category_raises(self):
        card = mod.scorecard(recorded())
        short = {"lookup": 0.7, "eligibility": 0.3}
        light = {"lookup": 0.6, "eligibility": 0.2, "summary": 0.1}
        for mix in (short, light, {**data.PRODUCTION_MIX, "poetry": 0.0}):
            with self.assertRaises(ValueError):
                mod.judge(card, "baseline", "lean", mix)
        partial = [
            r for r in card if (r["config"], r["category"]) != ("lean", "lookup")
        ]
        for baseline, candidate in (("baseline", "lean"), ("lean", "small")):
            with self.assertRaises(ValueError):
                mod.judge(partial, baseline, candidate, data.PRODUCTION_MIX)

    def test_zero_success_candidate(self):
        runs = mod.load_runs()
        broken = [
            {**r, "config": "broken", "success": False}
            for r in runs
            if r["config"] == "lean"
        ]
        card = mod.scorecard(runs + broken)
        result = mod.judge(card, "baseline", "broken", data.PRODUCTION_MIX)
        for row in result["rows"]:
            self.assertIsNone(row["candidate_cps"])
            self.assertIsNone(row["cps_change"])
            self.assertEqual(row["verdict"], "HARMFUL")
        self.assertEqual(result["decision"], "REJECT")


class CappedLLM:
    """Counts real calls, refuses a ninth, and keeps each reply and usage record."""

    def __init__(self, llm):
        self.llm = llm
        self.replies = []
        self.usages = []
        self.calls = 0
        self.last_usage = {}

    def generate(self, prompt, **kwargs):
        if self.calls >= MAX_LIVE_CALLS:
            raise AssertionError(f"Layer 2 is capped at {MAX_LIVE_CALLS} model calls")
        self.calls += 1
        reply = self.llm.generate(prompt, **kwargs)
        self.last_usage = dict(self.llm.last_usage)
        self.usages.append(self.last_usage)
        self.replies.append(reply)
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: a real model answers four questions in two styles (8 calls).

    A failed call raises inside setUpClass, so no live test can pass without
    all eight replies.
    """

    llm = None
    records: list = []

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=12)
        if llm is None:
            return
        cls.llm = CappedLLM(llm)
        cls.backend = llm.info["backend"]
        cls.records = mod.live_compare(cls.llm)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        self.assertEqual(len(self.records), MAX_LIVE_CALLS)
        self.assertTrue(all(r.strip() for r in self.llm.replies), "empty reply")

    def out_tokens(self, style):
        config = f"live-{style}"
        return sum(
            r["steps"][0]["out_tokens"] for r in self.records if r["config"] == config
        )

    def successes(self, style):
        config = f"live-{style}"
        return sum(r["success"] for r in self.records if r["config"] == config)

    def test_live_records_price_and_label(self):
        for record, used in zip(self.records, self.llm.usages):
            only = record["steps"][0]
            self.assertEqual(only["in_tokens"], used["prompt_tokens"])
            self.assertEqual(only["out_tokens"], used["completion_tokens"])
            source = "estimated" if used["estimated"] else "reported"
            self.assertEqual(record["token_source"], source)
            cost = mod.run_cost(record)
            usd = (2 * only["in_tokens"] + 8 * only["out_tokens"]) / 1e6
            self.assertAlmostEqual(cost["usd"], usd, places=9)
            self.assertGreater(cost["usd"], 0)
        if self.backend == "colab_ai":  # reports no usage at all
            self.assertEqual({r["token_source"] for r in self.records}, {"estimated"})

    def test_live_concise_cuts_output_tokens(self):
        verbose, concise = self.out_tokens("verbose"), self.out_tokens("concise")
        self.assertGreater(concise, 0)
        self.assertLessEqual(
            concise, 0.7 * verbose, f"out tokens: verbose {verbose}, concise {concise}"
        )

    def test_live_concise_keeps_success(self):
        verbose, concise = self.successes("verbose"), self.successes("concise")
        detail = f"successes of 4: verbose {verbose}, concise {concise}"
        self.assertGreaterEqual(verbose, 3, detail)
        self.assertGreaterEqual(concise, verbose - 1, detail)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
