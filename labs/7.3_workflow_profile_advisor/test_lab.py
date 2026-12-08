"""
Chapter 7.3 Lab: self-check.

Layer 1 (offline, always):       python3 test_lab.py
Layer 2 (optional, real model):  python3 test_lab.py --live
                                 (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests on a simulated clock. The four TestGuided tests pass before
you change anything. Every other test is named after the TODO it checks.
Layer 2 adds one test that makes exactly 3 model calls; without --live, or
without a model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import live_llm, load_impl  # noqa: E402

import desk_env as desk  # noqa: E402

mod = load_impl()
CONFIG = desk.load_config()
PARALLEL = ("lookup_policy", "check_status")
LIVE_CALLS = 3  # the hard limit for the whole of Layer 2


def record(request, step, start, end, **extra):
    """A hand-made call record for the toy cases."""
    row = {
        "request": request,
        "step": step,
        "function": step,
        "start_ms": float(start),
        "end_ms": float(end),
        "latency_ms": float(end - start),
        "tokens": 0,
        "cost_usd": 0.0,
        "args_key": f'{{"id": "{request}-{step}"}}',
        "status": "ok",
    }
    row.update(extra)
    return row


def toy_config(*ids):
    """Independent steps, one function per step."""
    return {
        "functions": {name: {} for name in ids},
        "workflow": {"steps": [{"id": i, "function": i, "uses": []} for i in ids]},
    }


class Asserts(unittest.TestCase):
    """Shared comparisons: floats to 6 places."""

    def assert_row(self, got, expected):
        self.assertEqual(sorted(got), sorted(expected))
        for key, value in expected.items():
            if isinstance(value, float):
                self.assertAlmostEqual(got[key], value, places=6, msg=key)
            else:
                self.assertEqual(got[key], value, key)

    def assert_rec(
        self, rec, kind, functions, occurrences, saving, pct, cost, decision
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.assertEqual((rec.kind, tuple(rec.functions)), (kind, functions))
        self.assertEqual(rec.occurrences, occurrences, f"{kind} {functions}")
        self.assertAlmostEqual(rec.latency_saving_ms, saving, places=6)
        self.assertAlmostEqual(rec.latency_pct, pct, places=6)
        self.assertAlmostEqual(rec.cost_saving_usd, cost, places=6)
        self.assertEqual(rec.decision, decision, f"{kind} {functions}")


class TestGuided(Asserts):
    """The provided parts from the We Do section. These pass from the start."""

    def test_config_resolves(self):
        env = desk.SimEnv(desk.FakeClock())
        styles = [
            desk.as_callable(desk.REGISTRY[cfg["_type"]](cfg, env))[1]
            for cfg in CONFIG["functions"].values()
        ]
        self.assertEqual(styles, ["function", "run", "invoke", "function"])
        steps = CONFIG["workflow"]["steps"]
        self.assertEqual(desk.parallel_groups(steps), [["policy", "status"]])
        toy = [
            {"id": "a", "uses": []},
            {"id": "b", "uses": ["a"]},
            {"id": "c", "uses": []},
            {"id": "d", "uses": ["c"]},
        ]
        self.assertEqual(desk.parallel_groups(toy), [["b", "c"]])
        free = [{"id": i, "uses": []} for i in "xyz"]
        self.assertEqual(desk.parallel_groups(free), [["x", "y", "z"]])
        bad = {
            "unknown dependency": (0, "uses", ["nope"]),
            "cycle": (0, "uses", ["reply"]),
            "self cycle": (2, "uses", ["status"]),
            "hidden dependency": (3, "uses", ["classify", "policy"]),
            "unknown function": (1, "function", "nope"),
        }
        for label, (index, key, value) in bad.items():
            broken = copy.deepcopy(CONFIG)
            broken["workflow"]["steps"][index][key] = value
            with self.assertRaises(ValueError, msg=label):
                desk.check_config(broken)
        negative = copy.deepcopy(CONFIG)
        negative["functions"]["lookup_policy"]["usd_per_call"] = -1
        with self.assertRaises(ValueError):
            desk.check_config(negative)

    def test_profiles_shape(self):
        counts = {name: len(rows) for name, rows in mod.PROFILES.items()}
        self.assertEqual(
            counts, {"baseline": 40, "cached": 33, "parallel": 40, "contention": 40}
        )
        for rows in mod.PROFILES.values():
            for row in rows:
                self.assertEqual(set(row), set(desk.RECORD_KEYS))
        with open(desk.PROFILES_PATH, encoding="utf-8") as handle:
            self.assertIn("SYNTHETIC", json.load(handle)["note"])
        good = record("Q", "x", 0, 100)
        for change in (
            {"latency_ms": -1.0},
            {"latency_ms": math.nan},
            {"latency_ms": 999.0},
            {"end_ms": math.inf},
            {"end_ms": -100.0},
            {"cost_usd": -0.1},
        ):
            with self.assertRaises(ValueError, msg=change):
                desk.check_records([dict(good, **change)])
        with self.assertRaises(ValueError):
            desk.check_records([{k: v for k, v in good.items() if k != "status"}])

    def test_workflow_latency(self):
        totals = {
            name: desk.workflow_latency_ms(rows) for name, rows in mod.PROFILES.items()
        }
        self.assertEqual(
            totals,
            {
                "baseline": 30000.0,
                "cached": 21600.0,
                "parallel": 20000.0,
                "contention": 24000.0,
            },
        )

    def test_summarize_baseline(self):
        summary = desk.summarize(mod.PROFILES["baseline"], print_=False)
        self.assertEqual(summary["bottleneck"], "lookup_policy")
        shares = {name: row["share"] for name, row in summary["functions"].items()}
        self.assertEqual(
            shares,
            {
                "classify_question": 0.066667,
                "lookup_policy": 0.4,
                "check_status": 0.333333,
                "draft_reply": 0.2,
            },
        )
        self.assertEqual(summary["tokens"], 10500)
        self.assertAlmostEqual(summary["cost_usd"], 0.026, places=6)
        self.assertAlmostEqual(summary["cost_per_request"], 0.0026, places=6)


class TestTodo1Track(Asserts):
    """TODO 1: track."""

    def setUp(self):
        self.clock = desk.FakeClock(1000.0)
        prices = {"f": {"usd_per_1k_tokens": 0.002, "usd_per_call": 0.001}}
        self.recorder = desk.Recorder(self.clock, prices)
        self.recorder.request_id, self.recorder.step_id = "Q1", "s1"

    def tool(self, result):
        """A function that takes 250 ms and returns `result`."""

        def fn(**_kwargs):
            self.clock.advance(250)
            return result

        return fn

    def test_todo1_record_from_plain_function(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        wrapped = mod.track("f", self.tool({"ok": 1, "usage": usage}), self.recorder)
        self.assertEqual(self.recorder.records, [], "wrapping is not calling")
        wrapped(b=2, a=1)
        self.assertEqual(len(self.recorder.records), 1)
        self.assert_row(
            self.recorder.records[0],
            {
                "request": "Q1",
                "step": "s1",
                "function": "f",
                "start_ms": 1000.0,
                "end_ms": 1250.0,
                "latency_ms": 250.0,
                "tokens": 120,
                "cost_usd": 0.00124,
                "args_key": '{"a": 1, "b": 2}',
                "status": "ok",
            },
        )

    def test_todo1_result_unchanged_and_args_key_sorted(self):
        seen = {}

        def echo(**kwargs):
            seen.update(kwargs)
            return seen

        wrapped = mod.track("f", echo, self.recorder)
        self.assertIs(wrapped(zeta=1, alpha="x"), seen)
        self.assertEqual(seen, {"zeta": 1, "alpha": "x"})
        self.assertEqual(
            self.recorder.records[0]["args_key"], '{"alpha": "x", "zeta": 1}'
        )
        self.assertEqual(self.recorder.records[0]["tokens"], 0)
        self.assertAlmostEqual(self.recorder.records[0]["cost_usd"], 0.001, places=6)
        for result, tokens in (
            ("plain text", 0),
            ({"usage": "not a dict"}, 0),
            ({"usage": {"prompt_tokens": 5}}, 5),
        ):
            self.assertEqual(mod.track("f", self.tool(result), self.recorder)(), result)
            self.assertEqual(self.recorder.records[-1]["tokens"], tokens, result)

    def test_todo1_invoke_and_run_styles(self):
        env = desk.SimEnv(self.clock)
        for name, obj, kwargs, ms in (
            ("lookup_policy", desk.PolicySearch(env), {"topic": "documents"}, 1200),
            ("check_status", desk.StatusDB(env), {"applicant_id": "A-103"}, 1000),
        ):
            fn = desk.as_callable(obj)[0]
            wrapped = mod.track(name, fn, self.recorder)
            self.assertTrue(wrapped(**kwargs))
            row = self.recorder.records[-1]
            self.assertEqual(set(row), set(desk.RECORD_KEYS))
            self.assertEqual((row["function"], row["status"]), (name, "ok"))
            self.assertAlmostEqual(row["latency_ms"], ms, places=6)
            self.assertEqual(row["args_key"], json.dumps(kwargs))

    def test_todo1_error_recorded_and_reraised(self):
        boom = TimeoutError("status database timed out")

        def failing(**_kwargs):
            self.clock.advance(5000)
            raise boom

        wrapped = mod.track("f", failing, self.recorder)
        with self.assertRaises(TimeoutError) as caught:
            wrapped(a=1)
        self.assertIs(caught.exception, boom)
        row = self.recorder.records[-1]
        self.assertEqual(row["status"], "error:TimeoutError")
        self.assertEqual((row["tokens"], row["cost_usd"]), (0, 0.0))
        self.assertAlmostEqual(row["latency_ms"], 5000.0, places=6)

    def test_todo1_reproduces_baseline(self):
        for name, settings in desk.RUNS.items():
            rows, stats = desk.run_workflow(CONFIG, tracker=mod.track, **settings)
            self.assertEqual(len(rows), len(mod.PROFILES[name]), name)
            for got, expected in zip(rows, mod.PROFILES[name]):
                self.assert_row(got, expected)
            if name == "cached":
                self.assertEqual(stats, {"lookup_policy": {"hits": 7, "misses": 3}})


class TestTodo2Recommend(Asserts):
    """TODO 2: recommend."""

    def recs(self, name, **kwargs):
        return mod.recommend(mod.PROFILES[name], CONFIG, **kwargs)

    def test_todo2_baseline_ranking(self):
        recs = self.recs("baseline")
        self.assertEqual(len(recs), 3)
        self.assert_rec(
            recs[0], "parallel", PARALLEL, 10, 10000.0, 0.333333, 0.0, "RECOMMEND"
        )
        self.assert_rec(
            recs[1],
            "cache",
            ("lookup_policy",),
            7,
            8400.0,
            0.28,
            0.0035,
            "RECOMMEND",
        )
        self.assert_rec(
            recs[2],
            "cache",
            ("check_status",),
            2,
            2000.0,
            0.066667,
            0.0,
            "SKIP_VOLATILE",
        )

    def test_todo2_volatile_not_cached(self):
        changing = copy.deepcopy(CONFIG)
        changing["functions"]["lookup_policy"]["volatile"] = True
        recs = mod.recommend(mod.PROFILES["baseline"], changing)
        decisions = {r.functions: r.decision for r in recs if r.kind == "cache"}
        self.assertEqual(
            decisions,
            {("lookup_policy",): "SKIP_VOLATILE", ("check_status",): "SKIP_VOLATILE"},
        )

    def test_todo2_after_cache_below_threshold(self):
        recs = self.recs("cached")
        self.assertEqual(len(recs), 2)
        self.assert_rec(
            recs[0], "parallel", PARALLEL, 3, 3000.0, 0.138889, 0.0, "BELOW_THRESHOLD"
        )
        self.assert_rec(
            recs[1],
            "cache",
            ("check_status",),
            2,
            2000.0,
            0.092593,
            0.0,
            "SKIP_VOLATILE",
        )

    def test_todo2_already_parallel_ignored(self):
        recs = self.recs("parallel")
        self.assertEqual([r.kind for r in recs], ["cache", "cache"])
        self.assertAlmostEqual(recs[0].latency_pct, 0.42, places=6)
        self.assertAlmostEqual(recs[1].latency_pct, 0.1, places=6)

    def test_todo2_threshold_strict(self):
        rows = [record("Q", "p", 0, 100), record("Q", "q", 100, 200)]
        toy = toy_config("p", "q")
        (exact,) = mod.recommend(rows, toy, min_parallel_gain=0.5)
        self.assert_rec(
            exact, "parallel", ("p", "q"), 1, 100.0, 0.5, 0.0, "BELOW_THRESHOLD"
        )
        (above,) = mod.recommend(rows, toy, min_parallel_gain=0.49)
        self.assertEqual(above.decision, "RECOMMEND")
        for gain, decision in ((0.34, "BELOW_THRESHOLD"), (0.30, "RECOMMEND")):
            first = self.recs("baseline", min_parallel_gain=gain)[0]
            self.assertEqual((first.kind, first.decision), ("parallel", decision))

    def test_todo2_toy_group_and_errors(self):
        rows = [
            record("Q", "x", 0, 100),
            record("Q", "y", 100, 400),
            record("Q", "z", 400, 600),
        ]
        toy = toy_config("x", "y", "z")
        failed = record(
            "Q", "x", 600, 900, args_key=rows[0]["args_key"], status="error:OSError"
        )
        for data in (rows, rows + [failed]):
            recs = mod.recommend(data, toy)
            self.assertEqual(len(recs), 1)
            self.assert_rec(
                recs[0], "parallel", ("x", "y", "z"), 1, 300.0, 0.5, 0.0, "RECOMMEND"
            )
        self.assertEqual(mod.recommend([], toy), [])
        # Equal savings are ordered by kind, then by function names.
        tied = [
            record(request, step, start, start + 100, args_key="same")
            for request, offset in (("Q1", 0), ("Q2", 1000))
            for step, start in (("b", offset), ("a", offset + 100))
        ]
        ranked = mod.recommend(tied, toy_config("b", "a"))
        self.assertEqual(
            [(r.kind, r.functions, r.latency_saving_ms) for r in ranked],
            [
                ("parallel", ("b", "a"), 200.0),
                ("cache", ("a",), 100.0),
                ("cache", ("b",), 100.0),
            ],
        )


class TestTodo3Validate(unittest.TestCase):
    """TODO 3: validate. Predictions are written by hand, so TODO 2 is not needed."""

    def rec(self, kind, saving):
        functions = PARALLEL if kind == "parallel" else ("lookup_policy",)
        return mod.Rec(kind, functions, 1, saving, 0.0, 0.0, "RECOMMEND")

    def run_check(self, kind, saving, after):
        return mod.validate(
            self.rec(kind, saving), mod.PROFILES["baseline"], mod.PROFILES[after]
        )

    def test_todo3_cache_confirmed(self):
        check = self.run_check("cache", 8400.0, "cached")
        self.assertEqual(
            (check.kind, check.predicted_ms, check.measured_ms, check.ratio),
            ("cache", 8400.0, 8400.0, 1.0),
        )
        self.assertEqual(check.verdict, "CONFIRMED")

    def test_todo3_parallel_and_contention(self):
        free = self.run_check("parallel", 10000.0, "parallel")
        self.assertEqual((free.measured_ms, free.verdict), (10000.0, "CONFIRMED"))
        pooled = self.run_check("parallel", 10000.0, "contention")
        self.assertEqual(pooled.measured_ms, 6000.0)
        self.assertAlmostEqual(pooled.ratio, 0.6, places=6)
        self.assertEqual(pooled.verdict, "UNDERDELIVERED")

    def test_todo3_overdelivered_and_tolerance_edge(self):
        over = self.run_check("parallel", 5000.0, "parallel")
        self.assertEqual((over.ratio, over.verdict), (2.0, "OVERDELIVERED"))
        for predicted, ratio in ((12500.0, 0.8), (8333.3333, 1.2)):
            edge = self.run_check("parallel", predicted, "parallel")
            self.assertAlmostEqual(edge.ratio, ratio, places=6)
            self.assertEqual(edge.verdict, "CONFIRMED", f"ratio {ratio} is inside")

    def test_todo3_value_errors(self):
        baseline = mod.PROFILES["baseline"]
        for saving in (0.0, -5.0, math.nan):
            with self.assertRaises(ValueError, msg=saving):
                mod.validate(self.rec("cache", saving), baseline, baseline)
        fewer = [r for r in baseline if r["request"] != "R10"]
        with self.assertRaises(ValueError):
            mod.validate(self.rec("cache", 8400.0), baseline, fewer)


class CappedLLM:
    """Passes calls to the real model and refuses any call past the limit."""

    def __init__(self, llm, limit):
        self.llm, self.limit, self.calls = llm, limit, 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(f"Layer 2 is limited to {self.limit} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)

    @property
    def last_usage(self):
        return self.llm.last_usage


class TestLive(unittest.TestCase):
    """Layer 2 (optional): a real model writes three replies. No cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=4)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_profile_and_recommend(self):
        capped = CappedLLM(self.llm, LIVE_CALLS)
        rows = mod.run_live(capped)
        self.assertEqual(capped.calls, LIVE_CALLS)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["status"] for r in rows}, {"ok"})
        replies = [r for r in rows if r["function"] == "draft_reply"]
        for row in replies:
            self.assertGreater(row["latency_ms"], 120)
            self.assertGreater(row["tokens"], 0)
        summary = desk.summarize(rows, print_=False)
        self.assertEqual(summary["bottleneck"], "draft_reply")
        cached = [
            r
            for r in mod.recommend(rows, CONFIG)
            if r.kind == "cache" and r.functions == ("lookup_policy",)
        ]
        self.assertEqual(
            [(r.decision, r.occurrences) for r in cached], [("RECOMMEND", 1)]
        )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
