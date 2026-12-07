"""
Chapter 4.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests on recorded and hand-made data: no clock, no network. The
five TestGuided tests pass before you change anything. Every other test is
named after the TODO it checks, so a FAIL or ERROR line tells you which TODO to
revisit. Layer 2 adds four TestLive tests that profile real requests (16 model
calls, never more than 20); without --live, or without any model backend, they
are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import statistics
import sys
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import make_data  # noqa: E402
import profkit  # noqa: E402

mod = load_impl()
DATA, TRACES = profkit.load_recorded()

LIVE_CALL_CAP = 20
CATS = ("llm", "tool", "retrieval", "preprocess", "overhead")


def toy(*rows):
    """A trace from (category, start, end) rows."""
    return [
        {"name": f"{cat}-{i}", "cat": cat, "start": a, "end": b, "parent": None}
        for i, (cat, a, b) in enumerate(rows)
    ]


T1 = toy(
    ("request", 0.0, 2.40),
    ("step", 0.0, 1.30),
    ("preprocess", 0.0, 0.05),
    ("retrieval", 0.05, 0.20),
    ("llm", 0.22, 0.80),
    ("tool", 0.80, 1.20),
    ("step", 1.30, 2.40),
    ("tool", 1.30, 1.75),
    ("llm", 1.78, 2.35),
)
T2 = toy(
    ("request", 0.0, 1.90),
    ("preprocess", 0.0, 0.05),
    ("retrieval", 0.05, 0.20),
    ("llm", 0.22, 0.80),
    ("tool", 0.80, 1.20),
    ("tool", 0.80, 1.25),
    ("llm", 1.27, 1.85),
)
T3 = toy(
    ("request", 0.0, 1.20),
    ("preprocess", 0.0, 0.10),
    ("llm", 0.50, 1.00),
    ("tool", 0.80, 1.20),
)
T4 = toy(("request", 0.0, 1.00), ("retrieval", -0.10, 0.30), ("llm", 0.30, 1.40))


def samples(n, util):
    """n GPU samples 0.1 s apart; util(k) gives the k-th value."""
    return [(round(0.1 * k, 6), util(k)) for k in range(n)]


def side(config, *runs):
    """One side of a comparison."""
    return {"config": config, "runs": [list(run) for run in runs]}


TB = side({"a": 1, "b": 1}, [5.0, 1.0, 1.2, 1.4], [5.0, 1.1, 1.3, 1.5])
FAST = side({"a": 2, "b": 1}, [5.0, 0.6, 0.8, 1.0], [5.0, 0.7, 0.9, 1.1])
SLOW = side({"a": 2, "b": 1}, [5.0, 1.6, 1.8, 2.0], [5.0, 1.7, 1.9, 2.1])
SAME = side({"a": 2, "b": 1}, [5.0, 1.0, 1.25, 1.45], [5.0, 1.1, 1.3, 1.42])
EDGE = side({"a": 2, "b": 1}, [5.0, 1.0, 1.2, 1.3], [5.0, 1.1, 1.2, 1.4])


class SecondsMixin(unittest.TestCase):
    """Compare a seconds dict to expected values (missing keys mean 0)."""

    def assert_seconds(self, got, expected, keys=CATS):
        self.assertEqual(sorted(got), sorted(keys))
        for key in keys:
            self.assertAlmostEqual(got[key], expected.get(key, 0.0), 6, key)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_recorded_data_shape(self):
        base = {
            "parallel_tools": False,
            "history_render": "naive",
            "model": "llm-8b",
        }
        configs = {
            "baseline": base,
            "parallel_tools": {**base, "parallel_tools": True},
            "incremental_history": {**base, "history_render": "incremental"},
            "parallel_plus_int8": {
                **base,
                "parallel_tools": True,
                "model": "llm-8b-int8",
            },
        }
        self.assertEqual({k: v["config"] for k, v in DATA.items()}, configs)
        for measured in DATA.values():
            self.assertEqual([len(run) for run in measured["runs"]], [40, 40, 40])
        for name in ("baseline", "parallel_tools"):
            self.assertEqual([len(t) for t in TRACES[name]], [9] * 40)
            self.assertEqual(
                [profkit.latency(t) for t in TRACES[name]], DATA[name]["runs"][0]
            )
        self.assertEqual(len(profkit.load_gpu_window()[0]), 98)
        for name, text in make_data.build_files().items():
            committed = (profkit.DATA_DIR / name).read_text(encoding="utf-8")
            self.assertEqual(committed, text, f"data/{name} differs from make_data")

    def test_percentile_nearest_rank(self):
        values = list(range(1, 41))
        self.assertEqual(profkit.percentile(values, 50), 20)
        self.assertEqual(profkit.percentile(values, 95), 38)
        self.assertEqual(profkit.percentile(values, 99), 40)
        with self.assertRaises(ValueError):
            profkit.percentile([], 95)

    def test_profiler_fake_clock(self):
        clock = profkit.FakeClock(100.0)
        profiler = profkit.Profiler(clock)
        with profiler.request(7) as trace:
            with profiler.range("step-1", "step"):
                clock.advance(0.25)
                with profiler.range("llm_plan", "llm"):
                    clock.advance(0.5)
            with profiler.range("late", "tool", parent="step-1"):
                clock.advance(0.125)
        # pylint: disable-next=not-an-iterable
        got = {r["name"]: (r["start"], r["end"], r["parent"]) for r in trace}
        self.assertEqual(
            got,
            {
                "request-7": (0.0, 0.875, None),
                "step-1": (0.0, 0.75, "request-7"),
                "llm_plan": (0.25, 0.75, "step-1"),
                "late": (0.75, 0.875, "step-1"),
            },
        )
        self.assertEqual(profiler.traces, [trace])
        with self.assertRaises(RuntimeError):
            with profiler.range("stray", "llm"):
                pass

    def test_agent_offline_sequential_and_parallel(self):
        llm = ScriptedLLM(['{"permit_id":"BP-1042","need_slots":true}'])
        clock = profkit.FakeClock()
        profiler = profkit.Profiler(clock)
        agent = profkit.PermitAgent(
            llm, profiler, dict(profkit.BASE_LIVE), sleep=clock.advance
        )
        answer = agent.handle(1, profkit.LIVE_QUESTIONS[0])
        ranges = {r["name"]: r for r in profiler.traces[0]}
        status, slots = ranges["permit_status"], ranges["inspection_slots"]
        self.assertAlmostEqual(status["end"] - status["start"], 0.35, 6)
        self.assertAlmostEqual(slots["end"] - slots["start"], 0.40, 6)
        self.assertAlmostEqual(slots["start"] - status["end"], 0.01, 6)
        self.assertIn("BP-1042", answer)
        self.assertEqual(agent.plan_source, "model JSON")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["kwargs"], {"cache": False})
        # Parallel: each tool waits for the other, so a sequential run would
        # break the barrier. The timeout only stops a broken run from hanging.
        barrier = threading.Barrier(2, timeout=10)
        agent = profkit.PermitAgent(
            ScriptedLLM(["no JSON here"]),
            profkit.Profiler(profkit.FakeClock()),
            {**profkit.BASE_LIVE, "parallel_tools": True},
            sleep=lambda _seconds: barrier.wait(),
        )
        answer = agent.handle(2, profkit.LIVE_QUESTIONS[1])
        self.assertIn("BP-1107", answer)
        self.assertEqual(agent.plan_source, "regex fallback")
        tools = [r for r in agent.profiler.traces[0] if r["cat"] == "tool"]
        self.assertEqual([r["parent"] for r in tools], ["step-1", "step-1"])

    def test_cpu_hotspots_call_counts(self):
        naive, incremental = (
            profkit.render_history_naive,
            profkit.render_history_incremental,
        )
        for renderer, expected in ((naive, 820), (incremental, 40)):
            calls = {
                name: n
                for name, n, _ in profkit.cpu_hotspots(renderer, profkit.HISTORY)
            }
            self.assertEqual(calls["_count_tokens"], expected)
        for budget in (2000, 40, 5):
            self.assertEqual(
                naive(profkit.HISTORY, budget), incremental(profkit.HISTORY, budget)
            )


class TestTodo1Attribute(SecondsMixin):
    """TODO 1: attribute."""

    def test_todo1_nested_ranges(self):
        result = mod.attribute(T1)
        self.assertAlmostEqual(result.total_s, 2.40, 6)
        self.assert_seconds(
            result.seconds,
            {
                "llm": 1.15,
                "tool": 0.85,
                "retrieval": 0.15,
                "preprocess": 0.05,
                "overhead": 0.20,
            },
        )
        self.assert_seconds(
            result.shares,
            {
                "llm": 0.479167,
                "tool": 0.354167,
                "retrieval": 0.0625,
                "preprocess": 0.020833,
                "overhead": 0.083333,
            },
        )
        self.assertEqual(result.bottleneck, "llm")

    def test_todo1_parallel_counted_once(self):
        result = mod.attribute(T2)
        self.assert_seconds(
            result.seconds,
            {
                "llm": 1.16,
                "tool": 0.45,  # not 0.85: the two calls overlap
                "retrieval": 0.15,
                "preprocess": 0.05,
                "overhead": 0.09,
            },
        )

    def test_todo1_priority_and_ties(self):
        result = mod.attribute(T3)
        self.assert_seconds(
            result.seconds,
            {"llm": 0.5, "tool": 0.2, "preprocess": 0.1, "overhead": 0.4},
        )
        tie = mod.attribute(
            toy(("request", 0.0, 1.0), ("tool", 0.5, 1.0), ("llm", 0.0, 0.5))
        )
        self.assertEqual(tie.bottleneck, "llm")

    def test_todo1_clips_to_the_request(self):
        result = mod.attribute(T4)
        self.assertAlmostEqual(result.total_s, 1.0, 6)
        self.assert_seconds(result.seconds, {"retrieval": 0.3, "llm": 0.7})
        self.assertEqual(result.bottleneck, "llm")

    def test_todo1_errors(self):
        bad = (
            toy(("llm", 0.0, 1.0)),
            toy(("request", 0.0, 1.0), ("request", 1.0, 2.0)),
            toy(("request", 0.0, 1.0), ("gpu", 0.0, 0.5)),
            toy(("request", 0.0, 1.0), ("llm", 0.5, 0.4)),
        )
        for trace in bad:
            with self.assertRaises(ValueError, msg=str(trace)):
                mod.attribute(trace)
        empty = mod.attribute(toy(("request", 1.0, 1.0)))
        self.assert_seconds(empty.shares, {})

    def test_todo1_recorded(self):
        result = mod.attribute(TRACES["baseline"][1])
        self.assertAlmostEqual(result.total_s, 2.264068, 6)
        self.assert_seconds(
            result.seconds,
            {
                "llm": 0.922979,
                "tool": 1.020096,
                "retrieval": 0.185307,
                "preprocess": 0.045686,
                "overhead": 0.09,
            },
        )
        self.assertAlmostEqual(result.shares["tool"], 0.450559, 6)
        self.assertEqual(result.bottleneck, "tool")
        warm = mod.attribute(TRACES["baseline"][0])
        self.assertAlmostEqual(warm.total_s, 3.750222, 6)
        self.assertAlmostEqual(warm.shares["llm"], 0.626391, 6)
        self.assertEqual(warm.bottleneck, "llm")
        parallel = mod.attribute(TRACES["parallel_tools"][1])
        self.assertAlmostEqual(parallel.seconds["tool"], 0.495793, 6)
        self.assertAlmostEqual(
            profkit.naive_sum(TRACES["parallel_tools"][1])["tool"], 0.92335, 6
        )
        self.assertEqual(parallel.bottleneck, "llm")
        later = [mod.attribute(t).bottleneck for t in TRACES["baseline"][1:]]
        self.assertEqual(later.count("tool"), 27)
        for trace in TRACES["baseline"] + TRACES["parallel_tools"]:
            got = mod.attribute(trace)
            self.assertAlmostEqual(sum(got.seconds.values()), got.total_s, delta=1e-5)


class TestTodo2GpuIdle(SecondsMixin):
    """TODO 2: gpu_idle."""

    LABELS = (
        "llm",
        "tool",
        "retrieval",
        "preprocess",
        "overhead",
        "between_requests",
    )

    def check(self, report, mean, idle, verdict, seconds):
        self.assertAlmostEqual(report.mean_util, mean, 6)
        self.assertAlmostEqual(report.idle_fraction, idle, 6)
        self.assertEqual(report.verdict, verdict)
        self.assert_seconds(report.idle_s, seconds, self.LABELS)

    def test_todo2_recorded_window(self):
        window, ranges, _ = profkit.load_gpu_window()
        self.check(
            mod.gpu_idle(window, ranges),
            36.561224,
            0.602041,
            "WAITING_ON_IO",
            {
                "tool": 3.7,
                "retrieval": 0.7,
                "preprocess": 0.1,
                "overhead": 0.4,
                "between_requests": 1.0,
            },
        )

    def test_todo2_busy(self):
        ranges = toy(("request", 0.0, 1.0), ("llm", 0.0, 0.9))
        got = mod.gpu_idle(samples(10, lambda k: 90 if k < 9 else 1), ranges)
        self.check(got, 81.1, 0.1, "GPU_BUSY", {"overhead": 0.1})

    def test_todo2_starved(self):
        ranges = toy(
            ("request", 0.0, 0.4),
            ("llm", 0.0, 0.4),
            ("request", 1.0, 1.4),
            ("llm", 1.0, 1.4),
        )
        window = samples(14, lambda k: 90 if k < 4 or k >= 10 else 0)
        self.check(
            mod.gpu_idle(window, ranges),
            51.428571,
            0.428571,
            "STARVED_FOR_WORK",
            {"between_requests": 0.6},
        )

    def test_todo2_preprocessing(self):
        ranges = toy(("request", 0.0, 1.0), ("preprocess", 0.0, 0.5), ("llm", 0.5, 1.0))
        got = mod.gpu_idle(samples(10, lambda k: 0 if k < 5 else 90), ranges)
        self.check(got, 45.0, 0.5, "CPU_PREPROCESSING", {"preprocess": 0.5})

    def test_todo2_ties_inside_llm_and_errors(self):
        ranges = toy(
            ("request", 0.0, 0.6),
            ("preprocess", 0.0, 0.2),
            ("tool", 0.2, 0.4),
            ("llm", 0.4, 0.6),
        )
        got = mod.gpu_idle(samples(6, lambda k: 0 if k < 4 else 90), ranges)
        self.check(
            got, 30.0, 0.666667, "WAITING_ON_IO", {"tool": 0.2, "preprocess": 0.2}
        )
        # Idle inside a model call is not "waiting on tools".
        stall = toy(("request", 0.0, 1.0), ("llm", 0.0, 1.0))
        got = mod.gpu_idle(samples(10, lambda k: 0 if k < 5 else 90), stall)
        self.check(got, 45.0, 0.5, "IDLE_INSIDE_LLM", {"llm": 0.5})
        with self.assertRaises(ValueError):
            mod.gpu_idle([], ranges)
        with self.assertRaises(ValueError):
            mod.gpu_idle(samples(3, lambda k: 0), ranges, period=0)


class TestTodo3Compare(unittest.TestCase):
    """TODO 3: compare."""

    def check(self, result, p95, noise, verdict):
        self.assertAlmostEqual(result.after["p95"], p95, 6)
        self.assertAlmostEqual(result.noise_s, noise, 6)
        self.assertEqual(result.verdict, verdict)

    def test_todo3_faster_slower_and_same(self):
        fast = mod.compare(TB, FAST)
        self.assertEqual(fast.changed, ["a"])
        self.assertEqual((fast.before["n"], fast.after["n"]), (6, 6))
        self.assertAlmostEqual(fast.before["p50"], 1.2, 6)
        self.assertAlmostEqual(fast.before["p95"], 1.5, 6)
        self.assertAlmostEqual(fast.before["p99"], 1.5, 6)
        self.assertAlmostEqual(fast.delta_p95, 0.4, 6)
        self.assertTrue(fast.meets_slo)
        self.check(fast, 1.1, 0.1, "IMPROVED")
        self.check(mod.compare(TB, SLOW), 2.1, 0.1, "REGRESSED")
        self.assertFalse(mod.compare(TB, SLOW).meets_slo)
        same = mod.compare(TB, SAME)
        self.assertAlmostEqual(same.delta_p95, 0.05, 6)
        self.check(same, 1.45, 0.1, "WITHIN_NOISE")
        # A gain exactly as large as the noise is not enough.
        self.check(mod.compare(TB, EDGE), 1.4, 0.1, "WITHIN_NOISE")

    def test_todo3_two_changes_are_confounded(self):
        two = side({"a": 2, "b": 2}, *FAST["runs"])
        result = mod.compare(TB, two)
        self.assertEqual(result.changed, ["a", "b"])
        self.assertEqual(result.verdict, "CONFOUNDED")
        vendor = mod.compare(DATA["baseline"], DATA["parallel_plus_int8"])
        self.assertEqual(vendor.changed, ["model", "parallel_tools"])
        self.assertEqual(vendor.verdict, "CONFOUNDED")
        self.assertAlmostEqual(vendor.after["p95"], 1.648425, 6)

    def test_todo3_missing_key_and_errors(self):
        extra = side({"a": 1, "b": 1, "c": None}, *FAST["runs"])
        result = mod.compare(TB, extra)
        self.assertEqual(result.changed, ["c"])
        self.assertEqual(result.verdict, "IMPROVED")
        bad = (
            (TB, side(TB["config"], *FAST["runs"]), 1),  # identical configs
            (TB, FAST, 4),  # warmup drops everything
            (TB, FAST, -1),
            (TB, side(FAST["config"], FAST["runs"][0]), 1),  # one run only
        )
        for before, after, warmup in bad:
            with self.assertRaises(ValueError, msg=f"warmup={warmup} {after}"):
                mod.compare(before, after, warmup=warmup)

    def test_todo3_recorded_parallel_improved(self):
        result = mod.compare(DATA["baseline"], DATA["parallel_tools"])
        self.assertEqual(result.changed, ["parallel_tools"])
        self.assertEqual((result.before["n"], result.after["n"]), (117, 117))
        for got, expected in (
            (result.before, (2.213725, 2.981498, 3.115088)),
            (result.after, (1.750983, 1.995297, 2.600795)),
        ):
            for key, value in zip(("p50", "p95", "p99"), expected):
                self.assertAlmostEqual(got[key], value, 6, key)
        self.assertAlmostEqual(result.delta_p95, 0.986201, 6)
        self.check(result, 1.995297, 0.722156, "IMPROVED")
        self.assertTrue(result.meets_slo)

    def test_todo3_recorded_history_within_noise(self):
        result = mod.compare(DATA["baseline"], DATA["incremental_history"])
        self.assertAlmostEqual(result.delta_p95, 0.577505, 6)
        self.check(result, 2.403993, 0.722156, "WITHIN_NOISE")
        self.assertFalse(result.meets_slo)

    def test_todo3_warmup_hides_gain(self):
        result = mod.compare(DATA["baseline"], DATA["parallel_tools"], warmup=0)
        self.assertEqual((result.before["n"], result.after["n"]), (120, 120))
        self.assertAlmostEqual(result.before["p95"], 3.092202, 6)
        self.assertAlmostEqual(result.delta_p95, 0.538714, 6)
        self.assertEqual(result.after["p95"], 2.553488)
        self.assertEqual(result.verdict, "WITHIN_NOISE")


class CappedLLM:
    """Passes calls to the real model, with a hard cap and no fake successes.

    labkit's call_budget only warns, so the cap is enforced here. An empty or
    cached reply is not a latency measurement, so it fails the run.
    """

    def __init__(self, llm, cap=LIVE_CALL_CAP):
        self.llm = llm
        self.cap = cap
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"live call cap of {self.cap} reached")
        self.calls += 1
        reply = self.llm.generate(prompt, **kwargs)
        if not str(reply or "").strip():
            raise AssertionError("the model returned no text")
        if self.llm.last_usage.get("cached"):
            raise AssertionError("a cached reply cannot be timed")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: 16 real calls (2 configs x 2 runs x 4 requests), made once."""

    llm = None
    result: dict = {}

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if model is None:
            return
        mod.attribute(T1)  # an unfinished TODO stops here,
        mod.compare(TB, FAST)  # before any model call is spent
        cls.llm = CappedLLM(model)
        cls.result = mod.live_compare(cls.llm)

    def setUp(self):
        if not self.result:
            self.skipTest("Layer 2 needs --live and a model backend")

    def traces(self):
        return [t for group in self.result["traces"].values() for t in group]

    def test_live_attribution_closes(self):
        self.assertEqual(len(self.traces()), 16)
        for trace in self.traces():
            got = mod.attribute(trace)
            self.assertAlmostEqual(sum(got.seconds.values()), got.total_s, delta=1e-5)
            self.assertGreater(got.seconds["llm"], 0)
        # The llm ranges must cover the call time labkit measured on its own.
        self.assertGreater(self.result["usage_s"], 0)
        self.assertGreaterEqual(
            sum(self.result["llm_s"]), 0.95 * self.result["usage_s"]
        )

    def test_live_parallel_tools_cut_tool_time(self):
        # Tool time is local sleeps, so this does not depend on the provider.
        median = {
            name: statistics.median(mod.attribute(t).seconds["tool"] for t in group)
            for name, group in self.result["traces"].items()
        }
        print(
            f"\nlive median tool time: sequential {median['before']:.3f} s, "
            f"parallel {median['after']:.3f} s"
        )
        self.assertGreaterEqual(median["before"], 0.70)
        self.assertLessEqual(median["after"], 0.55)

    def test_live_compare_single_variable(self):
        verdict = self.result["verdict"]
        self.assertEqual(verdict.changed, ["parallel_tools"])
        self.assertEqual((verdict.before["n"], verdict.after["n"]), (6, 6))
        self.assertIn(verdict.verdict, ("IMPROVED", "REGRESSED", "WITHIN_NOISE"))
        print(
            f"\nlive verdict (not graded): {verdict.verdict}, p95 "
            f"{verdict.before['p95']:.3f} -> {verdict.after['p95']:.3f} s, "
            f"noise {verdict.noise_s:.3f} s"
        )

    def test_live_llm_percentiles(self):
        llm_s = self.result["llm_s"]
        self.assertEqual((len(llm_s), self.llm.calls), (16, 16))
        self.assertTrue(all(seconds > 0 for seconds in llm_s), llm_s)
        p50, p95 = profkit.percentile(llm_s, 50), profkit.percentile(llm_s, 95)
        self.assertLessEqual(p50, p95)
        print(
            f"\nlive llm_plan latency over 16 calls: p50 {p50:.3f} s, p95 {p95:.3f} s"
        )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
