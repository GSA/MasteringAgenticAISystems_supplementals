"""
Chapter 8.1 Lab: self-check.

Layer 1 (offline, always):          python3 test_lab.py
Layer 2 (optional, real model):     python3 test_lab.py --live
                                    (in Colab: %run test_lab.py --live)

Layer 1 has 21 tests on a simulated clock. The five TestGuided tests pass before
you change anything. Every other test is named after the TODO it checks (the two
2,000-request tests of TODO 3 also need TODO 1 and TODO 2). Layer 2 adds three
TestLive tests that share one run of exactly 3 model calls; without --live, or
without a model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# Test method names say what they check.
# pylint: disable=missing-function-docstring
import copy
import json
import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import live_llm, load_impl  # noqa: E402

import helpdesk_env as desk  # noqa: E402
import labtrace  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "mini_traces.json"), encoding="utf-8") as f:
    TRACES = json.load(f)["traces"]

LIVE_REQUESTS = 3  # the hard limit on model calls for the whole of Layer 2
REPLY_A = "Please upload your most recent pay stub." * 4 + "Plea"  # 41 chunks


def trace(key):
    """A fresh copy of one fixture trace (A, B, C or D)."""
    return copy.deepcopy(TRACES[key])


def by_name(spans):
    """Spans keyed by name (for traces where names are unique)."""
    return {span["name"]: span for span in spans}


def took_ms(span):
    """A span's duration in milliseconds."""
    return (span["end_ns"] - span["start_ns"]) / 1e6


def run_one(handler, plan=None, **env_options):
    """Run one request on fixed plan A; return (reply, spans, env, tracer)."""
    clock, exporter = labtrace.SimClock(), labtrace.InMemoryExporter()
    tracer = labtrace.Tracer(clock, exporter)
    env = desk.HelpDeskEnv(clock, plans=[plan or desk.PLAN_A], **env_options)
    env.new_request()
    reply = handler(desk.make_query(0), env, tracer)
    return reply, exporter.spans


def mini_rows():
    """Traces A to D as request rows, written out so TODO 3 stands on its own."""
    table = (
        (100, 200, 100, 200, 400),
        (100, 200, 100, 3000, 400),
        (100, 300, 100, 200, 400),
        (100, 200, 100, 100, 400),
    )
    return [
        {"e2e_ms": float(sum(ms)), "steps": dict(zip(desk.STEP_NAMES, ms))}
        for ms in table
    ]


def simulated_rows(cache_hit_rate):
    """2,000 simulated requests through your TODO 1 and TODO 2."""
    spans = desk.run_requests(mod.handle_query, 2000, cache_hit_rate=cache_hit_rate)
    return [mod.request_metrics(t) for t in labtrace.group_traces(spans).values()]


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_faq_trace_shape(self):
        spans = desk.run_requests(mod.handle_faq, 1, plans=[desk.PLAN_A])
        self.assertEqual(len(spans), 3)
        found = by_name(spans)
        root = found["customer_query"]
        self.assertIsNone(root["parent_id"])
        for name in ("vector_search", "response_generation"):
            self.assertEqual(found[name]["parent_id"], root["span_id"])
        events = found["response_generation"]["events"]
        self.assertEqual([e["name"] for e in events], ["first_token"])
        self.assertEqual(events[0]["ts_ns"] - root["start_ns"], 200_000_000)

    def test_same_mean_different_tails(self):
        for values, expected in (
            (desk.AGENT_A, (600, 550, 750, 900)),
            (desk.AGENT_B, (600, 400, 2000, 8000)),
        ):
            stats = desk.summarize(values)
            got = tuple(stats[key] for key in ("mean", "p50", "p95", "p99"))
            self.assertEqual(got, expected)

    def test_diagnose_gpu_four_snapshots(self):
        labels = [desk.diagnose_gpu(s) for s in desk.GPU_SNAPSHOTS.values()]
        self.assertEqual(labels, ["memory", "compute", "throughput", "external"])
        # A missing or broken reading must never fall through to "external".
        for bad in ({}, {"gpu_util": 20, "mem_util": 40, "queue_ms": math.nan}):
            with self.assertRaises(ValueError):
                desk.diagnose_gpu(bad)

    def test_generator_request0(self):
        plan = desk.HelpDeskEnv(labtrace.SimClock(), seed=81).new_request()
        expected = {
            "vector_search": 150.594,
            "reasoning": 290.657,
            "database_query": 205.797,
            "tool_execution": 266.904,
            "model_ttft": 96.027,
            "per_token_ms": 4.818,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(plan[key], value, places=3, msg=key)
        self.assertEqual(plan["tokens"], 47)
        self.assertAlmostEqual(desk.generation_ms(plan), 317.668, places=3)

    def test_load_knee(self):
        points = [
            (rps, desk.percentile(desk.load_test(rps), 95)) for rps in desk.LOAD_POINTS
        ]
        p95 = dict(points)
        self.assertAlmostEqual(p95[100], 1469.8, delta=0.05)
        self.assertAlmostEqual(p95[120], 3945.2, delta=0.05)
        self.assertEqual(desk.find_knee(points), (100, 120))
        # The 60-second pass at 100 RPS does not survive a 10-minute run.
        soak = desk.percentile(desk.load_test(100, duration_s=600), 95)
        self.assertAlmostEqual(soak, 2404.4, delta=0.05)
        self.assertIsNone(desk.find_knee([]))
        self.assertIsNone(desk.find_knee([(10, 500.0), (12, 600.0)]))


class TestTodo1HandleQuery(unittest.TestCase):
    """TODO 1: handle_query."""

    def test_todo1_span_tree_shape(self):
        _, spans = run_one(mod.handle_query)
        self.assertEqual(len(spans), 6)
        root = labtrace.check_trace(spans)
        self.assertEqual(root["name"], "customer_query")
        children = sorted(
            (s for s in spans if s is not root), key=lambda s: s["start_ns"]
        )
        self.assertEqual([s["name"] for s in children], list(desk.STEP_NAMES))
        edge = root["start_ns"]
        for child in children:
            self.assertEqual(child["parent_id"], root["span_id"])
            self.assertEqual(child["start_ns"], edge, child["name"])
            edge = child["end_ns"]
        self.assertEqual(edge, root["end_ns"])
        self.assertAlmostEqual(took_ms(root), sum(took_ms(s) for s in children))

    def test_todo1_matches_fixture_trace_a(self):
        _, spans = run_one(mod.handle_query)
        self.assertEqual(len(spans), len(TRACES["A"]))
        got, want = by_name(spans), by_name(trace("A"))
        self.assertEqual(set(got), set(want))
        for name, span in want.items():
            mine = got[name]
            self.assertEqual(
                (mine["start_ns"], mine["end_ns"]),
                (span["start_ns"], span["end_ns"]),
                name,
            )
            self.assertEqual(
                [(e["name"], e["ts_ns"]) for e in mine["events"]],
                [(e["name"], e["ts_ns"]) for e in span["events"]],
                name,
            )

    def test_todo1_attributes(self):
        _, spans = run_one(mod.handle_query)
        found = by_name(spans)
        query = desk.make_query(0)
        root = found["customer_query"]["attributes"]
        self.assertEqual(root.get("query.type"), query["type"])
        self.assertEqual(root.get("query.length"), len(query["text"]))
        generation = found["response_generation"]["attributes"]
        self.assertEqual(generation.get("gen.tokens"), 41)
        self.assertEqual(generation.get("gen.chunks"), 41)
        self.assertIs(
            found["tool_execution"]["attributes"].get("tool.cache_hit"), False
        )
        for span in spans:
            recorded = [span["attributes"], *(e["attributes"] for e in span["events"])]
            for values in recorded:
                for value in values.values():
                    self.assertNotIn(query["text"], str(value), "raw text in a trace")
        _, hit = run_one(mod.handle_query, dict(desk.PLAN_A, cache_hit=True))
        self.assertIs(
            by_name(hit)["tool_execution"]["attributes"].get("tool.cache_hit"), True
        )

    def test_todo1_exception_closes_spans(self):
        clock, exporter = labtrace.SimClock(), labtrace.InMemoryExporter()
        env = desk.HelpDeskEnv(clock, plans=[desk.PLAN_A], fail_tool=True)
        env.new_request()
        with self.assertRaises(TimeoutError):
            mod.handle_query(desk.make_query(0), env, labtrace.Tracer(clock, exporter))
        status = {span["name"]: span["status"] for span in exporter.spans}
        self.assertEqual(len(exporter.spans), 5, f"ended spans: {sorted(status)}")
        self.assertEqual(
            status,
            {
                "customer_query": "ERROR",
                "vector_search": "UNSET",
                "reasoning": "UNSET",
                "database_query": "UNSET",
                "tool_execution": "ERROR",
            },
        )

    def test_todo1_returns_reply_text(self):
        reply, _ = run_one(mod.handle_query)
        self.assertEqual(reply, REPLY_A)

        # A real stream can open with an empty chunk: that is not a first token.
        clock, exporter = labtrace.SimClock(), labtrace.InMemoryExporter()

        def stream(_prompt):
            yield ""
            clock.advance_ms(50)
            yield "Hello "
            clock.advance_ms(10)
            yield "there."

        env = desk.HelpDeskEnv(clock, plans=[desk.PLAN_A], stream_fn=stream)
        env.new_request()
        tracer = labtrace.Tracer(clock, exporter)
        reply = mod.handle_query(desk.make_query(0), env, tracer)
        self.assertEqual(reply, "Hello there.")
        span = by_name(exporter.spans)["response_generation"]
        self.assertEqual(len(span["events"]), 1)
        self.assertEqual(span["events"][0]["ts_ns"] - span["start_ns"], 50_000_000)
        self.assertEqual(span["attributes"].get("gen.chunks"), 2)
        self.assertEqual(span["attributes"].get("gen.tokens"), 3)


class TestTodo2RequestMetrics(unittest.TestCase):
    """TODO 2: request_metrics."""

    def test_todo2_trace_a_values(self):
        got = mod.request_metrics(trace("A"))
        self.assertEqual(
            set(got),
            {
                "trace_id",
                "e2e_ms",
                "ttft_ms",
                "model_ttft_ms",
                "tokens_per_s",
                "steps",
            },
        )
        self.assertEqual(got["trace_id"], TRACES["A"][0]["trace_id"])
        self.assertAlmostEqual(got["e2e_ms"], 1000.0)
        self.assertAlmostEqual(got["ttft_ms"], 700.0)
        self.assertAlmostEqual(got["model_ttft_ms"], 100.0)
        self.assertAlmostEqual(got["tokens_per_s"], 40 / 0.3, places=6)
        self.assertEqual(
            got["steps"], dict(zip(desk.STEP_NAMES, (100, 200, 100, 200, 400)))
        )

    def test_todo2_slow_trace_b(self):
        spans = trace("B")
        got = mod.request_metrics(spans)
        self.assertAlmostEqual(got["e2e_ms"], 3800.0)
        self.assertAlmostEqual(got["steps"]["tool_execution"], 3000.0)
        # A retried step is summed; a span nested deeper is not a step.
        tool = by_name(spans)["tool_execution"]
        retry = dict(tool, span_id="aaaa", start_ns=tool["start_ns"] + 2_000_000_000)
        tool["end_ns"] = retry["start_ns"]
        nested = dict(tool, span_id="bbbb", parent_id=tool["span_id"], name="http")
        got = mod.request_metrics(spans + [retry, nested])
        self.assertAlmostEqual(got["steps"]["tool_execution"], 3000.0)
        self.assertEqual(set(got["steps"]), set(desk.STEP_NAMES))

    def test_todo2_batch_trace_has_no_ttft(self):
        got = mod.request_metrics(trace("D"))
        self.assertAlmostEqual(got["e2e_ms"], 900.0)
        for key in ("ttft_ms", "model_ttft_ms", "tokens_per_s"):
            self.assertIsNone(got[key], key)
        spans = trace("A")
        by_name(spans)["response_generation"]["attributes"]["gen.tokens"] = 1
        got = mod.request_metrics(spans)
        self.assertAlmostEqual(got["ttft_ms"], 700.0)
        self.assertIsNone(got["tokens_per_s"])
        spans = trace("A")
        generation = by_name(spans)["response_generation"]
        generation["events"][0]["ts_ns"] = generation["end_ns"]
        self.assertIsNone(mod.request_metrics(spans)["tokens_per_s"])

    def test_todo2_root_errors(self):
        def broken(change):
            spans = trace("A")
            change(spans, by_name(spans))
            return spans

        cases = {
            "empty": [],
            "no root": broken(
                lambda _, n: n["customer_query"].update(
                    parent_id=n["reasoning"]["span_id"]
                )
            ),
            "two roots": broken(lambda _, n: n["reasoning"].update(parent_id=None)),
            "orphan": broken(lambda _, n: n["reasoning"].update(parent_id="ffff")),
            "cycle": broken(
                lambda _, n: (
                    n["reasoning"].update(parent_id=n["database_query"]["span_id"]),
                    n["database_query"].update(parent_id=n["reasoning"]["span_id"]),
                )
            ),
            "duplicate id": broken(lambda s, n: s.append(dict(n["reasoning"]))),
            "ends before start": broken(lambda _, n: n["reasoning"].update(end_ns=0)),
            "not finite": broken(lambda _, n: n["reasoning"].update(end_ns=math.nan)),
            "never ended": broken(lambda _, n: n["reasoning"].update(end_ns=None)),
            "two traces": trace("A") + trace("B"),
        }
        for name, spans in cases.items():
            with self.assertRaises(ValueError, msg=name):
                mod.request_metrics(spans)

    def test_todo2_order_independent(self):
        expected = mod.request_metrics(trace("A"))
        shuffled = trace("A")
        random.Random(0).shuffle(shuffled)  # nosec B311
        for spans in (list(reversed(trace("A"))), shuffled):
            self.assertEqual(mod.request_metrics(spans), expected)


class TestTodo3TailAttribution(unittest.TestCase):
    """TODO 3: tail_attribution."""

    def test_todo3_mini_p95(self):
        got = mod.tail_attribution(mini_rows())
        self.assertEqual((got["threshold_ms"], got["n_tail"]), (3800.0, 1))
        self.assertAlmostEqual(got["tail_share"]["tool_execution"], 0.789474, places=6)
        shares = (0.058824, 0.132353, 0.058824, 0.514706, 0.235294)
        for name, share in zip(desk.STEP_NAMES, shares):
            self.assertAlmostEqual(got["mean_share"][name], share, places=6, msg=name)
        self.assertEqual(got["mean_driver"], "tool_execution")
        self.assertEqual(got["tail_driver"], "tool_execution")

    def test_todo3_mini_p50(self):
        got = mod.tail_attribution(mini_rows(), pct=50)
        self.assertEqual((got["threshold_ms"], got["n_tail"]), (1000.0, 3))
        self.assertAlmostEqual(got["tail_share"]["tool_execution"], 0.576271, places=6)

    def test_todo3_shares_sum_to_one(self):
        got = mod.tail_attribution(mini_rows())
        for key in ("mean_share", "tail_share"):
            self.assertAlmostEqual(math.fsum(got[key].values()), 1.0, msg=key)
        # A tie goes to the first name alphabetically; a missing step counts 0.
        rows = [
            {"e2e_ms": 100.0, "steps": {"zeta": 100.0}},
            {"e2e_ms": 100.0, "steps": {"alpha": 100.0}},
        ]
        got = mod.tail_attribution(rows)
        self.assertEqual(got["mean_share"], {"alpha": 0.5, "zeta": 0.5})
        self.assertEqual((got["mean_driver"], got["tail_driver"]), ("alpha", "alpha"))

    def test_todo3_empty_raises(self):
        good = {"e2e_ms": 10.0, "steps": {"reasoning": 10.0}}
        cases = {
            "no rows": [],
            "e2e missing": [good, {"steps": {"reasoning": 1.0}}],
            "e2e not finite": [good, dict(good, e2e_ms=math.nan)],
            "negative step": [good, dict(good, steps={"reasoning": -1.0})],
        }
        for name, rows in cases.items():
            with self.assertRaises(ValueError, msg=name):
                mod.tail_attribution(rows)

    def test_todo3_baseline_2000(self):
        rows = simulated_rows(0.0)
        e2e = [row["e2e_ms"] for row in rows]
        self.assertEqual(len(rows), 2000)
        self.assertAlmostEqual(desk.percentile(e2e, 95), 3079.6, delta=0.05)
        self.assertAlmostEqual(desk.percentile(e2e, 99), 5704.4, delta=0.05)
        got = mod.tail_attribution(rows)
        self.assertEqual(got["n_tail"], 101)
        mean, tail = got["mean_share"], got["tail_share"]
        self.assertAlmostEqual(mean["tool_execution"], 0.304, delta=0.0005)
        self.assertAlmostEqual(tail["tool_execution"], 0.805, delta=0.0005)

    def test_todo3_cache_shifts_mean_driver(self):
        got = mod.tail_attribution(simulated_rows(0.75))
        self.assertEqual(got["mean_driver"], "reasoning")
        self.assertEqual(got["tail_driver"], "tool_execution")
        self.assertAlmostEqual(got["mean_share"]["reasoning"], 0.271, delta=0.0005)
        self.assertAlmostEqual(got["tail_share"]["tool_execution"], 0.591, delta=0.0005)


class CountedModel:
    """Counts real model calls and the text each returned; refuses a fourth."""

    def __init__(self, llm):
        self.llm = llm
        self.replies = []

    def stream(self, prompt):
        """One counted llm.stream() call."""
        if len(self.replies) >= LIVE_REQUESTS:
            raise AssertionError(f"more than {LIVE_REQUESTS} model calls")
        self.replies.append("")
        number = len(self.replies) - 1
        for chunk in self.llm.stream(prompt):
            self.replies[number] += chunk
            yield chunk


class TestLive(unittest.TestCase):
    """Layer 2: one run of 3 requests with a real model's streamed replies."""

    model = None
    traces: list = []

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text", "stream"}, call_budget=10)
        if llm is None:
            return
        cls.model = CountedModel(llm)
        # Any model error propagates from here, so every live test then errors.
        spans = mod.run_live(cls.model, n=LIVE_REQUESTS, seed=8102)
        cls.traces = list(labtrace.group_traces(spans).values())

    def setUp(self):
        if self.model is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        # A call that returned no text has failed: nothing below may pass.
        self.assertEqual(len(self.model.replies), LIVE_REQUESTS)
        self.assertTrue(
            all(reply.strip() for reply in self.model.replies),
            "a model call returned no text",
        )
        self.assertEqual(len(self.traces), LIVE_REQUESTS)

    def test_live_spans_well_formed(self):
        with_token = 0
        for spans in self.traces:
            root = labtrace.check_trace(spans)
            children = sorted(
                (s for s in spans if s is not root), key=lambda s: s["start_ns"]
            )
            self.assertEqual([s["name"] for s in children], list(desk.STEP_NAMES))
            self.assertTrue(all(s["status"] == "UNSET" for s in spans))
            with_token += any(
                e["name"] == "first_token" for s in spans for e in s["events"]
            )
        self.assertGreaterEqual(with_token, 2)

    def test_live_ttft_ordering(self):
        timed = [
            row
            for row in map(mod.request_metrics, self.traces)
            if row["ttft_ms"] is not None
        ]
        self.assertGreaterEqual(len(timed), 2)
        for row in timed:
            self.assertLess(row["model_ttft_ms"], row["steps"]["response_generation"])
            before = sum(row["steps"][name] for name in desk.STEP_NAMES[:4])
            self.assertGreaterEqual(row["ttft_ms"], before - 1.0)

    def test_live_stream_is_incremental(self):
        good = 0
        for spans in self.traces:
            rate = mod.request_metrics(spans)["tokens_per_s"]
            chunks = by_name(spans)["response_generation"]["attributes"]["gen.chunks"]
            good += chunks >= 2 and rate is not None and rate > 0
        self.assertGreaterEqual(
            good, 2, "the backend did not stream in pieces (see lab.md, Self-Check)"
        )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
