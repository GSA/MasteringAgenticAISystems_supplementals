"""
Chapter 4.1 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 21 tests. The three TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 is optional: two TestLive tests share one run
of four documents (at most 12 model calls); without --live, or without any model
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names describe themselves; labkit is found through sys.path at run time.
# pylint: disable=wrong-import-position,missing-function-docstring,import-error
from labkit.testing import live_llm, load_impl  # noqa: E402

import intake_data as data  # noqa: E402
from backbone import (  # noqa: E402
    DeliveryError,
    Message,
    MetricsRegistry,
    OffsetOutOfRange,
    TopicExchange,
    alert_states,
    pages,
    raw_percentile,
)

mod = load_impl()

LIVE_TEST_DOCS = ("D01", "D02", "D03", "D04")
LIVE_CALL_CAP = 12  # 4 documents x at most 3 deliveries each

ROUTING = {
    "doc.invoice.routine": ["invoices"],
    "doc.invoice.urgent": ["invoices", "urgent"],
    "doc.contract": ["contracts"],
    "doc.contract.urgent.legal": ["contracts"],
    "doc.receipt.urgent": ["receipts", "urgent"],
    "doc.receipt.urgent.extra": [],
    "doc.permit.routine": [],
}
# queue: (enqueued, acked, dead_lettered, deliveries, redelivered)
INTAKE_DAY = {
    "invoices": (8, 7, 1, 10, 2),
    "contracts": (8, 8, 0, 10, 2),
    "receipts": (7, 7, 0, 7, 0),
    "urgent": (4, 4, 0, 4, 0),
}
REPLAY = {
    "live_deliveries": 34,
    "live_duplicates": 10,
    "live_committed": 24,
    "live_lag": 0,
    "reprocessed_v3": 24,
    "log_start_after_retention": 12,
    "seek_below_retention_raises": True,
    "audit_after_retention": 12,
}


def printed(function):
    """Everything `function()` prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function()
    return out.getvalue()


def queue_with(*ids, limit=2):
    """A learner WorkQueue holding one message per id."""
    queue = mod.WorkQueue("q", delivery_limit=limit)
    for msg_id in ids:
        queue.put(Message(msg_id, "doc.invoice.routine", {}))
    return queue


def log_of(count):
    """A learner EventLog holding `count` events."""
    log = mod.EventLog("t")
    for number in range(count):
        log.append({"n": number})
    return log


def offsets(records):
    """The offsets of polled `(offset, event)` pairs."""
    return [offset for offset, _ in records]


def dead(queue):
    """`(message id, reason)` for every dead letter."""
    return [(message.msg_id, reason) for message, reason in queue.dead_letters]


class TestGuided(unittest.TestCase):
    """The provided code behind the We Do steps. These pass from the start."""

    def test_topic_routing_table(self):
        queues = {name: mod.WorkQueue(name) for name, _ in data.BINDINGS}
        exchange = TopicExchange(data.BINDINGS)
        self.assertEqual(tuple(ROUTING), data.SAMPLE_KEYS)
        for number, (key, expected) in enumerate(ROUTING.items()):
            message = Message(f"S{number}", key, {})
            self.assertEqual(exchange.publish(message, queues), expected, key)
        self.assertEqual(exchange.unroutable, ["S5", "S6"])
        self.assertEqual(queues["urgent"].stats()["enqueued"], 2)
        self.assertEqual(printed(mod.show_routing).count("UNROUTABLE"), 2)

    def test_metrics_exposition_format(self):
        lines = printed(mod.demo_metrics).splitlines()
        types = [line.split()[2:] for line in lines if line.startswith("# TYPE")]
        self.assertEqual(
            sorted(kind for _, kind in types),
            ["counter", "counter", "gauge", "histogram"],
        )
        for name, kind in types:
            self.assertEqual(name.endswith("_total"), kind == "counter", name)
        buckets = [line for line in lines if "_bucket{" in line]
        counts = [int(line.split()[-1]) for line in buckets]
        self.assertEqual(counts, [1, 2, 4, 4, 5])
        self.assertIn('le="+Inf"', buckets[-1])
        self.assertIn("intake_latency_seconds_sum 10.3", lines)
        self.assertIn("intake_latency_seconds_count 5", lines)
        self.assertIn("intake_queue_depth 3", lines)

    def test_alert_states_sustained_vs_transient(self):
        off, wait, on = "inactive", "pending", "firing"
        held = [off, off, wait, off, off, wait, wait, on, on, off]
        at_once = [off, off, on, off, off, on, on, on, on, off]
        series, limit = data.P95_SERIES, data.ALERT_THRESHOLD_S
        self.assertEqual(alert_states(series, limit, 120), held)
        self.assertEqual(alert_states(series, limit, 0), at_once)
        self.assertEqual((pages(at_once), pages(held)), (2, 1))
        self.assertIn("for 0s = 2, for 2m = 1", printed(mod.show_alerts))


class TestTodo1WorkQueue(unittest.TestCase):
    """TODO 1: WorkQueue.get, ack, reject, crash."""

    def test_todo1_get_then_ack(self):
        queue = queue_with("A")
        delivery = queue.get("c1")
        self.assertEqual((delivery.tag, delivery.consumer), (1, "c1"))
        self.assertEqual(delivery.message.msg_id, "A")
        self.assertFalse(delivery.redelivered)
        self.assertEqual(queue.stats()["unacked"], 1)
        self.assertTrue(queue.conserved())
        queue.ack(delivery.tag)
        stats = queue.stats()
        self.assertEqual((stats["acked"], stats["deliveries"]), (1, 1))
        self.assertEqual((stats["ready"], stats["unacked"]), (0, 0))
        self.assertTrue(queue.conserved())

    def test_todo1_empty_queue_returns_none(self):
        queue = queue_with()
        self.assertIsNone(queue.get("c1"))
        self.assertEqual(queue.stats()["deliveries"], 0)

    def test_todo1_reject_requeues_at_the_front(self):
        queue = queue_with("A", "B")
        queue.reject(queue.get("c1").tag)
        again = queue.get("c1")
        self.assertEqual((again.tag, again.message.msg_id), (2, "A"))
        self.assertTrue(again.redelivered)
        self.assertEqual(again.message.delivery_count, 1)
        self.assertEqual(queue.stats()["redelivered"], 1)
        self.assertTrue(queue.conserved())

    def test_todo1_dead_letters_past_the_limit_and_on_refusal(self):
        queue = queue_with("A", "B", limit=2)
        for _ in range(3):
            delivery = queue.get("c1")
            self.assertEqual(delivery.message.msg_id, "A")
            queue.reject(delivery.tag)
        self.assertEqual(dead(queue), [("A", "delivery_limit")])
        queue.reject(queue.get("c1").tag, requeue=False)
        self.assertEqual(dead(queue), [("A", "delivery_limit"), ("B", "rejected")])
        self.assertEqual(queue.stats()["dead_lettered"], 2)
        self.assertEqual(queue.stats()["ready"], 0)
        self.assertTrue(queue.conserved())

    def test_todo1_crash_redelivers_in_order(self):
        queue = queue_with("A", "B", "C")
        queue.get("c1")
        queue.get("c1")
        kept = queue.get("c2")
        self.assertEqual(queue.crash("c1"), 2)
        self.assertEqual(queue.crash("nobody"), 0)
        self.assertEqual(list(queue.unacked), [kept.tag])
        first, second = queue.get("c3"), queue.get("c3")
        self.assertEqual([first.message.msg_id, second.message.msg_id], ["A", "B"])
        self.assertTrue(first.redelivered and second.redelivered)
        self.assertEqual(first.message.delivery_count, 1)
        self.assertTrue(queue.conserved())
        fragile = queue_with("Z", limit=0)
        fragile.get("c1")
        self.assertEqual(fragile.crash("c1"), 1)
        self.assertEqual(dead(fragile), [("Z", "delivery_limit")])
        self.assertTrue(fragile.conserved())

    def test_todo1_unknown_or_repeated_tag(self):
        queue = queue_with("A")
        with self.assertRaisesRegex(DeliveryError, "unknown delivery tag 99"):
            queue.ack(99)
        with self.assertRaises(DeliveryError):
            queue.reject(99)
        tag = queue.get("c1").tag
        queue.ack(tag)
        with self.assertRaisesRegex(DeliveryError, f"unknown delivery tag {tag}"):
            queue.ack(tag)
        self.assertEqual(queue.stats()["acked"], 1)

    def test_todo1_intake_day_conserves(self):
        result = mod.run_intake_day()
        keys = ("enqueued", "acked", "dead_lettered", "deliveries", "redelivered")
        table = {
            name: tuple(queue.stats()[k] for k in keys)
            for name, queue in result.queues.items()
        }
        self.assertEqual(table, INTAKE_DAY)
        self.assertTrue(all(queue.conserved() for queue in result.queues.values()))
        self.assertEqual(result.unroutable, ["D24"])
        self.assertEqual(dead(result.queues["invoices"]), [("D07", "delivery_limit")])
        self.assertEqual(sorted(result.latencies), sorted(data.intake_latencies()))
        self.assertEqual(result.log.end_offset, 24)


class TestTodo2EventLog(unittest.TestCase):
    """TODO 2: EventLog.poll, commit, seek."""

    def test_todo2_groups_are_independent(self):
        log = log_of(5)
        self.assertEqual(offsets(log.poll("a", 3)), [0, 1, 2])
        self.assertEqual(log.poll("b", 2), [(0, {"n": 0}), (1, {"n": 1})])
        self.assertEqual(offsets(log.poll("a", 3)), [3, 4])
        self.assertEqual(offsets(log.poll("b", 2)), [2, 3])
        self.assertEqual(log.poll("a"), [])
        with self.assertRaises(ValueError):
            log.poll("a", max_records=0)
        with self.assertRaises(ValueError):
            log.poll("c", auto_offset_reset="newest")

    def test_todo2_poll_does_not_commit(self):
        log = log_of(5)
        log.poll("a", 3)
        self.assertEqual(log.committed("a"), 0)
        log.restart("a")
        self.assertEqual(offsets(log.poll("a", 3)), [0, 1, 2])
        self.assertEqual(log.commit("a"), 3)
        self.assertEqual((log.committed("a"), log.lag("a")), (3, 2))
        log.restart("a")
        self.assertEqual(offsets(log.poll("a", 3)), [3, 4])
        with self.assertRaises(KeyError):
            log.commit("nobody")

    def test_todo2_seek_replays_all(self):
        log = log_of(5)
        log.poll("a")
        log.commit("a")
        log.seek("a", 0)
        self.assertEqual(log.committed("a"), 5)
        self.assertEqual(offsets(log.poll("a")), [0, 1, 2, 3, 4])
        log.seek("new", 2)
        self.assertEqual(log.committed("new"), 0)
        self.assertEqual(offsets(log.poll("new")), [2, 3, 4])

    def test_todo2_latest_sees_only_new_events(self):
        log = log_of(5)
        self.assertEqual(log.poll("tail", auto_offset_reset="latest"), [])
        self.assertEqual(log.committed("tail"), 5)
        log.append({"n": 5})
        self.assertEqual(log.poll("tail"), [(5, {"n": 5})])

    def test_todo2_out_of_range(self):
        log = log_of(5)
        log.poll("slow", 1)
        log.commit("slow")
        for offset in (-1, 6):
            with self.assertRaises(OffsetOutOfRange):
                log.seek("a", offset)
        log.seek("a", 5)
        self.assertEqual(log.poll("a"), [])
        log.apply_retention(keep_last=2)
        self.assertEqual((log.log_start, log.end_offset), (3, 5))
        with self.assertRaises(OffsetOutOfRange):
            log.seek("a", 2)
        with self.assertRaises(OffsetOutOfRange):
            log.poll("slow")
        log.seek("slow", 3)
        self.assertEqual(log.poll("slow"), [(3, {"n": 3}), (4, {"n": 4})])
        self.assertEqual(offsets(log.poll("late")), [3, 4])

    def test_todo2_replay_demo_numbers(self):
        self.assertEqual(mod.replay_demo(), REPLAY)


class TestTodo3HistogramQuantile(unittest.TestCase):
    """TODO 3: histogram_quantile."""

    HAND = [(1.0, 2), (2.0, 6), (math.inf, 8)]

    def test_todo3_interpolates_inside_a_bucket(self):
        self.assertAlmostEqual(mod.histogram_quantile(0.5, self.HAND), 1.5)

    def test_todo3_first_bucket_starts_at_zero(self):
        buckets = [(1.0, 4), (2.0, 6), (math.inf, 8)]
        self.assertAlmostEqual(mod.histogram_quantile(0.25, buckets), 0.5)

    def test_todo3_rank_in_the_inf_bucket(self):
        self.assertAlmostEqual(mod.histogram_quantile(0.99, self.HAND), 2.0)
        self.assertAlmostEqual(mod.histogram_quantile(1.0, self.HAND), 2.0)

    def test_todo3_empty_and_invalid_input(self):
        self.assertIsNone(mod.histogram_quantile(0.5, [(1.0, 0), (math.inf, 0)]))
        invalid = {
            "q is 0": (0, self.HAND),
            "q above 1": (1.1, self.HAND),
            "one bucket": (0.5, [(math.inf, 1)]),
            "no +Inf": (0.5, [(1.0, 1), (2.0, 2)]),
            "first le 0": (0.5, [(0.0, 1), (math.inf, 2)]),
            "le repeats": (0.5, [(1.0, 1), (1.0, 2), (math.inf, 3)]),
            "negative count": (0.5, [(1.0, -1), (math.inf, 2)]),
            "count falls": (0.5, [(1.0, 3), (2.0, 2), (math.inf, 4)]),
        }
        for label, (q, buckets) in invalid.items():
            with self.subTest(label), self.assertRaises(ValueError):
                mod.histogram_quantile(q, buckets)

    def test_todo3_intake_percentiles(self):
        histogram = MetricsRegistry().histogram("latency", data.INTAKE_BUCKETS)
        for seconds in data.intake_latencies():
            histogram.observe(seconds)
        buckets = histogram.cumulative()
        for q, expected in ((0.5, 1.16667), (0.95, 1.99167), (0.99, 8.0)):
            estimate = mod.histogram_quantile(q, buckets)
            self.assertAlmostEqual(estimate, expected, places=4)


class CappedLLM:
    """Counts the live calls and refuses to go past the cap."""

    def __init__(self, llm, limit):
        self.llm, self.limit, self.calls = llm, limit, 0

    def generate_json(self, prompt, schema, **kwargs):
        """Pass one call through; labkit must not add its own retries."""
        if kwargs.get("retries") != 0:
            raise AssertionError("each delivery must make one call (retries=0)")
        if self.calls >= self.limit:
            raise AssertionError(f"more than {self.limit} live calls")
        self.calls += 1
        return self.llm.generate_json(prompt, schema, **kwargs)

    @property
    def last_usage(self):
        """Token counts of the last call."""
        return self.llm.last_usage


class TestLive(unittest.TestCase):
    """Layer 2 (optional): a real model, one shared run, at most 12 calls."""

    result = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if llm is not None:
            capped = CappedLLM(llm, LIVE_CALL_CAP)
            cls.result = mod.run_live_sample(capped, doc_ids=LIVE_TEST_DOCS)

    def setUp(self):
        if self.result is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_nothing_lost(self):
        run = self.result
        self.assertEqual(run.enqueued, 4)
        self.assertEqual(run.acked + run.dead_lettered, 4)
        self.assertGreaterEqual(run.acked, 3, "the model extracted too few documents")
        self.assertLessEqual(run.calls, LIVE_CALL_CAP)

    def test_live_histogram_brackets_raw(self):
        run = self.result
        self.assertTrue(run.latencies, "no extraction succeeded")
        self.assertEqual(run.histogram[-1][1], run.acked)
        bounds = [le for le, _ in run.histogram]

        def bucket(value):
            return next(le for le in bounds if value <= le)

        for q in (0.5, 0.95):
            estimate = mod.histogram_quantile(q, run.histogram)
            raw = raw_percentile(run.latencies, q)
            print(f"\np{q * 100:.0f}: estimate {estimate:.3f} s, raw {raw:.3f} s")
            if raw > bounds[-2]:
                self.assertEqual(estimate, bounds[-2])
            else:
                self.assertEqual(bucket(estimate), bucket(raw))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
