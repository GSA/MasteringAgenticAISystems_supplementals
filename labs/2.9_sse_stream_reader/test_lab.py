"""
Chapter 2.9 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 20 tests on recorded streams and a fake clock. The four TestGuided
tests pass before you change anything. Every other test is named after the TODO it
checks. Layer 2 adds four TestLive tests that call a real model (at most 12
calls); without --live, or without any model backend, they are skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import asdict

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit import BackendError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import stream_env as env  # noqa: E402

mod = load_impl()
FIXTURES = env.load_fixtures()
RECORDINGS = FIXTURES["recordings"]
SCRIPTS = FIXTURES["scripts"]
Event = env.Event

ANSWER = (
    "Refunds for Línea Verde delays take 5–7 business days."
    "\nApply at any ticket office."
)
STATUSES = list(env.STATUSES)
CLEAN_EVENTS = [
    Event("metadata", '{"run_id": "r-17"}'),
    Event("status", "Searching fare policy"),
    Event("status", "Drafting answer"),
    Event("message", ""),
    Event("message", "Refunds for Línea Verde", "1"),
    Event("message", " delays take 5–7 business days.", "2"),
    Event("message", "\nApply at any ticket office.", "3"),
    Event("message", "[DONE]", "3"),
]
SERVER_WIRE = (
    b"event: status\ndata: Searching fare policy\n\n"
    b"event: status\ndata: Drafting answer\n\n"
    b"id: 1\ndata: \n\nid: 2\ndata: Hi\n\nid: 3\ndata:  there\ndata: next\n\n"
    b"data: [DONE]\n\n"
)


def wire(name):
    """The whole recording as bytes."""
    return RECORDINGS[name]["wire"].encode("utf-8")


def feed_all(chunks):
    """Feed chunks to one new parser; return every event."""
    parser = mod.SSEParser()
    return [event for chunk in chunks for event in parser.feed(chunk)]


def script(name, start=0.0):
    """A scripted event source and its clock."""
    clock = env.FakeClock(start)
    rec = SCRIPTS[name]
    return env.TimedEvents(rec["rows"], clock, rec["eof"]), clock


def replay(name):
    """A recording through your parser and consumer."""
    clock = env.FakeClock()
    source = env.ReplaySource(RECORDINGS[name], clock)
    events = env.client_events(source, mod.SSEParser())
    return mod.consume(events, clock=clock), source


def timed(clock, rows):
    """Yield (time, Event) rows, moving the clock."""
    for t, event in rows:
        clock.set(t)
        yield event


class BrokenSource:
    """A source whose connection fails while it is being read."""

    closed = False

    def __iter__(self):
        return self

    def __next__(self):
        raise ConnectionError("connection reset")

    def close(self):
        self.closed = True


class Checks(unittest.TestCase):
    """Shared float comparison."""

    def assert_times(self, result, **expected):
        for name, value in expected.items():
            actual = getattr(result, name)
            self.assertIsNotNone(actual, name)
            self.assertAlmostEqual(actual, value, places=6, msg=name)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def parsed(self, text):
        return [(e.type, e.data, e.id) for e in env.parse_complete(text)]

    def test_guided_framing_rules(self):
        self.assertEqual(self.parsed("data:  x\n\n"), [("message", " x", None)])
        self.assertEqual(self.parsed("data:x\n\n"), [("message", "x", None)])
        self.assertEqual(self.parsed("data\n\n"), [("message", "", None)])
        self.assertEqual(
            self.parsed("junk line\ndata: ok\n\n"), [("message", "ok", None)]
        )
        self.assertEqual(
            self.parsed("event: status\ndata: s\n\ndata: t\n\n"),
            [("status", "s", None), ("message", "t", None)],
        )
        self.assertEqual(
            self.parsed("id: 7\ndata: a\n\ndata: b\n\nid: x\x00y\ndata: c\n\n"),
            [("message", "a", "7"), ("message", "b", "7"), ("message", "c", "7")],
        )
        self.assertEqual(self.parsed(": ping\n\n\n\n"), [])

    def test_guided_encode_event_vs_naive(self):
        text = "Refunds take 5–7 business days.\n\nApply at any ticket office."
        naive = env.parse_complete(env.naive_encode(text))
        self.assertEqual([e.data for e in naive], ["Refunds take 5–7 business days."])
        framed = env.parse_complete(env.encode_event(text).decode("utf-8"))
        self.assertEqual([e.data for e in framed], [text])
        crlf = env.parse_complete(env.encode_event("x\r\ny").decode("utf-8"))
        self.assertEqual([e.data for e in crlf], ["x\ny"])
        with self.assertRaises(ValueError):
            env.encode_event("x", event="a\nb")
        with self.assertRaises(ValueError):
            env.encode_event("x", id="1\r2")

    def test_guided_server_wire(self):
        stats, slept = {}, []
        server = env.serve_sse(
            lambda: iter([None, "Hi", " there\nnext"]),
            sleep=slept.append,
            stats=stats,
        )
        self.assertEqual(b"".join(server), SERVER_WIRE)
        self.assertEqual(slept, [0.8])
        self.assertEqual(stats["raw"], ["", "Hi", " there\nnext"])
        self.assertTrue(stats["completed"])

        def failing():
            yield "Hi"
            raise RuntimeError("boom secret")

        stats = {}
        sent = b"".join(env.serve_sse(failing, sleep=slept.append, stats=stats))
        self.assertTrue(
            sent.endswith(b"event: error\ndata: generation failed; please retry\n\n")
        )
        self.assertNotIn(b"secret", sent)
        self.assertEqual(stats["error"], "RuntimeError: boom secret")

        pieces = list(env.rechunk(iter([SERVER_WIRE])))
        self.assertEqual(b"".join(pieces), SERVER_WIRE)
        self.assertTrue(all(1 <= len(piece) <= 7 for piece in pieces))

        # closing the client end reaches the server, before or after [DONE]
        stats = {}
        server = env.serve_sse(lambda: iter(["Hi"]), sleep=slept.append, stats=stats)
        network = env.rechunk(server)
        next(network)
        network.close()
        self.assertTrue(stats["closed_by_client"])
        self.assertNotIn("model_started", stats)
        stats = {}
        server = env.serve_sse(lambda: iter(["Hi"]), sleep=slept.append, stats=stats)
        for piece in server:
            if piece == b"data: [DONE]\n\n":
                break
        server.close()
        self.assertTrue(stats["completed"])
        self.assertNotIn("closed_by_client", stats)

    def test_guided_replay_clock(self):
        rec = RECORDINGS["clean"]
        clock = env.FakeClock()
        source = env.ReplaySource(rec, clock)
        times, split = [], []
        for number, piece in enumerate(source, 1):
            times.append(clock())
            try:
                piece.decode("utf-8")
            except UnicodeDecodeError:
                split.append(number)
        self.assertEqual(len(times), 11)
        self.assertEqual(times, [t for _, _, t in rec["cuts"]] + [rec["eof"]])
        self.assertEqual(split, [6, 7, 8])
        self.assertAlmostEqual(source.first_byte_t, 0.05, places=6)
        self.assertAlmostEqual(clock(), 2.55, places=6)
        self.assertEqual(len(env.segments(RECORDINGS["clean_crlf"])), 12)
        with self.assertRaises(ValueError):
            clock.set(1.0)


class TestTodo1Parser(unittest.TestCase):
    """TODO 1: SSEParser.feed."""

    def test_todo1_whole_wire(self):
        self.assertEqual(feed_all([wire("clean")]), CLEAN_EVENTS)

    def test_todo1_bytewise(self):
        data = wire("clean")
        chunks = [data[i : i + 1] for i in range(len(data))]
        self.assertEqual(feed_all(chunks), CLEAN_EVENTS)

    def test_todo1_utf8_split(self):
        for first, second, expected in (
            (b"data: L\xc3", b"\xadnea\n\n", "Línea"),
            (b"data: 5\xe2\x80", b"\x937\n\n", "5–7"),
        ):
            parser = mod.SSEParser()
            self.assertEqual(parser.feed(first), [])
            self.assertEqual(parser.feed(second), [Event("message", expected)])

    def test_todo1_line_endings(self):
        self.assertEqual(
            feed_all([b"event: status\r", b"\ndata: hi\r\n\r\n"]),
            [Event("status", "hi")],
        )
        self.assertEqual(
            feed_all([b"data: a\rdata: b\r\r"]), [Event("message", "a\nb")]
        )
        data = wire("clean_crlf")
        self.assertEqual(feed_all([data]), CLEAN_EVENTS)
        self.assertEqual(
            feed_all([data[i : i + 1] for i in range(len(data))]), CLEAN_EVENTS
        )

    def test_todo1_blank_line_dispatch(self):
        parser = mod.SSEParser()
        self.assertEqual(parser.feed(b"data: partial\n"), [])
        self.assertEqual(parser.feed(b"\n"), [Event("message", "partial")])
        events = feed_all([wire("truncated")])
        self.assertEqual(len(events), 2)
        self.assertFalse(any("busin" in event.data for event in events))

    def test_todo1_rejects_str(self):
        with self.assertRaisesRegex(TypeError, "expects bytes"):
            mod.SSEParser().feed("data: x\n\n")
        self.assertEqual(
            mod.SSEParser().feed(bytearray(b"data: x\n\n")), [Event("message", "x")]
        )


class TestTodo2Consume(Checks):
    """TODO 2: consume, on scripted events."""

    def test_todo2_consume_complete(self):
        source, clock = script("S1")
        result = mod.consume(source, clock=clock)
        self.assertEqual(result.outcome, "complete")
        self.assert_times(result, first_feedback_s=0.30, ttft_s=1.45, total_s=2.55)
        self.assertEqual(result.n_tokens, 3)
        self.assertEqual(result.statuses, STATUSES)
        self.assertEqual(result.text, ANSWER)
        self.assertIsNone(result.error)
        self.assertTrue(source.closed)
        # an empty message is neither a token nor feedback
        clock = env.FakeClock()
        rows = [[0.1, "message", ""], [0.5, "message", "x"]]
        result = mod.consume(env.TimedEvents(rows, clock, 0.6), clock=clock)
        self.assert_times(result, first_feedback_s=0.5, ttft_s=0.5)
        self.assertEqual((result.n_tokens, result.text), (1, "x"))

    def test_todo2_t0_respected(self):
        source, clock = script("S1", start=0.05)
        self.assert_times(mod.consume(source, clock=clock), ttft_s=1.40, total_s=2.50)
        source, clock = script("S1", start=0.05)
        result = mod.consume(source, clock=clock, t0=0.0)
        self.assert_times(result, ttft_s=1.45, total_s=2.55)

    def test_todo2_error_midstream(self):
        source, clock = script("S2")
        result = mod.consume(source, clock=clock)
        self.assertEqual(result.outcome, "error")
        self.assertEqual(result.error, "upstream model timeout")
        self.assert_times(result, ttft_s=1.10, total_s=1.70)
        self.assertEqual(result.n_tokens, 1)
        self.assertEqual(result.text, "Refunds for Línea Verde")
        self.assertEqual(source.delivered, 3)
        self.assertTrue(source.closed)
        # close() belongs in `finally`: it runs even when reading the source fails
        source = BrokenSource()
        with self.assertRaises(ConnectionError):
            mod.consume(source, clock=env.FakeClock())
        self.assertTrue(source.closed)

    def test_todo2_disconnect(self):
        source, clock = script("S3")
        result = mod.consume(source, clock=clock)
        self.assertEqual(result.outcome, "disconnected")
        self.assert_times(result, first_feedback_s=0.40, ttft_s=0.40, total_s=3.80)
        self.assertEqual(result.text, "Refunds for Línea Verde delays take")
        self.assertIsNone(result.error)

    def test_todo2_cancel(self):
        source, clock = script("S1")
        result = mod.consume(source, clock=clock, stop_after_s=1.5)
        self.assertEqual(result.outcome, "cancelled")
        self.assertEqual(result.text, "Refunds for Línea Verde")
        self.assertEqual(result.n_tokens, 1)
        self.assert_times(result, total_s=1.60)
        self.assertEqual(source.delivered, 6)
        self.assertTrue(source.closed)
        # the event that arrives at or after the stop time is not handled
        clock = env.FakeClock()
        rows = [(0.5, Event(data="a", id="1")), (1.0, Event(data="b", id="2"))]
        events = timed(clock, rows)
        result = mod.consume(events, clock=clock, stop_after_s=1.0)
        self.assertEqual((result.text, result.last_event_id), ("a", "1"))
        self.assertIsNone(next(events, None))  # the generator was closed

    def test_todo2_validation(self):
        with self.assertRaises(ValueError):
            mod.consume([], stop_after_s=-1)
        result = mod.consume([], clock=env.FakeClock())
        self.assertEqual(result.outcome, "disconnected")
        self.assertIsNone(result.ttft_s)
        self.assertIsNone(result.first_feedback_s)
        self.assert_times(result, total_s=0.0)


class TestTodo2Pipeline(Checks):
    """TODOs 1 and 2 together: recorded bytes, then a scripted model."""

    def test_todo2_pipeline_r1_clean(self):
        result, source = replay("clean")
        self.assertEqual(result.outcome, "complete")
        self.assertAlmostEqual(source.first_byte_t, 0.05, places=6)
        self.assert_times(result, first_feedback_s=0.30, ttft_s=1.45, total_s=2.55)
        self.assertEqual((result.n_tokens, result.last_event_id), (3, "3"))
        self.assertEqual(result.statuses, STATUSES)
        self.assertEqual(result.text, ANSWER)

    def test_todo2_pipeline_r2_crlf_equals_r1(self):
        self.assertEqual(asdict(replay("clean_crlf")[0]), asdict(replay("clean")[0]))

    def test_todo2_pipeline_faults(self):
        result, source = replay("error_midstream")
        self.assertEqual(result.outcome, "error")
        self.assertEqual(result.error, "upstream model timeout")
        self.assert_times(result, ttft_s=1.10, total_s=1.70)
        self.assertEqual(result.text, "Refunds for Línea Verde")
        self.assertEqual((source.delivered, source.closed), (3, True))
        self.assertEqual(len(env.segments(RECORDINGS["error_midstream"])), 4)
        result, source = replay("truncated")
        self.assertEqual(result.outcome, "disconnected")
        self.assert_times(result, ttft_s=0.40, total_s=3.80)
        self.assertEqual((result.n_tokens, result.last_event_id), (2, "2"))
        self.assertEqual(result.text, "Refunds for Línea Verde delays take")

    def test_todo2_pipeline_scripted_llm(self):
        reply = "Línea Verde riders:\r\n\r\nrefunds take 5–7 business days.\n"
        llm = ScriptedLLM([reply])
        result, stats = mod.run_pipeline(llm, retrieval_s=0)
        self.assertEqual(result.outcome, "complete")
        self.assertEqual(result.text, env.normalize_newlines(reply))
        self.assertEqual(result.statuses, STATUSES)
        self.assertEqual(llm.prompts, [env.PROMPT])
        self.assertTrue(stats["completed"])


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache.

    Worst case 12 calls: roundtrip 2, TTFT 3, batch versus stream 6, cancel 1.
    """

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text", "stream"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_sse_roundtrip_exact(self):
        def trial():
            result, stats = mod.run_pipeline(self.llm)
            sent = [chunk for chunk in stats.get("raw", []) if chunk]
            ok = (
                result.outcome == "complete"
                and len(sent) > 0  # an empty reply proves nothing
                and result.text == "".join(stats["raw"])
                and result.n_tokens == len(sent)
            )
            crossed = [char for char in ("í", "–") if char in result.text]
            print(f"\nroundtrip: {result.n_tokens} chunks, crossed {crossed}")
            return ok, (result.outcome, result.n_tokens, stats.get("error"))

        passes, runs, details = at_least(1, 2, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")

    def test_live_ttft_before_total(self):
        def trial():
            result, stats = mod.run_pipeline(self.llm)
            ttft, first = result.ttft_s, result.first_feedback_s
            ok = (
                result.outcome == "complete"
                and result.n_tokens >= 3  # fewer: the backend buffered the stream
                and first is not None
                and first < 0.5
                and ttft is not None
                and ttft >= 0.8
                and ttft - 0.8 <= 0.6 * (result.total_s - 0.8)
            )
            detail = (
                result.outcome,
                f"chunks={result.n_tokens}",
                f"ttft={ttft}",
                f"total={result.total_s:.2f}",
                stats.get("error"),
            )
            print(f"\nTTFT trial: {detail}")
            return ok, detail

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_stream_beats_batch_on_first_text(self):
        def trial():
            try:
                batch, stream = mod.compare_batch_stream(self.llm)
            except BackendError as exc:  # a failed call is a failed trial
                print(f"\nbatch-versus-stream trial failed: {exc}")
                return False, str(exc)
            ok = (
                batch["chunks"] > 0  # an empty batch reply proves nothing
                and stream["first_text_s"] is not None
                and stream["first_text_s"] < batch["complete_s"]
            )
            return ok, (stream["first_text_s"], batch["complete_s"])

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_cancel_closes_upstream(self):
        result, stats = mod.run_pipeline(self.llm, stop_after_s=0.85)
        print(f"\ncancel: asked at 0.85 s, returned at {result.total_s:.2f} s")
        self.assertNotIn("error", stats, "the model call failed")
        self.assertEqual(result.outcome, "cancelled")
        self.assertTrue(stats.get("model_started"))
        self.assertTrue(stats.get("raw"), "the model sent nothing before the cancel")
        self.assertTrue(stats.get("closed_by_client"))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
