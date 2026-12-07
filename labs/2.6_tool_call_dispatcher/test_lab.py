"""
Chapter 2.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so an ERROR or FAIL line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model,
at most 18 calls in all (a wrapper refuses a 21st); without --live, or without
any model backend, they are reported as skipped. A skipped test is not a pass.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
import labkit  # noqa: E402
import toolproto  # noqa: E402
from labkit.testing import (  # noqa: E402
    ScriptedLLM,
    at_least,
    live_enabled,
    live_llm,
    load_impl,
)
from permit_office import (  # noqa: E402
    PARALLEL_SAFE,
    Q_CHAIN,
    Q_PARALLEL,
    STATUS_IDS,
    TOOLS,
    PermitOffice,
    check_chain,
    check_status,
)
from toolproto import (  # noqa: E402
    ScriptedCompletions,
    ToolCall,
    audit_messages,
    load_fixture,
    user_message,
)

mod = load_impl()
SPECS = toolproto.index_specs(TOOLS)
SLOT = "2027-01-12T09:00"
LIVE_CALL_CAP = 20


def new_office():
    return PermitOffice(read_latency=0.05)


def call(name, arguments, call_id="c1"):
    """A proposed call; a dict becomes JSON text, as it is on the wire."""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return ToolCall(call_id, name, arguments)


def notice(permit_id, call_id, channel="email"):
    arguments = {
        "permit_id": permit_id,
        "channel": channel,
        "message": "Your inspection is booked.",
    }
    return call("send_notice", arguments, call_id)


def booking(permit_id, call_id):
    return call("schedule_inspection", {"permit_id": permit_id, "slot": SLOT}, call_id)


def execute(calls, office, registry=None):
    registry = office.registry() if registry is None else registry
    return mod.execute_calls(calls, SPECS, registry, PARALLEL_SAFE)


def payloads(replies):
    """call id -> the decoded content of its tool message."""
    return {r["tool_call_id"]: json.loads(r["content"]) for r in replies}


def native(name, cycle=False):
    """A native turn function over scripted replies, and its request log."""
    create = ScriptedCompletions(load_fixture(name), cycle=cycle)
    return toolproto.native_turn_fn(create, TOOLS), create


def run(turn_fn, office, question=Q_CHAIN, **kwargs):
    return mod.run_tool_loop(
        turn_fn, question, SPECS, office.registry(), PARALLEL_SAFE, **kwargs
    )


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_guided_fee_formula(self):
        office = PermitOffice(read_latency=0)
        self.assertEqual(office.get_fee_quote("deck", 300)["fee_usd"], 145.0)
        self.assertEqual(office.get_fee_quote("fence", 150)["fee_usd"], 60.0)
        with self.assertRaises(ValueError):
            office.get_fee_quote("deck", 6000)

    def test_guided_parallel_fixture_parses(self):
        first = load_fixture("native_parallel_status.json")[0]
        turn = toolproto.turn_from_completion(first)
        self.assertEqual([c.id for c in turn.calls], ["call_a1", "call_a2", "call_a3"])
        for proposed in turn.calls:
            self.assertIsInstance(proposed.arguments, str)
        self.assertIn("extra_content", turn.assistant_message["tool_calls"][0])

    def test_guided_full_response_keeps_provider_fields(self):
        # What the native adapter does: the SDK parses the reply, then dumps it.
        from openai.types.chat import ChatCompletion  # pylint: disable=C0415

        raw = load_fixture("native_full_response.json")[0]
        data = ChatCompletion.model_validate(raw).model_dump(exclude_none=True)
        turn = toolproto.turn_from_completion(data)
        self.assertEqual([c.name for c in turn.calls], ["get_inspector"])
        self.assertEqual(json.loads(turn.calls[0].arguments)["inspector_id"], "INS-07")
        self.assertNotIn("content", turn.assistant_message)
        kept = turn.assistant_message["tool_calls"][0]["extra_content"]
        self.assertEqual(kept, {"google": {"thought_signature": "c2lnLVM="}})

    def test_guided_prompted_turn_assigns_ids(self):
        llm = ScriptedLLM(load_fixture("prompted_parallel_turn.json"))
        turn_fn = toolproto.prompted_turn_fn(llm, TOOLS)
        turn = turn_fn([user_message(Q_PARALLEL)], "auto")
        self.assertEqual([c.id for c in turn.calls], ["call_1", "call_2"])
        self.assertEqual(json.loads(turn.calls[1].arguments)["square_feet"], 300)
        self.assertEqual(len(llm.prompts), 1)
        self.assertIn("get_permit_status(", llm.prompts[0])
        self.assertIn("otherwise answer", llm.prompts[0])
        none = toolproto.render_prompt([user_message(Q_PARALLEL)], TOOLS, "none")
        self.assertNotIn("get_permit_status(", none)
        prose = toolproto.prompted_turn_fn(ScriptedLLM(["Sure."]), TOOLS)
        self.assertEqual(prose([user_message("Hi")], "auto").text, "Sure.")

    def test_guided_unsynchronized_writes_double_book(self):
        office = PermitOffice(read_latency=0, write_latency=0.2)
        start = threading.Barrier(2)

        def book(permit_id):
            start.wait()
            office.schedule_inspection(permit_id, SLOT)

        threads = [
            threading.Thread(target=book, args=(permit_id,))
            for permit_id in ("PRM-1041", "PRM-1043")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual([b["slot"] for b in office.bookings], [SLOT, SLOT])


class TestTodo1CheckCall(unittest.TestCase):
    """TODO 1: check_call."""

    def assert_refused(self, proposed):
        args, error = mod.check_call(proposed, SPECS)
        self.assertIsNone(args)
        return error

    def test_todo1_unknown_tool_lists_valid_names(self):
        error = self.assert_refused(call("get_permit", "{not json"))
        self.assertEqual(
            error,
            "unknown tool 'get_permit'; valid tools: get_fee_quote, get_inspector, "
            "get_permit_status, schedule_inspection, send_notice",
        )

    def test_todo1_invalid_json(self):
        error = self.assert_refused(
            call("get_permit_status", '{"permit_id": "PRM-1041"')
        )
        self.assertTrue(error.startswith("arguments are not valid JSON: "), error)

    def test_todo1_arguments_must_be_an_object(self):
        error = self.assert_refused(call("get_permit_status", "[1, 2]"))
        self.assertEqual(error, "arguments must be a JSON object, got list")

    def test_todo1_unexpected_arguments(self):
        arguments = {"verbose": True, "lang": "en"}  # permit_id is missing too
        error = self.assert_refused(call("get_permit_status", arguments))
        self.assertEqual(
            error, "unexpected argument 'lang'; unexpected argument 'verbose'"
        )

    def test_todo1_schema_errors_name_the_property(self):
        cases = [
            ("get_fee_quote", {"permit_type": "pool", "square_feet": 300}),
            ("get_fee_quote", {"permit_type": "deck", "square_feet": 0}),
            ("get_fee_quote", {"permit_type": "deck", "square_feet": "300"}),
            ("get_permit_status", {}),
        ]
        names = ["permit_type", "square_feet", "square_feet", "permit_id"]
        errors = [self.assert_refused(call(*case)) for case in cases]
        for case, name, error in zip(cases, names, errors):
            with self.subTest(case=case):
                self.assertTrue(error.startswith("invalid arguments: "), error)
                self.assertIn(name, error)

    def test_todo1_valid_call(self):
        arguments = {"permit_type": "deck", "square_feet": 300}
        result = mod.check_call(call("get_fee_quote", arguments), SPECS)
        self.assertEqual(result, (arguments, None))


class TestTodo2ExecuteCalls(unittest.TestCase):
    """TODO 2: execute_calls."""

    def test_todo2_one_tool_message_per_call_in_order(self):
        office = new_office()
        calls = [
            booking("PRM-1041", "w1"),
            call("get_inspector", {"inspector_id": "INS-07"}, "r1"),
            call("get_permit_status", {"permit_id": "PRM-1042"}, "r2"),
        ]
        replies = execute(calls, office)
        self.assertEqual([r["tool_call_id"] for r in replies], ["w1", "r1", "r2"])
        self.assertEqual([r["role"] for r in replies], ["tool"] * 3)
        found = payloads(replies)
        self.assertEqual(found["w1"]["booking_id"], "BK-0001")
        self.assertEqual(found["r2"]["status"], "pending_review")
        self.assertIn(SLOT, found["r1"]["open_slots"], "reads run before writes")

    def test_todo2_invalid_calls_are_never_executed(self):
        ran = []
        registry = {name: lambda **kw: ran.append(kw) for name in SPECS}
        calls = [
            call("get_fee_quote", {"permit_type": "pool", "square_feet": 9}, "i1"),
            call("send_notice", {"permit_id": "PRM-1041"}, "i2"),
            call("delete_permit", {"permit_id": "PRM-1041"}, "i3"),
        ]
        found = payloads(execute(calls[:1] + calls[2:], new_office(), registry))
        found.update(payloads(execute(calls[1:2], new_office(), registry)))
        self.assertEqual(ran, [])
        self.assertTrue(found["i1"]["error"].startswith("invalid arguments: "))
        self.assertTrue(found["i2"]["error"].startswith("invalid arguments: "))
        self.assertTrue(found["i3"]["error"].startswith("unknown tool "))

    def test_todo2_tool_exception_becomes_error_result(self):
        office = new_office()
        calls = [call("get_permit_status", {"permit_id": "PRM-9999"}, "e1")]
        self.assertEqual(
            payloads(execute(calls, office))["e1"],
            {"error": "ValueError: unknown permit_id 'PRM-9999'"},
        )

        def broken(**_kwargs):
            raise RuntimeError("records system is down")

        registry = dict(office.registry(), get_inspector=broken)
        calls = [call("get_inspector", {"inspector_id": "INS-07"}, "e2")]
        self.assertEqual(
            payloads(execute(calls, office, registry))["e2"],
            {"error": "RuntimeError: records system is down"},
        )

    def test_todo2_reads_run_concurrently(self):
        office = new_office()
        calls = [
            call("get_permit_status", {"permit_id": permit_id}, permit_id)
            for permit_id in STATUS_IDS
        ]
        found = payloads(execute(calls, office))
        self.assertEqual(
            {p: found[p]["permit_id"] for p in found}, dict(zip(STATUS_IDS, STATUS_IDS))
        )
        self.assertGreaterEqual(office.max_inflight_reads, 2)

    def test_todo2_writes_run_one_at_a_time(self):
        office = new_office()
        calls = [booking("PRM-1041", "w1"), booking("PRM-1043", "w2")]
        found = payloads(execute(calls, office))
        self.assertEqual(len(office.bookings), 1)
        self.assertIn("already booked", found["w2"]["error"])
        self.assertEqual(office.max_inflight_writes, 1)

    def test_todo2_failed_write_stops_later_writes(self):
        office = new_office()
        first = load_fixture("native_failed_write.json")[0]
        found = payloads(execute(toolproto.turn_from_completion(first).calls, office))
        self.assertEqual(office.notices, [])
        self.assertEqual(
            found["call_f2"],
            {"error": "skipped: earlier side-effecting call call_f1 failed"},
        )
        # A refused write also stops the writes after it.
        office = new_office()
        calls = [notice("PRM-1041", "x1", channel="fax"), booking("PRM-1041", "x2")]
        found = payloads(execute(calls, office))
        self.assertTrue(found["x2"]["error"].startswith("skipped: "), found["x2"])
        self.assertEqual(office.bookings, [])
        # A failed read blocks nothing, writes before the failed write still
        # happen, and reads are never skipped.
        office = new_office()
        calls = [
            call("get_permit_status", {"permit_id": "PRM-9999"}, "r0"),
            notice("PRM-1041", "y0"),
            booking("PRM-1042", "y1"),
            notice("PRM-1042", "y2"),
            call("get_permit_status", {"permit_id": "PRM-1042"}, "y3"),
        ]
        found = payloads(execute(calls, office))
        self.assertEqual(office.events, ["notice:PRM-1041"])
        self.assertIn("y1", found["y2"]["error"])
        self.assertEqual(found["y3"]["status"], "pending_review")


class TestTodo3RunToolLoop(unittest.TestCase):
    """TODO 3: run_tool_loop."""

    def test_todo3_native_parallel_round_trip(self):
        turn_fn, create = native("native_parallel_status.json")
        turns = []

        def recording(messages, tool_choice):
            turns.append(turn_fn(messages, tool_choice))
            return turns[-1]

        result = run(recording, new_office(), Q_PARALLEL)
        self.assertEqual(
            (result.stopped_reason, result.rounds, result.tool_calls), ("final", 2, 3)
        )
        self.assertEqual((result.max_parallel, result.errors), (3, []))
        self.assertTrue(check_status(result.answer)[0], result.answer)
        sent = create.requests[1]["messages"]
        first = load_fixture("native_parallel_status.json")[0]["choices"][0]
        self.assertEqual(sent[1], first["message"])  # extra_content included
        self.assertEqual(
            [m.get("tool_call_id") for m in sent[2:]],
            ["call_a1", "call_a2", "call_a3"],
        )
        self.assertIs(result.messages[1], turns[0].assistant_message)
        self.assertIs(result.messages[-1], turns[1].assistant_message)
        self.assertEqual(len(result.messages), 6)
        with self.assertRaises(ValueError):
            run(recording, new_office(), max_rounds=0)

    def test_todo3_native_chain(self):
        office = new_office()
        result = run(native("native_chain.json")[0], office)
        self.assertEqual((result.rounds, result.tool_calls), (4, 4))
        self.assertEqual(result.max_parallel, 2)
        self.assertEqual(office.events, ["book:PRM-1041", "notice:PRM-1041"])
        self.assertEqual(audit_messages(result.messages), 0)
        self.assertTrue(check_chain(result.answer, office)[0])

    def test_todo3_prompted_chain_same_outcome(self):
        office = new_office()
        llm = ScriptedLLM(load_fixture("prompted_chain.json"))
        result = run(toolproto.prompted_turn_fn(llm, TOOLS), office)
        self.assertEqual((result.stopped_reason, result.rounds), ("final", 4))
        self.assertTrue(check_chain(result.answer, office)[0])
        self.assertEqual(audit_messages(result.messages), 0)
        self.assertEqual(len(llm.prompts), 4)
        self.assertIn('Tool result call_1: {"permit_id": "PRM-1041"', llm.prompts[1])

    def test_todo3_required_only_first_round(self):
        turn_fn, create = native("native_parallel_status.json")
        run(turn_fn, new_office(), Q_PARALLEL, tool_choice="required")
        choices = [request["tool_choice"] for request in create.requests]
        self.assertEqual(choices, ["required", "auto"])

    def test_todo3_stops_at_max_rounds(self):
        turn_fn, create = native("native_loop.json", cycle=True)
        result = run(turn_fn, new_office(), max_rounds=3)
        self.assertEqual(
            (result.stopped_reason, result.answer, result.rounds),
            ("max_rounds", None, 3),
        )
        self.assertEqual((result.tool_calls, len(create.requests)), (3, 3))
        self.assertEqual(audit_messages(result.messages), 0)

    def test_todo3_bad_calls_recover(self):
        result = run(native("native_bad_calls.json")[0], new_office())
        self.assertEqual((result.stopped_reason, result.rounds), ("final", 3))
        self.assertEqual((len(result.errors), result.tool_calls), (3, 5))
        self.assertEqual(audit_messages(result.messages), 0)


def pick_live_path():
    """(name, llm, turn_fn): native if a tools backend exists, else prompted."""
    with contextlib.redirect_stdout(io.StringIO()):  # "no tools" is not a skip
        tool_llm = live_llm(needs={"tools"}, call_budget=LIVE_CALL_CAP)
    if tool_llm is not None and labkit.openai_compatible(tool_llm) is not None:
        create = toolproto.make_native_create(tool_llm)
        return "native", tool_llm, toolproto.native_turn_fn(create, TOOLS)
    llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
    if llm is None:
        return "none", None, None
    return "prompted", llm, toolproto.prompted_turn_fn(llm, TOOLS, cache=False)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 18 calls (hard cap 20)."""

    turn_fn = None

    @classmethod
    def setUpClass(cls):
        cls.turn_fn = None
        if not live_enabled():
            print("SKIP live tests: run with --live (or LAB_LIVE=1)")
            return
        name, llm, turn_fn = pick_live_path()
        if turn_fn is not None:
            print(f"\nlive path: {name} ({llm.info['backend']}/{llm.info['model']})")
            cls.turn_fn = toolproto.CappedTurnFn(turn_fn, LIVE_CALL_CAP)

    @classmethod
    def tearDownClass(cls):
        if cls.turn_fn is not None:
            print(f"\nLayer 2 made {cls.turn_fn.calls} model calls")

    def setUp(self):
        if self.turn_fn is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_chain(self):
        def trial():
            office = PermitOffice()
            result = run(self.turn_fn, office, Q_CHAIN, max_rounds=5)
            passed, why = check_chain(result.answer, office)
            unanswered = audit_messages(result.messages)
            detail = (why, result.stopped_reason, f"unanswered={unanswered}")
            return passed and unanswered == 0, detail

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_parallel(self):
        office = PermitOffice()
        result = run(self.turn_fn, office, Q_PARALLEL, max_rounds=3)
        print(f"\nlive parallel: max calls in one reply = {result.max_parallel}")
        passed, why = check_status(result.answer)
        detail = f"{why}; stopped: {result.stopped_reason}; answer: {result.answer}"
        self.assertTrue(passed, detail)
        # A guessed answer must not pass: the records must really have been read.
        self.assertLessEqual(set(STATUS_IDS), set(office.lookups), detail)
        self.assertEqual(audit_messages(result.messages), 0)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
