"""
Chapter 2.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests. The seven TestGuided tests pass before you change anything.
Every other test class is named after the TODO it checks, so a FAIL or ERROR line
tells you which TODO to revisit. TODO 3 is graded with a stand-in status tool, so
it does not depend on your TODO 2. Layer 2 adds three TestLive tests that call a
real model (19 calls at most, hard cap 20); without --live, or without any model
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import unittest
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)
# The offline tests must stay offline even if LangSmith tracing is switched on.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# pylint: disable=wrong-import-position,missing-function-docstring
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import ToolException, tool  # noqa: E402

import desk_env as env  # noqa: E402
from desk_model import desk_model, parse_reply  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "replies.json"), encoding="utf-8") as handle:
    REPLIES = json.load(handle)

LIVE_CALL_CAP = 20
FOUND_412 = "RB-2026-00412: fence permit, status approved, inspection 2026-12-09."
ANSWER_977 = "RB-2026-00977 is approved; inspection 2026-12-15."


@tool("get_permit_status")
def stub_status(permit_id: str) -> str:
    """Stand-in status tool, so these tests do not depend on your TODO 2."""
    try:
        record = env.RECORDS.lookup(permit_id)
    except TimeoutError as exc:
        raise ToolException("The records system timed out. Retry once.") from exc
    return f"{permit_id}: {record}"


stub_status.handle_tool_error = True


def desk_for(script, tools):
    """A fresh desk driven by recorded replies: (scripted model, agent)."""
    llm = ScriptedLLM(list(script))
    return llm, mod.build_desk(desk_model(llm), tools)


def run(agent, question, thread_id="t"):
    """The raw agent call, so guided tests work before TODO 3 does."""
    return agent.invoke(
        {"messages": [HumanMessage(question)]},
        {"configurable": {"thread_id": thread_id}},
    )["messages"]


def tool_messages(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


def as_tool_call(item, args):
    """Run a tool the way the agent does, which returns a ToolMessage."""
    call = {"type": "tool_call", "name": item.name, "id": "call_test", "args": args}
    return item.invoke(call)


class LabTest(unittest.TestCase):
    def setUp(self):
        env.RECORDS.reset()


class TestGuided(LabTest):
    """The provided code from the We Do section. These pass from the start."""

    def test_search_is_deterministic(self):
        found = mod.search_handbook.invoke({"query": "fence fee waiver"})
        self.assertEqual(
            [line.split("]")[0] for line in found.splitlines()], ["[HB-2.4", "[HB-2.1"]
        )
        self.assertIn("the fee is waived", found)
        notices = env.search(env.NOTICES, "fence fee waiver", "notice")
        self.assertEqual(
            [line.split(" |")[0] for line in notices.splitlines()],
            ["[N-2026-047", "[N-2026-039"],
        )
        self.assertEqual(
            env.search(env.NOTICES, "parking", "notice"),
            "No notice matches 'parking'. Try different keywords.",
        )

    def test_poor_tools_fail_lint(self):
        poor = env.poor_tools()
        self.assertEqual(
            [t.name for t in poor],
            ["search_handbook", "search_notices", "get_permit_status"],
        )
        self.assertEqual([len(env.lint_description(t)) for t in poor], [5, 5, 5])
        self.assertEqual(env.lint_description(mod.search_handbook), [])

    def test_parse_reply_shapes(self):
        names = ["get_permit_status", "search_notices"]
        for script, name in (
            ("s2_retry", "get_permit_status"),
            ("fenced", "search_notices"),
            ("unknown_tool", "web_search"),
        ):
            message = parse_reply(REPLIES[script][0], names)
            self.assertEqual([c["name"] for c in message.tool_calls], [name], script)
        for text, answer in (
            (REPLIES["s3_followup"][0], "Its inspection is on 2026-12-15."),
            (REPLIES["prose"][0], "The permit is approved."),
        ):
            message = parse_reply(text, names)
            self.assertEqual((message.content, message.tool_calls), (answer, []))

    def test_catalog_reaches_model(self):
        llm, agent = desk_for(REPLIES["wedo_handbook"], [mod.search_handbook])
        messages = run(agent, "Do I need a permit for a 5-foot backyard fence?")
        description = " ".join(mod.search_handbook.description.split())
        self.assertIn(description, llm.prompts[0])
        self.assertIn("TOOL PROTOCOL", llm.prompts[0])
        self.assertTrue(tool_messages(messages)[0].content.startswith("[HB-2.1]"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mod.print_trace(messages)
        starts = [line.split()[0] for line in out.getvalue().splitlines()]
        self.assertEqual(starts, ["HUMAN:", "AI", "TOOL[success]:", "AI:"])

    def test_fragile_tool_crashes_agent(self):
        llm, agent = desk_for(REPLIES["fragile"], env.poor_tools())
        with self.assertRaises(TypeError):
            run(agent, env.QUESTIONS["Q2"])
        self.assertEqual(len(llm.prompts), 1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            crash = mod.demo_fragile(ScriptedLLM(list(REPLIES["fragile"])))
        self.assertEqual(crash, "TypeError")
        self.assertIn("RUN CRASHED: TypeError", out.getvalue())

    def test_validation_error_returned(self):
        for script, expected in (
            ("missing_arg", "Field required"),
            ("unknown_tool", "web_search is not a valid tool"),
        ):
            llm, agent = desk_for(REPLIES[script], [stub_status])
            messages = run(agent, "What is my permit status?")
            (error,) = tool_messages(messages)
            self.assertEqual(error.status, "error", script)
            self.assertIn(expected, error.content)
            self.assertEqual(len(llm.prompts), 2)
            self.assertIsInstance(messages[-1], AIMessage)

    def test_call_limit_ends_run(self):
        llm, agent = desk_for(REPLIES["limit_loop"], [stub_status])
        messages = run(agent, "What is the status of RB-2026-00412?")
        self.assertEqual(len(llm.prompts), 3)
        self.assertTrue(messages[-1].content.startswith(env.LIMIT_PREFIX))


class TestTodo1Descriptions(LabTest):
    """TODO 1: the docstrings the model reads."""

    def test_todo1_notices_description_passes_lint(self):
        self.assertEqual(env.lint_description(mod.search_notices), [])

    def test_todo1_status_description_passes_lint(self):
        self.assertEqual(env.lint_description(mod.get_permit_status), [])

    def test_todo1_descriptions_name_the_handbook_and_the_id_format(self):
        self.assertIn("handbook", mod.search_notices.description.lower())
        self.assertRegex(
            mod.get_permit_status.description, r"RB-YYYY-NNNNN|RB-\d{4}-\d{5}"
        )


class TestTodo2PermitStatus(LabTest):
    """TODO 2: get_permit_status and handle_tool_error."""

    @staticmethod
    def status(permit_id):
        return as_tool_call(mod.get_permit_status, {"permit_id": permit_id})

    def test_todo2_found_permit(self):
        self.assertEqual(
            mod.get_permit_status.invoke({"permit_id": "RB-2026-00412"}), FOUND_412
        )

    def test_todo2_id_is_normalized(self):
        self.assertEqual(
            mod.get_permit_status.invoke({"permit_id": " rb-2026-00412 "}), FOUND_412
        )

    def test_todo2_bad_format_is_an_error_message_not_a_crash(self):
        for bad in ("412", "RB-2026-412", "RB-2026-00412 please"):
            reply = self.status(bad)
            self.assertEqual(reply.status, "error", bad)
            self.assertIn("RB-YYYY-NNNNN", reply.content)
            self.assertTrue(re.search(r"RB-\d{4}-\d{5}", reply.content), reply)
        self.assertEqual(env.RECORDS.lookups, 0)  # checked before any lookup

    def test_todo2_unknown_permit_is_a_normal_result(self):
        reply = self.status("RB-2026-99999")
        self.assertEqual(reply.status, "success")
        self.assertEqual(
            reply.content,
            "No permit found with ID RB-2026-99999. Ask the user to check the "
            "number.",
        )

    def test_todo2_timeout_asks_for_a_retry(self):
        first = self.status("RB-2026-00977")
        self.assertEqual(first.status, "error")
        self.assertIn("Retry", first.content)
        second = self.status("RB-2026-00977")
        self.assertEqual(second.status, "success")
        self.assertIn("approved", second.content)


class TestTodo3Ask(LabTest):
    """TODO 3: ask."""

    def first_turn(self, extra):
        llm, agent = desk_for(REPLIES["s2_retry"] + extra, [stub_status])
        return llm, agent, mod.ask(agent, env.QUESTIONS["Q2"], "desk-1")

    def test_todo3_turn_reports_the_trace(self):
        llm, _, turn = self.first_turn([])
        self.assertEqual(
            turn,
            env.Turn(
                answer=ANSWER_977,
                tools_called=["get_permit_status", "get_permit_status"],
                tool_errors=1,
                model_calls=3,
                stopped="final",
                thread_id="desk-1",
                thread_messages=6,
            ),
        )
        self.assertEqual((len(llm.prompts), env.RECORDS.lookups), (3, 2))

    def test_todo3_same_thread_remembers(self):
        llm, agent, _ = self.first_turn(REPLIES["s3_followup"])
        turn = mod.ask(agent, env.QUESTIONS["Q3"], "desk-1")
        self.assertEqual(
            (turn.model_calls, turn.tools_called, turn.tool_errors), (1, [], 0)
        )
        self.assertEqual(turn.thread_messages, 8)
        self.assertIn("2026-12-15", llm.prompts[-1])
        self.assertIn("977", llm.prompts[-1])

    def test_todo3_no_thread_id_forgets(self):
        llm, agent, _ = self.first_turn(REPLIES["fresh_followup"] * 2)
        turn = mod.ask(agent, env.QUESTIONS["Q3"])
        self.assertEqual(turn.thread_messages, 2)
        self.assertNotIn("977", llm.prompts[-1])
        self.assertRegex(turn.thread_id, r"^oneshot-[0-9a-f]{8}$")
        again = mod.ask(agent, env.QUESTIONS["Q3"])
        self.assertNotEqual(again.thread_id, turn.thread_id)
        self.assertEqual(again.thread_messages, 2)

    def test_todo3_call_limit_and_blank_question(self):
        llm, agent = desk_for(REPLIES["limit_loop"], [stub_status])
        turn = mod.ask(agent, "What is the status of RB-2026-00412?", "limit")
        self.assertEqual(
            (turn.stopped, turn.model_calls, len(llm.prompts)), ("call_limit", 3, 3)
        )
        self.assertTrue(turn.answer.startswith(env.LIMIT_PREFIX))
        self.assertEqual((len(turn.tools_called), turn.thread_messages), (3, 8))
        silent, agent = desk_for([], [stub_status])  # any call would raise
        for blank in ("", "   "):
            with self.assertRaises(ValueError):
                mod.ask(agent, blank)
        self.assertEqual(silent.prompts, [])


class CappedLLM:
    """Layer 2's guard: at most `cap` calls in total, and no empty reply."""

    def __init__(self, llm, cap=LIVE_CALL_CAP):
        self.llm, self.cap, self.calls = llm, cap, 0

    def chat(self, messages, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 stops at {self.cap} model calls")
        self.calls += 1
        reply = self.llm.chat(messages, **{**kwargs, "cache": False})
        if not reply.strip():
            raise AssertionError("the model returned an empty reply")
        return reply


class TestLive(LabTest):
    """Layer 2: a real model, at most 19 calls (hard cap 20), no cache."""

    model = None

    @classmethod
    def setUpClass(cls):
        cache = os.environ.get("LABKIT_CACHE")
        os.environ["LABKIT_CACHE"] = "0"
        # Put the setting back: `%run` shares the notebook's environment.
        if cache is None:
            cls.addClassCleanup(os.environ.pop, "LABKIT_CACHE", None)
        else:
            cls.addClassCleanup(os.environ.__setitem__, "LABKIT_CACHE", cache)
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        cls.model = CappedLLM(llm) if llm is not None else None

    def setUp(self):
        super().setUp()
        if self.model is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_descriptions_steer_selection(self):
        tools = mod.desk_tools()

        def trial():
            first, _ = mod.probe_selection(self.model, tools, env.PROBES["P-A"])
            name, args = mod.probe_selection(self.model, tools, env.PROBES["P-B"])
            permit = str(args.get("permit_id", "")).strip().upper()
            ok = first == "search_notices" and name == "get_permit_status"
            return ok and permit == "RB-2026-00412", (first, name, args)

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_poor_description_cannot_format_id(self):
        name, args = mod.probe_selection(
            self.model, env.poor_tools(), env.PROBES["P-B"]
        )
        self.assertNotIn("RB-2026-00412", json.dumps(args).upper(), name)

    def test_live_timeout_retry_and_memory(self):
        def trial():
            env.RECORDS.reset()
            agent = mod.build_desk(
                desk_model(self.model), mod.desk_tools(), max_model_calls=3
            )
            thread = "live-" + uuid.uuid4().hex[:8]
            second = mod.ask(agent, env.QUESTIONS["Q2"], thread)
            recovered = (
                second.stopped == "final"
                and second.tools_called.count("get_permit_status") >= 2
                and second.tool_errors >= 1
                and env.CHECKS["Q2"](second.answer)
            )
            if not recovered:
                return False, second
            third = mod.ask(agent, env.QUESTIONS["Q3"], thread)
            return env.CHECKS["Q3"](third.answer), third

        passes, runs, details = at_least(1, 2, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
