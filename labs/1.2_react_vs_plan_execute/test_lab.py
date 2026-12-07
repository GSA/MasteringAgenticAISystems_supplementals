"""
Chapter 1.2 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests. The three TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks, so a FAIL or ERROR
line tells you which TODO to revisit. The TODO tests feed your code
hand-written model replies (fixtures/), so they never call a model. Layer 2 adds
three TestLive tests that call a real model, never more than 20 times in all;
without --live, or without any model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import ops_env  # noqa: E402

mod = load_impl()
REGISTRY = ops_env.REGISTRY


def replies(name):
    """The model replies in fixtures/<name>.json."""
    with open(os.path.join(HERE, "fixtures", f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)["replies"]


def action(tool, **args):
    """A well-formed ReAct reply that calls one tool."""
    return f"Thought: next step.\nAction: {json.dumps({'tool': tool, 'args': args})}"


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_tools_chain_is_deterministic(self):
        slow = ops_env.get_slow_queries("crash_windows")
        self.assertEqual(slow, ops_env.get_slow_queries("crash_windows"))
        self.assertEqual(slow[0]["query_id"], "Q-7731")
        self.assertIn("customer_id", ops_env.explain_query("Q-7731"))
        self.assertEqual(len(ops_env.fetch_logs("payment-api", "crash_windows")), 4)
        self.assertEqual(sorted(ops_env.TOOLS), sorted(REGISTRY))
        self.assertEqual(len(REGISTRY), 6)
        # The ID must be learnable only from a tool result, never from a prompt.
        first = mod.build_react_prompt(ops_env.TASK_INCIDENT, REGISTRY, history=[])
        self.assertNotIn("7731", first)
        self.assertTrue(first.endswith("Thought:"))
        week = ops_env.UPTIME["2026-W48"]
        self.assertTrue(ops_env.check_report(", ".join(sorted(week, key=week.get))))
        self.assertFalse(ops_env.check_report(", ".join(ops_env.SERVICES)))
        self.assertFalse(ops_env.check_report("payment-api only"))
        self.assertTrue(ops_env.check_incident("Add an INDEX on orders.customer_id"))
        self.assertFalse(ops_env.check_incident("Add an index on orders"))

    def test_plan_and_execute_uses_two_calls(self):
        plan = [
            {"tool": "get_uptime", "args": {"service": name, "week": "2026-W48"}}
            for name in ops_env.SERVICES
        ]
        llm = ScriptedLLM([json.dumps(plan), "payment-api, notify-svc, intake-api"])
        result = mod.plan_and_execute(llm, ops_env.TASK_REPORT)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.tool_calls, 3)
        self.assertEqual(result.stopped_reason, "final")
        self.assertTrue(ops_env.check_report(result.answer))
        self.assertIn("98.7", llm.prompts[1])
        self.assertNotIn("7731", llm.prompts[0])

    def test_plan_with_guessed_id_records_tool_error(self):
        plan = [
            {"tool": "get_slow_queries", "args": {"window": "crash_windows"}},
            {"tool": "explain_query", "args": {"query_id": "<id from step 1>"}},
        ]
        llm = ScriptedLLM([json.dumps(plan), "The cause could not be confirmed."])
        result = mod.plan_and_execute(llm, ops_env.TASK_INCIDENT)
        self.assertTrue(result.steps[1]["observation"].startswith("TOOL ERROR"))
        self.assertIn("unknown query_id", result.steps[1]["observation"])
        self.assertFalse(ops_env.check_incident(result.answer))


class TestTodo1ParseStep(unittest.TestCase):
    """TODO 1: parse_step."""

    def test_todo1_tool_action(self):
        step = mod.parse_step(
            "Thought: Check load.\n"
            'Action: {"tool": "query_db_metrics", "args": {"window": "last_24h"}}'
        )
        self.assertEqual(step.kind, "tool")
        self.assertEqual(step.thought, "Check load.")
        self.assertEqual(step.tool, "query_db_metrics")
        self.assertEqual(step.args, {"window": "last_24h"})
        self.assertIsNone(step.answer)
        both = mod.parse_step(
            'Action: {"tool": "list_services", "args": {}}\nFinal Answer: done'
        )
        self.assertEqual(
            (both.kind, both.tool, both.thought), ("tool", "list_services", "")
        )

    def test_todo1_final_answer(self):
        step = mod.parse_step(
            "Thought: I am done.\nFinal Answer: 1. payment-api\n2. notify-svc\n"
        )
        self.assertEqual(step.kind, "final")
        self.assertEqual(step.thought, "I am done.")
        self.assertEqual(step.answer, "1. payment-api\n2. notify-svc")
        self.assertIsNone(step.tool)
        self.assertEqual(step.args, {})

    def test_todo1_ignores_invented_observation(self):
        step = mod.parse_step(replies("react_invented_obs")[0])
        self.assertEqual(step.kind, "tool")
        self.assertEqual(step.tool, "query_db_metrics")
        self.assertIsNone(step.answer)
        with self.assertRaises(mod.ParseError):
            mod.parse_step("Observation: all good\nFinal Answer: nothing is wrong")

    def test_todo1_malformed_raises(self):
        for bad in (
            "I think the database is slow.",
            "Thought: hm.\nAction: fetch the logs",
            'Action: {"tool": "fetch_logs", "args": {"service": }}',
            'Action: {"args": {"window": "last_24h"}}',
            'Action: {"tool": "query_db_metrics", "args": ["last_24h"]}',
        ):
            with self.assertRaises(mod.ParseError, msg=repr(bad)):
                mod.parse_step(bad)

    def test_todo1_tolerates_json_fence(self):
        step = mod.parse_step(
            "Thought: Explain it.\nAction:\n```json\n"
            '{"tool": "explain_query", "args": {"query_id": "Q-1"}}\n```'
        )
        self.assertEqual((step.kind, step.tool), ("tool", "explain_query"))
        self.assertEqual(step.args, {"query_id": "Q-1"})


NUMBER_REGISTRY = {
    "scale": {
        "description": "Set the number of replicas.",
        "params": {
            "service": {"type": "string", "required": True},
            "replicas": {"type": "number", "required": False},
        },
    }
}


class TestTodo2CheckCall(unittest.TestCase):
    """TODO 2: check_call."""

    def assertNames(self, errors, *names):  # pylint: disable=invalid-name
        """One error per name, in order, each starting with the quoted name."""
        self.assertEqual(len(errors), len(names), errors)
        for error, name in zip(errors, names):
            self.assertTrue(error.startswith(f"'{name}'"), errors)

    def test_todo2_unknown_tool_lists_valid_names(self):
        errors = mod.check_call(REGISTRY, "restart_database", {})
        self.assertEqual(len(errors), 1)
        self.assertIn("restart_database", errors[0])
        for name in REGISTRY:
            self.assertIn(name, errors[0])

    def test_todo2_missing_required(self):
        self.assertNames(mod.check_call(REGISTRY, "get_uptime", {}), "service", "week")
        self.assertEqual(mod.check_call(REGISTRY, "list_services", {}), [])
        self.assertEqual(mod.check_call(NUMBER_REGISTRY, "scale", {"service": "x"}), [])

    def test_todo2_unexpected_parameter(self):
        self.assertNames(
            mod.check_call(
                REGISTRY, "query_db_metrics", {"window": "last_24h", "limit": 5}
            ),
            "limit",
        )
        # missing comes before unexpected, whatever order the args are in
        self.assertNames(
            mod.check_call(REGISTRY, "explain_query", {"id": "Q-1"}), "query_id", "id"
        )

    def test_todo2_wrong_type_including_bool(self):
        for value in (2, 2.5):
            call = {"service": "x", "replicas": value}
            self.assertEqual(mod.check_call(NUMBER_REGISTRY, "scale", call), [])
        for value in ("2", True, None):
            with self.subTest(replicas=value):
                call = {"service": "x", "replicas": value}
                self.assertNames(
                    mod.check_call(NUMBER_REGISTRY, "scale", call), "replicas"
                )
        self.assertNames(
            mod.check_call(REGISTRY, "explain_query", {"query_id": 7}), "query_id"
        )

    def test_todo2_enum_violation(self):
        call = {"service": "payment-api", "week": "2026-W01"}
        errors = mod.check_call(REGISTRY, "get_uptime", call)
        self.assertNames(errors, "week")
        self.assertIn("2026-W48", errors[0])
        # type mismatches are reported before enum violations
        call = {"service": "billing", "week": 48}
        self.assertNames(
            mod.check_call(REGISTRY, "get_uptime", call), "week", "service"
        )
        call = {"service": "payment-api", "week": "2026-W48"}
        self.assertEqual(mod.check_call(REGISTRY, "get_uptime", call), [])


class TestTodo3React(unittest.TestCase):
    """TODO 3: react."""

    def test_todo3_solves_incident_with_scripted_replies(self):
        llm = ScriptedLLM(replies("react_incident_ok"))
        result = mod.react(llm, ops_env.TASK_INCIDENT)
        self.assertEqual(result.stopped_reason, "final")
        self.assertEqual((result.llm_calls, result.tool_calls), (5, 4))
        self.assertEqual(len(result.steps), 4)
        self.assertTrue(ops_env.check_incident(result.answer))
        self.assertNotIn("Q-7731", llm.prompts[2])
        self.assertIn("Q-7731", llm.prompts[3])
        self.assertIn("Observation: ", llm.prompts[1])

    def test_todo3_bad_args_become_observation(self):
        llm = ScriptedLLM(replies("react_bad_args"))
        result = mod.react(llm, "What was payment-api's uptime in 2026-W48?")
        first = result.steps[0]["observation"]
        self.assertTrue(first.startswith("TOOL ERROR: 'service'"), first)
        self.assertIn(first, llm.prompts[1])
        self.assertEqual((result.llm_calls, result.tool_calls), (3, 1))
        # a tool that raises is reported the same way, and it did run
        llm = ScriptedLLM(
            [action("explain_query", query_id="Q-0"), "Final Answer: unknown"]
        )
        result = mod.react(llm, "Explain query Q-0.")
        self.assertTrue(
            result.steps[0]["observation"].startswith("TOOL ERROR: unknown query_id")
        )
        self.assertEqual((result.stopped_reason, result.tool_calls), ("final", 1))

    def test_todo3_format_error_recovers(self):
        llm = ScriptedLLM(replies("react_format_error"))
        result = mod.react(llm, "Which services does the portal run?")
        first = result.steps[0]["observation"]
        self.assertTrue(first.startswith("FORMAT ERROR: "), first)
        self.assertTrue(first.endswith(mod.FORMAT_HINT), first)
        self.assertIn(first, llm.prompts[1])
        self.assertEqual(result.stopped_reason, "final")
        self.assertEqual((result.llm_calls, result.tool_calls), (3, 1))

    def test_todo3_stops_at_max_steps(self):
        llm = ScriptedLLM(replies("react_incident_ok"))
        result = mod.react(llm, ops_env.TASK_INCIDENT, max_steps=3)
        self.assertEqual(result.stopped_reason, "max_steps")
        self.assertIsNone(result.answer)
        self.assertEqual((result.llm_calls, result.tool_calls), (3, 3))
        self.assertEqual(llm.remaining, 2)

    def test_todo3_detects_loop(self):
        llm = ScriptedLLM(replies("react_loop"))
        result = mod.react(llm, ops_env.TASK_INCIDENT)
        self.assertEqual(result.stopped_reason, "loop_detected")
        self.assertIsNone(result.answer)
        self.assertEqual((result.llm_calls, result.tool_calls), (3, 2))
        # the same tool with different arguments is not a loop
        llm = ScriptedLLM(
            [
                action("fetch_logs", service=s, window="last_24h")
                for s in ops_env.SERVICES
            ]
            + ["Final Answer: all quiet"]
        )
        self.assertEqual(mod.react(llm, "Check logs.").stopped_reason, "final")

    def test_todo3_ignores_invented_observation_in_loop(self):
        llm = ScriptedLLM(replies("react_invented_obs") + ["Final Answer: busy"])
        result = mod.react(llm, ops_env.TASK_INCIDENT)
        real = str(ops_env.query_db_metrics("crash_windows"))
        self.assertEqual(result.steps[0]["observation"], real)
        self.assertIn(real, llm.prompts[1])
        self.assertNotIn("'cpu_pct_p95': 12", llm.prompts[1])
        self.assertNotIn("restart payment-api", llm.prompts[1])
        self.assertEqual((result.answer, result.llm_calls), ("busy", 2))


LIVE_CALL_CAP = 20  # Layer 2 limit (lab conventions, D6)
MAX_STEPS = 8  # the most model calls one ReAct run can make


class CappedLLM:
    """Passes calls to the real model and refuses any call beyond the cap.

    labkit's call_budget only warns when it is passed, so the cap lives here.
    """

    def __init__(self, llm, cap=LIVE_CALL_CAP):
        self._llm = llm
        self.remaining = cap

    def _spend(self):
        if self.remaining <= 0:
            raise AssertionError(f"Layer 2 used all of its {LIVE_CALL_CAP} model calls")
        self.remaining -= 1

    def generate(self, prompt, **kwargs):
        self._spend()
        return self._llm.generate(prompt, **kwargs)

    def generate_json(self, prompt, schema, **kwargs):
        self._spend()
        return self._llm.generate_json(prompt, schema, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most LIVE_CALL_CAP calls.

    About 12 calls when the first runs pass. Each repeated test needs 1 pass in
    2 runs (at most 4 calls for the plans, 16 for ReAct). The cost comparison
    sorts last and runs only if a whole ReAct run still fits.
    """

    llm = None
    planned: list = []  # Plan-and-Execute report runs, reused to save calls

    @classmethod
    def setUpClass(cls):
        real = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        cls.llm = None if real is None else CappedLLM(real)
        cls.planned = []

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def plan_report(self):
        result = mod.plan_and_execute(self.llm, ops_env.TASK_REPORT)
        self.planned.append(result)
        ok = ops_env.check_report(result.answer) and result.llm_calls == 2
        return ok, f"{result.stopped_reason}, {result.llm_calls} calls: {result.answer}"

    def react_incident(self):
        result = mod.react(self.llm, ops_env.TASK_INCIDENT, max_steps=MAX_STEPS)
        ok = (
            ops_env.check_incident(result.answer)
            and result.stopped_reason == "final"
            and result.llm_calls <= MAX_STEPS
        )
        return ok, f"{result.stopped_reason}, {result.llm_calls} calls: {result.answer}"

    def test_live_plan_execute_report(self):
        passes, runs, details = at_least(1, 2, self.plan_report)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")

    def test_live_react_finds_root_cause(self):
        passes, runs, details = at_least(1, 2, self.react_incident)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")

    def test_live_report_costs_more_with_react(self):
        needed = MAX_STEPS + (0 if self.planned else 2)
        if self.llm.remaining < needed:
            self.skipTest("not enough of the call cap left to compare costs")
        if not self.planned:
            self.plan_report()
        planned = next(
            (r for r in self.planned if ops_env.check_report(r.answer)),
            self.planned[0],
        )
        looped = mod.react(self.llm, ops_env.TASK_REPORT, max_steps=MAX_STEPS)
        if not (
            ops_env.check_report(planned.answer) and ops_env.check_report(looped.answer)
        ):
            self.skipTest("one pattern failed the report, so costs are not compared")
        print(f"\nreport calls: ReAct {looped.llm_calls}, plan {planned.llm_calls}")
        self.assertGreater(looped.llm_calls, planned.llm_calls)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
