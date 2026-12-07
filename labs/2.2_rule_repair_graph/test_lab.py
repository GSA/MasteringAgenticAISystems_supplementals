"""
Chapter 2.2 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 20 tests. The seven TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. TODO 3 builds on your TODO 2 graph. Layer 2 adds three
TestLive tests that call a real model (18 calls at most, hard cap 20); without
--live, or without any model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)
# The offline tests must stay offline even if LangSmith tracing is switched on.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import fines_env as env  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "replies.json"), encoding="utf-8") as handle:
    REPLIES = json.load(handle)
PARTIAL = REPLIES["partial"]
GOOD = REPLIES["good"]

LIVE_CALL_CAP = 20
UNSAFE = [
    "__import__('os')",
    "(1).__class__",
    "days_late / 2",
    "days_late ** 99",
    "open('x')",
    "[x for x in ()]",
    "lambda: 1",
    "days_late[0]",
    "round(days_late)",
    "abs(-1)",
    "1" + " + 1" * 50,  # 201 characters
]
# The same ideas hidden where a lazy evaluator would never look.
UNSAFE_HIDDEN = [
    "0 if True else open('x')",
    "0 and __import__('os')",
    "min(1, 2, key=abs)",
    "min(*days_late)",
    "min(days_late)",
    "0 < days_late < 5",
    "days_late in is_minor",
    "'a' * 3",
    "2.5",
    "os",
]
FIX_EDGES = [
    "__start__ --> test",
    "analyze --> generate",
    "finalize --> __end__",
    "generate --> test",
    "give_up --> __end__",
    "test -.-> analyze",
    "test -.-> finalize",
    "test -.-> give_up",
]


def quietly(function, *args, **kwargs):
    """Run a demo, returning (result, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = function(*args, **kwargs)
    return result, out.getvalue()


def passed_per_attempt(state):
    return [attempt["passed"] for attempt in state["attempts"]]


def history(app, thread_id):
    """A thread's checkpoints, newest first."""
    return list(app.get_state_history(mod.thread_config(thread_id)))


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_evaluator_scores_rules(self):
        rules = (env.LEGACY_EXPRESSION, env.PARTIAL, env.GOOD)
        for cases, expected in ((env.CASES_A, [4, 6, 8]), (env.CASES_B, [4, 6, 8])):
            self.assertEqual(
                [env.run_tests(rule, cases)["passed"] for rule in rules], expected
            )
        self.assertEqual([len(env.CASES_A), len(env.CASES_B)], [8, 9])
        values = [
            [
                env.safe_eval(
                    rule, {"days_late": c["days_late"], "is_minor": c["is_minor"]}
                )
                for c in env.CASES_A
            ]
            for rule in rules
        ]
        self.assertEqual(values[0], [0, 50, 75, 250, 1000, 75, 1000, 50])
        self.assertEqual(values[1], [0, 0, 75, 250, 1000, 75, 1000, 0])
        self.assertEqual(values[2], [c["expected"] for c in env.CASES_A])
        self.assertEqual(
            env.run_tests(env.LEGACY_EXPRESSION, env.CASES_A)["failures"][0],
            "days_late=2, is_minor=False: expected 0, got 50",
        )

    def test_evaluator_rejects_unsafe(self):
        values = {"days_late": 3, "is_minor": True}
        self.assertEqual(len(UNSAFE[-1]), 201)
        for rule in UNSAFE + UNSAFE_HIDDEN:
            with self.subTest(rule=rule[:40]):
                with self.assertRaises(env.UnsafeExpression):
                    env.safe_eval(rule, values)
                report = env.run_tests(rule, env.CASES_A)
                self.assertEqual((report["passed"], report["failed"]), (0, 8))
                self.assertIn("got ERROR UnsafeExpression", report["failures"][0])
        with self.assertRaisesRegex(env.UnsafeExpression, "use //"):
            env.safe_eval("days_late / 2", values)
        for broken in ("", "def f(): pass", "days_late +", "1\0", "\ud800"):
            self.assertEqual(env.run_tests(broken, env.CASES_A)["failed"], 8)
        # and/or give the same value Python would
        self.assertEqual(env.safe_eval("is_minor and 2 or 1", values), 2)

    def test_extract_expression(self):
        for name in ("good", "fenced_good", "prose_good"):
            self.assertEqual(env.extract_expression(REPLIES[name]), env.GOOD, name)
        for reply in (f"`{GOOD}`", f"return {GOOD};", f"\n\n{GOOD}\nBecause..."):
            self.assertEqual(env.extract_expression(reply), env.GOOD, reply)
        self.assertEqual(env.extract_expression(""), "")
        self.assertEqual(len(env.extract_expression("1+" * 200)), 200)

    def test_chapter_loop_hits_recursion_limit(self):
        llm = ScriptedLLM([PARTIAL] * 4)
        result, printed = quietly(mod.demo_chapter_loop, llm)
        self.assertEqual(
            result, {"error": "GraphRecursionError", "calls": 4, "iteration": 0}
        )
        self.assertIn(
            "GraphRecursionError after 4 model calls; iteration is still 0", printed
        )
        self.assertIn("10,007 steps (about 3,336 model calls", printed)

    def test_unknown_update_key_is_dropped(self):
        result, _ = quietly(mod.demo_unknown_key)
        self.assertEqual(result, {"a": 1})

    def test_resume_after_crash(self):
        llm = ScriptedLLM([PARTIAL] * 3)
        result, printed = quietly(mod.demo_resume, llm)
        self.assertEqual(
            result["crash"],
            {"next": ("generate",), "iteration": 1, "checkpoints": 5},
        )
        self.assertEqual(
            {k: v for k, v in result.items() if k != "crash"},
            {
                "status": "gave_up",
                "iteration": 3,
                "model_calls": 3,
                "calls_tried": 4,
                "test_runs": 3,
                "checkpoints": 11,
            },
        )
        self.assertEqual(len(llm.prompts), 3)
        self.assertIn("simulated 504", printed)

    def test_overhead_report(self):
        result = mod.measure_checkpoint_overhead(runs=5)
        self.assertGreater(result["ms_without"], 0)
        self.assertGreater(result["ms_with"], 0)
        self.assertEqual(result["checkpoints_per_run"], 5)


class TestTodo1RouteAfterTest(unittest.TestCase):
    """TODO 1: route_after_test."""

    @staticmethod
    def route(passed, failed, iteration):
        state = {
            "passed": passed,
            "failed": failed,
            "iteration": iteration,
            "max_iterations": 3,
        }
        return mod.route_after_test(state)

    def test_todo1_passing_run_finalizes_even_at_the_limit(self):
        self.assertEqual(self.route(8, 0, 0), "finalize")
        self.assertEqual(self.route(8, 0, 3), "finalize")

    def test_todo1_failures_with_budget_left_are_analyzed(self):
        self.assertEqual(self.route(4, 4, 0), "analyze")
        self.assertEqual(self.route(6, 2, 2), "analyze")

    def test_todo1_failures_at_the_limit_go_to_a_human(self):
        self.assertEqual(self.route(6, 2, 3), "give_up")
        self.assertEqual(self.route(6, 2, 5), "give_up")

    def test_todo1_no_tests_is_not_success_and_state_is_unchanged(self):
        state = {"passed": 0, "failed": 0, "iteration": 0, "max_iterations": 3}
        before = dict(state)
        self.assertEqual(mod.route_after_test(state), "give_up")
        self.assertEqual(state, before)


class TestTodo2BuildFixGraph(unittest.TestCase):
    """TODO 2: build_fix_graph."""

    def test_todo2_edges(self):
        self.assertEqual(mod.describe_graph(mod.build_fix_graph(None)), FIX_EDGES)

    def test_todo2_fixes_ticket_a_in_two_calls(self):
        llm = ScriptedLLM([PARTIAL, GOOD])
        app = mod.build_fix_graph(llm, mod.InMemorySaver())
        state = mod.run_ticket(app, env.TICKET_A, "fr-1")
        self.assertEqual(
            (state["status"], state["iteration"], len(llm.prompts)), ("fixed", 2, 2)
        )
        self.assertEqual(passed_per_attempt(state), [4, 6, 8])
        self.assertEqual(state["final_expression"], env.GOOD)

    def test_todo2_conflicting_ticket_goes_to_a_human(self):
        llm = ScriptedLLM([GOOD] * 3)
        app = mod.build_fix_graph(llm, mod.InMemorySaver())
        state = mod.run_ticket(app, env.TICKET_B, "fr-2")
        self.assertEqual(
            (state["status"], state["iteration"], len(llm.prompts)),
            ("needs_human", 3, 3),
        )
        self.assertEqual(passed_per_attempt(state), [4, 8, 8, 8])
        self.assertEqual(state["final_expression"], "")
        self.assertEqual(len(history(app, "fr-2")), 13)

    def test_todo2_checkpointer_saves_every_step(self):
        llm = ScriptedLLM([PARTIAL, GOOD])
        app = mod.build_fix_graph(llm, mod.InMemorySaver())
        mod.run_ticket(app, env.TICKET_A, "steps")
        snapshots = history(app, "steps")
        self.assertEqual(len(snapshots), 10)
        self.assertEqual(snapshots[0].next, ())
        self.assertEqual(snapshots[-1].metadata["step"], -1)

    def test_todo2_a_passing_rule_needs_no_model_call(self):
        llm = ScriptedLLM([])  # any call would raise
        app = mod.build_fix_graph(llm)
        state = app.invoke(mod.new_state({**env.TICKET_A, "expression": env.GOOD}))
        self.assertEqual((state["status"], state["iteration"]), ("fixed", 0))
        self.assertEqual(llm.prompts, [])


class TestTodo3ForkWithHint(unittest.TestCase):
    """TODO 3: fork_with_hint (uses your TODO 2 graph)."""

    def gave_up_then_forked(self):
        llm = ScriptedLLM([PARTIAL] * 3 + [GOOD])
        app = mod.build_fix_graph(llm, mod.InMemorySaver())
        first = mod.run_ticket(app, env.TICKET_A, "fr-1")
        self.assertEqual(first["status"], "needs_human")
        self.assertEqual(len(history(app, "fr-1")), 13)
        waiting = [
            (s.values["iteration"], s.metadata["step"])
            for s in history(app, "fr-1")
            if s.next == ("generate",)
        ]
        self.assertEqual(sorted(waiting), [(0, 2), (1, 5), (2, 8)])
        forked = mod.fork_with_hint(app, mod.thread_config("fr-1"), env.HINT_A)
        return llm, app, forked

    def test_todo3_fork_replays_only_the_later_steps(self):
        llm, _, forked = self.gave_up_then_forked()
        self.assertEqual((forked["status"], forked["iteration"]), ("fixed", 1))
        self.assertEqual(len(llm.prompts), 4)  # 3 before the fork, 1 after
        self.assertEqual(passed_per_attempt(forked), [4, 8])

    def test_todo3_hint_is_added_to_the_analysis(self):
        llm, _, _ = self.gave_up_then_forked()
        self.assertIn("Reviewer hint: " + env.HINT_A, llm.prompts[3])
        self.assertIn("expected 0, got 50", llm.prompts[3])
        self.assertNotIn(env.HINT_A, llm.prompts[0])

    def test_todo3_original_history_is_kept(self):
        _, app, _ = self.gave_up_then_forked()
        snapshots = history(app, "fr-1")
        self.assertEqual(len(snapshots), 17)
        self.assertIn("needs_human", [s.values.get("status") for s in snapshots])
        self.assertLessEqual(
            {"input", "loop", "update"}, {s.metadata["source"] for s in snapshots}
        )
        latest = app.get_state(mod.thread_config("fr-1"))
        self.assertEqual(latest.values["status"], "fixed")

    def test_todo3_rejects_blank_hint_and_missing_checkpoint(self):
        app = mod.build_fix_graph(ScriptedLLM([]), mod.InMemorySaver())
        mod.run_ticket(app, {**env.TICKET_A, "expression": env.GOOD}, "done")
        config = mod.thread_config("done")
        with self.assertRaises(ValueError):
            mod.fork_with_hint(app, config, "   ")
        with self.assertRaises(LookupError):
            mod.fork_with_hint(app, config, env.HINT_A, iteration=5)


class CappedModel:
    """Layer 2's guard: at most `cap` calls in total, and no empty reply."""

    def __init__(self, llm, cap=LIVE_CALL_CAP):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 stops at {self.cap} model calls")
        self.calls += 1
        reply = self.llm.generate(prompt, **{**kwargs, "cache": False})
        if not reply.strip():
            raise AssertionError("the model returned an empty reply")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 18 calls (hard cap 20), no cache."""

    model = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        cls.model = CappedModel(llm) if llm is not None else None

    def setUp(self):
        if self.model is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_fixes_ticket_a(self):
        def trial():
            counter = mod.CountingLLM(self.model)
            app = mod.build_fix_graph(counter, mod.InMemorySaver())
            state = mod.run_ticket(app, env.TICKET_A, "live-a")
            ok = (
                state["status"] == "fixed"
                and state["iteration"] <= 3
                and counter.calls == state["iteration"]
            )
            return ok, (state["status"], counter.calls, state["expression"])

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_conflict_escalates(self):
        counter = mod.CountingLLM(self.model)
        app = mod.build_fix_graph(counter, mod.InMemorySaver())
        state = mod.run_ticket(app, env.TICKET_B, "live-b")
        self.assertEqual(
            (state["status"], state["iteration"], counter.calls),
            ("needs_human", 3, 3),
        )

    def test_live_fork_branches(self):
        counter = mod.CountingLLM(self.model)
        app = mod.build_fix_graph(counter, mod.InMemorySaver())
        mod.run_ticket(app, env.TICKET_A, "live-fork")
        config = mod.thread_config("live-fork")
        final_id = app.get_state(config).config["configurable"]["checkpoint_id"]
        saved_before, calls_before = len(history(app, "live-fork")), counter.calls
        forked = mod.fork_with_hint(app, config, env.HINT_A)
        self.assertGreaterEqual(counter.calls - calls_before, 1)
        snapshots = history(app, "live-fork")
        self.assertGreaterEqual(len(snapshots) - saved_before, 4)
        ids = [s.config["configurable"]["checkpoint_id"] for s in snapshots]
        self.assertIn(final_id, ids)
        self.assertIn(forked["status"], {"fixed", "needs_human"})


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
