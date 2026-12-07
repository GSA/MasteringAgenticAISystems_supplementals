"""
Chapter 1.6 Lab: self-check.

Layer 1 (offline, always):  python3 test_lab.py
Layer 2 (optional, model):  python3 test_lab.py --live
                            (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Search timings use a simulated clock, so they are
exact and nothing really waits. Layer 2 adds two TestLiveOptional tests that call
a real model (at most 4 calls); without --live, or without any model backend,
they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

import research_env as env  # noqa: E402

mod = load_impl()


def message(mid: str, text: str) -> dict:
    """A small hand-made message for the compaction tests."""
    return {
        "id": mid,
        "turn": 1,
        "role": "tool",
        "text": text,
        "tokens": env.est_tokens(text),
    }


def state_with(messages: list, memory: list, pruned: int = 0) -> dict:
    return {"goal": env.GOAL, "messages": messages, "memory": memory, "pruned": pruned}


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_guided_append_only_numbers(self):
        result = env.run_session("append_only")
        self.assertEqual(result["peak"], 86000)
        self.assertEqual(result["first_over"], 15)
        self.assertEqual(result["latency_t30"], 9.71)
        self.assertEqual(result["notes_kept"], 4)
        self.assertFalse(result["pass"])

    def test_guided_replace_merge_loses_updates(self):
        updates = env.branch_updates(1)
        replaced = env.merge_branches([], updates, env.replace_reducer)
        self.assertEqual([m["id"] for m in replaced], ["T01-S5"])
        added = env.merge_branches([], updates, env.add_reducer)
        self.assertEqual([m["id"] for m in added], [f"T01-S{k}" for k in range(1, 6)])

    def test_guided_sequential_baseline(self):
        questions = env.questions_for_turn(1)
        clock = env.SimClock()
        search = env.FakeSearch()
        results = clock.run(env.sequential_searches(questions, search))
        self.assertEqual([r["question"] for r in results], questions)
        self.assertEqual(search.max_in_flight, 1)
        self.assertAlmostEqual(clock.now, 1.00)

        # A gather over a blocking tool overlaps nothing.
        clock = env.SimClock()
        blocked = env.FakeSearch(blocking=True, block=clock.block)

        async def gather_all():
            return await asyncio.gather(*(blocked(q) for q in questions))

        clock.run(gather_all())
        self.assertEqual(blocked.max_in_flight, 1)
        self.assertAlmostEqual(clock.now, 1.00)

    def test_guided_build_context_sections(self):
        state = env.run_session("append_only", turns=2)["state"]
        context = env.build_context(state, env.NEXT_STEP_DEMO)
        headers = [
            f"Goal: {env.GOAL}",
            "Long-term memory (notes from 0 pruned messages):",
            "Recent messages (14):",
            f"Next step: {env.NEXT_STEP_DEMO}",
        ]
        positions = [context.find(header) for header in headers]
        self.assertNotIn(-1, positions)
        self.assertEqual(positions, sorted(positions))
        self.assertIn(env.F1, context)
        self.assertTrue(context.endswith(headers[-1]))


class TestTodo1KeepLastN(unittest.TestCase):
    """TODO 1: keep_last_n."""

    def test_todo1_trims_to_last_n(self):
        self.assertEqual(mod.keep_last_n(3)([1, 2], [3, 4, 5]), [3, 4, 5])

    def test_todo1_short_lists_new_object(self):
        reducer = mod.keep_last_n(15)
        existing, new = [1], []
        result = reducer(existing, new)
        self.assertEqual(result, [1])
        self.assertIsNot(result, existing)
        self.assertIsNot(result, new)
        only_new = [2]
        self.assertIsNot(reducer([], only_new), only_new)

    def test_todo1_inputs_not_mutated(self):
        existing, new = [1, 2], [3, 4]
        mod.keep_last_n(3)(existing, new)
        self.assertEqual(existing, [1, 2])
        self.assertEqual(new, [3, 4])

    def test_todo1_invalid_args_raise(self):
        for bad in (0, -1, True, "3"):
            with self.assertRaises(ValueError, msg=f"n={bad!r}"):
                mod.keep_last_n(bad)
        reducer = mod.keep_last_n(3)
        with self.assertRaises(TypeError):
            reducer({}, [1])
        with self.assertRaises(TypeError):
            reducer([1], {})
        with self.assertRaises(TypeError):
            reducer((1,), (2,))

    def test_todo1_window_session_numbers(self):
        result = env.run_session("window", mod)
        self.assertEqual(result["peak"], 4400)
        self.assertIsNone(result["first_over"])
        self.assertEqual(result["latency_t30"], 1.13)
        self.assertEqual(result["notes_kept"], 1)
        self.assertFalse(result["pass"])


class TestTodo2Compact(unittest.TestCase):
    """TODO 2: compact."""

    def test_todo2_keeps_last_and_counts(self):
        messages = [m for t in (1, 2, 3) for m in env.make_turn(t)][:20]
        result = mod.compact(state_with(messages, [], pruned=2), 15)
        self.assertEqual(
            [m["id"] for m in result["messages"]], [m["id"] for m in messages[-15:]]
        )
        self.assertEqual(result["pruned"], 7)
        self.assertEqual(result["goal"], env.GOAL)
        short = mod.compact(state_with(messages[:3], []), 15)
        self.assertEqual(short["messages"], messages[:3])
        self.assertEqual(short["pruned"], 0)
        for bad in (0, -1, True):
            with self.assertRaises(ValueError, msg=f"keep_last={bad!r}"):
                mod.compact(state_with(messages, []), bad)

    def test_todo2_extracts_from_dropped_only(self):
        messages = [
            message("a", "filler\nFACT: early"),
            message("b", "DECISION: middle\nfiller"),
            message("c", "FACT: late"),
        ]
        result = mod.compact(state_with(messages, []), 1)
        self.assertEqual(result["memory"], ["FACT: early", "DECISION: middle"])
        custom = mod.compact(
            state_with(messages, []), 1, extract=lambda text: [text[:4]]
        )
        self.assertEqual(custom["memory"], ["fill", "DECI"])

    def test_todo2_dedupes_notes(self):
        messages = [
            message("a", "FACT: known\nFACT: new"),
            message("b", "FACT: new\nFACT: known"),
            message("c", "filler"),
        ]
        result = mod.compact(state_with(messages, ["FACT: known"]), 1)
        self.assertEqual(result["memory"], ["FACT: known", "FACT: new"])

    def test_todo2_input_not_mutated(self):
        state = state_with(env.make_turn(2) + env.make_turn(3), ["FACT: kept"])
        before = copy.deepcopy(state)
        result = mod.compact(state, 5)
        self.assertEqual(state, before)
        self.assertIsNot(result, state)
        self.assertIsNot(result["messages"], state["messages"])
        self.assertIsNot(result["memory"], state["memory"])
        nothing_dropped = mod.compact(state, 100)
        self.assertIsNot(nothing_dropped["messages"], state["messages"])
        self.assertIsNot(nothing_dropped["memory"], state["memory"])

    def test_todo2_session_passes(self):
        result = env.run_session("window_memory", mod)
        self.assertEqual(result["peak"], 4439)
        self.assertEqual(result["tokens_by_turn"][3], 4411)
        self.assertEqual(result["state"]["memory"], [env.F1, env.F2, env.D1])
        self.assertEqual(result["state"]["pruned"], 265)
        self.assertEqual(result["notes_kept"], 4)
        self.assertTrue(result["pass"])


class TestTodo3GatherSearches(unittest.TestCase):
    """TODO 3: gather_searches, timed on a simulated clock."""

    def setUp(self):
        self.questions = env.questions_for_turn(1)
        self.clock = env.SimClock()
        self.search = env.FakeSearch()

    def run_gather(self, questions):
        return self.clock.run(mod.gather_searches(questions, self.search))

    def test_todo3_is_coroutine_and_ordered(self):
        self.assertTrue(inspect.iscoroutinefunction(mod.gather_searches))
        results = self.run_gather(self.questions)
        self.assertEqual([r["question"] for r in results], self.questions)
        self.assertEqual([r["topic"] for r in results], env.TOPICS)

    def test_todo3_runs_concurrently(self):
        self.run_gather(self.questions)
        self.assertEqual(self.search.max_in_flight, 5, "searches ran one at a time")
        self.assertEqual(self.search.calls, 5)

    def test_todo3_wall_time_bounded_by_slowest(self):
        self.run_gather(self.questions)
        self.assertAlmostEqual(
            self.clock.now,
            max(env.SEARCH_LATENCY_S.values()),
            msg="total (simulated) time should equal the slowest search",
        )

    def test_todo3_failure_becomes_error_entry(self):
        questions = list(self.questions)
        questions[2] += " [fail]"
        results = self.run_gather(questions)
        self.assertEqual(
            results[2],
            {"question": questions[2], "error": "SearchError: index unavailable"},
        )
        for i in (0, 1, 3, 4):
            self.assertEqual(results[i]["question"], questions[i])
            self.assertIn("text", results[i])
        self.assertEqual(len(results), 5)

    def test_todo3_empty_list(self):
        self.assertEqual(self.run_gather([]), [])
        self.assertEqual(self.search.calls, 0)


class TestLiveOptional(unittest.TestCase):
    """Layer 2 (optional): a real model, at most 4 calls, no cache."""

    llm: Any = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=6)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_bare_prompt_has_no_task(self):
        reply = self.llm.generate(env.BARE_PROMPT, cache=False)  # 1 call
        self.assertTrue(reply.strip(), "the model returned an empty reply")
        for fact in ("1.2m", "riverside", "route 14"):
            self.assertNotIn(fact, reply.lower())

    def test_live_rebuilt_context_grounds_reply(self):
        try:
            state = env.run_session("window_memory", mod)["state"]
        except NotImplementedError as exc:
            self.skipTest(f"{exc} not done yet: no model call made")
        prompt = env.build_context(state, env.NEXT_STEP_LIVE)

        def trial():
            reply = self.llm.generate(prompt, cache=False)
            low = reply.lower()
            dated = "2027-03-04" in low or "march 4" in low
            return "1.2" in low and dated, reply[:200]

        passes, runs, details = at_least(2, 3, trial)  # at most 3 calls
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
