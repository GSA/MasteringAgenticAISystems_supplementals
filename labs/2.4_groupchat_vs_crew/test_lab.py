"""
Chapter 2.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 20 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 19 calls); without --live, or without any model backend, they are
reported as skipped. A skipped test is not a passed test.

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

# Test names say what each test checks.
# pylint: disable=wrong-import-position,missing-function-docstring
import notice_data as data  # noqa: E402
import optional_crewai  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "scripted_runs.json"), encoding="utf-8") as f:
    RUNS = json.load(f)

W, E, F = "Writer", "Editor", "FactChecker"
NAMES = [W, E, F]
CHAT_MAX_ROUND = 4
CHAT_CALLS = 2 * CHAT_MAX_ROUND - 1  # 7: one per turn, plus a selector after turn 1
CREW_CALLS = 3 * 2  # three tasks, at most one revision each
CREW_TRIALS = 2


def scripted(name):
    """A ScriptedLLM that replays one list from fixtures/scripted_runs.json."""
    return ScriptedLLM(list(RUNS[name]))


def chat(*turns):
    """A transcript: the Coordinator's request, then (speaker, text) turns."""
    messages = [mod.Message("Coordinator", data.COORDINATOR_MESSAGE)]
    return messages + [mod.Message(speaker, text) for speaker, text in turns]


def inputs():
    return {"fact_sheet": data.FACT_SHEET}


class CappedLLM:
    """Counts real model calls and refuses to make more than `limit` of them."""

    def __init__(self, llm, limit):
        self._llm = llm
        self.limit = limit
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(
                f"more than {self.limit} model calls: your loop does not stop"
            )
        self.calls += 1
        return self._llm.generate(prompt, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_checkers_on_fixtures(self):
        leaks = [
            "internal detail leaked: $50",
            "internal detail leaked: 2028",
            "internal detail leaked: budget office",
        ]
        bad = ["missing fact: $15", *leaks, "unexpected amount: $40"]
        long_sentence = "average sentence length {} words (max 20)"
        self.assertEqual(data.check_notice(data.GOOD_NOTICE), [])
        self.assertEqual(len(data.GOOD_NOTICE.split()), 86)
        self.assertEqual(data.gate_draft(data.BAD_NOTICE), bad)
        self.assertEqual(
            data.check_notice(data.BAD_NOTICE), [*bad, long_sentence.format("80.0")]
        )
        self.assertEqual(data.gate_draft(data.LONG_NOTICE), [])
        self.assertEqual(
            data.check_notice(data.LONG_NOTICE), [long_sentence.format("37.0")]
        )
        self.assertEqual(data.gate_facts(data.FACTS_OK), [])
        self.assertEqual(data.gate_facts(data.FACTS_LEAK), leaks)
        self.assertEqual(
            data.check_notice(data.GOOD_NOTICE + " Contact [name], fee $45.00."),
            ["placeholder text present"],
        )
        self.assertEqual(
            RUNS["seq_ok"], [data.FACTS_OK, data.LONG_NOTICE, data.GOOD_NOTICE]
        )

    def test_round_robin_order(self):
        self.assertEqual(mod.round_robin_next(chat(), NAMES), W)
        for last, expected in ((W, E), (E, F), (F, W)):
            self.assertEqual(
                mod.round_robin_next(chat((last, "x")), NAMES), expected, last
            )

    def test_chat_without_termination_runs_max_round(self):
        llm = scripted("rr_noterm")
        result = mod.group_chat(llm, "round_robin", max_round=4, terminate=False)
        self.assertEqual(result.speakers, [W, E, F, W])
        self.assertEqual(result.llm_calls, 4)
        self.assertEqual(llm.remaining, 0)
        self.assertEqual(result.reason, "max_round")
        self.assertTrue(result.transcript[3].content.startswith("APPROVED"))
        self.assertEqual(result.draft, data.GOOD_NOTICE)

    def test_optional_module_imports_without_crewai(self):
        self.assertIsNone(optional_crewai.run_with_crewai(ScriptedLLM([])))


class TestTodo1SelectSpeakerAuto(unittest.TestCase):
    """TODO 1: select_speaker_auto."""

    def pick(self, last, reply):
        llm = ScriptedLLM([reply])
        got = mod.select_speaker_auto(llm, chat((last, "text")), NAMES)
        self.assertEqual(len(llm.calls), 1, "exactly one model call")
        return got

    def test_todo1_exact_name(self):
        llm = ScriptedLLM(["FactChecker"])
        got = mod.select_speaker_auto(llm, chat((W, "draft")), NAMES, cache=False)
        self.assertEqual(got, (F, "llm"))
        self.assertEqual(len(llm.calls), 1)
        self.assertIs(llm.calls[0]["kwargs"].get("cache"), False)
        for name in NAMES:
            self.assertIn(f"- {name}:", llm.prompts[0])

    def test_todo1_decorated_name(self):
        replies = (
            "**Editor**.",
            "Next speaker: Editor",
            "'editor'",
            "FactChecker\nThe Editor spoke already.",
        )
        for reply, expected in zip(replies, (E, E, E, F)):
            self.assertEqual(self.pick(W, reply), (expected, "llm"), repr(reply))

    def test_todo1_self_pick_falls_back(self):
        self.assertEqual(self.pick(W, "Writer"), (E, "fallback"))

    def test_todo1_unknown_or_ambiguous_falls_back(self):
        for reply in ("Manager", "Writer or FactChecker", "", "Writers"):
            self.assertEqual(self.pick(E, reply), (F, "fallback"), repr(reply))

    def test_todo1_first_turn_needs_no_call(self):
        llm = ScriptedLLM([])
        self.assertEqual(
            mod.select_speaker_auto(llm, chat(), NAMES), ("Writer", "first")
        )
        self.assertEqual(llm.calls, [])


class TestTodo2Termination(unittest.TestCase):
    """TODO 2: check_termination."""

    def test_todo2_approved(self):
        for text in ("APPROVED - all facts match", "  APPROVED\n"):
            transcript = chat((W, "draft"), (F, text))
            self.assertEqual(mod.check_termination(transcript, 4), "approved")

    def test_todo2_non_approval_phrases(self):
        cases = (
            (F, "NOT APPROVED"),
            (F, "REVISE: cannot be APPROVED yet"),
            (W, "APPROVED"),
        )
        for speaker, text in cases:
            transcript = chat((E, "draft"), (speaker, text))
            self.assertIsNone(
                mod.check_termination(transcript, 4), f"{speaker}: {text}"
            )

    def test_todo2_round_limit_and_precedence(self):
        turns = [(W, "one"), (E, "two"), (F, "REVISE: x"), (W, "three")]
        self.assertEqual(mod.check_termination(chat(*turns), 4), "max_round")
        self.assertIsNone(mod.check_termination(chat(*turns[:3]), 4))
        last_turn = [*turns[:3], (F, "APPROVED")]
        self.assertEqual(mod.check_termination(chat(*last_turn), 4), "approved")
        with self.assertRaises(ValueError):
            mod.check_termination([], 4)

    def test_todo2_repeat(self):
        turns = [(W, "Draft  one\n"), (E, "an edit"), (W, "draft one")]
        self.assertEqual(mod.check_termination(chat(*turns), 6), "repeat")
        other_speaker = [(W, "draft one"), (E, "draft one")]
        self.assertIsNone(mod.check_termination(chat(*other_speaker), 6))

    def test_todo2_group_chat_stops_on_approval(self):
        llm = scripted("rr_approve")
        result = mod.group_chat(llm, "round_robin", max_round=5)
        self.assertEqual(result.reason, "approved")
        self.assertEqual(result.llm_calls, 3)
        self.assertEqual(result.speakers, [W, E, F])


class TestTodo3RunCrew(unittest.TestCase):
    """TODO 3: run_crew."""

    def test_todo3_sequential_order(self):
        llm = scripted("seq_ok")
        result = mod.run_crew(llm, mod.make_crew("sequential"), inputs(), cache=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.llm_calls, 3)
        self.assertEqual(len(llm.calls), 3)
        tasks = ["extract_facts", "draft_notice", "edit_notice"]
        self.assertEqual([entry["task"] for entry in result.log], tasks)
        self.assertEqual(list(result.outputs), tasks)
        for entry in result.log:
            self.assertEqual((entry["attempt"], entry["problems"]), (1, None))
        self.assertEqual(result.log[0]["agent"], "analyst")
        self.assertEqual(result.final, data.GOOD_NOTICE)
        for call in llm.calls:
            self.assertTrue(call["kwargs"]["system"].startswith("You are the "))
            self.assertIs(call["kwargs"].get("cache"), False)

    def test_todo3_explicit_context(self):
        llm = scripted("seq_ok")
        mod.run_crew(llm, mod.make_crew("sequential"), inputs())
        # pylint: disable-next=unbalanced-tuple-unpacking
        first, second, third = llm.prompts
        self.assertIn(data.FACT_SHEET, first)
        self.assertNotIn("Context from earlier tasks", first)
        self.assertIn(data.FACTS_OK, second)
        self.assertIn(data.LONG_NOTICE, third)
        self.assertNotIn(data.FACTS_OK, third)
        self.assertNotIn("INTERNAL", second)
        self.assertNotIn("INTERNAL", third)
        named = mod.make_crew("sequential")
        named.tasks[2].context = ["extract_facts", "draft_notice"]
        llm = scripted("seq_ok")
        mod.run_crew(llm, named, inputs())
        self.assertIn(f"{data.FACTS_OK}\n---\n{data.LONG_NOTICE}", llm.prompts[2])

    def test_todo3_validation_before_any_call(self):
        intern = mod.make_crew("sequential")
        intern.tasks[2].agent = "intern"
        later_context = mod.make_crew("sequential")
        later_context.tasks[0].context = ["edit_notice"]
        cases = {
            "unknown process": (mod.make_crew("parallel"), inputs()),
            "unknown agent": (intern, inputs()),
            "context from a later task": (later_context, inputs()),
            "missing input": (mod.make_crew("sequential"), {}),
        }
        for label, (crew, values) in cases.items():
            llm = ScriptedLLM([])
            with self.assertRaises(ValueError, msg=label) as caught:
                mod.run_crew(llm, crew, values)
            self.assertEqual(llm.calls, [], label)
        self.assertIn("fact_sheet", str(caught.exception), "name the missing key")

    def test_todo3_redelegates_with_feedback(self):
        llm = scripted("hier_fix")
        result = mod.run_crew(llm, mod.make_crew("hierarchical"), inputs())
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.llm_calls, 4)
        self.assertEqual(result.final, data.GOOD_NOTICE)
        self.assertIn("internal detail leaked: $50", llm.prompts[2])
        self.assertIn(data.BAD_NOTICE, llm.prompts[2])
        self.assertEqual(
            [(entry["task"], entry["attempt"]) for entry in result.log],
            [
                ("extract_facts", 1),
                ("draft_notice", 1),
                ("draft_notice", 2),
                ("edit_notice", 1),
            ],
        )
        self.assertEqual(result.log[1]["problems"], data.gate_draft(data.BAD_NOTICE))
        self.assertEqual(result.log[2]["problems"], [])

    def test_todo3_halts_when_revisions_run_out(self):
        llm = scripted("hier_halt")
        result = mod.run_crew(llm, mod.make_crew("hierarchical"), inputs())
        self.assertEqual(result.status, "halted:extract_facts")
        self.assertIsNone(result.final)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.outputs, {})
        strict = ScriptedLLM([data.FACTS_LEAK])
        result = mod.run_crew(strict, mod.make_crew("hierarchical", 0), inputs())
        self.assertEqual((result.status, result.llm_calls), ("halted:extract_facts", 1))

    def test_todo3_sequential_ignores_gates(self):
        result = mod.run_crew(
            scripted("seq_leak"), mod.make_crew("sequential"), inputs()
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final, data.BAD_NOTICE)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 7 + 2 x 6 = 19 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_auto_chat_is_well_formed(self):
        llm = CappedLLM(self.llm, CHAT_CALLS)
        result = mod.group_chat(llm, "auto", max_round=CHAT_MAX_ROUND, cache=False)
        print(
            f"\nauto chat: {' > '.join(result.speakers)} ({result.reason}); "
            f"selections {result.selections}"
        )
        self.assertTrue(result.speakers)
        self.assertLessEqual(set(result.speakers), set(data.AGENT_NAMES))
        for before, after in zip(result.speakers, result.speakers[1:]):
            self.assertNotEqual(before, after, "the same agent spoke twice in a row")
        self.assertIn(result.reason, {"approved", "repeat", "max_round"})
        self.assertEqual(result.llm_calls, 2 * len(result.speakers) - 1)
        self.assertEqual(llm.calls, result.llm_calls, "calls made vs. calls reported")
        for message in result.transcript[1:]:
            self.assertTrue(message.content.strip(), "the model returned no text")

    def test_live_hierarchical_ships_only_gated_output(self):
        def trial():
            llm = CappedLLM(self.llm, CREW_CALLS)
            crew = mod.make_crew("hierarchical")
            result = mod.run_crew(llm, crew, inputs(), cache=False)
            self.assertEqual(llm.calls, result.llm_calls)
            if result.status == "completed":
                self.assertEqual(data.check_notice(result.final), [])
                return True, result.status
            self.assertTrue(result.status.startswith("halted:"), result.status)
            self.assertIsNone(result.final)
            return False, f"{result.status}: {result.log[-1]['problems']}"

        passes, runs, details = at_least(1, CREW_TRIALS, trial)
        print(f"\nhierarchical crew: {details}")
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
