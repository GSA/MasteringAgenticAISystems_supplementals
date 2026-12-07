"""
Chapter 1.1A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 27 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model (at most 9 calls); without --live, or without any model backend, they are
reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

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

import session_data as data  # noqa: E402

mod = load_impl()
S = data.SESSION
DRAFTS = data.recorded_drafts()
TOOLS = sorted({step.tool for turn in S.values() for step in turn.steps})

T1_ESSENTIAL = (
    "**Answer:** Application GA-2291 (Maple Street Bakery) is complete and waiting "
    "for budget review.\n"
    "Confidence: High (93%), based on all 6 required documents on file\n"
    "Actions: [Show Details] [Ask Follow-up]"
)

LEAKY_T7 = [
    "too long: 75 words > 70",
    "technical leak: session_lookup",
    "technical leak: list_documents",
    "technical leak: 5 ms",
    "technical leak: 190 ms",
    "technical leak: token",
    "confidence mismatch: expected High (88%)",
    "unsupported number: 5",
    "unsupported number: 190",
    "unsupported number: 0.88",
    "unsupported number: 3410",
    "unsupported number: 120",
]

UNCLASSIFIABLE = {
    "tool": "x_tool",
    "code": "E1",
    "exception": "RuntimeError: boom",
    "timestamp": "2026-11-18T10:40:00Z",
}
MISSING_FIELD = {
    "tool": "send_letter",
    "code": "MISSING_FIELD",
    "exception": "KeyError: 'award_amount'",
    "timestamp": "2026-11-18T10:41:00Z",
    "missing_field": "award amount",
    "hint": "You can find it on the approved budget page.",
    "user_action": "draft the award letter",
}


def lines(text):
    """Non-empty lines of a rendered view."""
    return [line for line in text.split("\n") if line.strip()]


def essential(tid):
    """The Essential view of one turn."""
    return mod.render_view(S[tid], "essential", S)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_session_is_consistent(self):
        self.assertEqual(data.ORDER, list(S))
        self.assertEqual(len(data.SUCCESS_IDS), 3)
        self.assertEqual(len(data.ERROR_IDS), 4)
        for tid in data.SUCCESS_IDS:
            self.assertIsNone(S[tid].error)
            self.assertIsNotNone(S[tid].headline)
        for tid in data.ERROR_IDS:
            self.assertIsNotNone(S[tid].error)
        for tid in data.ORDER:
            for ref in S[tid].refs:
                self.assertLess(data.ORDER.index(ref), data.ORDER.index(tid))
            for step in S[tid].steps:
                self.assertNotIn(step.tool, step.label)

    def test_debug_dump_exceeds_working_memory(self):
        dump = lines(mod.dump_debug(S["T2"]))
        self.assertEqual(len(dump), 16)
        self.assertGreater(len(dump), 9)  # beyond 7 plus or minus 2
        self.assertTrue(dump[-1].startswith("Result:"))

    def test_context_strip_last_five_and_warning(self):
        strip = mod.context_strip(S, data.ORDER, "T7", 27200, 32000).split("\n")
        self.assertEqual(len(strip), 7)
        body = "\n".join(strip)
        for tid in ("T3", "T4", "T5", "T6", "T7"):
            self.assertIn(S[tid].question, body)
        for tid in ("T1", "T2"):
            self.assertNotIn(S[tid].question, body)
        self.assertTrue(strip[5].endswith("<- Current"))
        self.assertIn("85%", strip[6])
        quiet = mod.context_strip(S, data.ORDER, "T7", 16000, 32000)
        self.assertNotIn("Context", quiet)
        with self.assertRaises(ValueError):
            mod.context_strip(S, data.ORDER, "T7", 1, 10, max_items=6)

    def test_scoped_prompt_hides_technical_fields(self):
        scoped = mod.build_draft_prompt(S["T2"], S, scoped=True)
        for hidden in [*TOOLS, " ms", "504", "Tokens"]:
            self.assertNotIn(hidden, scoped)
        self.assertIn("Medium (65%)", scoped)
        naive = mod.build_draft_prompt(S["T2"], S, scoped=False)
        self.assertIn("get_budget", naive)


class TestTodo1ConfidenceLine(unittest.TestCase):
    """TODO 1: confidence_line."""

    def test_todo1_bands_use_the_rounded_percent(self):
        cases = {
            0.93: "High (93%)",
            0.80: "High (80%)",
            0.79: "Medium (79%)",
            0.60: "Medium (60%)",
            0.59: "Low (59%)",
            0.795: "High (80%)",
        }
        for score, expected in cases.items():
            line = mod.confidence_line(score, "a check", "Ask first.").split("\n")[0]
            self.assertEqual(line, f"Confidence: {expected}, based on a check")

    def test_todo1_basis_is_shown_without_trailing_period(self):
        line = mod.confidence_line(0.9, "all 6 documents on file.")
        self.assertEqual(
            line, "Confidence: High (90%), based on all 6 documents on file"
        )

    def test_todo1_safer_option_only_when_not_high(self):
        medium = mod.confidence_line(0.65, "3 of 4 quotes", "Ask for the quote.").split(
            "\n"
        )
        self.assertEqual(medium[1], "Safer option: Ask for the quote.")
        self.assertEqual(
            len(mod.confidence_line(0.95, "checks", "Ask.").split("\n")), 1
        )
        low = mod.confidence_line(0.4, "one source").split("\n")
        self.assertEqual(
            low[1], "Safer option: Check the details before relying on this answer."
        )

    def test_todo1_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            mod.confidence_line(1.2, "a check")
        with self.assertRaises(ValueError):
            mod.confidence_line(-0.1, "a check")
        with self.assertRaises(ValueError):
            mod.confidence_line(0.9, "   ")


class TestTodo2Views(unittest.TestCase):
    """TODO 2: default_view and render_view."""

    def test_todo2_t1_essential_exact(self):
        self.assertEqual(essential("T1"), T1_ESSENTIAL)

    def test_todo2_essential_fits_working_memory(self):
        counts = {tid: len(lines(essential(tid))) for tid in ("T1", "T2", "T7")}
        self.assertEqual(counts, {"T1": 3, "T2": 6, "T7": 5})
        for tid in data.ORDER:
            self.assertLessEqual(len(lines(essential(tid))), 7)

    def test_todo2_views_are_cumulative(self):
        for tid in data.ORDER:
            views = [
                mod.render_view(S[tid], v, S)
                for v in ("essential", "expanded", "technical")
            ]
            self.assertTrue(views[1].startswith(views[0] + "\n\n"), tid)
            self.assertTrue(views[2].startswith(views[1] + "\n\n"), tid)
        with self.assertRaises(ValueError):
            mod.render_view(S["T1"], "debug", S)

    def test_todo2_internals_only_in_technical(self):
        for tid in data.SUCCESS_IDS:
            expanded = mod.render_view(S[tid], "expanded", S)
            for hidden in [*TOOLS, " ms", "{"]:
                self.assertNotIn(hidden, expanded, f"{tid}: {hidden!r}")
            technical = mod.render_view(S[tid], "technical", S)
            for step in S[tid].steps:
                self.assertIn(step.tool, technical)
            self.assertIn("Tokens:", technical)
        first = lines(
            mod.render_view(S["T1"], "technical", S).split("**Technical details:**")[1]
        )
        self.assertEqual(
            first[0], "- get_application(app_id='GA-2291') -> ok in 120 ms"
        )

    def test_todo2_references_earlier_context(self):
        t7 = essential("T7")
        for tid in ("T1", "T2"):
            self.assertIn(f'"{S[tid].question}" ({S[tid].time})', t7)
        self.assertNotIn("Builds on", essential("T1"))
        self.assertIn("(needed a retry)", mod.render_view(S["T2"], "expanded", S))

    def test_todo2_default_view(self):
        expected = {
            "T1": "essential",
            "T2": "expanded",
            "T3": "expanded",
            "T4": "expanded",
            "T5": "expanded",
            "T6": "expanded",
            "T7": "essential",
        }
        self.assertEqual(
            {tid: mod.default_view(S[tid]) for tid in data.ORDER}, expected
        )


class TestTodo3ErrorCards(unittest.TestCase):
    """TODO 3: error_card."""

    def test_todo3_categories_and_unclassifiable(self):
        expected = {
            "T3": "transient",
            "T4": "user_input",
            "T5": "capability_limit",
            "T6": "policy_violation",
        }
        for tid, category in expected.items():
            self.assertEqual(mod.error_card(S[tid].error).category, category)
        with self.assertRaises(ValueError):
            mod.error_card(UNCLASSIFIABLE)

    def test_todo3_policy_beats_retryable_signals(self):
        err = dict(S["T6"].error, http_status=503, retryable=True)
        card = mod.error_card(err)
        self.assertEqual(card.category, "policy_violation")
        self.assertFalse(card.auto_retry)
        self.assertNotIn("Try Again", card.actions)
        self.assertNotIn("Try Again", card.essential)

    def test_todo3_transient_retry_states(self):
        first = mod.error_card(S["T3"].error, attempt=1)
        self.assertTrue(first.auto_retry)
        self.assertIn("attempt 2 of 3", first.essential)
        self.assertEqual(first.actions, ["Cancel", "Skip This Step"])
        last = mod.error_card(S["T3"].error, attempt=3)
        self.assertFalse(last.auto_retry)
        self.assertIn("about 10 minutes", last.essential)
        self.assertIn("What you can do:", last.essential)
        self.assertIn("What we're doing:", last.essential)
        self.assertEqual(last.actions, ["Try Again", "Check Status"])

    def test_todo3_internals_hidden_by_default(self):
        for tid in data.ERROR_IDS:
            err = S[tid].error
            card = mod.error_card(err)
            for key in (
                "code",
                "exception",
                "tool",
                "timestamp",
                "http_status",
                "policy_id",
            ):
                if err.get(key) is not None:
                    self.assertNotIn(str(err[key]), card.essential, f"{tid}: {key}")
            self.assertIn(err["code"], card.technical)
            self.assertIn(err["exception"], card.technical)

    def test_todo3_category_content(self):
        t4 = mod.error_card(S["T4"].error)
        self.assertIn(
            'I found 3 matches for "Alex Kim". Which one did you mean?', t4.essential
        )
        self.assertIn("3. Alex J. Kim (Finance Office)", t4.essential)
        self.assertEqual(t4.actions, ["1", "2", "3"])
        for word in ("error", "invalid", "failed", "wrong"):
            self.assertNotIn(word, t4.essential.lower())
        missing = mod.error_card(MISSING_FIELD)
        self.assertIn(
            "I need the award amount to draft the award letter.", missing.essential
        )
        self.assertNotIn("KeyError", missing.essential)
        self.assertEqual(missing.actions, ["Add award amount"])
        t5 = mod.error_card(S["T5"].error).essential
        self.assertIn(
            "I can help with: text documents, spreadsheets, still photos.", t5
        )
        self.assertIn("Suggested: Ask the site-visit team", t5)
        t6 = mod.error_card(S["T6"].error)
        self.assertIn("supervisor approval, a records ticket number", t6.essential)
        self.assertEqual(t6.actions, ["Request Approval", "Learn More"])

    def test_todo3_error_turn_views(self):
        t3 = S["T3"]
        self.assertEqual(
            mod.render_view(t3, "essential", S), mod.error_card(t3.error).essential
        )
        expanded = mod.render_view(t3, "expanded", S)
        self.assertIn("**What I tried:**", expanded)
        self.assertIn("(did not complete)", expanded)
        self.assertNotIn("ServiceUnavailable", expanded)
        self.assertIn("fetch_report(", mod.render_view(t3, "technical", S))


class TestTodo4Guard(unittest.TestCase):
    """TODO 4: check_essential, and the guard that uses it."""

    def test_todo4_clean_draft_passes(self):
        self.assertEqual(mod.check_essential(DRAFTS["t7_scoped_clean"], S["T7"]), [])

    def test_todo4_leaky_draft(self):
        self.assertEqual(
            mod.check_essential(DRAFTS["t7_naive_leaky"], S["T7"]), LEAKY_T7
        )

    def test_todo4_invented_figure(self):
        self.assertEqual(
            mod.check_essential(DRAFTS["t2_hallucinated"], S["T2"]),
            ["unsupported number: 49000", "missing headline figure: 48500"],
        )

    def test_todo4_vague_confidence(self):
        self.assertEqual(
            mod.check_essential(DRAFTS["t2_vague_confidence"], S["T2"]),
            ["confidence mismatch: expected Medium (65%)"],
        )

    def test_todo4_dropped_headline_figure(self):
        self.assertEqual(
            mod.check_essential(DRAFTS["t2_drops_cap"], S["T2"]),
            ["missing headline figure: 50000"],
        )

    def test_todo4_templates_pass_and_failed_turns_raise(self):
        for tid in data.SUCCESS_IDS:
            self.assertEqual(mod.check_essential(essential(tid), S[tid]), [], tid)
        with self.assertRaises(ValueError):
            mod.check_essential("anything", S["T3"])

    def test_todo4_guard_switches_source(self):
        leaky = ScriptedLLM([DRAFTS["t7_naive_leaky"]])
        result = mod.essential_with_guard(leaky, S["T7"], S, scoped=False)
        self.assertEqual(result["source"], "template")
        self.assertEqual(result["shown"], essential("T7"))
        clean = ScriptedLLM([DRAFTS["t7_scoped_clean"]])
        result = mod.essential_with_guard(clean, S["T7"], S)
        self.assertEqual(result["source"], "model")
        self.assertEqual(result["shown"], DRAFTS["t7_scoped_clean"])


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 9 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=12)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def scoped_passes(self, tid):
        draft = mod.draft_essential(self.llm, S[tid], S, scoped=True, cache=False)
        violations = mod.check_essential(draft, S[tid])
        return not violations, violations

    def test_live_scoped_guard_T7(self):  # pylint: disable=invalid-name
        passes, runs, details = at_least(2, 3, lambda: self.scoped_passes("T7"))
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_scoped_guard_T2(self):  # pylint: disable=invalid-name
        passes, runs, details = at_least(2, 3, lambda: self.scoped_passes("T2"))
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_guard_output_always_clean(self):
        templates = 0
        for _ in range(3):
            result = mod.essential_with_guard(
                self.llm, S["T2"], S, scoped=False, cache=False
            )
            self.assertEqual(mod.check_essential(result["shown"], S["T2"]), [])
            templates += result["source"] == "template"
        print(f"\nnaive T2 drafts replaced by the template: {templates} of 3")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
