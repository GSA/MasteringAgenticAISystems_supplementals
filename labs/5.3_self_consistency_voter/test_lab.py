"""
Chapter 5.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 28 tests. The six TestGuided* tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds four TestLive tests that call a real model
(at most 20 calls); without --live, or without any model backend, they are
reported as skipped. Layer 2 never decides whether you passed the lab.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from collections import Counter
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import live_sc  # noqa: E402
import sample_bank  # noqa: E402
from labkit.errors import BadRequest  # noqa: E402
from labkit.testing import ScriptedLLM, live_enabled, live_llm, load_impl  # noqa: E402

mod = load_impl()
BANK = sample_bank.generate()
CASES = {
    cid: (text, kind, want) for cid, text, kind, want in sample_bank.EXTRACTION_CASES
}
LIVE_CALLS = 20
LIVE_N = 5
GOLDS = (
    "578 2289 1170 D 2317 335 2395 C 2262 1567 1170 A 1428 522 168 B 168 778 2009 A "
    "362 391 453 B 1311 1771 1715 C 1559 1666 1848 B 1608 2146 1568 A 292 1423 624 D"
).split()


class CappedLLM:  # pylint: disable=too-few-public-methods
    """A hard call cap. labkit's call_budget only warns, so the tests count."""

    def __init__(self, llm: Any, cap: int = LIVE_CALLS):
        self._llm = llm
        self.cap = cap
        self.calls = 0
        self.info = llm.info

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 is capped at {self.cap} model calls")
        self.calls += 1
        return self._llm.generate(prompt, **kwargs)


def cycling_stub() -> ScriptedLLM:
    """Test fixture only: hand-written replies, never used in your own runs."""
    replies = ["Answer: 1832", "Answer: 244", "Answer: 1621", "Answer: A"] * 5
    return ScriptedLLM(replies)


def failing_stub(error: Exception, times: int = 10**6) -> ScriptedLLM:
    """Raises `error` on the first `times` calls, then answers."""

    def reply(_prompt: str) -> str:
        if len(llm.calls) <= times:
            raise error
        return "Answer: 1832"

    llm = ScriptedLLM(reply)
    return llm


def bank_answers(qid: str, kind: str) -> list:
    return [mod.extract_answer(s.text, kind) for s in BANK.samples[qid]]


class TestGuided(unittest.TestCase):
    """The provided data and helpers from We Do. These pass from the start."""

    def test_bank_checksums(self):
        rows = [s for q in BANK.questions for s in BANK.samples[q.qid]]
        self.assertEqual(
            Counter(s.label for s in rows),
            {"correct": 205, "scattered": 145, "systematic": 34, "abstain": 16},
        )
        self.assertEqual(sum("\nCheck:" in s.text for s in rows), 54)
        self.assertEqual(round(sum(s.quality for s in rows), 2), 243.42)
        first = BANK.samples["Q01"][0]
        self.assertEqual(
            first.text,
            "Step 1: Start from the reported amount of $715.\n"
            "Step 2: Apply rule 3 of the program manual.\nFinal answer: $578",
        )
        self.assertEqual(first.quality, 0.89)
        self.assertEqual([q.gold for q in BANK.questions], GOLDS)

    def test_raw_answers_split_formats(self):
        raw = Counter(mod.raw_answer(s.text) for s in BANK.samples["Q10"])
        self.assertEqual(
            raw,
            {"$1,567.00": 4, "1567": 3, "$1,567": 2, "1,567 dollars": 1},
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mod.show_question(BANK, "Q10")
        self.assertIn("'$1,567.00' x4, '1567' x3", out.getvalue())

    def test_last_number_heuristic_is_fooled(self):
        with contextlib.redirect_stdout(io.StringIO()):
            failures, total = mod.last_number_failures(BANK)
        self.assertEqual((len(failures), total), (40, 287))
        self.assertIn(("Q02", 0), failures)
        self.assertEqual(mod.last_number(BANK.samples["Q02"][0].text), "1213")

    def test_sc_cost_matches_chapter(self):
        self.assertAlmostEqual(mod.sc_cost(1), 0.0042, delta=1e-9)
        self.assertAlmostEqual(mod.sc_cost(5), 0.0120, delta=1e-9)
        self.assertAlmostEqual(mod.sc_cost(5, input_once=False), 0.0210, delta=1e-9)


class TestGuidedLiveOffline(unittest.TestCase):
    """The provided live_sc.py, checked with hand-written replies and no model."""

    def test_collect_plumbing(self):
        questions = live_sc.LIVE_QUESTIONS
        with self.subTest("temperature mode: one fixed prompt, never cached"):
            llm = cycling_stub()
            grid = live_sc.collect(llm, questions, n=5, mode="temperature")
            self.assertEqual((grid.calls, len(llm.calls)), (20, 20))
            for call in llm.calls:
                self.assertEqual(call["kwargs"], {"cache": False, "temperature": 1.0})
            for start in range(0, 20, 5):
                self.assertEqual(len(set(llm.prompts[start : start + 5])), 1)
        with self.subTest("prompt ensemble: five prompts, no temperature"):
            llm = cycling_stub()
            live_sc.collect(llm, questions, n=5, mode="prompt-ensemble")
            for call in llm.calls:
                self.assertEqual(call["kwargs"], {"cache": False})
            for index, q in enumerate(questions):
                prompts = llm.prompts[5 * index : 5 * index + 5]
                self.assertEqual(len(set(prompts)), 5)
                for prompt in prompts:
                    self.assertIn(live_sc.FINAL_LINE, prompt)
                    self.assertIn(q.text, prompt)
        with self.subTest("stops before passing max_calls"):
            llm = cycling_stub()
            with self.assertRaises(live_sc.LiveBudgetError):
                live_sc.collect(llm, questions, mode="temperature", max_calls=7)
            self.assertEqual(len(llm.calls), 7)
        with self.subTest("the test cap holds even if the caller asks for more"):
            inner = ScriptedLLM(lambda _prompt: "Answer: 1")
            capped = CappedLLM(inner, cap=3)
            with self.assertRaises(live_sc.LiveCallError):
                live_sc.collect(capped, questions, max_calls=99)
            self.assertEqual(len(inner.calls), 3)
        with self.subTest("a failed or empty reply is an error, not an answer"):
            for llm in (
                failing_stub(BadRequest("no such model", "scripted", param="model")),
                ScriptedLLM(["  \n"]),
            ):
                with self.assertRaisesRegex(live_sc.LiveCallError, "^L1: "):
                    live_sc.collect(llm, questions)
                self.assertEqual(len(llm.calls), 1)

    def test_temperature_rejection_switches(self):
        refusal = BadRequest("temperature unsupported", "scripted", param="temperature")
        llm = failing_stub(refusal, times=1)
        with self.assertRaises(live_sc.TemperatureRejected) as caught:
            live_sc.collect(llm, live_sc.LIVE_QUESTIONS)
        self.assertEqual(caught.exception.calls_used, 1)
        llm = failing_stub(refusal, times=1)
        with contextlib.redirect_stdout(io.StringIO()):
            grid = live_sc.collect_with_fallback(
                llm, live_sc.LIVE_QUESTIONS, live_sc.LIVE_QUESTIONS[:3]
            )
        self.assertEqual(grid.mode, "prompt-ensemble")
        self.assertEqual(list(grid.texts), ["L1", "L2", "L3"])
        self.assertEqual((grid.calls, len(llm.calls)), (16, 16))
        for call in llm.calls[1:]:
            self.assertNotIn("temperature", call["kwargs"])


class TestTodo1ExtractAnswer(unittest.TestCase):
    """TODO 1: extract_answer."""

    def check(self, *case_ids):
        for case_id in case_ids:
            text, kind, expected = CASES[case_id]
            got = mod.extract_answer(text, kind)
            self.assertEqual(got, expected, f"case {case_id}: {text!r}")

    def test_todo1_number_formats_normalize(self):
        self.check("N1", "N2", "N3", "N4")

    def test_todo1_last_answer_line_wins(self):
        self.check("N5", "N6")

    def test_todo1_abstains_without_a_usable_answer(self):
        self.check("N7", "N8", "N9")

    def test_todo1_choice_letters(self):
        self.check("C1", "C2", "C3", "C4")

    def test_todo1_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            mod.extract_answer("Answer: 5", "date")

    def test_todo1_whole_bank_matches_recorded(self):
        for q in BANK.questions:
            expected = [s.value for s in BANK.samples[q.qid]]
            self.assertEqual(bank_answers(q.qid, q.kind), expected, q.qid)


class TestTodo2Vote(unittest.TestCase):
    """TODO 2: vote."""

    def test_todo2_chapter_fraction_example(self):
        result = mod.vote(["3/7", "5/12", "3/7", "3/7", "3/7"])
        self.assertEqual((result.answer, result.tie), ("3/7", False))
        self.assertAlmostEqual(result.share, 0.8)
        self.assertEqual((result.n_valid, result.n_abstain), (5, 0))

    def test_todo2_abstentions_do_not_vote(self):
        result = mod.vote(["1832", None, "1832", "1782"])
        self.assertEqual(result.answer, "1832")
        self.assertAlmostEqual(result.share, 2 / 3)
        self.assertEqual((result.n_valid, result.n_abstain), (3, 1))
        self.assertEqual(result.tally, {"1832": 2, "1782": 1})

    def test_todo2_tie_goes_to_first_seen(self):
        result = mod.vote(["655", "1311", "1311", "655"])
        self.assertEqual((result.answer, result.tie), ("655", True))
        self.assertAlmostEqual(result.share, 0.5)
        # 0.1 + 0.2 is a hair above 0.3 in floating point: still a tie.
        result = mod.vote(["x", "y", "y"], [0.3, 0.1, 0.2])
        self.assertEqual((result.answer, result.tie), ("x", True))

    def test_todo2_weights_break_tie(self):
        result = mod.vote(["655", "1311", "1311", "655"], [0.4, 0.9, 0.8, 0.5])
        self.assertEqual((result.answer, result.tie), ("1311", False))
        self.assertAlmostEqual(result.share, 0.6538, places=4)

    def test_todo2_chapter_medical_weighted(self):
        answers = ["PE"] * 5 + ["Pericarditis", "PE", "Anxiety"]
        weights = [0.92, 0.78, 0.88, 0.65, 0.85, 0.71, 0.90, 0.58]
        result = mod.vote(answers, weights)
        self.assertEqual(result.answer, "PE")
        for name, total in (("PE", 4.98), ("Pericarditis", 0.71), ("Anxiety", 0.58)):
            self.assertAlmostEqual(result.tally[name], total)
        self.assertAlmostEqual(result.share, 0.7943, places=4)

    def test_todo2_empty_and_bad_input(self):
        result = mod.vote([None, None])
        self.assertEqual((result.answer, result.share), (None, 0.0))
        self.assertEqual((result.n_valid, result.n_abstain), (0, 2))
        self.assertEqual(mod.vote(["a"], [0.0]).share, 0.0)
        with self.assertRaises(ValueError):
            mod.vote(["a", "b"], [1.0])
        with self.assertRaises(ValueError):
            mod.vote(["a", "b"], [1.0, -0.1])
        answers, weights = ["b", None, "a", "a"], [0.5, 0.2, 0.9, 0.1]
        mod.vote(answers, weights)
        self.assertEqual(answers, ["b", None, "a", "a"])
        self.assertEqual(weights, [0.5, 0.2, 0.9, 0.1])


class TestTodo3AdaptiveVote(unittest.TestCase):
    """TODO 3: adaptive_vote."""

    def run_on(self, values, **kwargs):
        return mod.adaptive_vote(mod.from_list(values), **kwargs)

    def test_todo3_unanimous_start_and_bad_bounds(self):
        outcome = self.run_on(["A"] * 10)
        self.assertEqual((outcome.reason, outcome.used), ("unanimous_start", 3))
        self.assertEqual((outcome.answer, outcome.result.n_valid), ("A", 3))
        with self.assertRaises(ValueError):
            self.run_on(["A"] * 10, k_min=0)
        with self.assertRaises(ValueError):
            self.run_on(["A"] * 10, k_min=5, k_max=4)

    def test_todo3_decided_without_unanimous_stop(self):
        outcome = self.run_on(["A"] * 10, unanimous_stop=False)
        self.assertEqual((outcome.reason, outcome.used), ("decided", 6))

    def test_todo3_stops_when_the_rest_cannot_change_the_winner(self):
        outcome = self.run_on(["X", "Y", "X", "X", "X"], k_max=5)
        self.assertEqual((outcome.reason, outcome.used), ("decided", 4))
        self.assertEqual(outcome.answer, "X")

    def test_todo3_budget_reached_on_a_tie(self):
        outcome = self.run_on(["A", "B"] * 5)
        self.assertEqual((outcome.reason, outcome.used), ("budget", 10))
        self.assertEqual((outcome.answer, outcome.result.tie), ("A", True))

    def test_todo3_never_overdraws(self):
        def counted(values, k_max):
            calls = []

            def draw():
                self.assertLess(len(calls), k_max, "drew more than k_max samples")
                calls.append(values[len(calls)])
                return calls[-1]

            return mod.adaptive_vote(draw, k_max=k_max), len(calls)

        outcome, calls = counted([None] * 3 + ["A"] * 7, 10)
        self.assertEqual((outcome.reason, outcome.used), ("decided", 7))
        self.assertEqual((outcome.answer, calls), ("A", 7))
        outcome, calls = counted(["A", "B", "C", "D", "E"], 5)
        self.assertEqual((outcome.reason, outcome.used, calls), ("budget", 5, 5))

    def test_todo3_lossless_rule_matches_full_vote_on_bank(self):
        used = {False: 0, True: 0}
        right = {False: 0, True: 0}
        for q in BANK.questions:
            answers = bank_answers(q.qid, q.kind)
            full = mod.vote(answers).answer
            for unanimous in (False, True):
                outcome = self.run_on(answers, unanimous_stop=unanimous)
                used[unanimous] += outcome.used
                right[unanimous] += outcome.answer == q.gold
                if not unanimous:
                    self.assertEqual(outcome.answer, full, q.qid)
        self.assertEqual(used, {False: 335, True: 291})
        self.assertEqual(right, {False: 29, True: 29})


class TestTodo4Route(unittest.TestCase):
    """TODO 4: route."""

    @staticmethod
    def result(share, answer="1832", tie=False, n_valid=5):
        return mod.VoteResult(answer, share, tie, n_valid, 0)

    def test_todo4_thresholds(self):
        decisions = [mod.route(self.result(s)) for s in (1.0, 0.8, 0.6, 0.5)]
        self.assertEqual(
            decisions, ["ANSWER", "ANSWER", "ANSWER_WITH_REVIEW", "ESCALATE"]
        )

    def test_todo4_escalates_ties_thin_votes_and_no_answer(self):
        tied = self.result(0.5, tie=True)
        self.assertEqual(mod.route(tied, review_at=0.3), "ESCALATE")
        self.assertEqual(mod.route(self.result(1.0, n_valid=2)), "ESCALATE")
        nothing = self.result(0.0, answer=None, n_valid=0)
        self.assertEqual(mod.route(nothing, min_valid=0), "ESCALATE")

    def test_todo4_rejects_bad_thresholds(self):
        for kwargs in (
            {"auto_at": 0.8, "review_at": 0.9},
            {"review_at": 0},
            {"auto_at": 1.1},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                mod.route(self.result(1.0), **kwargs)

    def test_todo4_bank_routing_counts(self):
        counts, right, wrong_auto = Counter(), Counter(), []
        for q in BANK.questions:
            result = mod.vote(bank_answers(q.qid, q.kind))
            decision = mod.route(result)
            counts[decision] += 1
            right[decision] += result.answer == q.gold
            if decision == "ANSWER" and result.answer != q.gold:
                wrong_auto.append(q.qid)
        self.assertEqual(
            counts, {"ANSWER": 10, "ANSWER_WITH_REVIEW": 9, "ESCALATE": 21}
        )
        self.assertEqual(right, {"ANSWER": 8, "ANSWER_WITH_REVIEW": 8, "ESCALATE": 13})
        self.assertEqual(wrong_auto, ["Q36", "Q39"])


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 20 calls, nothing cached."""

    llm: Any = None
    grid: Any = None
    error: Any = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"temperature"}, call_budget=LIVE_CALLS)
        if llm is None and live_enabled():
            print("No temperature backend; trying a text-only one (prompt ensemble).")
            llm = live_llm(needs={"text"}, call_budget=LIVE_CALLS)
        if llm is None:
            return
        cls.llm = CappedLLM(llm)
        try:
            cls.grid = live_sc.collect_with_fallback(
                cls.llm,
                live_sc.LIVE_QUESTIONS,
                live_sc.LIVE_QUESTIONS[:3],
                n=LIVE_N,
                max_calls=LIVE_CALLS,
            )
        # Not hidden: setUp makes every live test fail with this error.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            cls.error = exc
            return
        live_sc.print_live_report(live_sc.summarize_grid(mod, cls.grid), cls.grid)

    def setUp(self):
        if self.llm is None:
            self.skipTest(
                "Layer 2 needs --live and a model backend; your graded result is "
                "complete without it."
            )
        if self.grid is None:
            self.fail(f"no live samples: {type(self.error).__name__}: {self.error}")

    def answers_by_question(self):
        kinds = {q.qid: q.kind for q in live_sc.LIVE_QUESTIONS}
        try:
            return {
                qid: [mod.extract_answer(t, kinds[qid]) for t in texts]
                for qid, texts in self.grid.texts.items()
            }
        except NotImplementedError as todo:
            raise unittest.SkipTest(f"finish {todo} first") from todo

    def test_live_grid_complete_within_budget(self):
        print(f"\n{live_sc.BANNERS[self.grid.mode]}")
        self.assertIn(len(self.grid.texts), (3, 4))
        for qid, texts in self.grid.texts.items():
            self.assertEqual(len(texts), LIVE_N, qid)
            self.assertTrue(all(t.strip() for t in texts), qid)
        self.assertEqual(self.grid.calls, self.llm.calls)
        self.assertLessEqual(self.llm.calls, LIVE_CALLS)

    def test_live_answers_extract(self):
        answers = [a for row in self.answers_by_question().values() for a in row]
        found = sum(a is not None for a in answers)
        self.assertGreaterEqual(found / len(answers), 0.8, f"{found}/{len(answers)}")

    def test_live_majority_correct(self):
        gold = {q.qid: q.gold for q in live_sc.LIVE_QUESTIONS}
        rows = self.answers_by_question()
        try:
            winners = {qid: mod.vote(row).answer for qid, row in rows.items()}
        except NotImplementedError as todo:
            self.skipTest(f"finish {todo} first")
        right = [qid for qid, answer in winners.items() if answer == gold[qid]]
        self.assertGreaterEqual(len(right), len(rows) - 1, f"majorities: {winners}")

    def test_live_lossless_adaptive_agrees(self):
        for qid, row in self.answers_by_question().items():
            try:
                full = mod.vote(row)
                outcome = mod.adaptive_vote(
                    mod.from_list(row), k_max=len(row), unanimous_stop=False
                )
            except NotImplementedError as todo:
                self.skipTest(f"finish {todo} first")
            self.assertGreater(full.n_valid, 0, f"{qid}: no reply had an answer")
            self.assertEqual(outcome.answer, full.answer, qid)
            self.assertLessEqual(outcome.used, len(row), qid)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
