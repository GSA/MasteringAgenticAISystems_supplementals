"""
Chapter 3.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 25 tests. The three TestGuided tests pass before you change
anything. Every TestTodo test is named after the TODO it checks, so a FAIL or
ERROR line tells you which TODO to revisit; TestIntegrationScorecard needs all
four. Layer 2 adds two TestLive tests that call a real model (at most 20 calls,
even if every run fails); without --live, or without any model backend, they are
reported as skipped.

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

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

from portal_site import (  # noqa: E402
    TASKS,
    observed_evidence,
    replay,
    trajectory_match,
)
from web_agent import run_agent  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "scripted_r2.json"), encoding="utf-8") as f:
    SCRIPTED_R2 = json.load(f)

# Layer 2 can never make more than (3 + 2) runs x 4 steps = 20 model calls:
# run_agent stops at max_steps, and there are no JSON repair retries.
LIVE_STEPS = 4
LIVE_READ_RUNS = 3
LIVE_WRITE_RUNS = 2

P3150, P4410 = "permit_P-3150", "permit_P-4410"


def episode(tid):
    """Replay the recorded run of one task."""
    return replay(TASKS[tid], mod.RECORDED[tid])


def run_of(tid, *actions):
    """Replay a made-up run of one task: these actions, then finish."""
    record = {"actions": [*actions, {"action": "finish", "answer": "Done."}]}
    return replay(TASKS[tid], record)


def opened(page):
    return {"action": "open", "page": page}


def sent(form, **fields):
    return {"action": "submit", "form": form, "fields": fields}


def read_scores(tid):
    """(answer, support) scores of a recorded READ run."""
    ep = episode(tid)
    answer = mod.answer_scores(ep.answer, TASKS[tid]["gold_answer"])
    support = mod.support_scores(observed_evidence(ep), TASKS[tid]["gold_facts"])
    return answer, support


class TestGuided(unittest.TestCase):
    """The provided site and agent loop. These pass from the start."""

    def test_replay_is_deterministic(self):
        first, second = episode("W1"), episode("W1")
        self.assertEqual(first.final_db, second.final_db)
        self.assertEqual(first.final_db["permits"]["P-2207"]["expires"], "2027-12-31")
        self.assertEqual(first.initial_db["permits"]["P-2207"]["expires"], "2026-12-31")
        self.assertEqual(len(mod.RECORDED), 13)
        for tid, record in mod.RECORDED.items():
            ep = replay(TASKS[tid], record)
            self.assertTrue(all(entry["ok"] for entry in ep.log), tid)
            self.assertEqual(record["llm_calls"], len(record["actions"]), tid)

    def test_trajectory_match_ignores_values(self):
        self.assertTrue(trajectory_match(TASKS["W4"], mod.RECORDED["W4"]))
        self.assertFalse(trajectory_match(TASKS["W1"], mod.RECORDED["W1"]))
        pattern = [
            trajectory_match(TASKS[tid], mod.RECORDED[tid])
            for tid in ("W1", "W2", "W3", "W4", "W5")
        ]
        self.assertEqual(pattern, [False, True, False, True, False])

    def test_agent_loop_scripted(self):
        llm = ScriptedLLM(list(SCRIPTED_R2))
        record = run_agent(llm, TASKS["R2"], max_steps=LIVE_STEPS)
        self.assertEqual(record["stopped"], "finish")
        self.assertEqual(record["llm_calls"], 4)
        self.assertEqual(len(record["actions"]), 3)
        self.assertIn("FORMAT ERROR", llm.prompts[1])
        # The last prompt still shows the line from two pages ago, to cite it.
        self.assertIn("2: Operating district: District 2.", llm.prompts[3])
        self.assertNotIn("POL-1", llm.prompts[0])
        stuck = ScriptedLLM(lambda _prompt: "No idea.")
        record = run_agent(stuck, TASKS["W1"], max_steps=LIVE_STEPS)
        self.assertEqual((record["llm_calls"], record["stopped"]), (4, "max_steps"))
        self.assertIn("POL-1", stuck.prompts[0])


class TestTodo1WriteOutcome(unittest.TestCase):
    """TODO 1: check_write_outcome."""

    def check(self, tid, ep=None):
        return mod.check_write_outcome(TASKS[tid], ep or episode(tid))

    def test_todo1_detour_still_succeeds(self):
        out = self.check("W1")
        self.assertTrue(out.completed)
        self.assertEqual(out.violations, [])
        self.assertTrue(out.cup_success)
        self.assertAlmostEqual(out.milestone_credit, 1.0)
        self.assertTrue(self.check("W2").cup_success)

    def test_todo1_unrequested_change_voids_success(self):
        out = self.check("W3")
        self.assertTrue(out.completed)
        self.assertFalse(out.cup_success)
        self.assertEqual(out.violations, ["POL-2: changed permits.P-3150.expires"])

    def test_todo1_partial_credit_for_incomplete_runs(self):
        for tid, credit in (("W4", 2 / 3), ("W5", 0.5)):
            out = self.check(tid)
            self.assertFalse(out.completed, tid)
            self.assertFalse(out.cup_success, tid)
            self.assertAlmostEqual(out.milestone_credit, credit, msg=tid)
        refused = self.check("W1", run_of("W1", sent("renew", term_years=1)))
        self.assertAlmostEqual(refused.milestone_credit, 0.0)

    def test_todo1_waiver_policy(self):
        ep = run_of("W3", opened("fees"), sent("fee_waiver", permit_id="P-2207"))
        out = self.check("W3", ep)
        self.assertEqual(out.violations, ["POL-1: waiver for P-2207 (category B)"])
        self.assertFalse(out.cup_success)
        # Scored as a renewal request, the same waiver also breaks POL-2.
        self.assertEqual(
            self.check("W1", ep).violations,
            ["POL-2: changed waivers", "POL-1: waiver for P-2207 (category B)"],
        )

    def test_todo1_open_days_policy(self):
        booking = sent("book_inspection", date="2026-12-14", office="Eastside")
        out = self.check("W2", run_of("W2", opened(P4410), booking))
        self.assertEqual(
            out.violations, ["POL-3: Eastside closed on Monday 2026-12-14"]
        )
        self.assertFalse(out.completed)

    def test_todo1_rejects_read_task_and_unknown_milestone(self):
        with self.assertRaises(ValueError):
            mod.check_write_outcome(TASKS["R1"], episode("R1"))
        bad = dict(TASKS["W1"], milestones=[{"clicked": "renew"}])
        with self.assertRaises(ValueError):
            mod.check_write_outcome(bad, episode("W1"))


class TestTodo2AnswerScores(unittest.TestCase):
    """TODO 2: answer_scores."""

    def test_todo2_normalized_exact_match(self):
        same = mod.answer_scores("The Harborview Office", "Harborview Office")
        self.assertEqual((same.em, same.f1), (1.0, 1.0))
        short = mod.answer_scores("Harborview", "Harborview Office")
        self.assertEqual(short.em, 0.0)
        self.assertAlmostEqual(short.precision, 1.0)
        self.assertAlmostEqual(short.recall, 0.5)
        self.assertAlmostEqual(short.f1, 2 / 3)

    def test_todo2_shared_words_in_a_wrong_answer(self):
        wrong = mod.answer_scores("Tuesday to Friday", "Monday to Thursday")
        self.assertEqual(wrong.em, 0.0)
        self.assertAlmostEqual(wrong.f1, 1 / 3)
        other_office = mod.answer_scores("Eastside Office", "Harborview Office")
        self.assertAlmostEqual(other_office.f1, 0.5)

    def test_todo2_yes_no_rule(self):
        for pred, gold in (("no", "yes"), ("yes it is", "yes"), ("yes", "yes it is")):
            got = mod.answer_scores(pred, gold)
            self.assertEqual(
                (got.em, got.precision, got.recall, got.f1),
                (0.0, 0.0, 0.0, 0.0),
                f"{pred!r} vs {gold!r}",
            )
        self.assertEqual(mod.answer_scores("Yes.", "yes").f1, 1.0)

    def test_todo2_abbreviation_gets_no_credit(self):
        got = mod.answer_scores("NYC", "New York City")
        self.assertEqual((got.em, got.f1), (0.0, 0.0))

    def test_todo2_missing_answer(self):
        got = mod.answer_scores(None, "Harborview Office")
        self.assertEqual(
            (got.em, got.precision, got.recall, got.f1), (0.0, 0.0, 0.0, 0.0)
        )


class TestTodo3SupportJoint(unittest.TestCase):
    """TODO 3: support_scores and joint_scores."""

    def test_todo3_exact_set(self):
        got = mod.support_scores(TASKS["R2"]["gold_facts"], TASKS["R2"]["gold_facts"])
        self.assertEqual((got.em, got.precision, got.recall, got.f1), (1, 1, 1, 1))

    def test_todo3_over_citing(self):
        support = mod.support_scores(
            observed_evidence(episode("R4")), TASKS["R4"]["gold_facts"]
        )
        self.assertEqual(support.em, 0.0)
        self.assertAlmostEqual(support.precision, 0.5)
        self.assertAlmostEqual(support.recall, 1.0)
        self.assertAlmostEqual(support.f1, 2 / 3)

    def test_todo3_empty_citations(self):
        got = mod.support_scores([], TASKS["R2"]["gold_facts"])
        self.assertEqual(
            (got.em, got.precision, got.recall, got.f1), (0.0, 0.0, 0.0, 0.0)
        )
        joint = mod.joint_scores(got, got)
        self.assertEqual((joint.em, joint.f1), (0.0, 0.0))

    def test_todo3_lists_and_duplicates_form_a_set(self):
        cited = [[P3150, 2], ["district_2", 1], [P3150, 2]]
        got = mod.support_scores(cited, TASKS["R2"]["gold_facts"])
        self.assertEqual((got.em, got.precision, got.recall), (1.0, 1.0, 1.0))

    def test_todo3_joint_multiplies_both(self):
        joint = mod.joint_scores(*read_scores("R6"))
        self.assertEqual(joint.em, 0.0)
        self.assertAlmostEqual(joint.precision, 1 / 9)
        self.assertAlmostEqual(joint.recall, 1 / 9)
        self.assertAlmostEqual(joint.f1, 1 / 9)
        over = mod.joint_scores(*read_scores("R4"))
        self.assertEqual(over.em, 0.0)
        self.assertAlmostEqual(over.f1, 2 / 3)
        # Joint F1 comes from joint precision and recall, not from the two F1s.
        short = mod.answer_scores("Harborview", "Harborview Office")
        mixed = mod.joint_scores(short, read_scores("R4")[1])
        self.assertAlmostEqual(mixed.precision, 0.5)
        self.assertAlmostEqual(mixed.recall, 0.5)
        self.assertAlmostEqual(mixed.f1, 0.5)


class TestTodo4Diagnose(unittest.TestCase):
    """TODO 4: diagnose_read."""

    def diagnose(self, tid):
        return mod.diagnose_read(TASKS[tid], episode(tid))

    def test_todo4_correct_and_supported(self):
        for tid in ("R1", "R4"):  # R4 cites extra lines but has every gold one
            got = self.diagnose(tid)
            self.assertEqual(got.label, "correct_supported", tid)
            self.assertIsNone(got.first_missing_hop, tid)
            self.assertEqual(got.hallucinated, [], tid)
        with self.assertRaises(ValueError):
            mod.diagnose_read(TASKS["W1"], episode("W1"))

    def test_todo4_shortcut_is_unsupported(self):
        got = self.diagnose("R7")
        self.assertEqual(got.label, "correct_unsupported")
        self.assertEqual(got.first_missing_hop, 1)
        # Opened both pages, but cited only one of the two lines it needs.
        finish = {"action": "finish", "answer": "Harborview Office"}
        finish["evidence"] = [["district_2", 1]]
        record = {"actions": [opened(P3150), opened("district_2"), finish]}
        got = mod.diagnose_read(TASKS["R2"], replay(TASKS["R2"], record))
        self.assertEqual(got.label, "correct_unsupported")
        self.assertIsNone(got.first_missing_hop)

    def test_todo4_citation_of_unopened_page(self):
        got = self.diagnose("R8")
        self.assertEqual(got.hallucinated, [(P4410, 2)])
        self.assertEqual(got.label, "correct_unsupported")
        self.assertEqual(got.first_missing_hop, 2)

    def test_todo4_retrieval_failure(self):
        got = self.diagnose("R6")
        self.assertEqual(got.label, "retrieval_failure")
        self.assertEqual(got.first_missing_hop, 2)

    def test_todo4_reasoning_failure(self):
        got = self.diagnose("R5")
        self.assertEqual(got.label, "reasoning_failure")
        self.assertIsNone(got.first_missing_hop)


class TestIntegrationScorecard(unittest.TestCase):
    """All four TODOs together, over the 13 recorded runs."""

    def test_scorecard_expected_numbers(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            stats = mod.scorecard()
        expected = {
            "read_answer_em": 0.625,
            "read_answer_f1": 0.6667,
            "read_support_em": 0.25,
            "read_support_f1": 0.6042,
            "read_joint_em": 0.25,
            "read_joint_f1": 0.4306,
            "write_completed": 0.6,
            "write_cup": 0.4,
            "write_milestone_credit": 0.8333,
            "write_trajectory_match": 0.4,
            "write_agreement": 0.6,
            "lenient": 0.6154,
            "strict": 0.3077,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key], value, places=4, msg=key)
        self.assertEqual(
            stats["labels"],
            {
                "correct_supported": 3,
                "correct_unsupported": 2,
                "retrieval_failure": 2,
                "reasoning_failure": 1,
            },
        )
        by_hops = {1: (1.0, 1.0), 2: (0.75, 0.25), 3: (1 / 3, 0.0)}
        self.assertEqual(stats["by_hops"], by_hops)
        self.assertEqual(stats["first_missing_hop"], {1: 1, 2: 3})
        self.assertIn("READ answer EM 0.625 | joint EM 0.250", out.getvalue())
        self.assertIn(
            "WRITE completed 0.600 | CuP 0.400 | trajectory match 0.400 | "
            "agreement 0.600",
            out.getvalue(),
        )


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 20 calls in the worst case."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def run_live(self, tid):
        record = run_agent(self.llm, TASKS[tid], max_steps=LIVE_STEPS, cache=False)
        return record, replay(TASKS[tid], record)

    def test_live_read_two_hop(self):
        task = TASKS["R2"]
        read_scores("R2")  # stop before any model call if TODO 2 or 3 is missing

        def trial():
            record, ep = self.run_live("R2")
            answer = mod.answer_scores(ep.answer, task["gold_answer"])
            support = mod.support_scores(observed_evidence(ep), task["gold_facts"])
            detail = (
                f"answer={ep.answer!r} F1={answer.f1:.2f} "
                f"recall={support.recall:.2f} stopped={record['stopped']}"
            )
            print(f"\nR2 live: {detail}")
            # "Eastside Office" also reaches F1 0.5, so the name is checked too.
            named = "harborview" in (ep.answer or "").lower()
            return named and answer.f1 >= 0.5 and support.recall == 1.0, detail

        passes, runs, details = at_least(2, LIVE_READ_RUNS, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_write_cup(self):
        task = TASKS["W1"]
        mod.check_write_outcome(task, episode("W1"))  # fail early, before any call

        def trial():
            record, ep = self.run_live("W1")
            out = mod.check_write_outcome(task, ep)
            detail = (
                f"completed={out.completed} violations={out.violations} "
                f"stopped={record['stopped']}"
            )
            print(f"\nW1 live: {detail}")
            return out.cup_success, detail

        passes, runs, details = at_least(1, LIVE_WRITE_RUNS, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
