"""
Chapter 5.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. TODO 3 uses your TODO 1 code, so finish TODO 1 first.
Layer 2 adds two TestLive tests that make exactly 6 model calls at most. Without
--live, or without any model backend, they are reported as skipped. A skipped test
is not a passed test.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# The path set-up below has to run before the lab and kit imports.
# pylint: disable=wrong-import-position,missing-function-docstring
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

from labkit.testing import live_llm, load_impl  # noqa: E402  # pylint: disable=E0401

import htn_report  # noqa: E402
from htn_core import (  # noqa: E402
    ISSUE_CODES,
    PlanNode,
    ProposalError,
    UnknownTask,
    execute,
    leaves,
    load_tree,
    parse_proposal,
    schedule,
    tree_to_dict,
)
from summit_domain import (  # noqa: E402
    CATERER_CANCELS,
    CENTER_CLOSED,
    DOMAIN,
    Domain,
    Method,
    initial_state,
)

mod = load_impl()

LIVE_CALL_CAP = 6
LIVE_RUNS = 3

P1_STEPS = [
    "book_community_center",
    "schedule_av_crew",
    "confirm_speakers",
    "draft_agenda",
    "open_registration",
    "send_invitations",
    "close_registration",
    "order_catering",
]
P2_STEPS = [
    "setup_virtual_room",
    "confirm_speakers",
    "draft_agenda",
    "open_registration",
    "send_invitations",
    "close_registration",
    "send_access_links",
]
S0_TRACE = [
    "try host_summit/M_in_person",
    "skip secure_venue/M_auditorium: headcount <= 120",
    "try secure_venue/M_rent_hall",
    "try prepare_program/M_standard_program",
    "try run_outreach/M_invite_then_close",
    "skip arrange_catering/M_full_catering: budget >= 1400",
    "skip arrange_catering/M_boxed_lunch: budget >= 900",
    "try secure_venue/M_community_center",
    "try prepare_program/M_standard_program",
    "try run_outreach/M_invite_then_close",
    "try arrange_catering/M_full_catering",
]
GOAL_FACTS = (
    "venue_ready",
    "agenda_final",
    "invites_sent",
    "attendees_registered",
    "attendee_support",
)


def tree(name):
    """One hand-written plan tree from fixtures/."""
    return load_tree(f"fixtures/{name}.json")


def failed_run(failures, state=None):
    """The community-center plan run until the scenario stops it."""
    original = tree("plan_community_center")
    return original, execute(original, DOMAIN, state or initial_state(), failures)


class TestGuided(unittest.TestCase):
    """The provided parts used in We Do. These pass from the start."""

    def test_domain_is_well_formed(self):
        self.assertEqual(len(DOMAIN.operators), 14)
        self.assertEqual(DOMAIN.root, "host_summit")
        for task, methods in DOMAIN.methods.items():
            for method in methods:
                self.assertEqual(method.task, task)
                for sub in method.subtasks:
                    self.assertTrue(sub in DOMAIN.operators or sub in DOMAIN.methods)
                for first, then in method.order:
                    self.assertTrue(0 <= first < then < len(method.subtasks))
        loop = Method("M_loop", "again", (), ("again",), (), "calls itself")
        with self.assertRaises(ValueError):
            Domain({}, {"again": (loop,)}, (), "again")

    def test_search_space(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sizes = htn_report.search_space_report()
        self.assertEqual(
            sizes,
            {"sequences": 121_080_960, "orderings": 40_320, "decompositions": 7},
        )

    def test_schedule(self):
        original = tree("plan_community_center")
        rows, makespan, serial = schedule(original, DOMAIN)
        self.assertEqual((makespan, serial), (13, 18))
        self.assertEqual([row[0] for row in rows], P1_STEPS)
        self.assertEqual(
            [row[2:] for row in rows],
            [(0, 2), (2, 5), (0, 4), (4, 7), (7, 9), (9, 10), (10, 11), (11, 13)],
        )
        rows, makespan, serial = schedule(
            original, DOMAIN, htn_report.SHARED_COORDINATOR
        )
        self.assertEqual((makespan, serial), (15, 18))
        self.assertEqual(
            [row[2:] for row in rows],
            [(0, 2), (2, 5), (2, 6), (6, 9), (9, 11), (11, 12), (12, 13), (13, 15)],
        )

    def test_execute_stops_at_the_failed_step(self):
        state = initial_state()
        result = execute(tree("plan_community_center"), DOMAIN, state, CATERER_CANCELS)
        self.assertEqual(result.done, P1_STEPS[:7])
        self.assertEqual(result.failed_path, (3, 0))
        self.assertEqual(result.state["budget"], 2200)
        self.assertEqual(
            result.reason, "FAILED order_catering: caterer_available=False"
        )
        self.assertEqual(state, initial_state())

    def test_parse_proposal(self):
        reply = 'Sure.\n```json\n{"task": "a", "children": [{"task": "b"}]}\n```'
        self.assertEqual(leaves(parse_proposal(reply)), ["b"])
        deep = {"task": "leaf"}
        for _ in range(6):
            deep = {"task": "group", "children": [deep]}
        wide = {"task": "group", "children": [{"task": "leaf"}] * 40}
        for bad in (
            "I would book the community center first.",
            '[{"task": "a"}]',
            '{"task": 5}',
            '{"task": "a", "method": 2}',
            '{"task": "a", "children": "b"}',
            json.dumps(deep),
            json.dumps(wide),
        ):
            with self.assertRaises(ProposalError):
                parse_proposal(bad)


class TestTodo1Expansions(unittest.TestCase):
    """TODO 1: expansions."""

    def test_todo1_applicable_operator_yields_one_leaf(self):
        state = initial_state()
        found = list(mod.expansions("confirm_speakers", state, DOMAIN))
        self.assertEqual(len(found), 1)
        node, after = found[0]
        self.assertEqual(node, PlanNode("confirm_speakers"))
        self.assertTrue(after["speakers_confirmed"])
        self.assertEqual(state, initial_state())

    def test_todo1_inapplicable_operator_yields_nothing(self):
        state = dict(initial_state(), center_available=False, headcount=200)
        trace = []
        found = mod.expansions("book_community_center", state, DOMAIN, trace)
        self.assertEqual(list(found), [])
        self.assertEqual(
            trace,
            [
                "dead end book_community_center: "
                "center_available == True; headcount <= 150"
            ],
        )

    def test_todo1_unknown_task_raises(self):
        with self.assertRaises(UnknownTask):
            list(mod.expansions("hire_a_band", initial_state(), DOMAIN))

    def test_todo1_first_plan_is_the_community_center(self):
        state = initial_state()
        found = mod.plan(DOMAIN, state)
        self.assertIsNotNone(found)
        self.assertEqual(
            tree_to_dict(found), tree_to_dict(tree("plan_community_center"))
        )
        every = list(mod.expansions("host_summit", state, DOMAIN))
        self.assertEqual([after["budget"] for _, after in every], [800, 1300, 4500])
        self.assertEqual(state, initial_state())

    def test_todo1_backtracks_across_siblings(self):
        trace = []
        mod.plan(DOMAIN, initial_state(), trace)
        self.assertEqual(trace, S0_TRACE)

    def test_todo1_low_budget_goes_virtual(self):
        found = mod.plan(DOMAIN, dict(initial_state(), budget=2000))
        self.assertIsNotNone(found)
        self.assertEqual(found.method, "M_virtual")
        self.assertEqual(leaves(found), P2_STEPS)

    def test_todo1_no_possible_plan_returns_none(self):
        state = dict(initial_state(), budget=2000, video_license=False)
        self.assertIsNone(mod.plan(DOMAIN, state))


class TestTodo2CheckNetwork(unittest.TestCase):
    """TODO 2: check_network."""

    def issues(self, name):
        return mod.check_network(tree(name), DOMAIN, initial_state())

    def test_todo2_valid_plan_passes_and_inputs_are_unchanged(self):
        original, state = tree("plan_community_center"), initial_state()
        self.assertEqual(mod.check_network(original, DOMAIN, state), [])
        self.assertEqual(state, initial_state())
        self.assertEqual(original, tree("plan_community_center"))

    def test_todo2_shared_budget_across_subtrees(self):
        self.assertEqual(
            self.issues("proposal_overbudget"),
            [
                "METHOD_PRECONDITION arrange_catering/M_full_catering: budget >= 1400",
                "PRECONDITION order_catering: budget >= 1400",
            ],
        )

    def test_todo2_inapplicable_method(self):
        self.assertEqual(
            self.issues("proposal_auditorium"),
            [
                "METHOD_PRECONDITION secure_venue/M_auditorium: headcount <= 120",
                "PRECONDITION reserve_auditorium: headcount <= 120",
            ],
        )

    def test_todo2_free_plan_with_gaps_and_an_invented_tool(self):
        self.assertEqual(
            self.issues("proposal_free_flat"),
            [
                "PRECONDITION reserve_auditorium: headcount <= 120",
                "UNEXPANDED prepare_program",
                "PRECONDITION send_invitations: agenda_final == True",
                "PRECONDITION send_invitations: registration_open == True",
                "NO_CAPABILITY book_caterer",
                "PRECONDITION send_access_links: attendees_registered == True",
                "GOAL agenda_final == True",
                "GOAL attendees_registered == True",
            ],
        )

    def test_todo2_duplicate_step(self):
        self.assertEqual(
            self.issues("proposal_duplicate"),
            [
                "DUPLICATE send_invitations",
                "PRECONDITION send_invitations: registration_open == True",
            ],
        )

    def test_todo2_method_errors_and_missing_goals(self):
        self.assertEqual(
            self.issues("proposal_method_errors"),
            [
                "UNKNOWN_METHOD host_summit/M_hybrid",
                "METHOD_MISMATCH secure_venue/M_community_center",
                *[f"GOAL {fact} == True" for fact in GOAL_FACTS],
            ],
        )

    def test_todo2_saved_replies_give_only_known_codes(self):
        saved = os.path.join(HERE, "fixtures", "recorded_proposals.json")
        with open(saved, encoding="utf-8") as handle:
            replies = json.load(handle)["replies"]
        self.assertEqual(
            [item["mode"] for item in replies], ["library", "library", "free", "free"]
        )
        for item in replies:
            node = parse_proposal(item["reply"])
            for issue in mod.check_network(node, DOMAIN, initial_state()):
                self.assertIn(issue.split()[0], ISSUE_CODES)


class TestTodo3Repair(unittest.TestCase):
    """TODO 3: repair."""

    def test_todo3_caterer_repairs_only_the_catering_subtree(self):
        original, result = failed_run(CATERER_CANCELS)
        fixed = mod.repair(original, result, DOMAIN)
        self.assertEqual((fixed.repaired_at, fixed.level), ("arrange_catering", 1))
        self.assertEqual(fixed.new_leaves, ["order_boxed_lunches"])
        self.assertEqual(fixed.tried, ["arrange_catering"])
        finished = execute(original, DOMAIN, initial_state(), {})
        with self.assertRaises(ValueError):
            mod.repair(original, finished, DOMAIN)

    def test_todo3_repaired_plan_is_valid_and_keeps_finished_steps(self):
        original, result = failed_run(CATERER_CANCELS)
        facts = dict(result.state)
        fixed = mod.repair(original, result, DOMAIN)
        self.assertIsNotNone(fixed.plan)
        self.assertEqual(mod.check_network(fixed.plan, DOMAIN, initial_state()), [])
        self.assertEqual(leaves(fixed.plan)[:7], result.done)
        self.assertEqual(original, tree("plan_community_center"))
        self.assertEqual(result.state, facts)

    def test_todo3_venue_failure_escalates_to_the_top(self):
        original, result = failed_run(CENTER_CLOSED)
        fixed = mod.repair(original, result, DOMAIN)
        self.assertEqual(fixed.tried, ["secure_venue", "host_summit"])
        self.assertEqual((fixed.repaired_at, fixed.level), ("host_summit", 0))
        self.assertEqual(fixed.plan.method, "M_virtual")
        self.assertEqual(fixed.new_leaves, P2_STEPS)
        # With $6,000 the hall leaves enough for catering: no need to escalate.
        original, result = failed_run(CENTER_CLOSED, dict(initial_state(), budget=6000))
        fixed = mod.repair(original, result, DOMAIN)
        self.assertEqual((fixed.repaired_at, fixed.level), ("secure_venue", 1))
        self.assertEqual(
            fixed.new_leaves,
            ["request_hall_quote", "book_riverside_hall", "schedule_av_crew"],
        )
        self.assertEqual(leaves(fixed.plan)[3:], P1_STEPS[2:])
        # A free proposal's invented "food" group cannot be re-decomposed.
        free = tree("proposal_duplicate")
        del free.children[2].children[3]
        result = execute(free, DOMAIN, initial_state(), CATERER_CANCELS)
        fixed = mod.repair(free, result, DOMAIN)
        self.assertEqual(fixed.tried, ["food", "host_summit"])
        self.assertEqual(fixed.level, 0)

    def test_todo3_no_valid_repair_returns_no_plan(self):
        state = dict(initial_state(), video_license=False)
        original, result = failed_run(CENTER_CLOSED, state)
        fixed = mod.repair(original, result, DOMAIN)
        self.assertIsNone(fixed.plan)
        self.assertEqual((fixed.repaired_at, fixed.level), (None, None))
        self.assertEqual(fixed.new_leaves, [])
        self.assertEqual(fixed.tried, ["secure_venue", "host_summit"])
        # A remainder that runs but misses the goal is not a repair.
        meal = PlanNode(
            "arrange_catering", "M_full_catering", [PlanNode("order_catering")]
        )
        state = dict(initial_state(), venue_booked=True, attendees_registered=True)
        result = execute(meal, DOMAIN, state, CATERER_CANCELS)
        self.assertIsNone(mod.repair(meal, result, DOMAIN).plan)

    def test_todo3_local_beats_global(self):
        original, result = failed_run(CATERER_CANCELS)
        local = mod.repair(original, result, DOMAIN)
        fresh = mod.replan_from_root(DOMAIN, result.state)
        self.assertIsNotNone(fresh)
        self.assertEqual(
            [step for step in leaves(fresh) if step in result.done], P1_STEPS[2:7]
        )
        self.assertEqual([s for s in local.new_leaves if s in result.done], [])


class CountingLLM:
    """A hard cap on live calls, and a record of any call that gave nothing."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0
        self.failed = []

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            self.failed.append("call cap reached")
            raise AssertionError(f"Layer 2 is limited to {self.cap} model calls")
        self.calls += 1
        try:
            reply = self.llm.generate(prompt, **kwargs)
        except Exception as exc:
            self.failed.append(type(exc).__name__)
            raise
        if not reply.strip():
            self.failed.append("empty reply")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache. Every assertion is about your code."""

    llm = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=12)
        if llm is not None:
            cls.llm = CountingLLM(llm, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        # An unfinished TODO stops the test here, before any model call.
        mod.check_network(tree("plan_community_center"), DOMAIN, initial_state())
        mod.plan(DOMAIN, initial_state())

    def assert_runs_to_goal(self, node):
        result = execute(node, DOMAIN, initial_state(), {})
        self.assertIsNone(result.failed_path, result.reason)
        self.assertEqual(DOMAIN.unmet_conds(DOMAIN.goal, result.state), [])

    def test_live_library_proposals_validated_soundly(self):
        parsed = accepted = 0
        for _ in range(LIVE_RUNS):
            node, _, _ = mod.propose_plan(
                self.llm, DOMAIN, initial_state(), "library", cache=False
            )
            self.assertEqual(self.llm.failed, [], "a model call failed or was empty")
            if node is None:
                continue
            parsed += 1
            issues = mod.check_network(node, DOMAIN, initial_state())
            for issue in issues:
                self.assertIn(issue.split()[0], ISSUE_CODES)
            if not issues:
                accepted += 1
                self.assert_runs_to_goal(node)
        print(f"\nlibrary proposals: {parsed} parsed, {accepted} accepted of 3")
        self.assertGreaterEqual(parsed, 1, "no reply was a plan, so nothing was tested")

    def test_live_guard_always_returns_valid_plan(self):
        sources = []
        for _ in range(LIVE_RUNS):
            guard = mod.guarded_plan(self.llm, DOMAIN, initial_state(), "free")
            self.assertEqual(self.llm.failed, [], "a model call failed or was empty")
            self.assertIsNotNone(guard.plan)
            self.assertEqual(mod.check_network(guard.plan, DOMAIN, initial_state()), [])
            self.assert_runs_to_goal(guard.plan)
            sources.append(guard.source)
        print(f"\nfree-mode plan sources: {sources}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
