"""
Chapter 5.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The three TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks, so a FAIL or ERROR
line tells you which TODO to revisit. Layer 2 adds one TestLive test that makes
at most 3 model calls. Without --live, or without any model backend, it is
reported as skipped. A skipped test is not a passed test.

Expansion counts are exact. They depend on the heap key
(g + w*h, h, insertion number) and on visiting neighbors in dict order.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# The path set-up below has to run before the lab and kit imports.
# pylint: disable=wrong-import-position,missing-function-docstring
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

from labkit.testing import (  # noqa: E402  # pylint: disable=import-error
    at_least,
    live_llm,
    load_impl,
)

# isort: split
import town  # noqa: E402

mod = load_impl()

START, GOAL = town.START, town.GOAL
OPTIMAL = "A1-A2-A3-B3-C3-D3-E3-F3-F4-F5-F6-G6-H6"
SOUTH = "A1-B1-C1-D1-E1-F1-F2-F3-G3-H3-H4-H5-H6"
MODEL_ROUTE = "A1-B1-B2-B3-C3-D3-E3-F3-F4-F5-F6-G6-H6"
TRIGGERED_ROUTE = "A1-A2-A3-B3-C3-D3-D4-E4-E5-F5-G5-H5-H6"
REPAIR_ROUTE = "A1-A2-A3-B3-C3-D3-D2-E2-E3-F3-G3-H3-H4-H5-H6"
KEY_HINT = "check the heap key (g + w*h, h, insertion number) and neighbor order"
LIVE_TRIALS = 3  # one model call each: the live worst case is 3 calls
LIVE_MIN_ESTIMATES = 24  # fewer usable values and a trial checks nothing


def fast_lane():
    return town.manhattan_minutes(GOAL, 1)


def rule_of_thumb():
    return town.manhattan_minutes(GOAL, 2)


def placeholder_table():
    reply_file = os.path.join(HERE, "fixtures", "llm_heuristic_reply.txt")
    with open(reply_file, encoding="utf-8") as handle:
        return mod.parse_heuristic_reply(handle.read(), town.build_town())


def model_heuristic():
    return mod.table_heuristic(placeholder_table()[0], fast_lane())


def search(h, w=1.0):
    return mod.astar(town.build_town(), START, GOAL, h, w)


def audit(h, sample=None):
    return mod.audit_heuristic(h, town.build_town(), GOAL, sample)


def trip(events=town.EVENTS, world=None, **options):
    world = town.build_world() if world is None else world
    return mod.drive(world, town.build_town(), START, GOAL, events, **options)


def replans(log):
    return [(r.step, r.at, r.reason, r.expanded) for r in log.replans]


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_town_shape(self):
        belief, world = town.build_town(), town.build_world()
        self.assertEqual(len(belief), 48)
        self.assertEqual(sum(len(v) for v in belief.values()) // 2, 78)
        self.assertEqual(belief["G3"]["H3"], 1)
        self.assertNotIn("D2", belief["C2"])  # the river
        self.assertIn("F4", belief["E4"])
        self.assertNotIn("F4", world["E4"])  # the locked gate

    def test_ucs_baseline(self):
        found = mod.uniform_cost_search(town.build_town(), START, GOAL)
        self.assertAlmostEqual(found.cost, 16, places=6)
        self.assertEqual(found.expanded, 47)
        self.assertEqual("-".join(found.path), OPTIMAL)

    def test_parse_fixture_reply(self):
        table, issues = placeholder_table()
        self.assertEqual(len(table), 45)
        self.assertEqual(table["A3"], 13.0)
        self.assertEqual(
            issues,
            ["A6: missing", "B6: missing", "C5: not a number ('about 8')"],
        )


class TestTodo1Astar(unittest.TestCase):
    """TODO 1: astar."""

    def test_todo1_chapter_grid(self):
        informed = mod.astar(
            town.CHAPTER_GRID, "r0c0", "r3c3", town.chapter_manhattan("r3c3")
        )
        self.assertEqual("-".join(informed.path), "r0c0-r0c1-r0c2-r0c3-r1c3-r2c3-r3c3")
        self.assertEqual((informed.cost, informed.expanded), (6, 6), KEY_HINT)
        blind = mod.astar(town.CHAPTER_GRID, "r0c0", "r3c3", lambda node: 0)
        self.assertEqual((blind.cost, blind.expanded), (6, 12), KEY_HINT)

    def test_todo1_town_fast_lane(self):
        found = search(fast_lane())
        self.assertEqual("-".join(found.path), OPTIMAL)
        self.assertAlmostEqual(found.cost, 16, places=6)
        self.assertEqual((found.expanded, found.reopened), (27, 0), KEY_HINT)
        self.assertEqual(len(found.order), 27)
        self.assertEqual(found.order[0], START)
        self.assertNotIn(GOAL, found.order)  # the goal pop is not an expansion
        self.assertEqual(search(lambda node: 0).expanded, 47, KEY_HINT)

    def test_todo1_weighted(self):
        mild, strong = search(fast_lane(), 1.5), search(fast_lane(), 2)
        self.assertEqual((mild.cost, mild.expanded), (16, 18), KEY_HINT)
        self.assertEqual((strong.cost, strong.expanded), (20, 12), KEY_HINT)
        self.assertEqual("-".join(strong.path), SOUTH)
        self.assertLessEqual(mild.cost, 1.5 * 16)
        self.assertLessEqual(strong.cost, 2 * 16)

    def test_todo1_rule_of_thumb(self):
        found = search(rule_of_thumb())
        self.assertEqual((found.cost, found.expanded), (20, 12), KEY_HINT)
        self.assertEqual("-".join(found.path), SOUTH)

    def test_todo1_reopens_inconsistent(self):
        found = mod.astar(town.REOPEN_GRAPH, "S", "G", town.REOPEN_H.__getitem__)
        self.assertEqual(found.cost, 5, "a cheaper way to a closed node counts")
        self.assertEqual(found.path, ["S", "A", "C", "G"])
        self.assertEqual(found.order, ["S", "B", "C", "A", "C"])
        self.assertEqual((found.expanded, found.reopened), (5, 1))

    def test_todo1_edge_cases(self):
        graph = {"X": {"Y": 1}, "Y": {"X": 1}, "Z": {}}
        here = mod.astar(graph, "X", "X", lambda node: 0)
        self.assertEqual((here.path, here.cost, here.expanded), (["X"], 0, 0))
        cut_off = mod.astar(graph, "X", "Z", lambda node: 0)
        self.assertIsNone(cut_off.path)
        self.assertEqual(cut_off.cost, math.inf)
        self.assertEqual(cut_off.expanded, 2)
        for args in (("X", "Y", 0.5), ("Q", "Y", 1), ("X", "Q", 1)):
            with self.assertRaises(ValueError):
                mod.astar(graph, args[0], args[1], lambda node: 0, args[2])


class TestTodo2Audit(unittest.TestCase):
    """TODO 2: audit_heuristic and choose_heuristic."""

    def test_todo2_fast_lane_clean(self):
        result = audit(fast_lane())
        self.assertEqual(result.overestimates, [])
        self.assertEqual(result.inconsistent_edges, [])
        self.assertTrue(result.admissible_on_sample)
        self.assertTrue(result.consistent)
        self.assertLessEqual(result.max_ratio, 1.0)
        self.assertEqual(audit(fast_lane(), [GOAL]).max_ratio, 0.0)
        graph = {"X": {"Y": 1}, "Y": {"X": 1}, "Z": {}}
        lonely = mod.audit_heuristic({"X": 1, "Y": 0, "Z": 9}.__getitem__, graph, "Y")
        self.assertEqual(lonely.overestimates, [], "skip nodes with no route")

    def test_todo2_placeholder_table(self):
        result = audit(model_heuristic())
        self.assertEqual(result.overestimates, [("A3", 13.0, 12.0)])
        self.assertEqual(
            result.inconsistent_edges,
            [
                ("A3", "B3"),
                ("A5", "A6"),
                ("B5", "B6"),
                ("B5", "C5"),
                ("C4", "C5"),
                ("E3", "F3"),
                ("F2", "F3"),
            ],
        )
        self.assertFalse(result.admissible_on_sample)
        self.assertFalse(result.consistent)
        self.assertAlmostEqual(result.max_ratio, 13 / 12, places=6)

    def test_todo2_rule_of_thumb(self):
        result = audit(rule_of_thumb())
        self.assertEqual(len(result.overestimates), 30)
        self.assertEqual(result.overestimates, sorted(result.overestimates))
        self.assertEqual(result.overestimates[0], ("A1", 24, 16))
        self.assertEqual(len(result.inconsistent_edges), 12)
        self.assertAlmostEqual(result.max_ratio, 20 / 12, places=6)

    def test_todo2_sample_cannot_prove_admissible(self):
        spot = audit(model_heuristic(), ["A1", "B1", "C1", "D1"])
        self.assertTrue(spot.admissible_on_sample)
        self.assertEqual(spot.overestimates, [])
        self.assertFalse(spot.consistent, "edges are checked over the whole graph")
        self.assertFalse(audit(model_heuristic()).admissible_on_sample)

    def test_todo2_choose_returns_the_function_itself(self):
        safe, guess = fast_lane(), model_heuristic()
        self.assertIs(mod.choose_heuristic(guess, safe, audit(guess)), safe)
        self.assertIs(mod.choose_heuristic(safe, guess, audit(safe)), safe)
        # admissible but not consistent is still safe to use (A* reopens)
        bumpy = town.REOPEN_H.__getitem__
        verdict = mod.audit_heuristic(bumpy, town.REOPEN_GRAPH, "G")
        self.assertTrue(verdict.admissible_on_sample)
        self.assertFalse(verdict.consistent)
        self.assertIs(mod.choose_heuristic(bumpy, safe, verdict), bumpy)
        unguarded = search(guess)
        self.assertEqual((unguarded.cost, unguarded.expanded), (17, 18), KEY_HINT)
        self.assertEqual("-".join(unguarded.path), MODEL_ROUTE)
        chosen = mod.choose_heuristic(guess, safe, audit(guess))
        self.assertAlmostEqual(search(chosen).cost, 16, places=6)


class TestTodo3Trigger(unittest.TestCase):
    """TODO 3: check_trigger."""

    PLAN = ["C3", "D3", "D4", "E4"]

    def reason(self, event, tolerance=0.25, belief=None):
        belief = town.build_town() if belief is None else belief
        return mod.check_trigger(event, list(self.PLAN), belief, GOAL, tolerance)

    def test_todo3_close_off_plan_ignored(self):
        self.assertIsNone(self.reason(town.Event(1, "close", ("A5", "A6"))))
        # both ends are on the plan, but not next to each other
        self.assertIsNone(self.reason(town.Event(1, "close", ("C3", "D4"))))

    def test_todo3_close_on_plan_either_direction(self):
        for edge in (("D3", "D4"), ("D4", "D3")):
            self.assertEqual(self.reason(town.Event(1, "close", edge)), "plan_blocked")

    def test_todo3_cost_noise_tolerance(self):
        for new_cost in (2.4, 1.6):  # 20% slower, 20% faster
            event = town.Event(1, "cost", ("D3", "D4"), new_cost=new_cost)
            self.assertIsNone(self.reason(event, 0.25))
            self.assertEqual(self.reason(event, 0.10), "cost_change")

    def test_todo3_cost_off_plan_or_already_closed(self):
        far = town.Event(1, "cost", ("G6", "H6"), new_cost=6)
        self.assertIsNone(self.reason(far))
        closed = town.build_town()
        town.apply_event(closed, town.Event(1, "close", ("D3", "D4")))
        slow = town.Event(1, "cost", ("D3", "D4"), new_cost=9)
        self.assertIsNone(self.reason(slow, belief=closed))

    def test_todo3_goal_unknown_kind_and_inputs(self):
        self.assertEqual(
            self.reason(town.Event(1, "goal", new_goal="E6")), "goal_changed"
        )
        self.assertIsNone(self.reason(town.Event(1, "goal", new_goal=GOAL)))
        with self.assertRaises(ValueError):
            self.reason(town.Event(1, "flood", ("D3", "D4")))
        belief, plan = town.build_town(), list(self.PLAN)
        for event in (
            town.Event(1, "close", ("D3", "D4")),
            town.Event(1, "cost", ("D3", "D4"), new_cost=6),
        ):
            mod.check_trigger(event, plan, belief, GOAL)
        self.assertEqual(belief, town.build_town())
        self.assertEqual(plan, self.PLAN)


class TestTodo4Drive(unittest.TestCase):
    """TODO 4: drive."""

    def test_todo4_no_events(self):
        log = trip([], world=town.build_town())
        self.assertEqual((log.status, log.steps, log.failures), ("arrived", 12, 0))
        self.assertAlmostEqual(log.minutes, 16, places=6)
        self.assertEqual(log.expansions, 27, "count the first plan too")
        self.assertEqual("-".join(log.route), OPTIMAL)
        self.assertEqual((log.replans, log.news), ([], []))

    def test_todo4_triggered_full(self):
        log = trip()
        self.assertEqual((log.status, log.steps, log.failures), ("arrived", 12, 1))
        self.assertAlmostEqual(log.minutes, 21.4, places=6)
        self.assertEqual("-".join(log.route), TRIGGERED_ROUTE)
        self.assertEqual(
            replans(log),
            [
                (3, "B3", "plan_blocked", 28),
                (7, "E4", "action_failed", 13),
                (9, "F5", "cost_change", 6),
            ],
        )
        self.assertEqual(log.expansions, 74)
        self.assertEqual(
            log.news,
            [
                (1, "Tree down on Elm Ln", "ignored"),
                (3, "Water-main break, Harbor Ave closed", "plan_blocked"),
                (4, "Slow school bus (+20%)", "ignored"),
                (9, "Road crew flagging near station", "cost_change"),
            ],
        )

    def test_todo4_never_gets_stuck(self):
        log = trip(policy="never")
        self.assertEqual((log.status, log.route[-1]), ("stuck", "D3"))
        self.assertAlmostEqual(log.minutes, 7, places=6)
        self.assertEqual((log.steps, log.failures, log.expansions), (5, 1, 27))
        self.assertEqual(log.replans, [])

    def test_todo4_every_step(self):
        log = trip(policy="every_step")
        self.assertEqual((log.status, log.failures), ("arrived", 1))
        self.assertAlmostEqual(log.minutes, 21.4, places=6)
        self.assertEqual(log.expansions, 208)
        reasons = [r.reason for r in log.replans]
        self.assertEqual(reasons.count("every_step"), 11)
        self.assertIn((7, "E4", "action_failed", 13), replans(log))
        self.assertEqual("-".join(log.route), TRIGGERED_ROUTE)

    def test_todo4_repair(self):
        log = trip(strategy="repair")
        self.assertEqual((log.status, log.steps, log.failures), ("arrived", 14, 0))
        self.assertAlmostEqual(log.minutes, 22, places=6)
        self.assertEqual("-".join(log.route), REPAIR_ROUTE)
        self.assertEqual(
            replans(log), [(3, "B3", "plan_blocked", 12), (9, "F3", "cost_change", 13)]
        )
        self.assertEqual(log.expansions, 52)
        # a closure and a new destination in the same news bulletin
        both = [
            town.Event(3, "close", ("D3", "E3")),
            town.Event(3, "goal", new_goal="E6"),
        ]
        moved = trip(both, world=town.build_town(), strategy="repair")
        self.assertEqual((moved.status, moved.route[-1]), ("arrived", "E6"))
        self.assertEqual(
            replans(moved), [(3, "B3", "plan_blocked", 19)], "the first reason wins"
        )

    def test_todo4_goal_change(self):
        news = [town.Event(2, "goal", new_goal="E6", note="Call moved to E6")]
        log = trip(news, world=town.build_town())
        self.assertEqual((log.status, log.route[-1]), ("arrived", "E6"))
        self.assertAlmostEqual(log.minutes, 14, places=6)
        self.assertEqual((log.steps, log.expansions), (9, 46))
        self.assertEqual(replans(log), [(2, "A3", "goal_changed", 19)])
        blind = trip(news, world=town.build_town(), policy="never")
        self.assertEqual((blind.status, blind.route[-1]), ("wrong_goal", GOAL))
        here = [town.Event(2, "goal", new_goal="A3")]
        done = trip(here, world=town.build_town())
        self.assertEqual((done.status, done.steps), ("arrived", 2))

    def test_todo4_inputs_unmutated_and_limits(self):
        world, belief, events = town.build_world(), town.build_town(), list(town.EVENTS)
        mod.drive(world, belief, START, GOAL, events)
        self.assertEqual(world, town.build_world(), "deep-copy the world")
        self.assertEqual(belief, town.build_town(), "deep-copy the belief map")
        self.assertEqual(events, list(town.EVENTS))
        short = trip([], max_steps=3)
        self.assertEqual((short.status, short.steps), ("max_steps", 3))
        cut = [
            town.Event(1, "close", edge)
            for edge in (("A2", "A3"), ("A2", "B2"), ("A1", "A2"))
        ]
        trapped = trip(cut)
        self.assertEqual((trapped.status, trapped.route[-1]), ("no_route", "A2"))
        for bad in ({"policy": "sometimes"}, {"strategy": "patch"}):
            with self.assertRaises(ValueError):
                trip(**bad)


class TestLive(unittest.TestCase):
    """Layer 2: your guard on real model replies, at most 3 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=6)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def guard_trial(self, reply):
        """(passed, problems) for one model reply put through your code."""
        table, _ = mod.parse_heuristic_reply(reply, town.build_town())
        if len(table) < LIVE_MIN_ESTIMATES:
            why = f"only {len(table)} usable estimates; reply starts {reply[:80]!r}"
            return False, why
        safe = fast_lane()
        candidate = mod.table_heuristic(table, safe)
        result = audit(candidate)
        exact = town.dijkstra(town.build_town(), GOAL)
        over = sorted(
            (node, candidate(node), true)
            for node, true in exact.items()
            if candidate(node) > true + 1e-9
        )
        chosen = mod.choose_heuristic(candidate, safe, result)
        raw, guarded = search(candidate).cost, search(chosen).cost
        print(
            f"\n  live reply: {len(table)} of 48 estimates, {len(over)} "
            f"overestimates; route {raw:g} min with the raw table, "
            f"{guarded:g} min behind your guard"
        )
        problems = []
        if result.overestimates != over:
            problems.append("your audit's overestimates differ from a recount")
        if chosen is not (safe if over else candidate):
            problems.append("choose_heuristic picked the wrong one")
        if abs(guarded - 16) > 1e-6:
            problems.append(f"guarded route takes {guarded:g} minutes, not 16")
        return not problems, problems

    def test_live_guard_keeps_route_optimal(self):
        # An unfinished TODO stops here, before any model call is spent.
        search(mod.choose_heuristic(fast_lane(), fast_lane(), audit(fast_lane())))

        def trial():
            prompt = mod.build_heuristic_prompt(GOAL)
            return self.guard_trial(self.llm.generate(prompt, cache=False))

        passes, runs, details = at_least(LIVE_TRIALS, LIVE_TRIALS, trial)
        self.assertEqual(passes, LIVE_TRIALS, f"{passes} of {runs} trials: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
