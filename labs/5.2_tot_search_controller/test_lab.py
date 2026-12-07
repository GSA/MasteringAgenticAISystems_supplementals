"""
Chapter 5.2 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The eight TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that make at most 15
model calls (hard limit 20). Without --live, or without any model backend, they
are reported as skipped. A skipped test is not a passed test.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# The path set-up below has to run before the lab and kit imports.
# pylint: disable=wrong-import-position,missing-function-docstring
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import game24 as game  # noqa: E402
import tot_parts as parts  # noqa: E402
from labkit import usage  # noqa: E402  # pylint: disable=import-error
from labkit.testing import (  # noqa: E402  # pylint: disable=import-error
    ScriptedLLM,
    live_llm,
    load_impl,
)

mod = load_impl()

LIVE_CALL_CAP = 20
WORKED = (4, 9, 10, 13)
CHAPTER_PATH = ("13 - 9 = 4", "10 - 4 = 6", "4 * 6 = 24")
RESCUE_PATH = ("2 * 5 = 10", "10 - 7 = 3", "3 * 8 = 24")


def fixture(name):
    """One hand-written reply file."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


def chapter_parts(extra_root_thoughts=()):
    """The chapter's proposals and ratings."""
    table = dict(game.CHAPTER_PROPOSALS)
    table["4 9 10 13"] = table["4 9 10 13"] + list(extra_root_thoughts)
    proposer = parts.ScriptedProposer(table, fallback=parts.AllMovesProposer())
    return proposer, parts.ValueEvaluator(game.chapter_label)


def hasty_parts():
    """Every legal step, rated by the hasty rater."""
    return parts.AllMovesProposer(), parts.ValueEvaluator(game.hasty_label)


def bfs(nums, breadth, budget=None, max_depth=3, prune_below=1.0, made=None):
    proposer, evaluator = made or hasty_parts()
    return mod.bfs_search(
        game.make_root(nums),
        proposer,
        evaluator,
        breadth,
        max_depth,
        parts.CallMeter(budget),
        prune_below=prune_below,
    )


def dfs(nums, threshold=1.0, budget=None, max_depth=3, made=None):
    """Run the learner's depth-first search: (result, evaluator)."""
    proposer, evaluator = made or hasty_parts()
    result = mod.dfs_search(
        game.make_root(nums),
        proposer,
        evaluator,
        max_depth,
        parts.CallMeter(budget),
        threshold=threshold,
    )
    return result, evaluator


class TestGuided(unittest.TestCase):
    """The provided parts used in We Do. These pass from the start."""

    def test_apply_thought_checks_every_step(self):
        state = game.make_root((4, 4, 10))
        child = game.apply_thought(state, "10 / 4 = 2.5")
        self.assertEqual(child.nums, game.make_root((2.5, 4)).nums)
        self.assertEqual(child.steps, ("10 / 4 = (5/2)",))
        for thought, reason in (
            ("10 + 4 = 15", "wrong arithmetic"),
            ("9 + 4 = 13", "not one of the available"),
            ("4 - 10 = -6", "negative"),
            ("4 / 1/0 = 4", "not a number"),
            ("add them up", "no step"),
        ):
            with self.assertRaisesRegex(game.IllegalThought, reason):
                game.apply_thought(state, thought)

    def test_tree_size(self):
        self.assertEqual(len(game.legal_thoughts(game.make_root(WORKED))), 30)
        found, generated = game.brute_force(WORKED)
        self.assertEqual(generated, 522)
        self.assertTrue(game.verify_path(WORKED, found.steps))
        self.assertFalse(game.verify_path(WORKED, found.steps[:2]))

    def test_greedy_replays_the_chapter(self):
        proposer, evaluator = chapter_parts()
        result = parts.greedy_search(
            game.make_root(WORKED), proposer, evaluator, 3, parts.CallMeter()
        )
        self.assertEqual(result.stopped, "found")
        self.assertEqual(result.calls, {"propose": 3, "evaluate": 9})
        self.assertEqual(
            (result.generated, result.duplicates, result.pruned), (10, 1, 4)
        )
        self.assertEqual(result.solution.steps, CHAPTER_PATH)

    def test_call_meter_stops_before_the_budget(self):
        meter = parts.CallMeter(3)
        for _ in range(3):
            meter.charge("propose")
        with self.assertRaises(parts.BudgetExhausted):
            meter.charge("evaluate")
        self.assertEqual(meter.total, 3)

    def test_llm_proposer_keeps_matching_lines_only(self):
        llm = ScriptedLLM([fixture("propose_reply.json")["reply"]])
        proposer = parts.LLMProposer(llm, k=3)
        meter = parts.CallMeter()
        thoughts = proposer.propose(game.make_root(game.LIVE_PUZZLE), meter)
        self.assertEqual(thoughts, ["4 - 2 = 2", "4 * 6 = 28", "6 + 9 = 15"])
        self.assertEqual((meter.total, proposer.returned), (1, 3))

    def test_llm_value_reads_the_rating_word(self):
        replies = fixture("value_replies.json")["replies"]
        value = parts.LLMValue(ScriptedLLM(replies))
        state = game.make_root((4, 4, 10))
        labels = [value(state) for _ in replies]
        self.assertEqual(labels, ["sure", "impossible", "maybe", "maybe"])
        self.assertEqual(value.unparsed, 1)

    def test_llm_vote_reads_the_best_line(self):
        llm = ScriptedLLM([fixture("vote_reply.json")["reply"], "Best: 9"])
        pick = parts.llm_vote_pick(llm)
        states = [game.make_root((4, 4, 10)), game.make_root((3, 4, 9))]
        self.assertEqual(pick(states), 1)
        with self.assertRaises(ValueError):
            pick(states)

    def test_expressions_are_checked_not_run(self):
        nums = game.LIVE_PUZZLE
        self.assertTrue(game.check_expression("(4 - 2) * 9 + 6", nums))
        for bad in ("4*6", "(4 - 2) * 9 + 7", "__import__('os')", "2**4+9-6/6"):
            self.assertFalse(game.check_expression(bad, nums), bad)
        reply = fixture("single_pass_reply.json")["reply"]
        llm = ScriptedLLM([reply, "Answer:\n**(4 - 2) * 9 + 6 = 24**"])
        self.assertEqual(mod.single_pass(llm, nums), (True, "(4 - 2) * 9 + 6"))
        self.assertEqual(mod.single_pass(llm, nums), (True, "(4 - 2) * 9 + 6"))
        for reply, right in (
            ("$(4 - 2) \\times 9 + 6$", True),
            ("(4 - 2) x 9 + 6 = 24.", True),
            ("I could not find one.", False),
        ):
            self.assertEqual(mod.single_pass(ScriptedLLM([reply]), nums)[0], right)


class TestTodo1Bfs(unittest.TestCase):
    """TODO 1: bfs_search."""

    def check_chapter(self, result, illegal=0):
        self.assertEqual(result.stopped, "found")
        self.assertEqual(result.calls, {"propose": 5, "evaluate": 14})
        self.assertEqual(
            (result.generated, result.duplicates, result.pruned, result.illegal),
            (15, 2, 8, illegal),
        )
        self.assertEqual(result.solution.steps, CHAPTER_PATH)

    def test_todo1_chapter_replay_b3(self):
        self.check_chapter(bfs(WORKED, 3, made=chapter_parts()))

    def test_todo1_b1_equals_greedy(self):
        for nums in game.PUZZLES:
            proposer, evaluator = hasty_parts()
            greedy = parts.greedy_search(
                game.make_root(nums), proposer, evaluator, 3, parts.CallMeter()
            )
            self.assertEqual(bfs(nums, 1), greedy, nums)

    def test_todo1_breadth_rescues(self):
        narrow = bfs((2, 5, 7, 8), 1)
        self.assertEqual((narrow.stopped, narrow.total_calls), ("exhausted", 42))
        wide = bfs((2, 5, 7, 8), 3)
        self.assertEqual((wide.stopped, wide.total_calls), ("found", 74))
        self.assertEqual(wide.solution.steps, RESCUE_PATH)

    def test_todo1_proves_unsolvable(self):
        result = bfs((1, 1, 1, 1), 3)
        self.assertEqual((result.stopped, result.total_calls), ("exhausted", 4))
        self.assertEqual((result.pruned, result.duplicates), (3, 21))
        self.assertIsNone(result.solution)
        unpruned = bfs((1, 1, 1, 1), 3, prune_below=None)
        self.assertEqual((unpruned.pruned, unpruned.total_calls), (0, 18))
        shallow = bfs(WORKED, 3, max_depth=1)
        self.assertEqual((shallow.stopped, shallow.total_calls), ("max_depth", 31))

    def test_todo1_budget(self):
        for budget, stopped in ((10, "budget"), (18, "budget"), (19, "found")):
            result = bfs(WORKED, 3, budget=budget, made=chapter_parts())
            self.assertEqual((result.stopped, result.total_calls), (stopped, budget))

    def test_todo1_illegal_counted(self):
        made = chapter_parts(("10 + 4 = 15", "4 - 10 = -6"))
        self.check_chapter(bfs(WORKED, 3, made=made), illegal=2)


class TestTodo2Dfs(unittest.TestCase):
    """TODO 2: dfs_search."""

    def test_todo2_chapter_replay(self):
        result, _ = dfs(WORKED, made=chapter_parts())
        self.assertEqual((result.stopped, result.total_calls), ("found", 12))
        self.assertEqual((result.pruned, result.backtracks), (4, 0))
        self.assertEqual(result.solution.steps, CHAPTER_PATH)

    def test_todo2_backtracks_to_a_solution(self):
        result, _ = dfs((2, 5, 7, 8))
        self.assertEqual((result.stopped, result.total_calls), ("found", 60))
        self.assertEqual((result.backtracks, result.pruned), (3, 33))
        self.assertEqual(result.solution.steps, RESCUE_PATH)

    def test_todo2_threshold_trades_cost_for_recall(self):
        strict, rated = dfs((3, 3, 8, 8), threshold=1.0)
        self.assertEqual((strict.stopped, strict.total_calls), ("exhausted", 95))
        self.assertEqual((strict.pruned, rated.hits), (60, 16))
        loose, rated = dfs((3, 3, 8, 8), threshold=0.0)
        self.assertEqual((loose.stopped, loose.total_calls), ("found", 97))
        self.assertEqual((loose.backtracks, rated.hits), (39, 6))
        self.assertTrue(game.verify_path((3, 3, 8, 8), loose.solution.steps))

    def test_todo2_proves_unsolvable(self):
        result, rated = dfs((1, 1, 1, 1), threshold=0.0)
        self.assertEqual((result.stopped, result.total_calls), ("exhausted", 28))
        self.assertEqual((result.backtracks, rated.hits), (16, 5))
        shallow, _ = dfs(WORKED, max_depth=1)
        self.assertEqual((shallow.stopped, shallow.expanded), ("exhausted", 1))

    def test_todo2_budget(self):
        result, _ = dfs((3, 3, 8, 8), threshold=0.0, budget=50)
        self.assertEqual(result.stopped, "budget")
        self.assertEqual(result.calls, {"propose": 19, "evaluate": 31})
        self.assertIsNone(result.solution)


def depth1_states():
    """The distinct states one step from the worked example."""
    root = game.make_root(WORKED)
    children = [game.apply_thought(root, t) for t in game.legal_thoughts(root)]
    return list({c.key: c for c in children}.values())


class TestTodo3Calibration(unittest.TestCase):
    """TODO 3: calibration_report."""

    def check(self, report, counts, solvable, false_prune, wasted_keep):
        names = ("sure", "maybe", "impossible")
        self.assertEqual(report["n"], sum(counts))
        self.assertEqual(report["counts"], dict(zip(names, counts)))
        self.assertEqual(report["solvable"], dict(zip(names, solvable)))
        self.assertAlmostEqual(report["false_prune_rate"], false_prune)
        self.assertAlmostEqual(report["wasted_keep_rate"], wasted_keep)

    def test_todo3_chapter_rows(self):
        rated = [(game.make_root(n), label) for n, label in game.CHAPTER_ROWS]
        self.check(mod.calibration_report(rated), (3, 4, 7), (3, 1, 0), 0.0, 3 / 7)

    def test_todo3_hasty_rater(self):
        rated = [(s, game.hasty_label(s)) for s in depth1_states()]
        self.check(
            mod.calibration_report(rated), (3, 13, 14), (3, 0, 1), 1 / 14, 13 / 16
        )

    def test_todo3_oracle_and_empty_denominators(self):
        rated = [(s, game.oracle_label(s)) for s in depth1_states()]
        self.check(mod.calibration_report(rated), (4, 0, 26), (4, 0, 0), 0.0, 0.0)
        all_sure = [(s, "sure") for s in depth1_states()]
        self.assertIsNone(mod.calibration_report(all_sure)["false_prune_rate"])
        empty = mod.calibration_report([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["wasted_keep_rate"])

    def test_todo3_labels_are_cleaned_or_rejected(self):
        state = game.make_root((4, 6))
        report = mod.calibration_report([(state, " Sure ")])
        self.assertEqual(report["counts"]["sure"], 1)
        with self.assertRaises(ValueError):
            mod.calibration_report([(state, "likely")])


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
    """Layer 2: a real model, no cache. Finding a solution is not required."""

    llm = None
    result = None
    evaluator = None
    proposer = None
    spent = 0
    unfinished = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if llm is None:
            return
        cls.llm = CountingLLM(llm, LIVE_CALL_CAP)
        before = usage["calls"] + usage["cache_hits"]
        try:
            run = mod.live_tot(cls.llm, cache=False)
        except NotImplementedError as exc:
            cls.unfinished = exc  # raised before any model call
            return
        cls.result, cls.evaluator, cls.proposer = run
        cls.spent = usage["calls"] + usage["cache_hits"] - before
        steps = cls.result.solution.steps if cls.result.solution else "no solution"
        print(
            f"\nlive ToT: {cls.result.stopped}, {cls.result.total_calls} calls, "
            f"{steps}"
        )

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def check_live_run(self):
        """The shared run exists and every one of its calls returned text."""
        if self.unfinished is not None:
            raise self.unfinished
        self.assertEqual(self.llm.failed, [], "a model call failed or was empty")

    def test_live_call_accounting(self):
        self.check_live_run()
        total = self.result.total_calls
        self.assertGreaterEqual(total, 1, "the search made no call")
        self.assertLessEqual(total, 14)
        self.assertEqual(total, self.spent)

    def test_live_controller_safety(self):
        self.check_live_run()
        result, evaluator, proposer = self.result, self.evaluator, self.proposer
        self.assertGreaterEqual(result.generated, 1, "no proposed step was legal")
        seen = result.generated + result.illegal + result.duplicates
        if result.solution is None:
            self.assertEqual(seen, proposer.returned)
        else:
            self.assertLessEqual(seen, proposer.returned)
            self.assertTrue(
                game.verify_path(game.LIVE_PUZZLE, result.solution.steps),
                result.solution.steps,
            )
        rated = result.calls["evaluate"]
        self.assertGreaterEqual(rated, 1, "the rater was never called")
        self.assertLessEqual(
            evaluator.unparsed, 0.2 * rated, "too many replies had no rating word"
        )
        report = mod.calibration_report(evaluator.log)
        self.assertEqual(report["n"], rated)
        print(f"\nlive calibration: {report}")

    def test_live_vote_parses(self):
        # An error raises; an empty or unreadable reply returns None.
        index = mod.live_vote(self.llm, cache=False)
        self.assertIn(index, range(5), "the vote reply could not be read")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
