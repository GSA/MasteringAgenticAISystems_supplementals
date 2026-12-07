"""
Chapter 5.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that share at most 16
model calls. Without --live, or without any model backend, they are reported as
skipped. A skipped test is not a passed test.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# The path set-up below has to run before the lab and kit imports.
# pylint: disable=wrong-import-position,missing-function-docstring
import contextlib
import io
import json
import math
import os
import statistics
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for folder in (HERE, KIT):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from labkit.testing import (  # noqa: E402  # pylint: disable=import-error
    ScriptedLLM,
    live_llm,
    load_impl,
)

import planner_parts as parts  # noqa: E402
import window_env as env  # noqa: E402

mod = load_impl()

LIVE_CALL_CAP = len(env.NONTERMINAL_STATES)  # 16: one per unfinished plan
SPV = ("SNAPSHOT", "PATCH", "VERIFY")


def fixture_replies():
    """The hand-written reply file: {state: reply}."""
    with open(
        os.path.join(HERE, "fixtures", "value_replies.json"), encoding="utf-8"
    ) as handle:
        replies = json.load(handle)["replies"]
    return {tuple(key.split(">")): reply for key, reply in replies.items()}


def reply_by_prompt():
    """A ScriptedLLM script that answers each value prompt from the fixture."""
    table = {
        mod.build_value_prompt(state): text for state, text in fixture_replies().items()
    }
    return table.__getitem__


def visits(root):
    """{first action: (N, W)} in insertion order."""
    return {name: (child.N, child.W) for name, child in root.children.items()}


def expected(*pairs):
    """The same shape from (N, W) pairs listed in ACTIONS order."""
    return {name: (n, float(w)) for name, (n, w) in zip(env.ACTIONS, pairs)}


def root_with(parent_visits, stats):
    """A root whose children have the given (name, N, W) statistics."""
    root = mod.Node(())
    root.N = parent_visits
    for name, n, w in stats:
        child = mod.Node((), root, name)
        child.N, child.W = n, float(w)
        root.children[name] = child
    return root


def chapter_root():
    """The chapter's worked example: four tried moves under a 65-visit root."""
    return root_with(
        65,
        [("(0,2)", 20, 12), ("(1,0)", 30, 21), ("(2,0)", 10, 4), ("(2,1)", 5, 3)],
    )


def unfinished_nodes(root):
    """Tree nodes below the root whose plan still has an empty slot."""
    count, stack = 0, list(root.children.values())
    while stack:
        node = stack.pop()
        count += not env.is_terminal(node.state)
        stack.extend(node.children.values())
    return count


class TestGuided(unittest.TestCase):
    """The provided parts used in We Do. These pass from the start."""

    def test_window_rule_and_optimum(self):
        self.assertEqual(len(env.PLANS), 24)
        best = [p for p in env.PLANS if env.success_prob(p) >= env.exact_value(())]
        self.assertEqual(best, [SPV])
        self.assertEqual(env.success_prob(SPV), 0.90)
        for action, average in zip(env.ACTIONS, (0.55, 0.6167, 0.4417, 0.3917)):
            family = [env.success_prob(p) for p in env.PLANS if p[0] == action]
            self.assertAlmostEqual(math.fsum(family) / 6, average, places=4)
        means = env.flat_monte_carlo(400, seed=7)
        self.assertEqual(means["PATCH"], 0.6675)
        self.assertEqual(means["SNAPSHOT"], 0.5825)
        self.assertEqual(max(means, key=means.__getitem__), "PATCH")
        with self.assertRaises(ValueError):
            env.success_prob(("SNAPSHOT",))

    def test_reseed_pitfall(self):
        state = ("SNAPSHOT",)
        broken = env.rollout_values(state, 20, seed=7, reseed=True)
        self.assertEqual(broken, [1] * 20)
        shared = env.rollout_values(state, 20, seed=7)
        self.assertEqual(sum(shared), 14)

    def test_expand_one_child_in_order(self):
        root = mod.Node(())
        first, second = mod.expand(root), mod.expand(root)
        self.assertEqual((first.action, second.action), ("SNAPSHOT", "PATCH"))
        self.assertEqual(root.untried, ["RESTART", "VERIFY"])
        self.assertEqual(first.untried, ["PATCH", "RESTART", "VERIFY"])
        self.assertEqual((first.N, first.W, first.mean), (0, 0.0, 0.0))

    def test_llm_evaluator_parses_and_memoizes(self):
        state = ("SNAPSHOT", "PATCH")
        llm = ScriptedLLM(["VALUE: 0.8"])
        evaluator = mod.LLMEvaluator(llm)
        self.assertEqual(evaluator(state), 0.8)
        self.assertEqual(evaluator(state), 0.8)
        self.assertEqual((evaluator.calls, len(llm.prompts)), (1, 1))
        self.assertIn("SNAPSHOT -> PATCH", llm.prompts[0])
        self.assertIn("1 slot left", llm.prompts[0])
        for text, value in (
            ("VALUE: 85%", 0.85),
            ("value: 0.3\nVALUE: 0.6", 0.6),
            ("**VALUE:** 0.7.", 0.7),
            ("VALUE: 140", None),
            ("VALUE: -0.2", None),
            ("VALUE: 8/10", None),
            ("VALUE: <number between 0 and 1>", None),
        ):
            self.assertEqual(mod.parse_value(text), value, text)
        vague = mod.LLMEvaluator(ScriptedLLM(["Fairly likely, maybe high."]))
        self.assertEqual(vague(("PATCH",)), 0.5)
        self.assertEqual(vague.failures, 1)
        for not_partial in ((), SPV):  # never worth a model call
            with self.assertRaises(ValueError):
                vague(not_partial)
        self.assertEqual(vague.calls, 1)


class TestTodo1UctScore(unittest.TestCase):
    """TODO 1: uct_score."""

    def test_todo1_chapter_numbers(self):
        for value_sum, n, parent, score in (
            (12, 20, 65, 1.246),
            (21, 30, 65, 1.227),
            (4, 10, 65, 1.314),
            (3, 5, 65, 1.892),
            (4, 6, 66, 1.848),
        ):
            self.assertAlmostEqual(
                mod.uct_score(value_sum, n, parent, 1.414), score, delta=0.001
            )

    def test_todo1_unvisited_child_is_infinite(self):
        self.assertEqual(mod.uct_score(0.0, 0, 10, 1.414), math.inf)
        self.assertEqual(mod.uct_score(0.0, 0, 0, 0.0), math.inf)

    def test_todo1_c_zero_is_the_mean(self):
        self.assertEqual(mod.uct_score(21, 30, 65, 0.0), 0.7)

    def test_todo1_rejects_impossible_input(self):
        for args in ((0, -1, 5, 1.0), (1, 2, 5, -0.1), (1, 6, 5, 1.0)):
            with self.assertRaises(ValueError, msg=args):
                mod.uct_score(*args)


class TestTodo2SelectChild(unittest.TestCase):
    """TODO 2: select_child."""

    def test_todo2_chapter_root(self):
        root = chapter_root()
        self.assertEqual(mod.select_child(root, 1.414).action, "(2,1)")
        self.assertEqual(mod.select_child(root, 0.0).action, "(1,0)")

    def test_todo2_tie_goes_to_the_first(self):
        root = root_with(20, [("first", 10, 5), ("second", 10, 5)])
        self.assertEqual(mod.select_child(root, 1.414).action, "first")

    def test_todo2_no_children_raises(self):
        with self.assertRaises(ValueError):
            mod.select_child(mod.Node(()), 1.414)


class TestTodo3Backpropagate(unittest.TestCase):
    """TODO 3: backpropagate."""

    def test_todo3_every_node_on_the_path(self):
        path = [mod.Node(()), mod.Node(("PATCH",)), mod.Node(("PATCH", "VERIFY"))]
        mod.backpropagate(path, 1)
        mod.backpropagate(path, 0)
        self.assertEqual([(node.N, node.W) for node in path], [(2, 1.0)] * 3)

    def test_todo3_chapter_node_and_bad_reward(self):
        node = mod.Node(())
        node.N, node.W = 10, 8.0
        mod.backpropagate([node], 1)
        self.assertEqual((node.N, node.W), (11, 9.0))
        self.assertAlmostEqual(node.mean, 0.818, places=3)
        for reward in (1.5, -1):
            with self.assertRaises(ValueError):
                mod.backpropagate([node], reward)
        self.assertEqual((node.N, node.W), (11, 9.0), "a bad reward changed stats")


class TestTodo4RunMcts(unittest.TestCase):
    """TODO 4: run_mcts."""

    def test_todo4_first_four_expand_root(self):
        root = mod.run_mcts(4, seed=7)
        self.assertEqual(
            visits(root),
            expected((1, 1), (1, 0), (1, 0), (1, 1)),
            "four iterations must add the four first actions once each, with one "
            "generator seeded once before the loop (Hint 3)",
        )
        self.assertEqual(root.N, 4)
        self.assertEqual(mod.tree_stats(root), {"nodes": 5, "max_depth": 1})

    def test_todo4_exact_counts_seed7_400(self):
        root = mod.run_mcts(400, seed=7)
        self.assertEqual(
            visits(root), expected((188, 142), (113, 77), (50, 26), (49, 25))
        )
        self.assertEqual(root.N, 400)
        self.assertEqual(mod.tree_stats(root), {"nodes": 41, "max_depth": 3})

    def test_todo4_converges_2000(self):
        root = mod.run_mcts(2000, seed=7)
        self.assertEqual(
            visits(root), expected((1603, 1332), (197, 128), (102, 55), (98, 52))
        )
        self.assertEqual(mod.principal_variation(root), SPV)

    def test_todo4_reproducible(self):
        first = visits(mod.run_mcts(400, seed=7))
        self.assertEqual(visits(mod.run_mcts(400, seed=7)), first)
        self.assertNotEqual(visits(mod.run_mcts(400, seed=8)), first)
        locked = visits(mod.run_mcts(2000, c=0.0, seed=7))
        self.assertEqual([n for n, _ in locked.values()], [1989, 1, 1, 9])
        with self.assertRaises(ValueError):
            mod.run_mcts(0)

    def test_todo4_evaluator_replaces_rollouts(self):
        asked = []

        def oracle(state):
            asked.append(state)
            return env.exact_value(state)

        root = mod.run_mcts(48, seed=7, evaluator=oracle)
        want = expected((15, 12.25), (11, 7.75), (13, 9.7), (9, 5.4))
        for name, (n, w) in visits(root).items():
            self.assertEqual(n, want[name][0], name)
            self.assertAlmostEqual(w, want[name][1], places=6, msg=name)
        self.assertEqual(len(asked), 16)
        self.assertEqual(set(asked), set(env.NONTERMINAL_STATES))
        with self.assertRaises(ValueError):
            mod.run_mcts(4, evaluator=lambda state: 1.2)

    def test_todo4_llm_evaluator_scripted(self):
        for iterations in (16, 48, 500):
            llm = ScriptedLLM(reply_by_prompt())
            evaluator = mod.LLMEvaluator(llm)
            root = mod.run_mcts(iterations, seed=7, evaluator=evaluator)
            self.assertLessEqual(evaluator.calls, 16)
            self.assertEqual(evaluator.calls, unfinished_nodes(root), iterations)
            self.assertEqual(len(llm.prompts), evaluator.calls)
            self.assertEqual(len(set(llm.prompts)), len(llm.prompts))
            self.assertGreaterEqual(evaluator.failures, 1)


class TestTodo5Recommend(unittest.TestCase):
    """TODO 5: recommend."""

    def test_todo5_most_visits_wins(self):
        converged = root_with(
            6000,
            [
                ("(0,2)", 1000, 550),
                ("(1,0)", 1500, 1095),
                ("(2,0)", 500, 150),
                ("(2,1)", 2000, 1600),
                ("(1,2)", 800, 520),
                ("(2,2)", 200, 90),
            ],
        )
        self.assertEqual(mod.recommend(converged), "(2,1)")
        lucky = root_with(35, [("lucky", 5, 4), ("proven", 30, 21)])
        self.assertEqual(mod.recommend(lucky), "proven")
        with self.assertRaises(ValueError):
            mod.recommend(mod.Node(()))

    def test_todo5_tie_breaks_on_mean(self):
        root = mod.run_mcts(48, seed=7)
        self.assertEqual(
            visits(root), expected((16, 12), (16, 11), (7, 2), (9, 4)), "see TODO 4"
        )
        self.assertEqual(mod.recommend(root), "SNAPSHOT")
        second = root_with(20, [("first", 10, 5), ("second", 10, 7)])
        self.assertEqual(mod.recommend(second), "second")
        equal = root_with(20, [("first", 10, 5), ("second", 10, 5)])
        self.assertEqual(mod.recommend(equal), "first")

    def test_todo5_c_sweep_matches(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rows = mod.c_sweep()
        self.assertEqual([r["correct"] for r in rows], [10, 18, 19, 19, 20, 19, 15])
        shares = (0.985, 0.860, 0.807, 0.675, 0.546, 0.420, 0.336)
        for row, share in zip(rows, shares):
            self.assertAlmostEqual(row["mean_share"], share, delta=0.001)
        self.assertEqual(
            [r["verdict"] for r in rows],
            ["LOCK-IN RISK"] * 3 + ["BALANCED"] * 3 + ["OVER-EXPLORING"],
        )


class CountingLLM:
    """A hard cap on live calls, and a record of any call that gave nothing."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0
        self.empty = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 is limited to {self.cap} model calls")
        self.calls += 1
        reply = self.llm.generate(prompt, **kwargs)
        self.empty += not reply.strip()
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: a real model values all 16 unfinished plans once, no cache."""

    llm = None
    evaluator = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            return
        cls.llm = CountingLLM(llm, LIVE_CALL_CAP)
        evaluator = mod.LLMEvaluator(cls.llm)
        # A failed call raises here, and unittest reports the whole class as an error.
        for state in env.NONTERMINAL_STATES:
            evaluator(state)
        cls.evaluator = evaluator

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def require_readable_replies(self):
        """At least 14 of the 16 replies must carry a usable VALUE line."""
        self.assertEqual(self.llm.empty, 0, "a model call returned nothing")
        self.assertEqual(len(self.evaluator.values), 16)
        self.assertLessEqual(
            self.evaluator.failures, 2, "too many replies had no usable VALUE line"
        )

    def test_live_values_parse(self):
        self.require_readable_replies()
        for state, value in self.evaluator.values.items():
            self.assertTrue(0 <= value <= 1, (state, value))

    def test_live_snapshot_patch_rated_high(self):
        self.require_readable_replies()
        state = ("SNAPSHOT", "PATCH")
        self.assertNotIn(state, self.evaluator.unread, "no usable value for it")
        values = [v for s, v in self.evaluator.values.items() if len(s) == 2]
        self.assertGreater(
            len(set(values)), 1, "every two-step plan got the same value"
        )
        self.assertGreaterEqual(self.evaluator.values[state], statistics.median(values))

    def test_live_guided_run_bounded(self):
        self.require_readable_replies()
        before = self.llm.calls
        root = mod.run_mcts(48, seed=7, evaluator=self.evaluator)
        self.assertEqual(self.llm.calls, before, "the search asked again")
        pick = mod.recommend(root)
        self.assertIn(pick, env.ACTIONS)
        self.assertLessEqual(self.llm.calls, LIVE_CALL_CAP)
        print()
        parts.print_value_table(self.evaluator)
        print(f"guided pick: {pick} (best first action: {env.BEST_FIRST_ACTION})")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
