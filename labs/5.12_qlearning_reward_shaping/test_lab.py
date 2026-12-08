"""
Chapter 5.12 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, optional): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds one TestLive test that calls a real model
(at most 9 calls). It is not graded, and without --live, or without any model
backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# The test names say what each test checks, and the lab modules can only be
# imported after sys.path is set up.
# pylint: disable=missing-function-docstring,wrong-import-position

from __future__ import annotations

import contextlib
import io
import os
import random
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import case_env as env  # noqa: E402
from labkit.errors import JSONError  # noqa: E402
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

FAST_TRACK = ("advance", "pre_clear", "advance", "issue_decision")
LONG_ROUTE = ("advance",) * 5 + ("issue_decision",)
PHI_STAGE = {s: 5.0 * env.PROGRESS[s] for s in env.STATES}


def quiet(function, *args, **kwargs):
    """Call a function that prints, without its output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def zero_q():
    """An untrained Q-table for the case workflow."""
    return {s: [0.0] * len(env.ACTIONS) for s in env.STATES}


def route_of(q_table):
    """The greedy route a Q-table gives."""
    return env.greedy_rollout(env.WORKFLOW, env.greedy_policy(q_table))


def solved(reward_fn=None):
    """Exact solution and its greedy route under a reward."""
    best = env.value_iteration(env.WORKFLOW, env.GAMMA, reward_fn)
    return best, env.greedy_rollout(env.WORKFLOW, best.policy)


class StubRNG:
    """Hands out scripted draws and records how they were asked for."""

    def __init__(self, randoms, ranges=()):
        self._randoms = list(randoms)
        self._ranges = list(ranges)
        self.random_calls = 0
        self.range_calls = []

    def random(self):
        """The next scripted number in [0, 1)."""
        self.random_calls += 1
        return self._randoms.pop(0)

    def randrange(self, stop):
        """The next scripted index below `stop`."""
        self.range_calls.append(stop)
        return self._ranges.pop(0)


class TestGuided(unittest.TestCase):
    """The provided simulator and solver (We Do). These pass from the start."""

    def test_workflow_transitions(self):
        step = env.workflow_step
        self.assertEqual(step("DOCS_OK", 2), ("PRECLEARED", -1.0, False))
        self.assertEqual(step("REVIEW_C", 3), ("AUDIT_FAIL", -100.0, True))
        self.assertEqual(step("READY", 3), ("DECIDED", 100.0, True))
        self.assertEqual(step("PRECLEARED", 0), ("READY", -1.0, False))
        self.assertEqual(step("REVIEW_A", 2), ("REVIEW_A", -1.0, False))
        for bad in (("DECIDED", 0), ("NOWHERE", 0), ("INTAKE", 4)):
            with self.assertRaises(ValueError):
                step(*bad)

    def test_value_iteration_optimum(self):
        best, route = quiet(mod.solve_with_dp)
        expected = [94.0598, 96.02, 94.0598, 96.02, 98.0, 100.0, 98.0]
        self.assertEqual([round(best.V[s], 4) for s in env.STATES], expected)
        self.assertEqual(
            [round(q, 4) for q in best.Q["DOCS_OK"]],
            [92.1192, 92.1192, 96.02, -100.0],
        )
        self.assertEqual(
            [round(q, 4) for q in best.Q["REVIEW_A"]],
            [94.0598, 94.0598, 92.1192, -100.0],
        )
        self.assertEqual(route.actions, FAST_TRACK)
        self.assertEqual(env.OPTIMAL_ROUTE, FAST_TRACK)
        self.assertEqual((route.outcome, route.true_return), ("DECIDED", 97.0))

    def test_naive_bonus_changes_dp_route(self):
        _, two = quiet(mod.solve_with_dp, mod.naive_progress_bonus(2))
        self.assertEqual(two.actions, LONG_ROUTE)
        self.assertEqual((two.outcome, two.true_return), ("DECIDED", 95.0))
        best, five = quiet(mod.solve_with_dp, mod.naive_progress_bonus(5))
        self.assertEqual(five.actions, ("advance",) * 5 + ("send_back",))
        self.assertEqual((five.outcome, five.true_return), ("loop", -6.0))
        self.assertEqual(five.states[-2:], ("READY", "REVIEW_C"))
        self.assertAlmostEqual(best.V["INTAKE"], 161.0578, places=4)

    def test_random_baseline(self):
        self.assertEqual(
            quiet(mod.random_baseline),
            {"DECIDED": 5, "AUDIT_FAIL": 195, "max_steps": 0, "mean_return": -97.97},
        )

    def test_same_decisions_handles_tie(self):
        policy = solved()[0].policy
        for action, expected in ((0, True), (1, True), (2, False)):
            policy["REVIEW_A"] = action
            self.assertIs(env.same_decisions(policy, env.Q_STAR), expected)


class TestTodo1EpsilonGreedy(unittest.TestCase):
    """TODO 1: epsilon_greedy."""

    def test_todo1_exploits_when_u_not_below_eps(self):
        for draw in (0.5, 0.2):  # equal to epsilon is not below it
            rng = StubRNG([draw])
            self.assertEqual(mod.epsilon_greedy([0.0, 3.0, 1.0], 0.2, rng), 1)
            self.assertEqual(rng.range_calls, [])

    def test_todo1_explores_with_randrange(self):
        rng = StubRNG([0.1], ranges=[2])
        self.assertEqual(mod.epsilon_greedy([0.0, 3.0, 1.0], 0.2, rng), 2)
        self.assertEqual(rng.range_calls, [3])

    def test_todo1_ties_lowest_index(self):
        self.assertEqual(mod.epsilon_greedy([2.0, 5.0, 5.0], 0.0, StubRNG([0.9])), 1)

    def test_todo1_one_draw_even_at_zero_eps(self):
        rng = StubRNG([0.0])
        mod.epsilon_greedy([1.0, 0.0], 0.0, rng)
        self.assertEqual((rng.random_calls, rng.range_calls), (1, []))
        for row, epsilon in (([], 0.5), ([1.0], 1.5), ([1.0], -0.1)):
            with self.assertRaises(ValueError):
                mod.epsilon_greedy(row, epsilon, StubRNG([0.5]))

    def test_todo1_seeded_sequence(self):
        rng = random.Random(7)  # nosec B311
        picks = [mod.epsilon_greedy([0.0, 1.0, 0.0, 0.0], 0.5, rng) for _ in range(10)]
        self.assertEqual(picks, [1, 0, 0, 0, 1, 0, 0, 3, 0, 1])


class TestTodo2TdUpdate(unittest.TestCase):
    """TODO 2: td_update."""

    def test_todo2_terminal_target_ignores_next(self):
        q_table = zero_q()  # "DECIDED" has no row: reading it would fail
        error = mod.td_update(q_table, "READY", 3, 100.0, "DECIDED", True, 0.5, 0.99)
        self.assertEqual(error, 100.0)
        self.assertEqual(q_table["READY"], [0.0, 0.0, 0.0, 50.0])

    def test_todo2_bootstrap_target(self):
        q_table = zero_q()
        q_table["READY"][3] = 50.0
        error = mod.td_update(q_table, "REVIEW_C", 0, -1.0, "READY", False, 0.5, 0.99)
        self.assertAlmostEqual(error, 48.5, places=6)
        self.assertAlmostEqual(q_table["REVIEW_C"][0], 24.25, places=6)

    def test_todo2_only_one_entry_changes(self):
        q_table = zero_q()
        q_table["READY"][3] = 50.0
        mod.td_update(q_table, "REVIEW_C", 0, -1.0, "READY", False, 0.5, 0.99)
        changed = [
            (s, a)
            for s in env.STATES
            for a, value in enumerate(q_table[s])
            if value != 0.0
        ]
        self.assertEqual(changed, [("REVIEW_C", 0), ("READY", 3)])
        self.assertEqual(q_table["READY"][3], 50.0)


class TestTodo3TrainQ(unittest.TestCase):
    """TODO 3: train_q."""

    def assert_table(self, q_table, expected):
        """Compare a small Q-table to 6 decimals."""
        self.assertEqual(sorted(q_table), sorted(expected))
        for state, row in expected.items():
            for got, want in zip(q_table[state], row):
                self.assertAlmostEqual(got, want, places=6, msg=state)

    def test_todo3_tiny_exact(self):
        greedy = mod.train_q(env.TINY, 3, seed=0, gamma=0.9, eps_start=0.0, eps_min=0.0)
        self.assert_table(greedy.Q, {"A": [3.625, -0.5], "B": [8.75, 0.0]})
        self.assertEqual(greedy.returns, [9.0, 8.0, 9.0])
        self.assertEqual(greedy.lengths, [2, 3, 2])
        self.assertEqual(greedy.outcomes, ["GOAL"] * 3)
        mixed = mod.train_q(env.TINY, 5, seed=3, gamma=0.9, eps_decay=0.5, eps_min=0.1)
        self.assert_table(mixed.Q, {"A": [6.34375, -0.075], "B": [9.6875, -0.5]})
        self.assertEqual(mixed.returns, [8.0, 8.0, 8.0, 9.0, 9.0])
        self.assertEqual(mixed.lengths, [3, 3, 3, 2, 2])
        self.assertEqual(mixed.epsilons, [1.0, 0.5, 0.25, 0.125, 0.1])

    def test_todo3_workflow_seed7(self):
        run = mod.train_q(seed=7)
        self.assertEqual(Counter(run.outcomes), {"DECIDED": 820, "AUDIT_FAIL": 180})
        self.assertEqual(run.returns[:3], [-105.0, -101.0, -102.0])
        self.assertEqual(run.outcomes.index("DECIDED") + 1, 19)
        self.assertAlmostEqual(sum(run.returns[-100:]) / 100, 96.97, places=6)
        for episode, epsilon in ((1, 1.0), (100, 0.608815), (500, 0.081982)):
            self.assertAlmostEqual(run.epsilons[episode - 1], epsilon, places=6)
        self.assertEqual(run.epsilons[-1], 0.01)
        self.assertEqual(route_of(run.Q).actions, FAST_TRACK)

    def test_todo3_snapshots_show_backward_propagation(self):
        run = mod.train_q(snapshot_at=(19, 100))
        values = {
            episode: [round(max(table[s]), 2) for s in env.STATES]
            for episode, table in run.snapshots.items()
        }
        self.assertEqual(
            values,
            {
                19: [-1.69, -0.75, 0.0, 0.0, 0.0, 50.0, 0.0],
                100: [93.99, 95.95, 93.19, 85.97, 76.44, 100.0, 97.98],
            },
        )

    def test_todo3_snapshots_are_copies(self):
        run = mod.train_q(snapshot_at=(19,))
        # By episode 19 the agent has tried advance (-0.5) and then the first
        # audit-safe decision (+50) at READY. Later training must not change it.
        self.assertEqual(run.snapshots[19]["READY"], [-0.5, 0.0, 0.0, 50.0])
        self.assertIsNot(run.snapshots[19]["READY"], run.Q["READY"])
        self.assertAlmostEqual(max(run.Q["READY"]), 100.0, places=6)

    def test_todo3_shaped_learning_true_returns(self):
        run = mod.train_q(reward_fn=mod.naive_progress_bonus(5))
        counts = Counter(run.outcomes)
        self.assertEqual(
            (counts["DECIDED"], counts["AUDIT_FAIL"], counts["max_steps"]),
            (114, 566, 320),
        )
        self.assertAlmostEqual(sum(run.returns[-100:]) / 100, -50.17, places=6)
        capped = {
            total
            for total, outcome in zip(run.returns, run.outcomes)
            if outcome == "max_steps"
        }
        self.assertEqual(capped, {-50.0}, "returns must use TRUE rewards")

    def test_todo3_rejects_bad_args(self):
        for kwargs in ({"episodes": 0}, {"max_steps": 0}):
            with self.assertRaises(ValueError):
                mod.train_q(**kwargs)


class TestTodo4Potential(unittest.TestCase):
    """TODO 4: potential_shaping."""

    def test_todo4_transition_values(self):
        shaped = mod.potential_shaping(PHI_STAGE, 0.99)
        cases = (
            (("REVIEW_C", 0, -1.0, "READY", False), 3.75),
            (("READY", 3, 100.0, "DECIDED", True), 75.0),
            (("DOCS_OK", 2, -1.0, "PRECLEARED", False), -6.0),
            (("PRECLEARED", 0, -1.0, "READY", False), 23.75),
        )
        for transition, expected in cases:
            self.assertAlmostEqual(shaped(*transition), expected, places=6)

    def test_todo4_terminal_phi_zero(self):
        done = ("READY", 3, 100.0, "DECIDED", True)
        for phi in ({"READY": 25.0}, {"READY": 25.0, "DECIDED": 1000.0}):
            self.assertAlmostEqual(
                mod.potential_shaping(phi, 0.99)(*done), 75.0, places=6
            )

    def test_todo4_telescoping(self):
        phi = {s: value + 3.0 for s, value in PHI_STAGE.items()}
        shaped = mod.potential_shaping(phi, env.GAMMA)
        state, true_total, shaped_total = env.START, 0.0, 0.0
        for step, name in enumerate(FAST_TRACK):
            action = env.ACTIONS.index(name)
            s_next, reward, done = env.workflow_step(state, action)
            weight = env.GAMMA**step
            true_total += weight * reward
            shaped_total += weight * shaped(state, action, reward, s_next, done)
            state = s_next
        self.assertAlmostEqual(true_total, 94.0598, places=6)
        # The shaping terms cancel except -phi(start).
        self.assertAlmostEqual(shaped_total, true_total - phi["INTAKE"], places=6)

    def test_todo4_preserves_optimum(self):
        backwards = {s: 7.0 - env.PROGRESS[s] for s in env.STATES}
        rng = random.Random(512)  # nosec B311
        any_phi = [{s: rng.uniform(0, 50) for s in env.STATES} for _ in range(20)]
        for phi in (PHI_STAGE, backwards, *any_phi):
            best, route = solved(mod.potential_shaping(phi, env.GAMMA))
            self.assertTrue(env.same_decisions(best.policy, env.Q_STAR), phi)
            self.assertEqual(route.actions, FAST_TRACK)
        for phi, settled in ((PHI_STAGE, 31), (backwards, None)):
            run = mod.train_q(
                reward_fn=mod.potential_shaping(phi, env.GAMMA),
                snapshot_at=range(1, 1001),
            )
            self.assertEqual(route_of(run.Q).actions, FAST_TRACK)
            if settled:
                got = env.settled_episode(run.snapshots, env.WORKFLOW, FAST_TRACK)
                self.assertEqual(got, settled)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 9 calls (3 trials of 1 call + 2 retries)."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=9)
        if cls.llm is None:
            raise unittest.SkipTest(
                "Layer 2 needs --live and a model backend; the graded result is "
                "complete without it"
            )

    def trial(self):
        """One model rating of the stages, used as potential-based shaping."""
        try:
            phi = mod.propose_potential(self.llm, cache=False)
        except (JSONError, ValueError) as exc:
            return False, f"unusable reply: {exc}"
        if set(phi) != set(env.STATES) or not all(
            0.0 <= value <= 10.0 for value in phi.values()
        ):
            return False, f"bad ratings: {phi}"
        shaped = mod.potential_shaping(phi, env.GAMMA)
        if not env.same_decisions(solved(shaped)[0].policy, env.Q_STAR):
            return False, f"the optimal decisions changed under {phi}"
        route = route_of(mod.train_q(seed=7, reward_fn=shaped).Q)
        if route.actions != env.OPTIMAL_ROUTE:
            return False, f"Q-learning ended on {env.route_str(route)} under {phi}"
        return True, "ok"

    def test_live_model_potential_is_safe(self):
        # Run your TODOs once first, so an unfinished one costs no model call.
        zero = dict.fromkeys(env.STATES, 0.0)
        mod.train_q(episodes=1, reward_fn=mod.potential_shaping(zero, env.GAMMA))
        passes, runs, details = at_least(2, 3, self.trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
