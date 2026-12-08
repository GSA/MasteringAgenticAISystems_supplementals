"""
Chapter 7.1A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds one TestLive test that calls a real model
at most 6 times (3 paired runs); without --live, or without any model backend,
it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit import BackendUnavailable  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import spec_env as env  # noqa: E402

mod = load_impl()


def _fixture(name):
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


OUTPUTS = _fixture("targets.json")["outputs"]
EXPECTED = _fixture("expected.json")
LIVE_MIN_TOKENS_PER_STEP = 1.4
P = {"a": 0.6, "b": 0.4}
Q = {"a": 0.5, "b": 0.5}
BONUS = {"z": 1.0}
TRIALS = 20000
DRAFT_DISTS = {
    "3B distilled": env.ALIGNED,
    "7B general": env.GENERIC,
    "uniform": [dict.fromkeys(env.VOCAB, 0.2)] * 4,
}


class FixedRNG:
    """Hands out the listed values; fails the test if asked for one too many."""

    def __init__(self, values):
        self.values = list(values)

    def random(self):
        if not self.values:
            raise AssertionError("verify_draft drew more random numbers than needed")
        return self.values.pop(0)

    @property
    def left(self):
        return len(self.values)


@functools.lru_cache(maxsize=None)
def simulate(name):
    """Per context: first-token frequencies and how often the draft was accepted."""
    results = []
    for ctx, (p, q) in enumerate(zip(env.TARGET, DRAFT_DISTS[name])):
        rng = random.Random(7110 + ctx)  # nosec B311
        counts = dict.fromkeys(env.VOCAB, 0)
        accepted = 0
        for _ in range(TRIALS):
            draft = env.sample(q, rng)
            out = mod.verify_draft([draft], [q], [p], p, rng)
            counts[out[0]] += 1
            accepted += len(out) == 2  # draft token plus the bonus token
        freq = {t: n / TRIALS for t, n in counts.items()}
        results.append((freq, accepted / TRIALS))
    return results


def live_trial(llm):
    """One paired run on fresh G1 and O1 outputs. No usable reply never passes."""
    texts = mod.generate_targets(llm, ids=("G1", "O1"), cache=False)
    if not all(env.usable(text) for text in texts.values()):
        return False, "empty or very short reply: nothing to measure"
    grounded = mod.replay_text("G1", texts["G1"]).tokens_per_step
    open_ended = mod.replay_text("O1", texts["O1"]).tokens_per_step
    passed = grounded >= LIVE_MIN_TOKENS_PER_STEP and grounded > open_ended
    return passed, f"tokens per step: G1 {grounded}, O1 {open_ended}"


def advise_quietly(targets):
    """Run advise() without its printed table; return rows and the text."""
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        rows = mod.advise(targets)
    return rows, printed.getvalue()


class TestGuided(unittest.TestCase):
    """The provided parts used in the We Do section. These pass from the start."""

    def test_toy_alphas(self):
        rates = {
            name: env.acceptance_rate(env.TARGET, d["q"])
            for name, d in env.DRAFTS.items()
        }
        self.assertEqual(rates, {"3B distilled": 0.80, "7B general": 0.65})
        for dists in (env.TARGET, env.ALIGNED, env.GENERIC):
            for dist in dists:
                self.assertAlmostEqual(sum(dist.values()), 1.0)

    def test_ngram_longest_first(self):
        context = "p q r s q t p q".split()
        self.assertEqual(env.ngram_draft(context, 4, 3), ["r", "s", "q", "t"])

    def test_ngram_latest_occurrence(self):
        context = "p q r s q t p q".split()
        self.assertEqual(env.ngram_draft(context, 4, max_ngram=1), ["t", "p", "q"])
        self.assertEqual(env.ngram_draft(["a", "b"], 4, 3), [])

    def test_tokenize(self):
        self.assertEqual(
            env.tokenize("Fee: $25, due May 1."),
            ["Fee", ":", "$", "25", ",", "due", "May", "1", "."],
        )

    def test_decide_fails_closed(self):
        self.assertEqual(env.decide(0.8, 2.1), "ENABLE")
        self.assertEqual(env.decide(0.45, 1.2), "REDUCE K")
        self.assertEqual(env.decide(0.2, 1.5), "DISABLE")
        self.assertEqual(env.decide(0.8, 0.9), "DISABLE")
        for alpha, net in (
            (math.nan, 2.0),
            (0.8, math.nan),
            (0.8, math.inf),
            (None, 2.0),
            (0.8, None),
            (1.5, 2.0),
        ):
            self.assertEqual(env.decide(alpha, net), "DISABLE", (alpha, net))
        for reply in ("", None, "I can't help with that."):
            self.assertFalse(env.usable(reply), reply)


class TestTodo1VerifyDraft(unittest.TestCase):
    """TODO 1: verify_draft."""

    def test_todo1_accepts_without_draw(self):
        rng = FixedRNG([0.5])  # only the bonus token needs a draw
        self.assertEqual(mod.verify_draft(["a"], [Q], [P], BONUS, rng), ["a", "z"])
        self.assertEqual(rng.left, 0)
        self.assertEqual(mod.verify_draft([], [], [], BONUS, FixedRNG([0.5])), ["z"])

    def test_todo1_accepts_by_ratio(self):
        rng = FixedRNG([0.79, 0.5])  # 0.79 < p/q = 0.8, so "b" is accepted
        self.assertEqual(mod.verify_draft(["b"], [Q], [P], BONUS, rng), ["b", "z"])
        self.assertEqual(rng.left, 0)

    def test_todo1_rejects_and_resamples_residual(self):
        rng = FixedRNG([0.81, 0.5])  # "b" is rejected; the residual is all "a"
        out = mod.verify_draft(["a", "b", "a"], [Q] * 3, [P] * 3, BONUS, rng)
        self.assertEqual(out, ["a", "a"])
        self.assertEqual(rng.left, 0)
        # a high second draw still gives "a": sample max(0, p - q), not p itself
        out = mod.verify_draft(["b"], [Q], [P], BONUS, FixedRNG([0.81, 0.99]))
        self.assertEqual(out, ["a"])

    def test_todo1_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            mod.verify_draft(["a", "b"], [Q], [P, P], BONUS, FixedRNG([0.5] * 4))
        with self.assertRaises(ValueError):
            mod.verify_draft(["a"], [Q], [P, P], BONUS, FixedRNG([0.5] * 4))

    def test_todo1_impossible_draft_token_raises(self):
        # A token the draft gives probability 0 cannot have been proposed. Block
        # the step; never accept it just because p >= q reads as 0 >= 0.
        for q in ({"a": 1.0, "c": 0.0}, {"a": 1.0}):
            for p in (P, {"a": 0.5, "c": 0.5}):
                with self.assertRaises(ValueError):
                    mod.verify_draft(["c"], [q], [p], BONUS, FixedRNG([0.5] * 4))

    def test_todo1_preserves_target_distribution(self):
        for name in DRAFT_DISTS:
            for ctx, (freq, _) in enumerate(simulate(name)):
                for token, probability in env.TARGET[ctx].items():
                    self.assertAlmostEqual(
                        freq[token],
                        probability,
                        delta=0.02,
                        msg=f"{name}, context {ctx + 1}, {token}",
                    )

    def test_todo1_acceptance_matches_overlap(self):
        for name, dists in DRAFT_DISTS.items():
            for ctx, (_, accepted) in enumerate(simulate(name)):
                self.assertAlmostEqual(
                    accepted,
                    env.overlap(env.TARGET[ctx], dists[ctx]),
                    delta=0.02,
                    msg=f"{name}, context {ctx + 1}",
                )


class TestTodo2Payoff(unittest.TestCase):
    """TODO 2: expected_tokens, speedup, net_throughput, best_k."""

    def test_todo2_expected_tokens(self):
        for (alpha, k), value in (
            ((0.8, 4), 3.3616),
            ((1.0, 4), 5.0),
            ((0.0, 4), 1.0),
        ):
            self.assertAlmostEqual(mod.expected_tokens(alpha, k), value, places=4)

    def test_todo2_speedup(self):
        for args, value in (
            ((0.8, 4, 0.05), 2.8013),
            ((0.65, 4, 0.1), 1.8040),
            ((0.8, 4, 0.1), 2.4011),
        ):
            self.assertAlmostEqual(mod.speedup(*args), value, places=4)

    def test_todo2_net_throughput(self):
        good = mod.net_throughput(0.8, 4, 0.05, 16, 12)
        slow = mod.net_throughput(0.65, 4, 0.1, 16, 8)
        self.assertAlmostEqual(good, 2.1010, places=4)
        self.assertAlmostEqual(slow, 0.9020, places=4)
        self.assertLess(slow, 1.0)  # slower than no speculation at all

    def test_todo2_best_k(self):
        for args, value in (
            ((0.8, 0.05), 5),
            ((0.8, 0.1), 4),
            ((0.65, 0.1), 2),
            ((0.45, 0.1), 1),
        ):
            self.assertEqual(mod.best_k(*args), value, args)

    def test_todo2_invalid_inputs_raise(self):
        bad_calls = (
            (mod.expected_tokens, (1.1, 4)),
            (mod.expected_tokens, (-0.1, 4)),
            (mod.expected_tokens, (math.nan, 4)),
            (mod.expected_tokens, (0.8, 0)),
            (mod.speedup, (0.8, 4, -0.1)),
            (mod.speedup, (0.8, 4, math.nan)),
            (mod.net_throughput, (0.8, 4, 0.1, 0, 8)),
            (mod.net_throughput, (0.8, 4, 0.1, 16, 0)),
            (mod.best_k, (1.5, 0.1)),
        )
        for function, args in bad_calls:
            with self.assertRaises(ValueError, msg=f"{function.__name__}{args}"):
                function(*args)


class TestTodo3Replay(unittest.TestCase):
    """TODO 3: replay_prompt_lookup, and what advise() builds on it."""

    def test_todo3_hand_case(self):
        stats = mod.replay_prompt_lookup(
            "a b c d e f".split(), "c d e f g c d".split(), k=4, max_ngram=3
        )
        self.assertEqual(
            (stats.steps, stats.proposed, stats.accepted, stats.tokens), (4, 8, 4, 7)
        )
        self.assertEqual((stats.alpha, stats.tokens_per_step), (0.5, 1.75))
        self.assertEqual(stats.emitted, [1, 4, 1, 1])

    def test_todo3_no_copy_case(self):
        stats = mod.replay_prompt_lookup(["a", "b"], ["c", "d", "e", "f"])
        self.assertEqual((stats.steps, stats.proposed), (4, 0))
        self.assertEqual((stats.alpha, stats.tokens_per_step), (0.0, 1.0))
        empty = mod.replay_prompt_lookup(["a", "b"], [])
        self.assertEqual((empty.steps, empty.alpha, empty.tokens_per_step), (0, 0, 0))

    def test_todo3_invariants_on_fixtures(self):
        for pid, text in OUTPUTS.items():
            stats = mod.replay_text(pid, text)
            self.assertEqual(stats.tokens, len(env.tokenize(text)), pid)
            self.assertEqual(sum(stats.emitted), stats.tokens, pid)
            self.assertEqual(len(stats.emitted), stats.steps, pid)
            self.assertLessEqual(math.ceil(stats.tokens / 5), stats.steps, pid)
            self.assertLessEqual(stats.steps, stats.tokens, pid)
            self.assertLessEqual(stats.accepted, stats.proposed, pid)

    def test_todo3_pooled_matches_expected(self):
        pooled = {}
        for load in ("grounded", "open"):
            pooled[load] = mod.pool(
                [
                    mod.replay_text(pid, text)
                    for pid, text in OUTPUTS.items()
                    if env.WORKLOAD[pid] == load
                ]
            )
            self.assertAlmostEqual(
                pooled[load].alpha, EXPECTED[load]["alpha"], places=4
            )
            self.assertAlmostEqual(
                pooled[load].tokens_per_step,
                EXPECTED[load]["tokens_per_step"],
                places=4,
            )
        self.assertGreater(
            pooled["grounded"].tokens_per_step, pooled["open"].tokens_per_step
        )

    def test_todo3_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            mod.replay_prompt_lookup(["a"], ["a"], k=0)
        with self.assertRaises(ValueError):
            mod.replay_prompt_lookup(["a"], ["a"], max_ngram=0)

    def test_todo3_advise_disables_without_output(self):
        mod.replay_prompt_lookup(["a"], ["a"])  # errors until the replay exists
        for broken in ("", "I can't help with that."):
            rows, _ = advise_quietly(dict(OUTPUTS, G2=broken))
            lookup = {r["workload"]: r for r in rows if r["option"] == "prompt lookup"}
            self.assertEqual(
                lookup["grounded"]["decision"], "DISABLE (no usable output)"
            )
            self.assertIsNone(lookup["grounded"]["net"])
        rows, _ = advise_quietly({})
        lookup = [r["decision"] for r in rows if r["option"] == "prompt lookup"]
        self.assertEqual(lookup, ["DISABLE (no usable output)"] * 2)
        _, printed = advise_quietly(OUTPUTS)
        self.assertIn("WARNING: placeholder text", printed)

    def test_todo3_live_check_fails_closed(self):
        good, plain = OUTPUTS["G1"], OUTPUTS["O1"]
        self.assertTrue(live_trial(ScriptedLLM([good, plain]))[0])
        self.assertFalse(live_trial(ScriptedLLM([plain, good]))[0])
        for replies in (["", ""], ["", plain], [good, ""], [good, "No."]):
            self.assertFalse(live_trial(ScriptedLLM(replies))[0], replies)

        def unavailable(_prompt):
            raise BackendUnavailable("scripted outage", "scripted")

        with self.assertRaises(BackendUnavailable):  # an error, never a pass
            live_trial(ScriptedLLM(unavailable))


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 6 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=8)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_grounded_beats_open(self):
        mod.replay_prompt_lookup(["a"], ["a"])  # do not spend calls before TODO 3
        passes, runs, details = at_least(2, 3, lambda: live_trial(self.llm))
        print("\n" + "\n".join(str(d) for d in details))
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
