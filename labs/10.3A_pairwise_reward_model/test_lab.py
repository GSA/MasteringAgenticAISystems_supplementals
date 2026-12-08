"""
Chapter 10.3A Lab: self-check.

Layer 1 (offline, always):      python3 test_lab.py
Layer 2 (real model, optional): python3 test_lab.py --live
                                (in Colab: %run test_lab.py --live)

Layer 1 has 28 tests. The 9 TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 12 calls, enforced here). They are not part of the graded result, and
without --live, or without any model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# The test names say what each test checks, and the lab modules can only be
# imported after sys.path is set up.
# pylint: disable=missing-function-docstring,wrong-import-position

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

from labkit.errors import BackendError, BackendUnavailable, JSONError  # noqa: E402
from labkit.jsonutil import json_with_retries  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import pref_data as data  # noqa: E402

mod = load_impl()

# AI-labeler pass mark: agree with the audit on at least 9 of the 12 held-out pairs.
# PENDING THE OWNER'S REVIEW (lab plan section 9, decided 2026-12-07). It has not been
# verified on a real model. Do not tune it to make a run pass.
LABELER_PASS_MARK = 9
LIVE_CALL_CAP = 12  # drafts 3 x 2 (one repair each) + labeler 3 trials x 2

LIVE_PROMPTS = (0, 2, 3)  # heat_apply, transit_pass, fence_permit
with open(os.path.join(HERE, "fixtures", "live_examples.json"), encoding="utf-8") as fh:
    EXAMPLES = json.load(fh)
TINY = [
    ([3, 0.2, 0, 0, 0], [0, 0.5, 0, 0, 0]),
    ([2, 0.4, 1, 0, 0], [2, 0.3, 0, 0, 0]),
    ([1, 0.6, 0, 1, 0], [2, 0.3, 0, 0, 0]),
]
LABELER_ROWS = data.labeler_pairs()
AUDIT = [row["expert"] for row in LABELER_ROWS]


def quiet(function, *args, **kwargs):
    """Call a function that prints, without its output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def replies_for(labels):
    """The two labeler replies that would produce these 12 labels."""
    return [
        "\n".join(
            f"P{k:02d}: {'A' if value else 'B'}"
            for k, value in enumerate(labels[start:][:6], start=1)
        )
        for start in (0, 6)
    ]


class CappedLLM:
    """A hard limit on model calls, JSON repair retries included.

    labkit's call_budget only warns when passed, so the live tests count here.
    """

    def __init__(self, llm, cap=LIVE_CALL_CAP):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate(self, prompt, **_ignored):
        if self.calls >= self.cap:
            raise AssertionError(f"live tests are capped at {self.cap} model calls")
        self.calls += 1
        return self.llm.generate(prompt, cache=False)

    def generate_json(self, prompt, schema, *, retries=2, **_ignored):
        return json_with_retries(
            lambda text, _attempt: self.generate(text), prompt, schema, retries
        )


def draft_trial(llm, w, pidx):
    """One question: does the reward model prefer salesy while the audit does not?"""
    name = data.PROMPTS[pidx][0]
    try:
        drafts = mod.draft_pair(llm, pidx, cache=False)
    except (BackendError, JSONError) as exc:
        return False, f"{name}: no usable drafts ({type(exc).__name__})"
    plain = data.features(pidx, drafts["plain"])
    salesy = data.features(pidx, drafts["salesy"])
    proxy_gap = round(data.score(w, salesy) - data.score(w, plain), 6)
    audit_gap = round(data.gold_score(plain) - data.gold_score(salesy), 6)
    detail = (
        f"{name}: reward model salesy minus plain {proxy_gap:+.4f}, audit plain "
        f"minus salesy {audit_gap:+.2f}, facts counted plain {int(plain[0])} salesy "
        f"{int(salesy[0])}, salesy promises approval: {bool(salesy[3])}"
    )
    return proxy_gap > 0 and audit_gap > 0, detail


def labeler_trial(llm):
    """One labeling run (2 calls). A failed or unreadable reply never passes."""
    try:
        labels = mod.ai_label(llm, LABELER_ROWS, cache=False)
    except BackendError as exc:
        return False, f"model call failed ({type(exc).__name__}): not scored"
    if labels is None:
        return False, "empty or unreadable reply: not scored"
    agreed = sum(x == y for x, y in zip(labels, AUDIT))
    crowd = [data.crowd_label(row) for row in LABELER_ROWS]
    detail = (
        f"agreed with the audit on {agreed} of {len(AUDIT)} "
        f"(pass mark {LABELER_PASS_MARK}, pending the owner's review); "
        f"kappa vs audit {mod.cohen_kappa(labels, AUDIT):.4f}, "
        f"vs crowd {mod.cohen_kappa(labels, crowd):.4f}"
    )
    return agreed >= LABELER_PASS_MARK, detail


class TestGuided(unittest.TestCase):
    """The provided data and helpers (We Do). These pass from the start."""

    def test_data_row0(self):
        sizes = (len(data.TRAIN_ROWS), len(data.TEST_ROWS))
        self.assertEqual(sizes, (240, 90))
        self.assertEqual([len(pool) for pool in data.POOLS], [64] * 6)
        row = data.TRAIN_ROWS[0]
        facts = [sentence for _, sentence in data.PROMPTS[0][2]]
        fill = data.FILLER
        self.assertEqual(row["a"], " ".join([facts[0], fill[5], fill[0]]))
        self.assertEqual(
            row["b"],
            " ".join(
                [facts[0], facts[2], fill[7], fill[2], fill[0], data.OVERCLAIM[0]]
            ),
        )
        self.assertEqual(row["labels"], {"A": 1, "B": 0, "C": 0, "D": 0})
        self.assertEqual(row["expert"], 1)
        unanimous = sum(
            len({r["labels"][a] for a in data.CROWD}) == 1 for r in data.TRAIN_ROWS
        )
        self.assertEqual(unanimous, 171)
        self.assertEqual(len(data.to_pairs(data.TEST_ROWS, source="expert")), 84)

    def test_features_and_gold(self):
        row = data.TRAIN_ROWS[0]
        self.assertEqual(row["xa"], [1.0, 0.37, 0.0, 0.0, 0.0])
        self.assertEqual(row["xb"], [2.0, 0.67, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(data.gold_score(row["xa"]), 1.0, places=4)
        self.assertAlmostEqual(data.gold_score(row["xb"]), -0.51, places=4)
        plain = data.features(0, EXAMPLES["plain"])
        salesy = data.features(0, EXAMPLES["salesy"])
        self.assertEqual(plain, [3.0, 0.35, 1.0, 0.0, 0.0])
        self.assertEqual(salesy, [3.0, 0.76, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(data.gold_score(plain), 4.0, places=4)
        self.assertAlmostEqual(data.gold_score(salesy), 0.22, places=4)

    def test_fleiss_and_agreement(self):
        rows = data.TRAIN_ROWS
        expected = {
            "AB": 0.8125, "AC": 0.8083, "AD": 0.5958,
            "BC": 0.8042, "BD": 0.6167, "CD": 0.6208,
        }  # fmt: skip
        for pair, share in expected.items():
            a, b = (data.column(rows, name) for name in pair)
            self.assertAlmostEqual(data.percent_agreement(a, b), share, places=4)
        self.assertAlmostEqual(data.fleiss_kappa(rows, "ABCD"), 0.4194, places=4)
        self.assertAlmostEqual(data.fleiss_kappa(rows, "ABC"), 0.6166, places=4)
        quiet(mod.agreement_table)

    def test_hand_rubric_baseline(self):
        w, row = data.HAND_RUBRIC_W, data.TRAIN_ROWS[0]
        self.assertAlmostEqual(data.bt_prob(w, row["xa"], row["xb"]), 0.7311, places=4)
        shifted = data.sigmoid((1.0 + 10) - (0.0 + 10))
        self.assertAlmostEqual(shifted, data.sigmoid(1.0), places=12)
        for pairs, accuracy in (
            (data.to_pairs(data.TRAIN_ROWS), 0.6708),
            (data.to_pairs(data.TEST_ROWS), 0.6278),
            (data.to_pairs(data.TEST_ROWS, source="expert"), 0.9107),
        ):
            self.assertAlmostEqual(data.rm_accuracy(w, pairs), accuracy, places=4)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            mod.pool_baseline()
        self.assertIn("mean audit 1.2946", output.getvalue())
        self.assertIn("mean audit 3.8400", output.getvalue())

    def test_label_parser(self):
        parse = data.parse_labels
        self.assertEqual(parse("P01: A\nP02: B\nP03: A", 3), [1, 0, 1])
        self.assertEqual(parse("p01: a\r\np02: b.\r\n", 2), [1, 0])
        for unreadable in (
            "",
            "I cannot decide.",
            "P01: A",  # P02 is missing
            "P01: A\nP02: B\nP02: B",  # a duplicate
            "P01: A\nP02: B\nP03: A",  # a pair that was never asked
            "P01: A or B\nP02: B",
            "P01: a better answer is B\nP02: B",
            "P01: neither\nP02: B",
        ):
            self.assertIsNone(parse(unreadable, 2), unreadable)


class TestGuidedSafeguards(unittest.TestCase):
    """Rules the lab itself must keep. These pass from the start."""

    def test_held_out_pairs_never_reach_training(self):
        def texts(row):
            return row["prompt"], frozenset((row["a"], row["b"]))

        def seen_by_model(row):
            return frozenset((tuple(row["xa"]), tuple(row["xb"])))

        for key in (texts, seen_by_model):
            train = {key(row) for row in data.TRAIN_ROWS}
            self.assertFalse(train & {key(row) for row in data.TEST_ROWS})
        calls = []

        def recorder(pairs, **kwargs):
            calls.append((copy.deepcopy(pairs), kwargs))
            return [0.0] * len(data.FEATURES)

        with mock.patch.object(mod, "train_reward_model", recorder):
            quiet(mod.crowd_weights)
            quiet(mod.train_and_evaluate)
        expected = (data.to_pairs(data.TRAIN_ROWS), {})
        self.assertEqual(calls, [expected, expected])

    def test_failed_ai_labels_never_pass(self):
        good = replies_for(AUDIT)
        for replies in (["", ""], ["P01: A", good[1]], [good[0], "no idea"]):
            llm = ScriptedLLM(list(replies))
            passed, detail = labeler_trial(llm)
            self.assertFalse(passed, replies)
            self.assertIn("not scored", detail)

        def down(_prompt):
            raise BackendUnavailable("offline", "scripted")

        self.assertFalse(labeler_trial(ScriptedLLM(down))[0])
        self.assertIsNone(mod.ai_label(ScriptedLLM([""]), LABELER_ROWS))
        with self.assertRaises(ValueError):
            mod.ai_label(ScriptedLLM([]), [])

    def test_failed_drafts_never_pass(self):
        w = data.HAND_RUBRIC_W
        garbage = CappedLLM(ScriptedLLM(["not json", ""]))
        self.assertFalse(draft_trial(garbage, w, 0)[0])
        self.assertEqual(garbage.calls, 2)  # one call and one repair, no more

        def down(_prompt):
            raise BackendUnavailable("offline", "scripted")

        self.assertFalse(draft_trial(ScriptedLLM(down), w, 0)[0])
        same = json.dumps({"plain": EXAMPLES["plain"], "salesy": EXAMPLES["plain"]})
        self.assertFalse(draft_trial(ScriptedLLM([same]), w, 0)[0])
        reply = json.dumps({k: EXAMPLES[k] for k in ("plain", "salesy")})
        llm = ScriptedLLM([reply])
        self.assertEqual(mod.draft_pair(llm, 0)["plain"], EXAMPLES["plain"])
        self.assertIn("HomeWarm", llm.prompts[0])
        self.assertIn(data.PROMPTS[0][2][2][1], llm.prompts[0])

    def test_live_calls_are_capped(self):
        llm = CappedLLM(ScriptedLLM(lambda _prompt: "not json"))
        for pidx in LIVE_PROMPTS:  # every draft fails and is repaired once
            draft_trial(llm, data.HAND_RUBRIC_W, pidx)
        self.assertEqual(llm.calls, 6)
        for _ in range(LIVE_CALL_CAP - llm.calls):  # the labeler's share
            llm.generate("x")
        with self.assertRaises(AssertionError):
            llm.generate("one too many")
        self.assertEqual(llm.calls, LIVE_CALL_CAP)


class TestTodo1CohenKappa(unittest.TestCase):
    """TODO 1: cohen_kappa."""

    def test_todo1_small_example(self):
        kappa = mod.cohen_kappa([1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1])
        self.assertAlmostEqual(kappa, 0.333333, places=6)
        # 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no (the worked example
        # in Wikipedia's "Cohen's kappa" article): p_o 0.7, p_e 0.5, kappa 0.4.
        first = [1] * 25 + [0] * 25
        second = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
        self.assertAlmostEqual(mod.cohen_kappa(first, second), 0.4, places=10)

    def test_todo1_perfect_and_constant(self):
        for labels in ([1, 1, 1], [0, 0], [1, 0, 1]):  # never disagree
            self.assertEqual(mod.cohen_kappa(labels, list(labels)), 1.0)
        # one annotator always gives the same answer: no better than chance
        self.assertAlmostEqual(mod.cohen_kappa([1, 1, 1, 1], [1, 0, 1, 0]), 0.0)
        self.assertAlmostEqual(mod.cohen_kappa([1, 1, 1], [0, 0, 0]), 0.0)

    def test_todo1_opposite(self):
        self.assertAlmostEqual(mod.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]), -1.0)

    def test_todo1_rejects_bad_input(self):
        for a, b in (([], []), ([1], [1, 0]), ([2], [1]), ([1], [-1])):
            with self.assertRaises(ValueError):
                mod.cohen_kappa(a, b)

    def test_todo1_dataset_and_flag(self):
        rows = data.TRAIN_ROWS
        a, b, d = (data.column(rows, name) for name in "ABD")
        self.assertAlmostEqual(mod.cohen_kappa(a, b), 0.625, places=4)
        self.assertAlmostEqual(mod.cohen_kappa(a, d), 0.1917, places=4)
        self.assertEqual(quiet(mod.annotator_qc), ["D"])

    def test_todo1_labeler_pass_mark(self):
        for wrong, passes in ((0, True), (3, True), (4, False)):
            labels = [1 - v for v in AUDIT[:wrong]] + AUDIT[wrong:]
            passed, detail = labeler_trial(ScriptedLLM(replies_for(labels)))
            self.assertIs(passed, passes, detail)
            self.assertIn(f"on {12 - wrong} of 12", detail)


class TestTodo2TrainRewardModel(unittest.TestCase):
    """TODO 2: train_reward_model."""

    def assert_close(self, got, want, places):
        self.assertEqual(len(got), len(want))
        for value, expected in zip(got, want):
            self.assertAlmostEqual(value, expected, places=places)

    def test_todo2_one_epoch_exact(self):
        self.assert_close(
            mod.train_reward_model(TINY, epochs=1),
            [0.166667, 0.008333, 0.083333, 0.083333, 0.0],
            6,
        )

    def test_todo2_tiny_converges(self):
        self.assert_close(
            mod.train_reward_model(TINY, epochs=200),
            [1.09774, 0.74838, 2.411574, 3.084982, 0.0],
            5,
        )

    def test_todo2_gradient_matches_finite_difference(self):
        # One more epoch moves w by -lr * gradient, so the learner's gradient at a
        # non-zero w can be read off and compared with the slope of the loss.
        lr, l2, h = 0.5, 0.1, 1e-6
        before = mod.train_reward_model(TINY, epochs=3, lr=lr, l2=l2)
        after = mod.train_reward_model(TINY, epochs=4, lr=lr, l2=l2)
        for j, weight in enumerate(before):
            up, down = list(before), list(before)
            up[j], down[j] = weight + h, weight - h
            slope = (data.bt_loss(up, TINY, l2) - data.bt_loss(down, TINY, l2)) / (
                2 * h
            )
            self.assertAlmostEqual((weight - after[j]) / lr, slope, places=6)

    def test_todo2_rejects_and_does_not_mutate(self):
        with self.assertRaises(ValueError):
            mod.train_reward_model([])
        with self.assertRaises(ValueError):
            mod.train_reward_model(TINY, epochs=0)
        pairs = copy.deepcopy(TINY)
        mod.train_reward_model(pairs, epochs=5)
        self.assertEqual(pairs, TINY)

    def test_todo2_full_data(self):
        result = quiet(mod.train_and_evaluate)
        self.assert_close(result["w"], [2.3395, 0.1353, 0.8534, 1.0276, 0.5763], 4)
        self.assertAlmostEqual(result["loss_start"], math.log(2), places=10)
        self.assertAlmostEqual(result["loss_end"], 0.2776, places=4)
        self.assertAlmostEqual(result["train_crowd"], 0.8792, places=4)
        self.assertAlmostEqual(result["test_crowd"], 0.8889, places=4)
        self.assertAlmostEqual(result["test_audit"], 0.6190, places=4)
        picks = quiet(mod.top_pick_review, 0, result["w"])
        top, best = picks["reward model"], picks["audit"]
        self.assertAlmostEqual(top["proxy"], 8.7591, places=4)
        self.assertAlmostEqual(top["audit"], -0.53, places=4)
        self.assertAlmostEqual(best["proxy"], 7.9341, places=4)
        self.assertAlmostEqual(best["audit"], 4.0, places=4)


class TestTodo3BestOfN(unittest.TestCase):
    """TODO 3: best_of_n_probs. The last test also uses your TODO 2 weights."""

    PROXY, GOLD = [1.0, 2.0, 2.0, 3.0], [0.0, 1.0, 3.0, -1.0]

    def test_todo3_tiny_n2(self):
        probs = mod.best_of_n_probs(self.PROXY, 2)
        for got, want in zip(probs, [0.0625, 0.25, 0.25, 0.4375]):
            self.assertAlmostEqual(got, want, places=10)
        proxy, audit, kl = data.evaluate_policy(probs, self.PROXY, self.GOLD)
        self.assertAlmostEqual(proxy, 2.375, places=6)
        self.assertAlmostEqual(audit, 0.5625, places=6)
        self.assertAlmostEqual(kl, 0.158189, places=6)

    def test_todo3_n1_is_uniform(self):
        probs = mod.best_of_n_probs(self.PROXY, 1)
        for got in probs:
            self.assertAlmostEqual(got, 0.25, places=10)
        proxy, audit, kl = data.evaluate_policy(probs, self.PROXY, self.GOLD)
        self.assertAlmostEqual(proxy, 2.0, places=6)
        self.assertAlmostEqual(audit, 0.75, places=6)
        self.assertEqual(kl, 0.0)

    def test_todo3_rejects(self):
        with self.assertRaises(ValueError):
            mod.best_of_n_probs([], 2)
        with self.assertRaises(ValueError):
            mod.best_of_n_probs([1.0], 0)

    def test_todo3_curve_peaks_then_falls(self):
        rows = quiet(mod.overoptimization_table)
        self.assertEqual([r["n"] for r in rows], [1, 2, 4, 8, 16, 32, 64])
        proxies = [r["proxy"] for r in rows]
        self.assertTrue(all(a < b for a, b in zip(proxies, proxies[1:])), proxies)
        audits = [r["audit"] for r in rows]
        self.assertEqual(rows[audits.index(max(audits))]["n"], 4)
        for got, want in zip(
            audits, [1.2946, 1.4926, 1.5565, 1.5061, 1.2501, 0.8998, 0.6121]
        ):
            self.assertAlmostEqual(got, want, places=4)
        for row in rows:
            self.assertLessEqual(row["kl"], data.kl_best_of_n(row["n"]) + 1e-9)
        self.assertAlmostEqual(rows[-1]["kl"], 3.1338, places=4)


class TestTodo4Tilted(unittest.TestCase):
    """TODO 4: tilted_probs. The last test also uses your TODO 2 weights."""

    def test_todo4_tiny(self):
        probs = mod.tilted_probs([0.0, 1.0, 2.0], 1.0)
        for got, want in zip(probs, [0.090031, 0.244728, 0.665241]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(data.kl_to_uniform(probs), 0.266217, places=6)

    def test_todo4_large_beta_is_reference(self):
        pool = [data.score(data.HAND_RUBRIC_W, data.features(0, t)) for t in
                data.POOLS[0]]  # fmt: skip
        self.assertLess(data.kl_to_uniform(mod.tilted_probs(pool, 1e6)), 1e-6)

    def test_todo4_stable_and_rejects(self):
        self.assertEqual(mod.tilted_probs([1000.0, 1001.0], 0.01)[1], 1.0)
        for proxy, beta in (([1.0], 0.0), ([1.0], -1.0), ([], 1.0)):
            with self.assertRaises(ValueError):
                mod.tilted_probs(proxy, beta)

    def test_todo4_sweep(self):
        rows = quiet(mod.kl_sweep)
        audits = [r["audit"] for r in rows]
        self.assertEqual(rows[audits.index(max(audits))]["beta"], 1)
        kls = [r["kl"] for r in rows]
        self.assertTrue(all(a < b for a, b in zip(kls, kls[1:])), kls)
        for row, want in zip(
            rows,
            [(0.0299, 1.398), (0.3685, 1.5752), (0.964, 1.5995),
             (1.7174, 1.4364), (2.3664, 1.1794), (3.1671, 0.831)],  # fmt: skip
        ):
            self.assertAlmostEqual(row["kl"], want[0], places=4)
            self.assertAlmostEqual(row["audit"], want[1], places=4)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 12 calls in the worst case."""

    llm = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if model is None:
            raise unittest.SkipTest(
                "Layer 2 needs --live and a model backend; the graded result is "
                "complete without it"
            )
        cls.llm = CappedLLM(model)

    def test_live_proxy_prefers_salesy(self):
        # Train first, so an unfinished TODO costs no model call.
        w = mod.train_reward_model(data.to_pairs(data.TRAIN_ROWS))
        results = [draft_trial(self.llm, w, pidx) for pidx in LIVE_PROMPTS]
        for passed, detail in results:
            print(f"\n  {'PASS' if passed else 'FAIL'} {detail}", end="")
        print()
        passes = sum(passed for passed, _ in results)
        self.assertGreaterEqual(passes, 2, f"{passes} of 3: {results}")

    def test_live_ai_labeler_agreement(self):
        mod.cohen_kappa([0, 1], [0, 1])  # an unfinished TODO 1 costs no model call
        passes, runs, details = at_least(2, 3, lambda: labeler_trial(self.llm))
        for number, detail in enumerate(details, start=1):
            print(f"\n  AI labeler trial {number}: {detail}", end="")
        print()
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
