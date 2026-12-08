"""
Chapter 6.1A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 16 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model: exactly 6 calls, made once and shared by the three tests, with no cache and
no retries by this file. Without --live, or without any model backend, they are
reported as skipped. A failed or empty model reply never passes.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
import permit_kb as kb  # noqa: E402
from labkit.errors import LabkitError  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()
QUESTIONS = kb.QUESTIONS
BY_QID = {q["qid"]: q for q in QUESTIONS}
CHUNK = {c["id"]: c for c in kb.CHUNKS}
with open(os.path.join(HERE, "fixtures", "answers.json"), encoding="utf-8") as handle:
    FIXTURES = json.load(handle)

DENSE = ["A", "B", "C"]  # the toy rankings for TODO 1
SPARSE = ["C", "D", "A"]

# Layer 2: these six questions, one model call each, and nothing else.
LIVE_HYBRID = ("Q1", "Q2", "Q4", "Q6")
LIVE_DENSE = ("Q4", "Q6")


def top_ids(search: Any, qid: str, k: int = 3) -> list:
    """The IDs a retriever returns for one labeled question."""
    return [cid for cid, _ in search(BY_QID[qid]["question"], k)]


def fixed(*ids: str) -> Any:
    """A search function that always returns these IDs, in this order."""
    return lambda _text: [(cid, 1.0) for cid in ids]


def asked(count: int) -> list:
    """`count` made-up questions whose gold passage is "G"."""
    return [{"qid": f"T{i}", "question": f"t{i}", "gold": "G"} for i in range(count)]


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_dense_matches_paraphrase(self):
        question = BY_QID["Q2"]["question"]
        self.assertEqual(mod.dense_search(question, 3), [("KB-08#1", 0.866025)])
        self.assertEqual(mod.bm25_search(question, 3), [])

    def test_bm25_finds_code_dense_misses(self):
        question = BY_QID["Q5"]["question"]
        self.assertEqual(mod.bm25_search(question, 3)[0], ("KB-06#1", 2.441614))
        self.assertEqual(mod.dense_search(question, 3), [])

    def test_dense_context_lacks_facts(self):
        expected = {
            "Q4": ["KB-10#1", "KB-06#1", "KB-09#1"],
            "Q6": ["KB-10#1", "KB-04#1", "KB-06#1"],
        }
        for qid, ids in expected.items():
            self.assertEqual(top_ids(mod.dense_search, qid), ids)
            shown = " ".join(f"{CHUNK[i]['title']} {CHUNK[i]['text']}" for i in ids)
            for fact in ("37", "PX-4471", "PX-4417", "food truck"):
                self.assertNotIn(fact.lower(), shown.lower(), f"{qid}: {fact}")

    def test_check_answer_rules(self):
        context = ["KB-02#1", "KB-10#1"]
        got = {
            name: mod.check_answer(FIXTURES[name], context, "37")
            for name in ("ok", "outside", "uncited", "not_found")
        }
        self.assertTrue(got["ok"]["grounded"] and got["ok"]["has_fact"])
        self.assertEqual(got["ok"]["cited"], ["KB-02#1"])
        self.assertFalse(got["outside"]["grounded"])
        self.assertFalse(got["uncited"]["grounded"])
        self.assertTrue(got["not_found"]["grounded"] and got["not_found"]["not_found"])

    def test_answer_prompt_has_ids_and_rule(self):
        llm = ScriptedLLM([FIXTURES["prompt_probe"]])
        result = mod.answer_with_context(llm, "Q4", ["KB-02#1", "KB-10#1"])
        self.assertEqual(len(llm.calls), 1)
        for part in ("[KB-02#1]", "NOT FOUND", BY_QID["Q4"]["question"]):
            self.assertIn(part, llm.prompts[0])
        self.assertEqual(result["context_ids"], ["KB-02#1", "KB-10#1"])


class TestTodo1RrfFuse(unittest.TestCase):
    """TODO 1: rrf_fuse."""

    def test_todo1_toy_values(self):
        self.assertEqual(
            mod.rrf_fuse(DENSE, SPARSE, alpha=0.5, k=4),
            [("A", 0.016133), ("C", 0.016133), ("B", 0.008065), ("D", 0.008065)],
        )
        # Equal scores are ordered by ID, not by which list was read first.
        self.assertEqual(mod.rrf_fuse(["Z"], ["X"]), [("X", 0.008197), ("Z", 0.008197)])

    def test_todo1_agreement_beats_single_first(self):
        self.assertEqual(mod.rrf_fuse(["X", "Y"], ["Y", "Z"])[0][0], "Y")
        # Second in both lists beats first in only one.
        self.assertEqual(
            mod.rrf_fuse(["X", "Y"], ["Z", "Y"]),
            [("Y", 0.016129), ("X", 0.008197), ("Z", 0.008197)],
        )

    def test_todo1_alpha_one_is_dense_order(self):
        self.assertEqual(
            mod.rrf_fuse(DENSE, SPARSE, alpha=1.0, k=4),
            [("A", 0.016393), ("B", 0.016129), ("C", 0.015873)],  # D scores 0
        )

    def test_todo1_alpha_zero_is_sparse_order(self):
        self.assertEqual(
            mod.rrf_fuse(DENSE, SPARSE, alpha=0.0, k=4),
            [("C", 0.016393), ("D", 0.016129), ("A", 0.015873)],  # B scores 0
        )

    def test_todo1_truncates_to_k(self):
        self.assertEqual(
            [i for i, _ in mod.rrf_fuse(DENSE, SPARSE, k=2)],
            ["A", "C"],
        )
        self.assertEqual(len(mod.rrf_fuse(DENSE, SPARSE)), 3)
        self.assertEqual(mod.rrf_fuse([], []), [])

    def test_todo1_invalid_inputs_raise(self):
        cases = {
            "alpha below 0": (DENSE, SPARSE, {"alpha": -0.1}),
            "alpha above 1": (DENSE, SPARSE, {"alpha": 1.5}),
            "k of 0": (DENSE, SPARSE, {"k": 0}),
            "repeated dense ID": (["A", "A"], SPARSE, {}),
            "repeated sparse ID": (DENSE, ["C", "C"], {}),
        }
        for name, (dense, sparse, kwargs) in cases.items():
            with self.assertRaises(ValueError, msg=name):
                mod.rrf_fuse(dense, sparse, **kwargs)


class TestTodo2Evaluate(unittest.TestCase):
    """TODO 2: evaluate."""

    def test_todo2_perfect(self):
        result = mod.evaluate(fixed("G", "x"), asked(3))
        self.assertEqual((result["recall@k"], result["mrr"]), (1.0, 1.0))
        self.assertEqual(result["ranks"], {"T0": 1, "T1": 1, "T2": 1})

    def test_todo2_mixed_ranks(self):
        replies = {
            "t0": ["G"],
            "t1": ["x", "G"],
            "t2": ["x", "y"],
            "t3": ["x", "y", "G"],
        }
        result = mod.evaluate(lambda t: fixed(*replies[t])(t), asked(4))
        self.assertEqual(result["ranks"], {"T0": 1, "T1": 2, "T2": 0, "T3": 3})
        self.assertAlmostEqual(result["recall@k"], 0.75, places=6)
        self.assertAlmostEqual(result["mrr"], 0.458333, places=6)

    def test_todo2_only_first_k_count(self):
        search = fixed("x", "y", "z", "G")
        self.assertEqual(mod.evaluate(search, asked(1))["ranks"], {"T0": 0})
        self.assertEqual(mod.evaluate(search, asked(1), k=4)["ranks"], {"T0": 4})

    def test_todo2_empty_raises(self):
        with self.assertRaises(ValueError):
            mod.evaluate(fixed("G"), [])
        with self.assertRaises(ValueError):
            mod.evaluate(fixed("G"), asked(1), k=0)

    def test_todo2_pinned_table(self):
        def hybrid(alpha):
            return lambda text: mod.hybrid_search(text, 3, alpha)

        rows = {
            "dense": (mod.dense_search, 0.625, 0.625, "11100011"),
            "bm25": (mod.bm25_search, 0.625, 0.625, "00011111"),
            "a=0.25": (hybrid(0.25), 1.0, 0.875, "21211111"),
            "a=0.50": (hybrid(0.5), 1.0, 0.729167, "21221311"),
            "a=0.75": (hybrid(0.75), 0.75, 0.6875, "11201011"),
        }
        for name, (search, recall, mrr, ranks) in rows.items():
            result = mod.evaluate(search, QUESTIONS)
            self.assertAlmostEqual(result["recall@k"], recall, places=6, msg=name)
            self.assertAlmostEqual(result["mrr"], mrr, places=6, msg=name)
            got = "".join(str(result["ranks"][q["qid"]]) for q in QUESTIONS)
            self.assertEqual(got, ranks, name)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, 6 calls in total, nothing cached."""

    results: dict = {}  # (mode, qid) -> answer record; empty means "skip"

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        llm = live_llm(needs={"text"}, call_budget=10)
        if llm is None:
            return
        # Build every context first: an unfinished TODO 1 stops here, before
        # any model call is spent.
        plan = [("hybrid", q, top_ids(mod.hybrid_search, q)) for q in LIVE_HYBRID]
        plan += [("dense", q, top_ids(mod.dense_search, q)) for q in LIVE_DENSE]
        for mode, qid, ids in plan:
            try:
                got = mod.answer_with_context(llm, qid, ids)
            except LabkitError as exc:
                got = {"error": f"{type(exc).__name__}: {exc}"}
            cls.results[mode, qid] = got
            said = got.get("answer", got.get("error"))
            print(f"\n{mode} context, {qid} {ids}: {said}")

    def setUp(self):
        if not self.results:
            self.skipTest("Layer 2 needs --live and a model backend")

    def usable(self, mode: str, qid: str) -> dict:
        """One stored result; a failed or empty reply fails the test."""
        got = self.results[mode, qid]
        self.assertNotIn("error", got, f"{mode} {qid}: the model call failed")
        self.assertTrue(got["answer"], f"{mode} {qid}: the model replied nothing")
        return got

    def test_live_hybrid_answers(self):
        passed = {}
        for qid in LIVE_HYBRID:
            got = self.usable("hybrid", qid)
            gold = BY_QID[qid]["gold"]
            passed[qid] = got["has_fact"] and gold in got["cited"] and got["grounded"]
        self.assertGreaterEqual(sum(passed.values()), 3, passed)

    def test_live_dense_miss_propagates(self):
        for qid in LIVE_DENSE:
            got = self.usable("dense", qid)
            self.assertFalse(
                got["has_fact"],
                f"{qid}: the dense context lacks the fact, so the model guessed or "
                f"it leaked into the prompt: {got['answer']}",
            )

    def test_live_citations_in_context(self):
        keys = [("hybrid", q) for q in LIVE_HYBRID]
        keys += [("dense", q) for q in LIVE_DENSE]
        grounded = {f"{m} {q}": self.usable(m, q)["grounded"] for m, q in keys}
        self.assertGreaterEqual(sum(grounded.values()), 5, grounded)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
