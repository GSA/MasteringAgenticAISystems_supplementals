"""
Chapter 6.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. The last TODO 2 test, the
workload table, needs both TODOs. Layer 2 adds three TestLive tests that call a
real model (at most 10 calls in the worst case); without --live, or without any
model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import json
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

# The most model calls Layer 2 can make: 3 + (1 + 2) + (1 + 2 + 1).
LIVE_CALL_CAP = 10


def fixture(name: str) -> dict:
    """Hand-written replies from the fixtures folder."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


CONFIDENCE = fixture("confidence.json")
SYNTHESIS = fixture("synthesis.json")
W = {item.qid: item for item in mod.WORKLOAD}
W1 = mod.W1
NEEDS = W["W1"].needs
BLENDED = [
    ("C05", 9.043455),
    ("C06", 4.947502),
    ("C07", 3.96922),
    ("C03", 3.08678),
    ("C04", 3.02101),
]
DECOMPOSED_REFS = {
    "1.1": "C01",
    "1.2": "C02",
    "1.3": "C07",
    "2.1": "C01",
    "2.2": "C02",
    "2.3": "C07",
    "3.1": "C03",
    "3.2": "C05",
    "3.3": "C04",
    "4.1": "C04",
    "4.2": "C03",
    "4.3": "C05",
}
FALLBACK_EVIDENCE = {
    "subqueries": [W1],
    "refs": {f"1.{j}": cid for j, (cid, _) in enumerate(BLENDED, start=1)},
    "chunk_ids": [cid for cid, _ in BLENDED],
    "per_subquery": [5],
    "empty": [],
    "fallback": True,
    "retrieved": 5,
}


class StubSearch:
    """A search function that records its calls and returns a fixed result."""

    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def __call__(self, query, k):
        self.calls.append((query, k))
        return list(self.hits)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_blended_query_misses_prices(self):
        top = mod.search(W1, 5)
        self.assertEqual(top, BLENDED)
        self.assertEqual(mod.coverage([cid for cid, _ in top], NEEDS), 2)
        ranking = [cid for cid, _ in mod.search(W1, 12)]
        self.assertEqual(ranking[5:], ["C01", "C11", "C10", "C02"])
        self.assertEqual(len(ranking), 9)

    def test_parser_handles_chapter_failure_modes(self):
        self.assertEqual(
            mod.naive_parse(mod.DECOMP_REPLY),
            [
                "4 sub-queries cover this question:",
                "Kestrel K8 GPU pricing per hour",
                "Osprey O4 GPU pricing per hour",
                "- Cost per fine-tuning job comparison Kestrel K8 Osprey O4",
            ],
        )
        counts = [len(mod.search(s, 3)) for s in mod.naive_parse(mod.DECOMP_REPLY)]
        self.assertEqual(counts, [0, 3, 3, 3])
        self.assertEqual(
            mod.parse_subqueries(mod.DECOMP_REPLY), list(mod.SUBQUERIES_W1)
        )
        self.assertEqual(len(mod.parse_subqueries(mod.DECOMP_REPLY, max_n=2)), 2)
        # A model's list is untrusted: it is capped, and junk gives nothing.
        flood = "\n".join(f"{i}. query number {i}" for i in range(1, 500))
        self.assertEqual(len(mod.parse_subqueries(flood)), 4)
        self.assertEqual(mod.parse_subqueries("1. " + "very long " * 100), [])
        self.assertEqual(mod.parse_subqueries("I am not able to help with that."), [])
        self.assertEqual(
            mod.parse_subqueries("1. [First sub-query]\n2. a b\n3. A B"), ["a b"]
        )
        with self.assertRaises(ValueError):
            mod.parse_subqueries(mod.DECOMP_REPLY, max_n=0)

    def test_retrieve_all_keeps_order(self):
        def slow_then_fast(query, k):
            time.sleep(0.05 if query == mod.SUBQUERIES_W1[0] else 0.0)
            return mod.search(query, k)

        expected = [mod.search(s, 3) for s in mod.SUBQUERIES_W1]
        for parallel in (True, False):
            got = mod.retrieve_all(
                mod.SUBQUERIES_W1, slow_then_fast, 3, parallel=parallel
            )
            self.assertEqual(got, expected)

    def test_latency_model(self):
        self.assertEqual(mod.estimate_ms("retrieve"), 800)
        self.assertEqual(mod.estimate_ms("decompose", 4), 1400)
        self.assertEqual(mod.estimate_ms("decompose", 4, parallel=False), 2000)
        self.assertEqual(mod.estimate_ms("ask>parametric"), 500)
        self.assertEqual(mod.estimate_ms("ask>retrieve"), 1300)
        self.assertEqual(mod.estimate_ms("ask>fallback"), 700)
        self.assertEqual(mod.estimate_ms("retrieve-empty"), 200)
        with self.assertRaises(ValueError):
            mod.estimate_ms("guess")

    def test_is_multi_part(self):
        self.assertTrue(mod.is_multi_part(W1))
        for qid in ("W2", "W3", "W4", "W5", "W6", "W7", "W8"):
            self.assertFalse(mod.is_multi_part(W[qid].query), qid)
        self.assertTrue(mod.is_multi_part("Is K8 faster? Is O4 cheaper?"))

    def test_confidence_and_synthesis_helpers(self):
        def ask(reply):
            return mod.ask_with_confidence(ScriptedLLM([reply]), W["W4"].query)

        self.assertEqual(
            ask(CONFIDENCE["w4"]), ("15 percent of 240 is 36.", "HIGH", 0.9)
        )
        self.assertEqual(ask(CONFIDENCE["nolabel"]), ("It depends.", None, 0.5))
        self.assertEqual(
            ask("It is 36.\n**Confidence:** low"), ("It is 36.", "LOW", 0.3)
        )
        self.assertEqual(ask("36. Confidence: HIGH/MEDIUM/LOW")[1:], (None, 0.5))
        self.assertEqual(ask("Confidence: HIGH"), ("", None, 0.5))
        evidence = {"refs": {"1.1": "C01", "2.2": "C02", "4.1": "C04"}}
        good = mod.check_synthesis(SYNTHESIS["good"], evidence, W["W1"].facts)
        self.assertEqual(good["facts_found"], ["6.40", "2.90"])
        self.assertEqual(good["cited"], ["1.1", "2.2", "4.1"])
        self.assertEqual(good["invalid_refs"], [])
        bad = mod.check_synthesis(SYNTHESIS["bad_ref"], evidence, W["W1"].facts)
        self.assertEqual(bad["invalid_refs"], ["9.9"])
        grouped = mod.check_synthesis("See [1.1, 3.3].", evidence)
        self.assertEqual(grouped["invalid_refs"], ["3.3"])
        self.assertFalse(mod.has_fact("It costs $26.40 per hour.", "6.40"))
        self.assertFalse(mod.has_fact("Book it a day ahead [1.5].", "5"))
        self.assertTrue(mod.has_fact("Logs are kept for 400 days.", "400"))


class TestTodo1GatherEvidence(unittest.TestCase):
    """TODO 1: gather_evidence."""

    def test_todo1_decomposed_covers_all_needs(self):
        evidence = mod.gather_evidence(W1, list(mod.SUBQUERIES_W1))
        self.assertEqual(
            evidence,
            {
                "subqueries": list(mod.SUBQUERIES_W1),
                "refs": DECOMPOSED_REFS,
                "chunk_ids": ["C01", "C02", "C07", "C03", "C05", "C04"],
                "per_subquery": [3, 3, 3, 3],
                "empty": [],
                "fallback": False,
                "retrieved": 12,
            },
        )
        self.assertEqual(mod.coverage(evidence["chunk_ids"], NEEDS), 4)

    def test_todo1_cleans_subqueries(self):
        stub = StubSearch([("C01", 1.0)])
        evidence = mod.gather_evidence(W1, ["  A ", "", "a", "B"], search_fn=stub)
        self.assertEqual(evidence["subqueries"], ["A", "B"])
        self.assertEqual(evidence["refs"], {"1.1": "C01", "2.1": "C01"})
        self.assertEqual(evidence["chunk_ids"], ["C01"])
        self.assertEqual(evidence["retrieved"], 2)

    def test_todo1_flags_empty_subquery(self):
        subqueries = [mod.SUBQUERIES_W1[0], "satellite uplink bandwidth"]
        evidence = mod.gather_evidence(W1, subqueries)
        self.assertEqual(evidence["refs"], {"1.1": "C01", "1.2": "C02", "1.3": "C07"})
        self.assertEqual(evidence["per_subquery"], [3, 0])
        self.assertEqual(evidence["empty"], [2])
        self.assertEqual(evidence["retrieved"], 3)
        self.assertFalse(evidence["fallback"])

    def test_todo1_all_empty_falls_back(self):
        subqueries = ["quantum annealing tariffs", "satellite uplink bandwidth"]
        evidence = mod.gather_evidence(W1, subqueries)
        self.assertEqual(evidence, FALLBACK_EVIDENCE)
        self.assertEqual(mod.coverage(evidence["chunk_ids"], NEEDS), 2)

    def test_todo1_empty_list_falls_back(self):
        self.assertEqual(mod.gather_evidence(W1, []), FALLBACK_EVIDENCE)
        self.assertEqual(mod.gather_evidence(W1, ["  ", ""]), FALLBACK_EVIDENCE)

    def test_todo1_search_calls_and_errors(self):
        stub = StubSearch([("C01", 1.0)])
        mod.gather_evidence(W1, ["a", "b", "c"], search_fn=stub, k_per=2)
        self.assertEqual(sorted(stub.calls), [("a", 2), ("b", 2), ("c", 2)])
        nothing = StubSearch([])
        evidence = mod.gather_evidence(W1, ["a", "b", "c"], search_fn=nothing)
        self.assertEqual(len(nothing.calls), 4)
        self.assertEqual(nothing.calls[-1], (W1, 5))
        self.assertEqual(evidence["per_subquery"], [0])
        self.assertEqual(evidence["empty"], [])
        with self.assertRaises(ValueError):
            mod.gather_evidence("   ", ["a"])
        with self.assertRaises(ValueError):
            mod.gather_evidence(W1, ["a"], k_per=0)
        with self.assertRaises(ValueError):
            mod.gather_evidence(W1, ["a"], fallback_k=0)


class TestTodo2Route(unittest.TestCase):
    """TODO 2: route."""

    def test_todo2_multi_part_decomposes(self):
        self.assertEqual(
            mod.route(W1, 0.9), mod.Route("decompose", "multi-part question")
        )

    def test_todo2_pattern_forces_retrieval(self):
        self.assertEqual(
            mod.route(W["W2"].query, 0.95),
            mod.Route("retrieve", "forced by pattern kestrel|osprey"),
        )
        self.assertEqual(
            mod.route("Is there a QUOTA for storage?").reason,
            "forced by pattern quota|pricing",
        )

    def test_todo2_asks_when_unknown(self):
        self.assertEqual(
            mod.route(W["W4"].query), mod.Route("ask", "confidence needed")
        )

    def test_todo2_threshold_boundary(self):
        query = W["W4"].query
        self.assertEqual(
            mod.route(query, 0.70),
            mod.Route("parametric", "confidence 0.70 >= 0.70"),
        )
        self.assertEqual(
            mod.route(query, 0.69),
            mod.Route("retrieve", "confidence 0.69 < 0.70"),
        )

    def test_todo2_invalid_raises(self):
        query = W["W4"].query
        for kwargs in (
            {"confidence": 1.2},
            {"confidence": -0.1},
            {"threshold": 1.5},
            {"threshold": -0.5},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                mod.route(query, **kwargs)
        with self.assertRaises(ValueError):  # checked before any routing rule
            mod.route(W1, 7.0)

    def test_todo2_run_adaptive_call_counts(self):
        def run(qid, *replies):
            llm = ScriptedLLM(list(replies))
            result = mod.run_adaptive(llm, W[qid].query)
            self.assertEqual(len(llm.calls), result["llm_calls"], qid)
            self.assertEqual(llm.remaining, 0, qid)
            return result

        forced = run("W2", SYNTHESIS["good"])
        self.assertEqual((forced["action"], forced["llm_calls"]), ("retrieve", 1))
        memory = run("W7", CONFIDENCE["w7"])
        self.assertEqual(memory["action"], "ask>parametric")
        self.assertEqual(memory["answer"], "Job logs are kept for 30 days.")
        self.assertEqual((memory["llm_calls"], memory["est_ms"]), (1, 500))
        looked_up = run("W6", CONFIDENCE["w6"], SYNTHESIS["good"])
        self.assertEqual(looked_up["action"], "ask>retrieve")
        self.assertEqual((looked_up["llm_calls"], looked_up["est_ms"]), (2, 1300))
        # Low confidence but nothing to retrieve: keep the answer from memory.
        nothing = run("W5", CONFIDENCE["w6"])
        self.assertEqual(nothing["action"], "ask>fallback")
        self.assertEqual(nothing["answer"], "Usually 24 hours ahead.")

    def test_todo2_pinned_workload_table(self):
        expected = [
            ("standard top-5", 0.750, 800.0, 8, 26, 0),
            ("always decompose", 1.000, 1400.0, 16, 20, 0),
            ("adaptive t=0.70", 0.875, 787.5, 10, 21, 1),
            ("adaptive t=0.95", 1.000, 1037.5, 12, 27, 0),
            ("adaptive t=0.70 + logs pattern", 1.000, 825.0, 10, 25, 0),
        ]
        adaptive = [
            "decompose",
            "retrieve",
            "retrieve",
            "ask>parametric",
            "ask>parametric",
            "ask>retrieve",
            "ask>parametric",
            "ask>parametric",
        ]
        cautious = [
            "decompose",
            "retrieve",
            "retrieve",
            "ask>retrieve",
            "ask>fallback",
            "ask>retrieve",
            "ask>retrieve",
            "ask>fallback",
        ]
        rows = mod.compare_strategies()
        keys = (
            "variant",
            "coverage",
            "avg_ms",
            "llm_calls",
            "chunks_sent",
            "unsupported",
        )
        self.assertEqual([tuple(row[k] for k in keys) for row in rows], expected)
        self.assertEqual(
            [row["actions"] for row in rows],
            [
                ["retrieve"] * 8,
                ["decompose"] * 8,
                adaptive,
                cautious,
                adaptive[:6] + ["retrieve"] + adaptive[7:],
            ],
        )


class CappedLLM:
    """Passes calls to the real model and refuses to exceed Layer 2's limit."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 stops at {self.cap} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 10 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        real = live_llm(needs={"text"}, call_budget=15)
        cls.llm = None if real is None else CappedLLM(real, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_decomposition_covers_needs(self):
        def trial():
            subqueries = mod.decompose(self.llm, W1)
            evidence = mod.gather_evidence(W1, subqueries)
            found = mod.coverage(evidence["chunk_ids"], NEEDS)
            ok = 2 <= len(subqueries) <= 4 and found >= 3
            return ok, f"coverage {found} of 4 from {subqueries}"

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_decomposed_answer_beats_standard(self):
        standard = mod.answer_standard(self.llm, W1)
        self.assertTrue(standard["answer"], "the model returned an empty answer")
        self.assertEqual(standard["facts_found"], [], standard["answer"])

        def trial():
            evidence = mod.gather_evidence(W1, list(mod.SUBQUERIES_W1))
            result = mod.synthesize(self.llm, W1, evidence)
            valid = len(result["cited"]) - len(result["invalid_refs"])
            ok = (
                result["facts_found"] == list(W["W1"].facts)
                and valid >= 1
                and not result["invalid_refs"]
            )
            return ok, result["answer"]

        passes, runs, details = at_least(1, 2, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")

    def test_live_router_saves_calls(self):
        forced = mod.run_adaptive(self.llm, W["W2"].query)
        self.assertEqual(forced["llm_calls"], 1)
        self.assertTrue(forced["reason"].startswith("forced"), forced["reason"])
        self.assertTrue(forced["answer"], "the model returned an empty answer")
        seen = []
        for qid in ("W4", "W5"):
            result = mod.run_adaptive(self.llm, W[qid].query)
            stated = mod.has_fact(result["answer"], W[qid].facts[0])
            seen.append((qid, result["action"], result["label"], stated))
            if result["action"] == "ask>parametric" and stated:
                return
        self.fail(f"neither W4 nor W5 was answered from memory correctly: {seen}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
