"""
Chapter 1.7B Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 17 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model: usually 10 calls, never more than 15 (hard cap: 20). Each one first checks
your context offline, so unfinished or wrong code costs no model call. Without
--live, or without any model backend, they are reported as skipped.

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
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

# isort: split
import grants_kg as data  # noqa: E402

mod = load_impl()
with open(os.path.join(HERE, "fixtures", "answers.json"), encoding="utf-8") as handle:
    ANSWERS = json.load(handle)

Q1, Q2, Q3 = (data.QUESTIONS[qid].text for qid in ("Q1", "Q2", "Q3"))
DOC = {doc.id: doc for doc in data.DOCS}
LIVE_CALL_LIMIT = 20
ALIAS_SENTENCE = (
    "Kestrel Water Labs Inc. and KESTREL both applied; Brightliner buses are "
    "unrelated; see Brightline Holdings LLC."
)
# A two-node graph where an Org's name hides inside a Location's name.
TINY = data.Graph(
    nodes={
        "X1": data.Node("X1", "Org", "Cedar"),
        "X2": data.Node("X2", "Location", "Cedar Point"),
    },
    facts=[data.Fact("T1", "X1", "LOCATED_IN", "X2")],
)
# (evidence recall, facts, nodes visited, characters) per question and mode.
MATRIX = {
    ("Q1", "text"): (1.00, 0, 0, 448),
    ("Q1", "graph"): (0.00, 0, 0, 39),
    ("Q1", "hybrid"): (1.00, 0, 0, 489),
    ("Q2", "text"): (0.00, 0, 0, 382),
    ("Q2", "graph"): (1.00, 12, 11, 640),
    ("Q2", "hybrid"): (1.00, 12, 11, 1024),
    ("Q3", "text"): (0.09, 0, 0, 435),
    ("Q3", "graph"): (0.91, 12, 11, 640),
    ("Q3", "hybrid"): (1.00, 12, 11, 1077),
}


def quietly(func, *args):
    """Run a printing demo without cluttering the test output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


def walk(seeds, hops, rel_types):
    """Fact IDs and node count of one expansion."""
    facts, depth = data.expand(data.KG, seeds, hops, rel_types)
    return [f.id for f in facts], len(depth)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_guided_corpus_and_ranking(self):
        for doc in data.DOCS:
            for hidden in ("Brightline", "Jordan Alvarez", "12000", "12,000"):
                self.assertNotIn(hidden, doc.text, doc.id)
        expected = {Q1: ["D1", "D3"], Q2: ["D5", "D1"], Q3: ["D1", "D2"]}
        for question, ids in expected.items():
            hits = data.retrieve(question, data.DOCS, 2)
            self.assertEqual([d.id for d, _ in hits], ids)

    def test_guided_join_demo(self):
        result = quietly(data.join_demo)
        self.assertEqual(len(result["top"]), 10)
        self.assertEqual(len(result["found"]), 3)
        self.assertEqual(result["missing"], ["F05", "F08"])
        self.assertEqual(result["scores"]["F05"], 0.0)
        self.assertEqual(result["scores"]["F08"], 0.0)

    def test_guided_expand_hop_budget(self):
        two, nodes = walk(["G1"], 2, data.COMPLIANCE_RELS)
        self.assertEqual((len(two), nodes), (10, 11))
        self.assertFalse({"F08", "F09"} & set(two))
        three, nodes = walk(["G1"], 3, data.COMPLIANCE_RELS)
        self.assertEqual((len(three), nodes), (12, 11))
        self.assertTrue({"F08", "F09"} <= set(three))

    def test_guided_expand_hub_noise(self):
        three, nodes = walk(["G1"], 3, None)
        self.assertEqual((len(three), nodes), (16, 14))
        self.assertIn("F19", three)
        self.assertNotIn("F04", three)
        far, nodes = walk(["G1"], 10, None)
        self.assertEqual((len(far), nodes), (20, 17))
        self.assertIn("F04", far)

    def test_guided_answer_prompt_and_checks(self):
        ctx = mod.HybridContext(
            "hybrid", ["D1"], [], [], 0, "DOCUMENTS:\n" + data.format_doc(DOC["D1"])
        )
        llm = ScriptedLLM([ANSWERS["Q1_hybrid"]])
        self.assertEqual(mod.answer(llm, Q1, ctx), ANSWERS["Q1_hybrid"])
        self.assertEqual(len(llm.calls), 1)
        for part in (ctx.text, Q1, "INSUFFICIENT CONTEXT"):
            self.assertIn(part, llm.prompts[0])
        for qid in ("Q1", "Q2", "Q3"):
            self.assertTrue(data.check_answer(qid, ANSWERS[f"{qid}_hybrid"]), qid)
        self.assertFalse(data.check_answer("Q2", ANSWERS["Q2_text"]))
        self.assertFalse(data.check_answer("Q3", ANSWERS["Q3_graph"]))


class TestTodo1LinkEntities(unittest.TestCase):
    """TODO 1: link_entities."""

    def test_todo1_aliases_collapse(self):
        self.assertEqual(mod.link_entities(ALIAS_SENTENCE), ["O1", "O2"])

    def test_todo1_word_boundaries_and_case(self):
        self.assertEqual(mod.link_entities("Brightliner coaches"), [])
        self.assertEqual(mod.link_entities("Round GR-22071 is not ours"), [])
        self.assertEqual(mod.link_entities("kestrel water labs"), ["O1"])
        self.assertEqual(mod.link_entities("Signed: (r. alvarez)."), ["P1"])

    def test_todo1_first_mention_order(self):
        self.assertEqual(mod.link_entities(DOC["D4"].text), ["G1", "P5", "P1", "P3"])

    def test_todo1_type_filter(self):
        text = DOC["D6"].text
        self.assertEqual(mod.link_entities(text), ["O1", "P8"])
        with_places = data.SEED_TYPES | {"Location"}
        self.assertEqual(
            mod.link_entities(text, allowed_types=with_places), ["O1", "P8", "L1"]
        )
        # A dropped match still uses up its words: no "Cedar" inside "Cedar Point".
        self.assertEqual(mod.link_entities("Visit Cedar Point today.", TINY), [])
        self.assertEqual(mod.link_entities("Cedar bid again.", TINY), ["X1"])

    def test_todo1_no_mentions(self):
        self.assertEqual(mod.link_entities(Q1), [])
        self.assertEqual(mod.link_entities(""), [])


class TestTodo2BuildContext(unittest.TestCase):
    """TODO 2: build_context."""

    def test_todo2_text_mode_has_no_graph(self):
        ctx = mod.build_context(Q2, "text")
        self.assertEqual(ctx.mode, "text")
        self.assertEqual(ctx.doc_ids, ["D5", "D1"])
        self.assertEqual((ctx.seeds, ctx.fact_ids, ctx.nodes_visited), ([], [], 0))
        lines = ["DOCUMENTS:", *(data.format_doc(DOC[i]) for i in ("D5", "D1"))]
        self.assertEqual(ctx.text, "\n".join(lines))
        self.assertEqual(mod.build_context(Q2, "text", k=1).doc_ids, ["D5"])
        self.assertEqual(mod.build_context("zebra", "text").text, "DOCUMENTS:\n(none)")

    def test_todo2_graph_mode_links_question_only(self):
        ctx = mod.build_context(Q2, "graph")
        self.assertEqual((ctx.mode, ctx.doc_ids), ("graph", []))
        self.assertEqual(ctx.seeds, ["G1", "O1"])
        self.assertEqual(
            ctx.fact_ids, "F01 F02 F03 F11 F13 F14 F16 F05 F06 F08 F12 F09".split()
        )
        self.assertEqual(ctx.nodes_visited, 11)
        self.assertNotIn("DOCUMENTS", ctx.text)
        self.assertTrue(
            ctx.text.startswith("GRAPH FACTS:\n[F01] Rosa Alvarez -REVIEWS-> GR-2207\n")
        )
        near = mod.build_context(Q2, "graph", max_hops=1)
        self.assertEqual(near.fact_ids, "F01 F02 F03 F11 F13 F14 F16".split())
        every = mod.build_context(Q2, "graph", rel_types=None)
        self.assertIn("F17", every.fact_ids)
        tiny = mod.build_context("Who is Cedar?", "graph", kg=TINY, rel_types=None)
        self.assertEqual((tiny.seeds, tiny.fact_ids), (["X1"], ["T1"]))

    def test_todo2_hybrid_seeds_question_then_docs(self):
        ctx = mod.build_context(Q2, "hybrid")
        self.assertEqual(ctx.mode, "hybrid")
        self.assertEqual(ctx.doc_ids, ["D5", "D1"])
        self.assertEqual(ctx.seeds, ["G1", "O1", "O3"])
        self.assertEqual(
            ctx.fact_ids, "F01 F02 F03 F11 F12 F13 F14 F16 F05 F06 F08 F09".split()
        )
        self.assertTrue(ctx.text.startswith("DOCUMENTS:\n[D5] "))
        self.assertIn("\n\nGRAPH FACTS:\n[F01] ", ctx.text)
        self.assertIn("[D1]", ctx.text)
        self.assertIn("[F08]", ctx.text)
        # The question's own link (Dev Chen) comes before the document's.
        memo = [data.Doc("X1", "Zebra permit filed by Mei Chen.")]
        own = mod.build_context("zebra permit for Dev Chen", "hybrid", docs=memo)
        self.assertEqual((own.doc_ids, own.seeds), (["X1"], ["P3", "P4"]))

    def test_todo2_no_seeds_no_walk(self):
        ctx = mod.build_context(Q1, "graph")
        self.assertEqual((ctx.seeds, ctx.fact_ids, ctx.nodes_visited), ([], [], 0))
        self.assertEqual(ctx.text, "GRAPH FACTS:\n(none: no entities linked)")
        stuck = mod.build_context(Q2, "graph", max_hops=0)
        self.assertEqual((stuck.fact_ids, stuck.nodes_visited), ([], 2))
        self.assertEqual(stuck.text, "GRAPH FACTS:\n(none: no facts within hop limit)")

    def test_todo2_max_facts_keeps_nearest(self):
        ctx = mod.build_context(Q3, "graph", max_facts=5)
        self.assertEqual(ctx.fact_ids, ["F01", "F02", "F03", "F13", "F14"])
        self.assertEqual(ctx.nodes_visited, 11)
        self.assertEqual(len(ctx.text.split("\n")), 6)

    def test_todo2_bad_mode_raises(self):
        with self.assertRaises(ValueError) as caught:
            mod.build_context(Q1, "vector")
        self.assertEqual(
            str(caught.exception),
            "mode must be one of text, graph, hybrid; got 'vector'",
        )

    def test_todo2_recall_matrix(self):
        for (qid, mode), expected in MATRIX.items():
            ctx = mod.build_context(data.QUESTIONS[qid].text, mode)
            recall = round(data.evidence_recall(ctx, data.GOLD[qid]), 2)
            got = (recall, len(ctx.fact_ids), ctx.nodes_visited, ctx.chars)
            self.assertEqual(got, expected, f"{qid} {mode}")


class CappedLLM:
    """Refuses any request past the limit, so Layer 2 cannot overspend."""

    def __init__(self, llm: Any, limit: int):
        self.llm, self.limit, self.calls = llm, limit, 0

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls >= self.limit:
            raise RuntimeError(f"Layer 2 call limit of {self.limit} reached")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 5 checks of 3 runs each."""

    llm: Any = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_LIMIT)
        cls.llm = None if model is None else CappedLLM(model, LIVE_CALL_LIMIT)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def context(self, qid, mode):
        """Build the context and check it offline, before spending any call."""
        ctx = mod.build_context(data.QUESTIONS[qid].text, mode)
        recall = round(data.evidence_recall(ctx, data.GOLD[qid]), 2)
        self.assertEqual(
            (recall, len(ctx.fact_ids), ctx.nodes_visited, ctx.chars),
            MATRIX[(qid, mode)],
            f"pass Layer 1 first: wrong {mode} context for {qid} (no model call made)",
        )
        return ctx

    def two_of_three(self, qid, ctx, want_pass):
        """At least 2 of 3 non-empty replies pass (or fail) the answer check."""

        def trial():
            reply = mod.answer(self.llm, data.QUESTIONS[qid].text, ctx).strip()
            # An empty reply is never a good run, whichever result we expect.
            good = bool(reply) and data.check_answer(qid, reply) is want_pass
            return good, " ".join(reply.split())[:300] or "(empty reply)"

        passes, runs, details = at_least(2, 3, trial)
        wanted = "passed" if want_pass else "failed"
        print(f"\n{qid} {ctx.mode}: {passes} of {runs} replies {wanted} the check")
        self.assertGreaterEqual(passes, 2, f"{qid} {ctx.mode}: {details}")

    def test_live_hybrid_answers_each_class(self):
        contexts = {qid: self.context(qid, "hybrid") for qid in ("Q1", "Q2", "Q3")}
        for qid, ctx in contexts.items():
            with self.subTest(qid=qid):
                self.two_of_three(qid, ctx, want_pass=True)

    def test_live_text_only_fails_relational(self):
        self.two_of_three("Q2", self.context("Q2", "text"), want_pass=False)

    def test_live_graph_only_misses_policy(self):
        self.two_of_three("Q3", self.context("Q3", "graph"), want_pass=False)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
