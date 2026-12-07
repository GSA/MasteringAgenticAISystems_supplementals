"""
Chapter 1.7A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test class is named after the TODO it checks, so a FAIL or ERROR line
tells you what to revisit (TestTodoPipeline needs all three TODOs). Layer 2 adds
one TestLive test that calls a real model at most 18 times (hard cap: 20). It
makes no call until your code passes on the recorded replies. Without --live, or
without any model backend, it is reported as skipped.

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

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

# isort: split
import kg_core as kg  # noqa: E402

mod = load_impl()
REPLIES = json.loads(kg.REPLIES_FILE.read_text(encoding="utf-8"))
LIVE_CALL_LIMIT = 20
NORTHWIND = [{"investor": "Northwind Capital", "amount1": 12.0, "amount2": 7.5}]


def scripted(**changed):
    """The six recorded replies in filing order, with any of them replaced."""
    return ScriptedLLM([changed.get(d["id"], REPLIES[d["id"]]) for d in kg.DOCS])


def fact(subject, subject_label, relation, obj, object_label, **props):
    """One raw triple, as an extractor would return it."""
    values = (subject, subject_label, relation, obj, object_label)
    return {**dict(zip(kg.FIELDS, values)), "props": props}


def gold_graph(mode="merge", loads=1, exclude=()):
    graph = kg.PropertyGraph()
    for _ in range(loads):
        kg.load_gold(graph, mode, exclude)
    return graph


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_merge_twice_is_idempotent(self):
        graph = gold_graph(loads=2)
        self.assertEqual(graph.stats(), {"nodes": 12, "edges": 22})
        pairs = {
            (graph.key(a), graph.key(b))
            for a in graph.nodes_with_label("Company")
            for b, _ in graph.out(a, "COMPETES_WITH")
        }
        self.assertEqual(len(pairs), 6)
        for first, second in pairs:
            self.assertIn((second, first), pairs)

    def test_create_twice_duplicates(self):
        graph = gold_graph("create", loads=2)
        self.assertEqual(graph.stats(), {"nodes": 24, "edges": 44})
        rows = kg.common_investors(graph, "C-COBALT", "C-RIDGEWAY")
        self.assertEqual(rows, NORTHWIND * 2)

    def test_common_investors_two_hop(self):
        graph = gold_graph()
        self.assertEqual(
            kg.common_investors(graph, "C-COBALT", "C-RIDGEWAY"), NORTHWIND
        )
        self.assertEqual(
            kg.common_investors(graph, "C-HARBOR", "C-JUNIPER"),
            [{"investor": "Bluestem Ventures", "amount1": 5.0, "amount2": 3.0}],
        )
        self.assertEqual(kg.common_investors(graph, "C-HARBOR", "C-COBALT"), [])

    def test_extraction_prompt_lists_schema(self):
        prompt = kg.build_extraction_prompt(kg.DOCS[0]["text"])
        for word in [*kg.SCHEMA["relations"], "Company", "Person"]:
            self.assertIn(word, prompt)
        self.assertEqual(len(kg.SCHEMA["relations"]), 4)
        self.assertIn("exactly as it is written", prompt)
        self.assertTrue(prompt.endswith(kg.DOCS[0]["text"]))

    def test_extract_triples_parses_reply(self):
        llm = ScriptedLLM([REPLIES["D1"], REPLIES["D4"], "no json here"])
        self.assertEqual(len(kg.extract_triples(llm, kg.DOCS[0])), 3)
        self.assertEqual(len(kg.extract_triples(llm, kg.DOCS[3])), 3)
        with self.assertRaises(kg.ExtractionError):
            kg.extract_triples(llm, kg.DOCS[0])
        sizes = {k: len(v) for k, v in kg.recorded_extractions().items()}
        self.assertEqual(sizes, {"D1": 3, "D2": 2, "D3": 3, "D4": 3, "D5": 2, "D6": 5})


class TestTodo1ValidateTriple(unittest.TestCase):
    """TODO 1: validate_triple."""

    def assert_rejected(self, raw, message):
        with self.assertRaises(kg.SchemaError) as caught:
            mod.validate_triple(raw)
        self.assertEqual(str(caught.exception), message)

    def test_todo1_canonical(self):
        raw = fact(
            " Harbor Logistics Inc. ",
            "Company",
            "EMPLOYS",
            "Dana Okafor",
            "Person",
            role=" chief operating officer ",
        )
        self.assertEqual(
            mod.validate_triple(raw),
            kg.Triple(
                "Harbor Logistics Inc.",
                "Company",
                "EMPLOYS",
                "Dana Okafor",
                "Person",
                {"role": "chief operating officer"},
            ),
        )

    def test_todo1_aliases(self):
        triple = mod.validate_triple(
            fact("Northwind Capital", "Fund", "holds-stake-in", "Ridgeway", " org ")
        )
        self.assertEqual(
            (triple.subject_label, triple.relation, triple.object_label),
            ("Company", "INVESTED_IN", "Company"),
        )
        spouse = mod.validate_triple(
            fact("Jordan Marsh", "PERSON", "spouse of", "Lee Marsh", "individual")
        )
        self.assertEqual(spouse.relation, "FAMILY_OF")
        self.assertEqual(spouse.subject, "Jordan Marsh")
        rivals = mod.validate_triple(
            fact("Ridgeway", "Company", "competes with", "HarborLog", "Company")
        )
        self.assertEqual(rivals.relation, "COMPETES_WITH")

    def test_todo1_reversal_keeps_role(self):
        raw = fact(
            "Lee Marsh",
            "Person",
            "WORKS_AT",
            "Ridgeway",
            "Company",
            role="chief financial officer",
        )
        self.assertEqual(
            mod.validate_triple(raw),
            kg.Triple(
                "Ridgeway",
                "Company",
                "EMPLOYS",
                "Lee Marsh",
                "Person",
                {"role": "chief financial officer"},
            ),
        )
        backed = mod.validate_triple(
            fact("Juniper Analytics", "Company", "BACKED_BY", "Bluestem", "Company")
        )
        self.assertEqual(
            (backed.subject, backed.relation, backed.object),
            ("Bluestem", "INVESTED_IN", "Juniper Analytics"),
        )

    def test_todo1_unknown_values_are_named(self):
        self.assert_rejected(
            fact("Harbor", "Organization", "HEADQUARTERED_IN", "Riverbend", "Location"),
            "unknown label 'Location'",
        )
        self.assert_rejected(
            fact("Juniper", "Company", "supplies", "Riverbend", "Organization"),
            "unknown relation 'SUPPLIES'",
        )

    def test_todo1_domain_and_range(self):
        self.assert_rejected(
            fact("Priya Nand", "Person", "EMPLOYS", "Cobalt Freight", "Company"),
            "EMPLOYS expects Company->Person, got Person->Company",
        )
        self.assert_rejected(
            fact("Cobalt Freight", "Company", "INVESTED_IN", "Priya Nand", "Person"),
            "INVESTED_IN expects Company->Company or Person->Company, "
            "got Company->Person",
        )

    def test_todo1_coercion_and_missing_field(self):
        base = ("Samira Okafor", "Person", "INVESTED_IN", "Cobalt Freight", "Company")
        good = mod.validate_triple(
            fact(*base, amount_millions="$1,200.5", year=" 2025 ", source="D2")
        )
        self.assertEqual(good.props, {"amount_millions": 1200.5, "year": 2025})
        self.assertIsInstance(good.props["year"], int)
        bad = mod.validate_triple(
            fact(*base, amount_millions="about five", year="2025.5")
        )
        self.assertEqual(bad.props, {})
        no_props = dict(zip(kg.FIELDS, base))
        self.assertEqual(mod.validate_triple(no_props).props, {})
        self.assert_rejected({**no_props, "object": "  "}, "missing field 'object'")
        self.assert_rejected({**no_props, "subject": None}, "missing field 'subject'")
        del no_props["relation"]
        self.assert_rejected(no_props, "missing field 'relation'")


class TestTodo2ResolveEntity(unittest.TestCase):
    """TODO 2: normalize_name and resolve_entity."""

    def test_todo2_legal_suffixes(self):
        cases = {
            "Harbor Logistics Inc.": "harbor logistics",
            "Cobalt Freight, LLC": "cobalt freight",
            "The Bluestem Ventures L.P.": "bluestem ventures",
            "Ridgeway Fleet Services Co., Ltd.": "ridgeway fleet services",
            "Smith & Sons": "smith and sons",
            "Company": "company",
        }
        for mention, key in cases.items():
            self.assertEqual(mod.normalize_name(mention), key, mention)
        self.assertEqual(
            mod.resolve_entity("Ridgeway Fleet Services Corp.", "Company"),
            "C-RIDGEWAY",
        )

    def test_todo2_aliases_and_unknown_names(self):
        for mention, key in (
            ("HarborLog", "C-HARBOR"),
            ("Ridgeway", "C-RIDGEWAY"),
            ("Bluestem", "C-BLUESTEM"),
        ):
            self.assertEqual(mod.resolve_entity(mention, "Company"), key)
        # Close to "Theo Nand", but a pipeline must not guess.
        self.assertEqual(
            mod.resolve_entity("Theodore Nand", "Person"), "NEW:Person:theodore nand"
        )

    def test_todo2_possessive_and_case(self):
        for mention in ("cobalt freight's", "COBALT FREIGHT’S", " Cobalt Freight "):
            self.assertEqual(mod.resolve_entity(mention, "Company"), "C-COBALT")
        self.assertEqual(mod.resolve_entity("dana OKAFOR", "Person"), "P-DOKAFOR")

    def test_todo2_label_scoped(self):
        self.assertEqual(
            mod.resolve_entity("Northwind Capital", "Person"),
            "NEW:Person:northwind capital",
        )

    def test_todo2_empty_name_raises(self):
        for mention in ("", "   ", "The"):
            with self.assertRaises(ValueError):
                mod.resolve_entity(mention, "Company")


class TestTodo3FindConflicts(unittest.TestCase):
    """TODO 3: find_conflicts, on the gold graph (no TODO 1 or 2 needed)."""

    def test_todo3_gold_conflicts_ranked(self):
        self.assertEqual(mod.find_conflicts(gold_graph()), kg.EXPECTED_CONFLICTS)
        # A stake with no stated amount is still a conflict, and ranks last.
        stake = ("P-SOKAFOR", "INVESTED_IN", "C-COBALT")
        graph = gold_graph(exclude=[stake])
        graph.merge_edge(
            graph.find_key(stake[0])[0], stake[1], graph.find_key(stake[2])[0]
        )
        rows = mod.find_conflicts(graph)
        self.assertEqual(
            [(r["executive"], r["amount_millions"]) for r in rows],
            [("Lee Marsh", 0.8), ("Dana Okafor", None)],
        )

    def test_todo3_needs_the_competition_edge(self):
        graph = gold_graph(exclude=[("C-HARBOR", "COMPETES_WITH", "C-COBALT")])
        self.assertEqual(mod.find_conflicts(graph), kg.EXPECTED_CONFLICTS[1:])

    def test_todo3_rows_are_distinct(self):
        graph = gold_graph("create", loads=2)
        self.assertEqual(mod.find_conflicts(graph), kg.EXPECTED_CONFLICTS)

    def test_todo3_empty_graph(self):
        self.assertEqual(mod.find_conflicts(kg.PropertyGraph()), [])


class TestTodoPipeline(unittest.TestCase):
    """All three TODOs together, on six recorded replies."""

    def test_pipeline_fixture_counts(self):
        llm = scripted()
        report = mod.run_pipeline(llm, cache=False)["report"]
        self.assertEqual(len(llm.calls), 6)  # one request per filing, no repair
        self.assertEqual(
            (report.raw, report.accepted, report.failed_docs, report.llm_calls),
            (18, 15, [], 6),
        )
        self.assertEqual(
            report.rejected,
            [
                ("D1", "unknown label 'Location'"),
                ("D6", "EMPLOYS expects Company->Person, got Person->Company"),
                ("D6", "unknown relation 'SUPPLIES'"),
            ],
        )
        self.assertEqual(report.new_entities, ["NEW:Person:theodore nand"])
        self.assertEqual((report.nodes, report.edges), (12, 21))

    def test_pipeline_answers(self):
        result = mod.run_pipeline(scripted(), cache=False)
        self.assertEqual(result["conflicts"], kg.EXPECTED_CONFLICTS)
        self.assertEqual(result["common"], NORTHWIND)
        graph = result["graph"]
        new = graph.find_key("NEW:Person:theodore nand")
        self.assertEqual([graph.name(n) for n in new], ["Theodore Nand"])
        broken = mod.run_pipeline(scripted(D6="I cannot help."), cache=False)
        self.assertEqual(broken["report"].failed_docs, ["D6"])
        self.assertEqual(broken["conflicts"], kg.EXPECTED_CONFLICTS)

    def test_pipeline_naive_fragments(self):
        result = mod.run_pipeline(scripted(), cache=False)
        self.assertEqual(result["naive_conflicts"], [])
        self.assertEqual(result["naive_common"], [])
        self.assertEqual(result["naive_nodes"], 23)
        # With consistent names the naive graph can match, even with text amounts.
        clean = [
            fact("A Co", "Company", "EMPLOYS", "Bo", "Person"),
            fact("Bo", "Person", "FAMILY_OF", "Cy", "Person"),
            fact("Cy", "Person", "INVESTED_IN", "D Co", "Company", amount_millions="2"),
            fact("D Co", "Company", "COMPETES_WITH", "A Co", "Company"),
        ]
        rows = mod.find_conflicts(kg.naive_build({"X": clean}))
        self.assertEqual([r["amount_millions"] for r in rows], [2.0])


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
    """Layer 2: a real model, no cache, at most 3 runs of 6 calls."""

    llm: Any = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_LIMIT)
        cls.llm = None if model is None else CappedLLM(model, LIVE_CALL_LIMIT)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_pipeline_recovers_conflicts(self):
        offline = mod.run_pipeline(scripted(), cache=False)
        self.assertEqual(
            offline["conflicts"],
            kg.EXPECTED_CONFLICTS,
            "pass Layer 1 first (no model call was made)",
        )

        def trial():
            result = mod.run_pipeline(self.llm, cache=False)
            found = kg.conflict_names(result["conflicts"])
            investors = [row["investor"] for row in result["common"]]
            # A filing that was never extracted cannot count as a good run.
            passed = (
                not result["failures"]
                and found == kg.conflict_names(kg.EXPECTED_CONFLICTS)
                and investors == ["Northwind Capital"]
            )
            detail = (
                f"{'PASS' if passed else 'FAIL'}: conflicts "
                f"{[f'{row[0]} / {row[3]}' for row in found]}; common investors "
                f"{investors}; not extracted {result['failures'] or 'none'}; "
                f"naive found {len(result['naive_conflicts'])}"
            )
            print(f"\nlive run {detail}")
            return passed, detail

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
