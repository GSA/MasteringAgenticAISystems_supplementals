"""
Chapter 1.7A Lab: Conflict-of-Interest Graph (starter)

You support the procurement integrity unit of the fictional Riverbend Transit
Authority. Read lab.md first: it explains the scenario and the guided steps.

Your job: implement the four functions marked TODO below (TODO 1 to TODO 3).
Do not change their names or signatures, because test_lab.py calls them directly.
Everything below the TODOs is provided.

`python3 starter.py` runs offline at any point and lists which TODOs are done.
"""

# The default arguments are shared, read-only lab data; imports serve the TODOs.
# pylint: disable=unused-argument,unused-import,dangerous-default-value,too-many-locals

from __future__ import annotations

import re  # noqa: F401  (you will need it in TODO 2)
from typing import Any

from kg_core import (  # noqa: F401  (some are for the TODOs)
    CORP_SUFFIXES,
    DOCS,
    FIELDS,
    NAME_KEYS,
    REGISTRY,
    SCHEMA,
    BuildReport,
    ExtractionError,
    PropertyGraph,
    SchemaError,
    Triple,
    common_investors,
    extract_triples,
    idempotency_demo,
    naive_build,
    print_report,
    report_todos,
    show_schema,
)


def validate_triple(raw: dict, schema: dict = SCHEMA) -> Triple:
    """TODO 1: check one extracted triple against the schema (rules in lab.md)."""
    raise NotImplementedError("TODO 1")


def normalize_name(text: str) -> str:
    """TODO 2: reduce a mention to a comparable key (steps in lab.md)."""
    raise NotImplementedError("TODO 2")


def resolve_entity(name: str, label: str, registry: dict = REGISTRY) -> str:
    """TODO 2: the canonical ID for a mention, or a NEW: key to be reviewed."""
    raise NotImplementedError("TODO 2")


def find_conflicts(g: PropertyGraph) -> list[dict]:
    """TODO 3: the four-hop conflict-of-interest traversal (pattern in lab.md)."""
    raise NotImplementedError("TODO 3")


# --- Provided: the pipeline around your three TODOs ---


def build_graph(
    raw_by_doc: dict, mode: str = "merge"
) -> tuple[PropertyGraph, BuildReport]:
    """Validate, link, and write every triple. mode="create" never matches."""
    g, report, new = PropertyGraph(), BuildReport(), set()
    add_node = g.create_node if mode == "create" else g.merge_node
    add_edge = g.create_edge if mode == "create" else g.merge_edge
    for doc_id, triples in raw_by_doc.items():
        for raw in triples:
            report.raw += 1
            try:
                t = validate_triple(raw)
            except SchemaError as exc:
                report.rejected.append((doc_id, str(exc)))
                continue
            if not (normalize_name(t.subject) and normalize_name(t.object)):
                report.rejected.append((doc_id, "a name has no usable words"))
                continue
            ends = []
            pairs = zip((t.subject, t.object), (t.subject_label, t.object_label))
            for name, label in pairs:
                key = resolve_entity(name, label)
                if key.startswith("NEW:"):
                    new.add(key)
                shown = name if key in new else REGISTRY[key]["name"]
                ends.append(add_node(key, label, name=shown))
            add_edge(ends[0], t.relation, ends[1], **t.props)
            report.accepted += 1
    report.new_entities = sorted(new)
    report.nodes, report.edges = g.stats()["nodes"], g.stats()["edges"]
    return g, report


def analyse(raw_by_doc: dict) -> dict:
    """Build the validated and the naive graph from the same triples; query both."""
    graph, report = build_graph(raw_by_doc)
    naive = naive_build(raw_by_doc)
    return {
        "graph": graph,
        "report": report,
        "conflicts": find_conflicts(graph),
        "common": common_investors(graph, "C-COBALT", "C-RIDGEWAY"),
        "naive_conflicts": find_conflicts(naive),
        "naive_common": common_investors(
            naive, "Cobalt Freight", "Ridgeway Fleet Services"
        ),
        "naive_nodes": naive.stats()["nodes"],
        "llm_calls": 0,
        "failures": {},
    }


def run_pipeline(llm: Any, docs: list = DOCS, cache: bool = True) -> dict:
    """Extract every filing with the model (one request each), then analyse."""
    raw_by_doc, failures = {}, {}
    for doc in docs:
        try:
            raw_by_doc[doc["id"]] = extract_triples(llm, doc, cache=cache)
        except ExtractionError as exc:
            failures[doc["id"]] = str(exc)
    result = analyse(raw_by_doc)
    result["report"].failed_docs = list(failures)
    result["report"].llm_calls = result["llm_calls"] = len(docs)
    result["failures"], result["raw_by_doc"] = failures, raw_by_doc
    return result


def main() -> None:
    """Offline tour: the schema, CREATE against MERGE, and your TODO status."""
    show_schema()
    print()
    idempotency_demo()
    print()
    sample = dict(zip(FIELDS, ("Ridgeway", "Company", "HIRED", "Lee Marsh", "Person")))
    report_todos(
        (1, "validate_triple", lambda: validate_triple(sample)),
        (2, "normalize_name, resolve_entity", lambda: resolve_entity("A", "Person")),
        (3, "find_conflicts", lambda: find_conflicts(PropertyGraph())),
    )


if __name__ == "__main__":
    main()
