"""
Chapter 1.7A Lab: Conflict-of-Interest Graph (reference solution)

Turns the Riverbend Transit Authority's short filings into a schema-checked
knowledge graph and flags conflicts of interest by a four-hop traversal.
`python3 solution.py` runs offline; `run_pipeline(llm)` uses a real model.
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
    values = {}
    for name in FIELDS:
        text = "" if raw.get(name) is None else str(raw[name]).strip()
        if not text:
            raise SchemaError(f"missing field '{name}'")
        values[name] = text
    labels = []
    for name in ("subject_label", "object_label"):
        label = schema["label_aliases"].get(values[name].upper())
        if label is None:
            raise SchemaError(f"unknown label '{values[name]}'")
        labels.append(label)
    ends = [(values["subject"], labels[0]), (values["object"], labels[1])]
    rel = values["relation"].upper().replace(" ", "_").replace("-", "_")
    if rel not in schema["relations"]:
        if rel not in schema["rel_aliases"]:
            raise SchemaError(f"unknown relation '{rel}'")
        rel, swap = schema["rel_aliases"][rel]
        if swap:
            ends.reverse()
    (subject, subject_label), (obj, object_label) = ends
    rule = schema["relations"][rel]
    if (subject_label, object_label) not in rule["pairs"]:
        allowed = " or ".join(f"{a}->{b}" for a, b in rule["pairs"])
        got = f"{subject_label}->{object_label}"
        raise SchemaError(f"{rel} expects {allowed}, got {got}")
    given = raw["props"] if isinstance(raw.get("props"), dict) else {}
    props: dict[str, Any] = {}
    for name, kind in rule["props"].items():
        text = "" if given.get(name) is None else str(given[name]).strip()
        try:
            if kind == "float":
                props[name] = float(text.replace("$", "").replace(",", ""))
            elif kind == "int":
                props[name] = int(text)
            elif text:
                props[name] = text
        except ValueError:
            pass  # an unreadable property is dropped; the fact itself stands
    return Triple(subject, subject_label, rel, obj, object_label, props)


def normalize_name(text: str) -> str:
    """TODO 2: reduce a mention to a comparable key (steps in lab.md)."""
    s = text.strip().lower().replace("’", "'").replace("&", " and ")
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[.,'\"()]", "", s)
    words = s.split()
    if words[:1] == ["the"]:
        words = words[1:]
    while len(words) > 1 and words[-1] in CORP_SUFFIXES:
        words.pop()
    return " ".join(words)


def resolve_entity(name: str, label: str, registry: dict = REGISTRY) -> str:
    """TODO 2: the canonical ID for a mention, or a NEW: key to be reviewed."""
    key = normalize_name(name)
    if not key:
        raise ValueError(f"no usable name in {name!r}")
    for entity_id, entry in registry.items():
        known = [entry["name"], *entry["aliases"]]
        if entry["label"] == label and key in map(normalize_name, known):
            return entity_id
    return f"NEW:{label}:{key}"


def find_conflicts(g: PropertyGraph) -> list[dict]:
    """TODO 3: the four-hop conflict-of-interest traversal (pattern in lab.md)."""
    found: dict[tuple, dict] = {}
    for company in g.nodes_with_label("Company"):
        for boss, _ in g.out(company, "EMPLOYS"):
            for relative, _ in g.out(boss, "FAMILY_OF"):
                for rival, deal in g.out(relative, "INVESTED_IN"):
                    labels = (g.label(boss), g.label(relative), g.label(rival))
                    if boss == relative or labels != ("Person", "Person", "Company"):
                        continue
                    if all(x != company for x, _ in g.out(rival, "COMPETES_WITH")):
                        continue
                    names = tuple(map(g.name, (company, boss, relative, rival)))
                    row = dict(zip(NAME_KEYS, names))
                    found[names] = {
                        **row,
                        "amount_millions": deal.get("amount_millions"),
                    }

    def order(row: dict) -> tuple:
        amount = row["amount_millions"]
        return amount is None, -(amount or 0), row["employer"], row["executive"]

    return sorted(found.values(), key=order)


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
