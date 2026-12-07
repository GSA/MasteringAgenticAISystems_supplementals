"""
Chapter 1.7B Lab: Hybrid RAG+KG Context Builder (reference solution)

The ethics office of the fictional Tri-County Innovation Fund keeps its rules in
documents and its relationships in a knowledge graph. This module links names in
text to graph nodes and builds a text-only, graph-only, or hybrid context.

`python3 solution.py` runs offline: the We Do demos and the context matrix.
"""

# The default arguments are shared, read-only lab data; some imports and
# arguments are used only once the TODOs are written.
# pylint: disable=dangerous-default-value,unused-argument,unused-import
# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

from __future__ import annotations

import re  # noqa: F401  (for TODO 1)
from dataclasses import dataclass
from typing import Any, Optional

from grants_kg import (  # noqa: F401  (some are only for the TODOs)
    COMPLIANCE_RELS,
    DOCS,
    GOLD,
    KG,
    MODES,
    QUESTIONS,
    SEED_TYPES,
    Doc,
    Graph,
    check_answer,
    evidence_recall,
    expand,
    expand_demo,
    format_doc,
    format_fact,
    join_demo,
    retrieve,
    show_data,
)

ANSWER_PROMPT = """\
You are a grants-ethics analyst. Answer the question using ONLY the context below.
Use DOCUMENTS for policy rules and definitions. Use GRAPH FACTS for who is \
connected to whom.
Cite the ids you used, like [D1] or [F05]. If the context does not contain what \
you need,
say INSUFFICIENT CONTEXT and name what is missing. Answer in at most 5 sentences.

{context}

QUESTION: {question}
ANSWER:"""


@dataclass
class HybridContext:
    """What the model will be shown, and which evidence went into it."""

    mode: str
    doc_ids: list[str]
    seeds: list[str]
    fact_ids: list[str]
    nodes_visited: int
    text: str

    @property
    def chars(self) -> int:
        """Context size in characters, a simple measure of cost."""
        return len(self.text)


def link_entities(
    text: str, kg: Graph = KG, allowed_types: frozenset = SEED_TYPES
) -> list[str]:
    """TODO 1: the IDs of the seed-worthy nodes that `text` mentions."""
    hits = []
    for node in kg.nodes.values():
        for alias in (node.name, *node.aliases):
            pattern = rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                start, end = match.span()
                hits.append((start, start - end, end, node.id))
    linked: list[str] = []
    covered = 0
    for start, _, end, node_id in sorted(hits):  # by start, longer first
        if start < covered:
            continue
        covered = end  # a dropped type still uses up its span
        if kg.nodes[node_id].type in allowed_types and node_id not in linked:
            linked.append(node_id)
    return linked


def build_context(
    question: str,
    mode: str,
    kg: Graph = KG,
    docs: list[Doc] = DOCS,
    k: int = 2,
    max_hops: int = 3,
    rel_types: Optional[frozenset] = COMPLIANCE_RELS,
    max_facts: int = 25,
) -> HybridContext:
    """TODO 2: assemble the "text", "graph", or "hybrid" context for a question."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of text, graph, hybrid; got '{mode}'")
    hits = [] if mode == "graph" else [doc for doc, _ in retrieve(question, docs, k)]

    seeds: list[str] = []
    if mode != "text":
        mentioned = link_entities(question, kg)
        if mode == "hybrid":
            for doc in hits:
                mentioned += link_entities(doc.text, kg)
        seeds = list(dict.fromkeys(mentioned))
    facts, depth = expand(kg, seeds, max_hops, rel_types) if seeds else ([], {})
    facts = facts[:max_facts]

    blocks = []
    if mode != "graph":
        lines = [format_doc(doc) for doc in hits] or ["(none)"]
        blocks.append("\n".join(["DOCUMENTS:", *lines]))
    if mode != "text":
        reason = "no facts within hop limit" if seeds else "no entities linked"
        lines = [format_fact(kg, fact) for fact in facts] or [f"(none: {reason})"]
        blocks.append("\n".join(["GRAPH FACTS:", *lines]))
    return HybridContext(
        mode=mode,
        doc_ids=[doc.id for doc in hits],
        seeds=seeds,
        fact_ids=[fact.id for fact in facts],
        nodes_visited=len(depth),
        text="\n\n".join(blocks),
    )


# --- Provided: asking the model, and comparing the three modes ---


def answer(llm: Any, question: str, ctx: HybridContext) -> str:
    """One model call: answer the question from this context only."""
    return llm.generate(ANSWER_PROMPT.format(context=ctx.text, question=question))


def compare_contexts(
    qids: tuple[str, ...] = ("Q1", "Q2", "Q3"), modes: tuple[str, ...] = MODES
) -> list[dict]:
    """Offline: evidence recall and context size for each question and mode."""
    try:
        built = [
            (qid, build_context(QUESTIONS[qid].text, mode))
            for qid in qids
            for mode in modes
        ]
    except NotImplementedError as exc:
        print(f"{exc} not implemented: compare_contexts skipped")
        return []
    print(
        f"{'Q':<4}{'Query class':<22}{'Mode':<8}{'Recall':>7}{'Facts':>7}"
        f"{'Nodes':>7}{'Chars':>7}"
    )
    rows = []
    for qid, ctx in built:
        row = {
            "q": qid,
            "query_class": QUESTIONS[qid].query_class,
            "mode": ctx.mode,
            "recall": evidence_recall(ctx, GOLD[qid]),
            "facts": len(ctx.fact_ids),
            "nodes": ctx.nodes_visited,
            "chars": ctx.chars,
        }
        rows.append(row)
        print(
            f"{qid:<4}{row['query_class']:<22}{ctx.mode:<8}{row['recall']:>7.2f}"
            f"{row['facts']:>7}{row['nodes']:>7}{row['chars']:>7}"
        )
    return rows


def compare_answers(
    llm: Any,
    qids: tuple[str, ...] = ("Q1", "Q2", "Q3"),
    modes: tuple[str, ...] = MODES,
) -> list[dict]:
    """Ask the model once per question and mode, and check each answer."""
    try:
        built = [
            (qid, build_context(QUESTIONS[qid].text, mode))
            for qid in qids
            for mode in modes
        ]
    except NotImplementedError as exc:
        print(f"{exc} not implemented: compare_answers skipped (no model calls)")
        return []
    if llm is None:
        print("SKIP: no model backend, so there are no answers to compare")
        return []
    print(f"{'Q':<4}{'Mode':<8}{'Check':<7}{'Chars':>6}{'Seconds':>9}")
    rows = []
    for qid, ctx in built:
        reply = answer(llm, QUESTIONS[qid].text, ctx)
        used = llm.last_usage
        row = {
            "q": qid,
            "mode": ctx.mode,
            "check": "PASS" if check_answer(qid, reply) else "FAIL",
            "chars": ctx.chars,
            "seconds": used.get("seconds", 0.0),
            "answer": reply,
        }
        rows.append(row)
        seconds = "cached" if used.get("cached") else f"{row['seconds']:.1f}"
        print(f"{qid:<4}{ctx.mode:<8}{row['check']:<7}{ctx.chars:>6}{seconds:>9}")
    return rows


def main() -> None:
    """The offline walkthrough: the We Do demos, then your TODO status."""
    show_data()
    print()
    join_demo()
    print()
    expand_demo()
    print()
    checks = (
        ("TODO 1", lambda: link_entities("")),
        ("TODO 2", lambda: build_context("policy", "text")),
    )
    finished = True
    for name, check in checks:
        try:
            check()
            print(f"{name} implemented")
        except NotImplementedError:
            finished = False
            print(f"{name} not implemented")
    if finished:
        print()
        compare_contexts()


if __name__ == "__main__":
    main()
