"""
Chapter 1.7B Lab: Hybrid RAG+KG Context Builder (starter)

You support the ethics office of the fictional Tri-County Innovation Fund. Read
lab.md first: it explains the scenario and the guided steps.

Your job: implement the two functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. Everything else is
provided.

`python3 starter.py` runs offline at any point and shows which TODOs are done.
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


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
