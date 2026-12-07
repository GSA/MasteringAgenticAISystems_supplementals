"""
Chapter 1.7B Lab: Hybrid RAG+KG Context Builder (starter)

You support the ethics office of the fictional Tri-County Innovation Fund. Read
lab.md first: it explains the scenario and the guided steps.

Your job: implement the two functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. Everything else is
provided.

`python3 starter.py` runs offline at any point and shows which TODOs are done.
"""

# Default arguments are shared, read-only lab data; some names serve only the TODOs.
# pylint: disable=dangerous-default-value,unused-argument,unused-import
# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

from __future__ import annotations

import re  # noqa: F401  (for TODO 1)
from dataclasses import dataclass
from typing import Any, Optional

from grants_kg import (  # noqa: F401  (some are only for the TODOs)
    COMPLIANCE_RELS,
    DOCS,
    KG,
    MODES,
    QUESTIONS,
    SEED_TYPES,
    Doc,
    Graph,
    answer_table,
    context_table,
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


def _contexts(qids: tuple[str, ...], modes: tuple[str, ...]) -> list:
    """(question id, context) for every question and mode, or [] if unfinished."""
    try:
        return [
            (qid, build_context(QUESTIONS[qid].text, mode))
            for qid in qids
            for mode in modes
        ]
    except NotImplementedError as exc:
        print(f"{exc} not implemented: comparison skipped (no model calls)")
        return []


def compare_contexts(
    qids: tuple[str, ...] = ("Q1", "Q2", "Q3"), modes: tuple[str, ...] = MODES
) -> list[dict]:
    """Offline: evidence recall and context size for each question and mode."""
    built = _contexts(qids, modes)
    return context_table(built) if built else []


def compare_answers(
    llm: Any,
    qids: tuple[str, ...] = ("Q1", "Q2", "Q3"),
    modes: tuple[str, ...] = MODES,
) -> list[dict]:
    """Ask the model once per question and mode, and check each answer."""
    built = _contexts(qids, modes)
    if built and llm is None:
        print("SKIP: no model backend, so there are no answers to compare")
        return []
    return answer_table(llm, built, answer) if built else []


def main() -> None:
    """The offline walkthrough: the We Do demos, then your TODO status."""
    for demo in (show_data, join_demo, expand_demo):
        demo()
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
