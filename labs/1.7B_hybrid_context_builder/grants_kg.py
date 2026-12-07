"""
Chapter 1.7B Lab: data and provided tools (read it, but you do not edit it).

The fictional Tri-County Innovation Fund: a financial-disclosure registry loaded
as a small knowledge graph, eight policy and program documents, three questions,
a standard-library TF-IDF retriever, and a bounded, typed graph walk.
Everything here is deterministic and offline. Every name is made up.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class Node:
    """One entity. `aliases` lists the other ways text may write its name."""

    id: str
    type: str  # Person, Org, Grant, Location
    name: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Fact:
    """One directed, typed relationship. `hop` is set by expand()."""

    id: str
    src: str
    rel: str
    dst: str
    props: dict = field(default_factory=dict)
    hop: int = 0


@dataclass(frozen=True)
class Doc:
    """One retrievable passage."""

    id: str
    text: str


@dataclass(frozen=True)
class Graph:
    """Nodes by ID, and the facts that join them."""

    nodes: dict[str, Node]
    facts: list[Fact]


@dataclass(frozen=True)
class Question:
    """A test question and the chapter's query class for it."""

    id: str
    text: str
    query_class: str


# ---------------------------------------------------------------------------
# The disclosure registry as a graph: 17 nodes, 20 facts
# ---------------------------------------------------------------------------

_NODE_ROWS: tuple[tuple, ...] = (
    ("G1", "Grant", "GR-2207", "clean-water sensor grants"),
    ("G2", "Grant", "GR-2231", "library broadband grants"),
    ("P1", "Person", "Rosa Alvarez", "R. Alvarez"),
    ("P2", "Person", "Jordan Alvarez", "J. Alvarez"),
    ("P3", "Person", "Dev Chen", "D. Chen"),
    ("P4", "Person", "Mei Chen"),
    ("P5", "Person", "Sam Iverson"),
    ("P6", "Person", "Lena Novak"),
    ("P7", "Person", "Theo Novak"),
    ("P8", "Person", "Priya Raman"),
    ("O1", "Org", "Kestrel Water Labs", "Kestrel Water Labs Inc.", "Kestrel"),
    ("O2", "Org", "Brightline Holdings", "Brightline Holdings LLC", "Brightline"),
    ("O3", "Org", "Orbit Sensing"),
    ("O4", "Org", "Harborview Capital", "Harborview"),
    ("O5", "Org", "Northgate Library Cooperative", "Northgate"),
    ("O6", "Org", "Pinecrest Analytics"),
    ("L1", "Location", "Port Ellis"),
)

_FACT_ROWS: tuple[tuple, ...] = (
    ("F01", "P1", "REVIEWS", "G1"),
    ("F02", "P3", "REVIEWS", "G1"),
    ("F03", "P5", "REVIEWS", "G1"),
    ("F04", "P6", "REVIEWS", "G2"),
    ("F05", "P1", "SPOUSE_OF", "P2"),
    ("F06", "P3", "SPOUSE_OF", "P4"),
    ("F07", "P6", "SPOUSE_OF", "P7"),
    ("F08", "P2", "HOLDS_STAKE_IN", "O2", {"amount_usd": 12000}),
    ("F09", "P4", "HOLDS_STAKE_IN", "O4", {"amount_usd": 2000}),
    ("F10", "P7", "HOLDS_STAKE_IN", "O6", {"amount_usd": 9000}),
    ("F11", "O1", "SUBSIDIARY_OF", "O2"),
    ("F12", "O3", "SUBSIDIARY_OF", "O4"),
    ("F13", "O1", "APPLIED_FOR", "G1"),
    ("F14", "O3", "APPLIED_FOR", "G1"),
    ("F15", "O5", "APPLIED_FOR", "G2"),
    ("F16", "P8", "EMPLOYED_BY", "O1", {"role": "executive director"}),
    ("F17", "O1", "LOCATED_IN", "L1"),
    ("F18", "O3", "LOCATED_IN", "L1"),
    ("F19", "O5", "LOCATED_IN", "L1"),
    ("F20", "O6", "LOCATED_IN", "L1"),
)

KG = Graph(
    nodes={row[0]: Node(row[0], row[1], row[2], row[3:]) for row in _NODE_ROWS},
    facts=[Fact(*row) for row in _FACT_ROWS],
)

# ---------------------------------------------------------------------------
# Documents, questions, and the evidence each question needs
# ---------------------------------------------------------------------------

DOCS = [
    Doc(
        "D1",
        "Grants Ethics Policy section 4.2: A reviewer must file a conflict "
        "disclosure when the reviewer or a household member (spouse or domestic "
        "partner) holds a financial interest above $7,500 in an applicant or in "
        "the parent company of an applicant.",
    ),
    Doc(
        "D2",
        "Grants Ethics Policy section 4.3: Disclosures are filed on Form ETH-7 "
        "within 10 business days of reviewer assignment. A filed disclosure can "
        "lead to recusal from scoring.",
    ),
    Doc(
        "D3",
        "Grants Ethics Policy section 2.1: A financial interest includes stock, "
        "partnership shares, and loans. Broad mutual funds that the holder does "
        "not control are not a financial interest.",
    ),
    Doc(
        "D4",
        "Program memo: The review panel for the clean-water sensor grants GR-2207 "
        "is Sam Iverson (chair), Rosa Alvarez, and Dev Chen.",
    ),
    Doc(
        "D5",
        "Application log for GR-2207: applications arrived from Kestrel Water "
        "Labs Inc. and Orbit Sensing before the deadline.",
    ),
    Doc(
        "D6",
        "Grantee news: Kestrel Water Labs names Priya Raman executive director "
        "and opens a Port Ellis field office.",
    ),
    Doc(
        "D7",
        "Program memo: Lena Novak will review the library broadband grants "
        "GR-2231. Northgate Library Cooperative submitted the only application.",
    ),
    Doc(
        "D8",
        "Ethics training note: recusal protects the integrity of a review. When "
        "in doubt, ask the ethics office before scoring applications.",
    ),
]

QUESTIONS = {
    q.id: q
    for q in (
        Question(
            "Q1",
            "What is the dollar threshold above which a household member's "
            "financial interest must be disclosed?",
            "simple factual",
        ),
        Question(
            "Q2",
            "Which GR-2207 reviewer has a family connection to the applicant "
            "Kestrel Water Labs, and through which company?",
            "multi-hop relational",
        ),
        Question(
            "Q3",
            "Under the grants ethics policy, which GR-2207 reviewers must file a "
            "conflict disclosure, and which policy section requires it?",
            "hybrid",
        ),
    )
}

GOLD = {
    "Q1": frozenset({"D1"}),
    "Q2": frozenset("F01 F05 F08 F11 F13".split()),
    "Q3": frozenset("D1 F01 F02 F05 F06 F08 F09 F11 F12 F13 F14".split()),
}

MODES = ("text", "graph", "hybrid")
SEED_TYPES = frozenset({"Person", "Org", "Grant"})
COMPLIANCE_RELS = frozenset(f.rel for f in KG.facts if f.rel != "LOCATED_IN")
STOPWORDS = frozenset(
    "a an and any are as be by do does for from has have in is it its of on or s "
    "that the their this through to under what when which who with within "
    "will".split()
)

# ---------------------------------------------------------------------------
# Text retrieval (a standard-library stand-in for vector search)
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def retrieve(query: str, docs: list[Doc], k: int = 2) -> list[tuple[Doc, float]]:
    """The k passages most similar to the query (TF-IDF cosine, scores above 0).

    Weight = term count x (ln((1+N)/(1+df)) + 1). A query word that no passage
    contains (df = 0) still counts toward the query's length.
    """
    bags = [Counter(tokenize(d.text)) for d in docs]
    df = Counter(term for bag in bags for term in bag)

    def unit(bag: Counter) -> dict[str, float]:
        weights = {
            t: count * (math.log((1 + len(docs)) / (1 + df[t])) + 1)
            for t, count in bag.items()
        }
        norm = math.sqrt(sum(w * w for w in weights.values()))
        return {t: w / norm for t, w in weights.items()} if norm else {}

    wanted = unit(Counter(tokenize(query)))
    scored = []
    for doc, bag in zip(docs, bags):
        vector = unit(bag)
        score = sum(w * vector.get(t, 0.0) for t, w in wanted.items())
        if score > 0:
            scored.append((doc, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0].id))
    return scored[:k]


# ---------------------------------------------------------------------------
# Bounded, typed graph expansion, and how context lines are written
# ---------------------------------------------------------------------------


def expand(
    kg: Graph,
    seeds: list[str],
    max_hops: int = 3,
    rel_types: Optional[frozenset] = None,
) -> tuple[list[Fact], dict[str, int]]:
    """Breadth-first walk from the seeds, following facts in both directions.

    Only facts whose type is in `rel_types` are walked (None means every type).
    Returns (facts, depth): the facts within `max_hops`, nearest first, each
    with its `hop` number, and the hop at which every visited node was reached.
    """
    allowed = sorted(
        (f for f in kg.facts if rel_types is None or f.rel in rel_types),
        key=lambda f: f.id,
    )
    depth = dict.fromkeys(seeds, 0)
    frontier = list(depth)
    for level in range(1, max_hops + 1):
        reached = []
        for node in frontier:
            for fact in allowed:
                if node not in (fact.src, fact.dst):
                    continue
                other = fact.dst if node == fact.src else fact.src
                if other not in depth:
                    depth[other] = level
                    reached.append(other)
        frontier = reached
    facts = []
    for fact in allowed:
        if fact.src in depth and fact.dst in depth:
            nearest = min(depth[fact.src], depth[fact.dst])
            if nearest < max_hops:
                facts.append(replace(fact, hop=nearest + 1))
    facts.sort(key=lambda f: (f.hop, f.id))
    return facts, depth


def format_doc(d: Doc) -> str:
    """A context line for one document: [D1] text"""
    return f"[{d.id}] {d.text}"


def format_fact(kg: Graph, f: Fact) -> str:
    """A context line for one fact: [F08] A -REL-> B (key=value)"""
    line = f"[{f.id}] {kg.nodes[f.src].name} -{f.rel}-> {kg.nodes[f.dst].name}"
    if f.props:
        pairs = ", ".join(f"{k}={v}" for k, v in sorted(f.props.items()))
        line += f" ({pairs})"
    return line


# ---------------------------------------------------------------------------
# Scoring: evidence delivered, and keyword checks on an answer
# ---------------------------------------------------------------------------


def evidence_recall(ctx: Any, gold: frozenset) -> float:
    """The share of the gold documents and facts that the context contains."""
    return len(gold & (set(ctx.doc_ids) | set(ctx.fact_ids))) / len(gold)


def check_answer(qid: str, text: str) -> bool:
    """Keyword check of an answer. It does not read negation or reasoning."""
    low = text.lower()
    if qid == "Q1":
        return "7,500" in low or "7500" in low
    if qid == "Q2":
        return "alvarez" in low and "brightline" in low
    if qid == "Q3":
        cited = any(key in low for key in ("f08", "12,000", "12000"))
        return "alvarez" in low and "4.2" in low and cited
    raise ValueError(f"unknown question id '{qid}'")


# ---------------------------------------------------------------------------
# Comparison tables (starter.py builds the contexts, these print them)
# ---------------------------------------------------------------------------


def context_table(built: list) -> list[dict]:
    """Print evidence recall and size for each (question id, context) pair."""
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


def answer_table(llm: Any, built: list, ask: Callable) -> list[dict]:
    """Ask once per (question id, context) pair and print PASS or FAIL for each."""
    print(f"{'Q':<4}{'Mode':<8}{'Check':<7}{'Chars':>6}{'Seconds':>9}")
    rows = []
    for qid, ctx in built:
        reply = ask(llm, QUESTIONS[qid].text, ctx)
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


# ---------------------------------------------------------------------------
# We Do demos
# ---------------------------------------------------------------------------

_SENTENCES = {
    "REVIEWS": "{src} reviews applications for {dst}.",
    "SPOUSE_OF": "{src} is the spouse of {dst}.",
    "HOLDS_STAKE_IN": "{src} holds a financial stake of ${amount_usd} in {dst}.",
    "SUBSIDIARY_OF": "{src} is a subsidiary of {dst}.",
    "APPLIED_FOR": "{src} applied for {dst}.",
    "EMPLOYED_BY": "{src} is employed by {dst} as {role}.",
    "LOCATED_IN": "{src} is located in {dst}.",
}


def facts_as_documents(kg: Graph = KG) -> list[Doc]:
    """Every fact written as an English sentence, so a text retriever can see it."""
    return [
        Doc(
            f.id,
            _SENTENCES[f.rel].format(
                src=kg.nodes[f.src].name, dst=kg.nodes[f.dst].name, **f.props
            ),
        )
        for f in kg.facts
    ]


def show_data() -> None:
    """We Do 1: the graph, the documents, and the three questions."""
    types = Counter(n.type for n in KG.nodes.values())
    counts = ", ".join(f"{count} {name}" for name, count in types.most_common())
    print(f"Graph: {len(KG.nodes)} nodes ({counts})")
    rels = len({f.rel for f in KG.facts})
    print(f"       {len(KG.facts)} facts over {rels} relationship types")
    for fact in KG.facts:
        print(f"  {format_fact(KG, fact)}")
    print(f"\nDocuments: {len(DOCS)}")
    for doc in DOCS:
        print(f"  {format_doc(doc)}")
    print("\nQuestions")
    for q in QUESTIONS.values():
        print(f"  {q.id} ({q.query_class}): {q.text}")


def join_demo(k: int = 10) -> dict:
    """We Do 2: can text similarity alone fetch the whole chain for Q2?"""
    corpus = DOCS + facts_as_documents(KG)
    question = QUESTIONS["Q2"].text
    ranked = retrieve(question, corpus, len(corpus))
    scores = {doc.id: 0.0 for doc in corpus}
    scores.update({doc.id: score for doc, score in ranked})
    top = [doc.id for doc, _ in ranked[:k]]
    found = [doc_id for doc_id in top if doc_id in GOLD["Q2"]]
    missing = sorted(GOLD["Q2"] - set(top))
    texts = {doc.id: doc.text for doc in corpus}

    print(f"Q2: {question}")
    print(f"Corpus: {len(DOCS)} documents + {len(KG.facts)} facts as sentences")
    print(f"Top {k} by text similarity (CHAIN marks a fact the answer needs):")
    for rank, doc_id in enumerate(top, 1):
        mark = "CHAIN" if doc_id in GOLD["Q2"] else ""
        short = (
            texts[doc_id] if len(texts[doc_id]) <= 60 else texts[doc_id][:57] + "..."
        )
        print(f"  {rank:>2}  {doc_id:<4}{scores[doc_id]:.4f}  {mark:<6}{short}")
    print(f"Chain facts retrieved: {len(found)} of {len(GOLD['Q2'])}")
    for doc_id in missing:
        print(f"  missing {doc_id} (score {scores[doc_id]:.4f}): {texts[doc_id]}")
    return {"top": top, "found": found, "missing": missing, "scores": scores}


def expand_demo() -> list[dict]:
    """We Do 3: the same walk from GR-2207 with four different budgets."""
    settings = (
        (2, COMPLIANCE_RELS, "compliance"),
        (3, COMPLIANCE_RELS, "compliance"),
        (3, None, "all"),
        (10, None, "all"),
    )
    print(f"Walk from {KG.nodes['G1'].name}")
    print(
        f"{'max_hops':>8}  {'rel_types':<11}{'facts':>6}{'nodes':>6}  "
        f"{'F08 stake':<10}F04 (GR-2231 reviewer)"
    )
    rows = []
    for hops, rel_types, label in settings:
        facts, depth = expand(KG, ["G1"], hops, rel_types)
        ids = {f.id for f in facts}
        row = {
            "max_hops": hops,
            "rel_types": label,
            "facts": len(facts),
            "nodes": len(depth),
            "has_f08": "F08" in ids,
            "has_f04": "F04" in ids,
        }
        rows.append(row)
        print(
            f"{hops:>8}  {label:<11}{row['facts']:>6}{row['nodes']:>6}  "
            f"{'yes' if row['has_f08'] else 'no':<10}"
            f"{'yes' if row['has_f04'] else 'no'}"
        )
    return rows
