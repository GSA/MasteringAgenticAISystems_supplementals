"""
Chapter 1.7A Lab: provided code for the conflict-of-interest graph. Read it,
do not edit it.

It holds the synthetic filings and entity registry of the fictional Riverbend
Transit Authority, the graph schema, a small in-memory property graph, the
guided (We Do) queries, the model extraction step, and the report printer.
Everything except `extract_triples` is deterministic standard-library Python.
The Cypher strings are for reading beside the Python: this lab never connects
to Neo4j.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

from labkit import extract_json  # noqa: E402  # pylint: disable=C0413

REPLIES_FILE = Path(__file__).resolve().parent / "fixtures" / "extract_replies.json"

# The five fields every extracted triple must carry, in checking order.
FIELDS = ("subject", "subject_label", "relation", "object", "object_label")
# The four names that identify one conflict finding.
NAME_KEYS = ("employer", "executive", "family_member", "competitor")


@dataclass
class Triple:
    """One validated fact: (subject)-[relation {props}]->(object)."""

    subject: str
    subject_label: str
    relation: str
    object: str
    object_label: str
    props: dict = field(default_factory=dict)


class SchemaError(ValueError):
    """An extracted triple does not fit the graph schema."""


class ExtractionError(RuntimeError):
    """The model call failed, or its reply held no usable list of triples."""


# ---------------------------------------------------------------------------
# Schema and registry
# ---------------------------------------------------------------------------

SCHEMA: dict[str, Any] = {
    # What an extractor may call a label (upper-cased) -> the graph's label.
    "label_aliases": {
        "COMPANY": "Company",
        "ORGANIZATION": "Company",
        "ORG": "Company",
        "FIRM": "Company",
        "BUSINESS": "Company",
        "FUND": "Company",
        "PERSON": "Person",
        "PER": "Person",
        "INDIVIDUAL": "Person",
    },
    # Allowed relationship types: (subject label, object label) pairs and props.
    "relations": {
        "EMPLOYS": {
            "pairs": [("Company", "Person")],
            "props": {"role": "str"},
            "symmetric": False,
        },
        "FAMILY_OF": {
            "pairs": [("Person", "Person")],
            "props": {"relation": "str"},
            "symmetric": True,
        },
        "INVESTED_IN": {
            "pairs": [("Company", "Company"), ("Person", "Company")],
            "props": {"amount_millions": "float", "year": "int"},
            "symmetric": False,
        },
        "COMPETES_WITH": {
            "pairs": [("Company", "Company")],
            "props": {},
            "symmetric": True,
        },
    },
    # Other verbs we accept: alias -> (canonical type, swap the two ends?).
    "rel_aliases": {
        "SIBLING_OF": ("FAMILY_OF", False),
        "SPOUSE_OF": ("FAMILY_OF", False),
        "MARRIED_TO": ("FAMILY_OF", False),
        "RELATIVE_OF": ("FAMILY_OF", False),
        "RELATED_TO": ("FAMILY_OF", False),
        "WORKS_AT": ("EMPLOYS", True),
        "WORKS_FOR": ("EMPLOYS", True),
        "EMPLOYED_BY": ("EMPLOYS", True),
        "HIRED": ("EMPLOYS", False),
        "INVESTS_IN": ("INVESTED_IN", False),
        "HOLDS_STAKE_IN": ("INVESTED_IN", False),
        "FUNDED_BY": ("INVESTED_IN", True),
        "BACKED_BY": ("INVESTED_IN", True),
        "COMPETITOR_OF": ("COMPETES_WITH", False),
        "RIVAL_OF": ("COMPETES_WITH", False),
    },
}

# Legal-form words that do not tell two companies apart.
CORP_SUFFIXES = {
    "inc",
    "incorporated",
    "llc",
    "corp",
    "corporation",
    "co",
    "ltd",
    "lp",
    "company",
}


def _entity(label: str, name: str, *aliases: str) -> dict:
    return {"label": label, "name": name, "aliases": list(aliases)}


# The unit's list of known entities: canonical ID -> label, name, aliases.
REGISTRY: dict[str, dict] = {
    "C-HARBOR": _entity("Company", "Harbor Logistics", "HarborLog"),
    "C-COBALT": _entity("Company", "Cobalt Freight"),
    "C-RIDGEWAY": _entity("Company", "Ridgeway Fleet Services", "Ridgeway"),
    "C-JUNIPER": _entity("Company", "Juniper Analytics"),
    "C-NORTHWIND": _entity("Company", "Northwind Capital"),
    "C-BLUESTEM": _entity("Company", "Bluestem Ventures", "Bluestem"),
    "P-DOKAFOR": _entity("Person", "Dana Okafor"),
    "P-SOKAFOR": _entity("Person", "Samira Okafor"),
    "P-LMARSH": _entity("Person", "Lee Marsh"),
    "P-JMARSH": _entity("Person", "Jordan Marsh"),
    "P-PNAND": _entity("Person", "Priya Nand"),
    "P-TNAND": _entity("Person", "Theo Nand"),
}

# ---------------------------------------------------------------------------
# The filings, and what a perfect pipeline would read from them
# ---------------------------------------------------------------------------

DOCS: list[dict] = [
    {
        "id": "D1",
        "kind": "vendor disclosure",
        "text": (
            "Harbor Logistics Inc. has named Dana Okafor as its chief operating "
            "officer. Bluestem Ventures LP led a $5 million investment in Harbor "
            "Logistics in 2023. The company is headquartered in Riverbend."
        ),
    },
    {
        "id": "D2",
        "kind": "ethics filing",
        "text": (
            "In the ethics filing for solicitation RFP-2026-118, Dana Okafor lists "
            "Samira Okafor as a sibling. Samira Okafor reported a $2.5 million "
            "stake in Cobalt Freight LLC, acquired in 2025."
        ),
    },
    {
        "id": "D3",
        "kind": "market note",
        "text": (
            "Cobalt Freight competes with HarborLog for the Riverbend Transit "
            "fleet-maintenance contract, and Ridgeway Fleet Services competes "
            "with both of them."
        ),
    },
    {
        "id": "D4",
        "kind": "vendor disclosure",
        "text": (
            "Lee Marsh works at Ridgeway Fleet Services Corp. as chief financial "
            "officer. Northwind Capital invested $7.5 million in Ridgeway in 2025 "
            "and $12 million in Cobalt Freight in 2024."
        ),
    },
    {
        "id": "D5",
        "kind": "ethics filing",
        "text": (
            "Jordan Marsh, spouse of Lee Marsh, holds a $0.8 million investment in "
            "Harbor Logistics made in 2024."
        ),
    },
    {
        "id": "D6",
        "kind": "vendor disclosure",
        "text": (
            "Cobalt Freight's general counsel is Priya Nand. Priya Nand's spouse, "
            "Theodore Nand, invested $1.2 million in Juniper Analytics, a "
            "transit-scheduling software firm, in 2025. Bluestem Ventures invested "
            "$3 million in Juniper Analytics in 2024. Juniper Analytics supplies "
            "scheduling software to the Riverbend Transit Authority."
        ),
    },
]


def _investment(doc: str, src: str, dst: str, amount: float, year: int) -> tuple:
    return (doc, src, "INVESTED_IN", dst, {"amount_millions": amount, "year": year})


# (filing, source ID, relationship, target ID, properties): 16 facts.
GOLD_TRIPLES: list[tuple] = [
    ("D1", "C-HARBOR", "EMPLOYS", "P-DOKAFOR", {"role": "chief operating officer"}),
    _investment("D1", "C-BLUESTEM", "C-HARBOR", 5.0, 2023),
    ("D2", "P-DOKAFOR", "FAMILY_OF", "P-SOKAFOR", {"relation": "sibling"}),
    _investment("D2", "P-SOKAFOR", "C-COBALT", 2.5, 2025),
    ("D3", "C-HARBOR", "COMPETES_WITH", "C-COBALT", {}),
    ("D3", "C-HARBOR", "COMPETES_WITH", "C-RIDGEWAY", {}),
    ("D3", "C-COBALT", "COMPETES_WITH", "C-RIDGEWAY", {}),
    ("D4", "C-RIDGEWAY", "EMPLOYS", "P-LMARSH", {"role": "chief financial officer"}),
    _investment("D4", "C-NORTHWIND", "C-RIDGEWAY", 7.5, 2025),
    _investment("D4", "C-NORTHWIND", "C-COBALT", 12.0, 2024),
    ("D5", "P-LMARSH", "FAMILY_OF", "P-JMARSH", {"relation": "spouse"}),
    _investment("D5", "P-JMARSH", "C-HARBOR", 0.8, 2024),
    ("D6", "C-COBALT", "EMPLOYS", "P-PNAND", {"role": "general counsel"}),
    ("D6", "P-PNAND", "FAMILY_OF", "P-TNAND", {"relation": "spouse"}),
    # The decoy: Juniper Analytics competes with nobody, so this is no conflict.
    _investment("D6", "P-TNAND", "C-JUNIPER", 1.2, 2025),
    _investment("D6", "C-BLUESTEM", "C-JUNIPER", 3.0, 2024),
]


def _finding(*names: str, amount: float) -> dict:
    return {**dict(zip(NAME_KEYS, names)), "amount_millions": amount}


EXPECTED_CONFLICTS: list[dict] = [
    _finding(
        "Harbor Logistics",
        "Dana Okafor",
        "Samira Okafor",
        "Cobalt Freight",
        amount=2.5,
    ),
    _finding(
        "Ridgeway Fleet Services",
        "Lee Marsh",
        "Jordan Marsh",
        "Harbor Logistics",
        amount=0.8,
    ),
]


def conflict_names(rows: Iterable[dict]) -> list[tuple]:
    """The sorted name 4-tuples of some conflict rows, for comparing findings."""
    return sorted(tuple(row[k] for k in NAME_KEYS) for row in rows)


# ---------------------------------------------------------------------------
# A small property graph (typed, directed edges with properties)
# ---------------------------------------------------------------------------


class PropertyGraph:
    """Nodes with a label and key; directed, typed edges with properties.

    `create_*` always appends, like Cypher CREATE. `merge_*` matches first, like
    Cypher MERGE. Symmetric types (FAMILY_OF, COMPETES_WITH) are stored in both
    directions, so every query can follow arrows.
    """

    def __init__(self) -> None:
        self._nodes: list[tuple] = []  # (label, key, props)
        self._index: dict[tuple, int] = {}  # (label, key) -> first node
        self._out: list[dict] = []  # node -> {rel: [(other, props)]}
        self._in: list[dict] = []

    def create_node(self, key: str, label: str, /, **props: Any) -> int:
        """Append a new node, even if one with this label and key exists."""
        node = len(self._nodes)
        self._nodes.append((label, key, dict(props)))
        self._out.append({})
        self._in.append({})
        self._index.setdefault((label, key), node)
        return node

    def merge_node(self, key: str, label: str, /, **props: Any) -> int:
        """Match (label, key) or create it, then SET the properties."""
        node = self._index.get((label, key))
        if node is None:
            return self.create_node(key, label, **props)
        self._nodes[node][2].update(props)
        return node

    def _add(self, src: int, rel: str, dst: int, props: dict) -> None:
        stored = dict(props)
        self._out[src].setdefault(rel, []).append((dst, stored))
        self._in[dst].setdefault(rel, []).append((src, stored))

    def _merge(self, src: int, rel: str, dst: int, props: dict) -> None:
        for other, stored in self._out[src].get(rel, []):
            if other == dst:
                stored.update(props)
                return
        self._add(src, rel, dst, props)

    @staticmethod
    def _symmetric(rel: str) -> bool:
        return SCHEMA["relations"].get(rel, {}).get("symmetric", False)

    def create_edge(self, src: int, rel: str, dst: int, /, **props: Any) -> None:
        """Append a new edge, even if the same one already exists."""
        self._add(src, rel, dst, props)
        if self._symmetric(rel):
            # The reverse edge: ends swapped on purpose.
            # pylint: disable-next=arguments-out-of-order
            self._add(dst, rel, src, props)

    def merge_edge(self, src: int, rel: str, dst: int, /, **props: Any) -> None:
        """Match (src, rel, dst) or create it, then SET the properties."""
        self._merge(src, rel, dst, props)
        if self._symmetric(rel):
            # The reverse edge: ends swapped on purpose.
            # pylint: disable-next=arguments-out-of-order
            self._merge(dst, rel, src, props)

    def out(self, node: int, rel: str) -> list[tuple]:
        """[(target, props)] for the `rel` edges leaving `node`."""
        return list(self._out[node].get(rel, []))

    def inc(self, node: int, rel: str) -> list[tuple]:
        """[(source, props)] for the `rel` edges arriving at `node`."""
        return list(self._in[node].get(rel, []))

    def find_key(self, key: str) -> list[int]:
        """Every node with this key, whatever its label."""
        return [n for n, (_, k, _) in enumerate(self._nodes) if k == key]

    def nodes_with_label(self, label: str) -> list[int]:
        """Every node carrying this label."""
        return [n for n, (lab, _, _) in enumerate(self._nodes) if lab == label]

    def label(self, node: int) -> str:
        return self._nodes[node][0]

    def key(self, node: int) -> str:
        return self._nodes[node][1]

    def name(self, node: int) -> str:
        """The display name, or the key when the node has no name."""
        return self._nodes[node][2].get("name") or self.key(node)

    def stats(self) -> dict:
        """Node and directed-edge counts."""
        edges = sum(len(found) for out in self._out for found in out.values())
        return {"nodes": len(self._nodes), "edges": edges}


def load_gold(
    g: PropertyGraph, mode: str = "merge", exclude: Iterable[tuple] = ()
) -> None:
    """Write the 16 gold facts into `g` once, with MERGE or with CREATE.

    `exclude` lists (source ID, relationship, target ID) facts to leave out.
    """
    if mode not in ("merge", "create"):
        raise ValueError(f"mode must be 'merge' or 'create', not {mode!r}")
    add_node = g.merge_node if mode == "merge" else g.create_node
    add_edge = g.merge_edge if mode == "merge" else g.create_edge
    skipped = set(exclude)
    nodes: dict[str, int] = {}  # each entity is written once per load
    for _, src, rel, dst, props in GOLD_TRIPLES:
        if (src, rel, dst) in skipped:
            continue
        for key in (src, dst):
            if key not in nodes:
                entry = REGISTRY[key]
                nodes[key] = add_node(key, entry["label"], name=entry["name"])
        add_edge(nodes[src], rel, nodes[dst], **props)


# ---------------------------------------------------------------------------
# We Do: the guided queries
# ---------------------------------------------------------------------------

CYPHER_MERGE_EXAMPLE = """\
// Node: MERGE on the immutable identifier, then SET what may change.
MERGE (c:Company {id: $id})
SET c.name = $name

// Relationship: MATCH both ends, MERGE the edge, SET its properties.
MATCH (investor:Company {id: $investor_id})
MATCH (target:Company {id: $target_id})
MERGE (investor)-[r:INVESTED_IN]->(target)
SET r.amount_millions = $amount_millions, r.year = $year"""

CYPHER_COMMON_INVESTORS = """\
MATCH (c1:Company {id: $company1})<-[inv1:INVESTED_IN]-(investor)
      -[inv2:INVESTED_IN]->(c2:Company {id: $company2})
RETURN investor.name AS investor,
       inv1.amount_millions AS amount1,
       inv2.amount_millions AS amount2
ORDER BY inv1.amount_millions + inv2.amount_millions DESC, investor"""

CYPHER_CONFLICTS = """\
MATCH (c:Company)-[:EMPLOYS]->(e:Person)-[:FAMILY_OF]->(f:Person)
      -[inv:INVESTED_IN]->(comp:Company)-[:COMPETES_WITH]->(c)
WHERE e <> f
RETURN DISTINCT c.name AS employer, e.name AS executive,
       f.name AS family_member, comp.name AS competitor,
       inv.amount_millions AS amount_millions
ORDER BY amount_millions IS NULL, amount_millions DESC, employer, executive"""


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def common_investors(g: PropertyGraph, key1: str, key2: str) -> list[dict]:
    """Two hops: who invested in company `key1` and also in company `key2`?

    Walk INVESTED_IN backwards from the first company, then forwards again.
    """
    rows = []
    for first in g.find_key(key1):
        for investor, deal1 in g.inc(first, "INVESTED_IN"):
            for second, deal2 in g.out(investor, "INVESTED_IN"):
                if g.key(second) == key2 and second != first:
                    rows.append(
                        {
                            "investor": g.name(investor),
                            "amount1": deal1.get("amount_millions"),
                            "amount2": deal2.get("amount_millions"),
                        }
                    )

    def order(row: dict) -> tuple:
        total = sum(_number(row[k]) or 0.0 for k in ("amount1", "amount2"))
        return -total, row["investor"]

    return sorted(rows, key=order)


def show_schema() -> None:
    """Print the labels, relationship types, and accepted aliases."""
    print("Entity labels: Company, Person")
    print("Relationship types (subject -> object):")
    for rel, rule in SCHEMA["relations"].items():
        pairs = " or ".join(f"{a}->{b}" for a, b in rule["pairs"])
        props = ", ".join(f"{k} ({v})" for k, v in rule["props"].items()) or "none"
        both = ", stored both ways" if rule["symmetric"] else ""
        print(f"  {rel}: {pairs}; props: {props}{both}")
    print("Accepted label aliases:")
    for label in ("Company", "Person"):
        names = [k for k, v in SCHEMA["label_aliases"].items() if v == label]
        print(f"  {', '.join(names)} -> {label}")
    print("Accepted relationship aliases:")
    for alias, (rel, swap) in SCHEMA["rel_aliases"].items():
        print(f"  {alias} -> {rel}{' (swap the two ends)' if swap else ''}")


def _hop_filing(src: str, rel: str, dst: str) -> str:
    """The filing that states one fact, looked up by display names."""
    for doc, first, kind, second, _ in GOLD_TRIPLES:
        names = (REGISTRY[first]["name"], REGISTRY[second]["name"])
        symmetric = SCHEMA["relations"][kind]["symmetric"]
        if kind == rel and (names == (src, dst) or symmetric and names == (dst, src)):
            return doc
    raise KeyError((src, rel, dst))


def chain_map() -> None:
    """Print each fact beside its filing, then the filings each conflict needs."""
    for doc in DOCS:
        print(f"{doc['id']} ({doc['kind']})")
        for filing, src, rel, dst, props in GOLD_TRIPLES:
            if filing != doc["id"]:
                continue
            extra = ""
            if "amount_millions" in props:
                extra = f"  (${props['amount_millions']:g}M, {props['year']})"
            arrow = "-" if SCHEMA["relations"][rel]["symmetric"] else "->"
            print(
                f"    {REGISTRY[src]['name']} -[{rel}]{arrow} "
                f"{REGISTRY[dst]['name']}{extra}"
            )
    print("\nFilings needed to see each conflict:")
    for row in EXPECTED_CONFLICTS:
        company, boss, relative, rival = (row[k] for k in NAME_KEYS)
        hops = [
            (company, "EMPLOYS", boss),
            (boss, "FAMILY_OF", relative),
            (relative, "INVESTED_IN", rival),
            (rival, "COMPETES_WITH", company),
        ]
        filings = sorted({_hop_filing(*hop) for hop in hops})
        print(f"    {company} and {rival}: {', '.join(filings)}")


def idempotency_demo() -> list[dict]:
    """Load the gold facts twice with CREATE and twice with MERGE; compare."""
    results = []
    print(f"{'two loads with':<16}{'nodes':>6}{'edges':>7}{'common-investor rows':>22}")
    for mode in ("create", "merge"):
        g = PropertyGraph()
        load_gold(g, mode)
        load_gold(g, mode)
        rows = len(common_investors(g, "C-COBALT", "C-RIDGEWAY"))
        results.append({"mode": mode, **g.stats(), "rows": rows})
        stats = g.stats()
        print(f"{mode.upper():<16}{stats['nodes']:>6}{stats['edges']:>7}{rows:>22}")
    print("\nThe same idea in Cypher:\n" + CYPHER_MERGE_EXAMPLE)
    return results


# ---------------------------------------------------------------------------
# Extraction (the only step that calls a model) and the naive baseline
# ---------------------------------------------------------------------------


def build_extraction_prompt(text: str) -> str:
    """The one-document extraction prompt."""
    return (
        "You extract facts for a compliance knowledge graph.\n"
        "Allowed entity labels: Company, Person.\n"
        "Allowed relations (subject -> object):\n"
        "- EMPLOYS: Company -> Person. props: role\n"
        "- FAMILY_OF: Person -> Person. props: relation (for example sibling, spouse)\n"
        "- INVESTED_IN: Company or Person -> Company. "
        "props: amount_millions (number), year (integer)\n"
        "- COMPETES_WITH: Company -> Company. "
        "Write one triple for every pair of competitors.\n"
        "Copy every name exactly as it is written in the text; do not expand, "
        "shorten, or correct names. State only facts the text states. Output only "
        "a JSON array of objects with keys subject, subject_label, relation, "
        "object, object_label, props.\n"
        "Text:\n"
        f"{text}"
    )


def parse_triples(reply: str) -> list[dict]:
    """The raw triple dicts in one model reply (fences and prose are fine)."""
    try:
        value: Any = extract_json(reply)
    except Exception as exc:
        raise ExtractionError(f"{type(exc).__name__}: {exc}") from exc
    if isinstance(value, dict):
        value = value.get("triples")
    if not isinstance(value, list):
        raise ExtractionError("the reply is not a JSON array of triples")
    triples = [item for item in value if isinstance(item, dict)]
    if value and not triples:
        raise ExtractionError("the JSON array holds no triple objects")
    return triples


def extract_triples(llm: Any, doc: dict, cache: bool = True) -> list[dict]:
    """Ask the model for the triples in one filing: one call, no repair retry."""
    try:
        reply = llm.generate(build_extraction_prompt(doc["text"]), cache=cache)
    except Exception as exc:
        raise ExtractionError(f"{type(exc).__name__}: {exc}") from exc
    return parse_triples(reply)


def recorded_extractions() -> dict[str, list[dict]]:
    """Triples parsed from the six hand-written replies in fixtures/."""
    replies = json.loads(REPLIES_FILE.read_text(encoding="utf-8"))
    return {doc_id: parse_triples(reply) for doc_id, reply in replies.items()}


def naive_build(raw_by_doc: dict[str, list[dict]]) -> PropertyGraph:
    """The pipeline with no schema and no linking: trust every mention.

    Nodes are keyed by the raw name and raw label. Relationship names are only
    upper-cased. Amounts are made numeric so the same queries can sort them.
    """
    g = PropertyGraph()
    for triples in raw_by_doc.values():
        for raw in triples:
            values = ["" if raw.get(f) is None else str(raw[f]).strip() for f in FIELDS]
            if not all(values):
                continue
            subject, subject_label, relation, obj, object_label = values
            props = raw.get("props")
            props = dict(props) if isinstance(props, dict) else {}
            if "amount_millions" in props:
                props["amount_millions"] = _number(props["amount_millions"])
            g.merge_edge(
                g.merge_node(subject, subject_label, name=subject),
                relation.upper().replace(" ", "_"),
                g.merge_node(obj, object_label, name=obj),
                **props,
            )
    return g


# ---------------------------------------------------------------------------
# The build report (starter.py and solution.py fill it in)
# ---------------------------------------------------------------------------


@dataclass
class BuildReport:
    """What happened while the extracted triples were written to the graph."""

    raw: int = 0
    accepted: int = 0
    rejected: list = field(default_factory=list)  # (filing, reason)
    failed_docs: list = field(default_factory=list)
    new_entities: list = field(default_factory=list)  # for a person to review
    nodes: int = 0
    edges: int = 0
    llm_calls: int = 0


def print_report(result: dict) -> None:
    """Print rejections, review flags, naive vs validated, findings, checks."""
    report = result["report"]
    print(
        f"Triples: {report.raw} extracted, {report.accepted} accepted, "
        f"{len(report.rejected)} rejected"
    )
    for doc_id, reason in report.rejected:
        print(f"  rejected {doc_id}: {reason}")
    for doc_id, reason in result["failures"].items():
        print(f"  NOT EXTRACTED {doc_id}: {reason}")
    flagged = ", ".join(report.new_entities) or "none"
    print(f"Flagged for review (not in the registry): {flagged}")
    print(f"\n{'':<30}{'naive':>7}{'validated':>11}")
    for title, naive, checked in (
        ("graph nodes", result["naive_nodes"], report.nodes),
        ("conflicts found", len(result["naive_conflicts"]), len(result["conflicts"])),
        ("common-investor rows", len(result["naive_common"]), len(result["common"])),
    ):
        print(f"{title:<30}{naive:>7}{checked:>11}")
    print("\nConflicts in the validated graph:")
    for row in result["conflicts"]:
        amount = row["amount_millions"]
        money = "an unstated amount" if amount is None else f"${amount:g}M"
        print(
            f"  {row['employer']}: {row['executive']}'s relative "
            f"{row['family_member']} put {money} into {row['competitor']}"
        )
    good = conflict_names(result["conflicts"]) == conflict_names(EXPECTED_CONFLICTS)
    shared = [row["investor"] for row in result["common"]] == ["Northwind Capital"]
    print(f"CHECK conflicts: {'PASS' if good else 'FAIL'}")
    print(f"CHECK common investor: {'PASS' if shared else 'FAIL'}")


def report_todos(*probes: tuple) -> None:
    """For each (number, name, call): is the TODO still unimplemented?"""
    for number, what, probe in probes:
        try:
            probe()
            state = "implemented; check it with test_lab.py"
        except NotImplementedError:
            state = "not implemented yet"
        print(f"TODO {number} ({what}): {state}")
