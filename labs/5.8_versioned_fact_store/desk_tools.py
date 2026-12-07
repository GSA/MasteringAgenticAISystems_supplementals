"""
Chapter 5.8 Lab: provided tools (read, do not edit).

The store types, the name and value normalizers, extraction, the "naive" store,
similarity search, printing, and the answer prompts. starter.py and solution.py
import these, so the provided code is the same for both.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

from desk_data import (
    CHUNKS_PROMPT,
    EXTRACTION_PROMPT,
    EXTRACTION_SCHEMA,
    QUESTIONS,
    REGISTRY,
    SCHEMA,
    SOURCES,
    TODAY,
    load_fixtures,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position
from labkit.errors import JSONError  # noqa: E402
from labkit.text import TfidfIndex  # noqa: E402

__all__ = [
    "Fact",
    "FactRecord",
    "FactStore",
    "JSONError",
    "PROBE_FACT",
    "check_answer",
    "chunks_prompt",
    "diff_from_recorded",
    "extract_facts",
    "naive_latest",
    "naive_report",
    "naive_rows",
    "parse_value",
    "print_sources",
    "print_store",
    "render_fact",
    "resolve_subject",
    "show_similarity",
    "to_facts",
    "walkthrough",
]

OUTCOMES = (
    "inserted",
    "corroborated",
    "superseded",
    "rejected",
    "disputed",
    "duplicate",
)


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    """One claim, from one source, about one attribute of one entity."""

    subject: str
    attribute: str
    value: Any  # int, or a version string such as "4.2"
    valid_from: date  # the day the claim says it takes effect
    source_id: str


# A throwaway fact: upserting it into an empty store shows whether TODO 1 is done.
PROBE_FACT = Fact("probe", "probe", 0, TODAY, "S1")


@dataclass
class FactRecord:
    """What the store keeps: a claim, its validity interval, and its provenance."""

    subject: str
    attribute: str
    value: Any
    valid_from: date
    valid_to: Optional[date]  # None = no known end; the end day is not included
    sources: list[str]
    status: str  # "current", "superseded", "disputed", or "rejected"

    def as_tuple(self) -> tuple:
        """The record in the shape of desk_data.EXPECTED_RECORDS."""
        return (
            self.subject,
            self.attribute,
            self.value,
            self.valid_from,
            self.valid_to,
            tuple(self.sources),
            self.status,
        )


class FactStore:
    """An append-mostly list of records. Nothing is ever deleted."""

    def __init__(self) -> None:
        self.records: list[FactRecord] = []
        # Filled in by build_store() so that print_store() can summarize a run.
        self.last_outcomes: list[str] = []
        self.last_problems: list[str] = []
        self.last_diff: Optional[dict[str, int]] = None

    def add(self, record: FactRecord) -> FactRecord:
        """Append a record and return it."""
        self.records.append(record)
        return record

    def history(self, subject: str, attribute: str) -> list[FactRecord]:
        """Every record for one (subject, attribute), in insertion order."""
        return [
            r for r in self.records if r.subject == subject and r.attribute == attribute
        ]

    def open_records(self, subject: str, attribute: str) -> list[FactRecord]:
        """Records with no end date that are current or disputed."""
        return [
            r
            for r in self.history(subject, attribute)
            if r.valid_to is None and r.status in ("current", "disputed")
        ]

    def table(self) -> str:
        """The records as fixed-width text rows."""
        rows = [
            f"{'subject.attribute':<34}{'value':<7}{'valid from':<12}"
            f"{'valid to':<12}{'status':<12}sources"
        ]
        for r in self.records:
            end = r.valid_to.isoformat() if r.valid_to else "open"
            if r.status == "rejected":
                end = "-"
            rows.append(
                f"{r.subject + '.' + r.attribute:<34}{str(r.value):<7}"
                f"{r.valid_from.isoformat():<12}{end:<12}{r.status:<12}"
                f"{', '.join(r.sources)}"
            )
        return "\n".join(rows)

    @classmethod
    def from_tuples(cls, rows: Iterable[tuple]) -> "FactStore":
        """Build a store from tuples shaped like EXPECTED_RECORDS."""
        store = cls()
        for subject, attribute, value, start, end, sources, status in rows:
            store.add(
                FactRecord(subject, attribute, value, start, end, list(sources), status)
            )
        return store


# ---------------------------------------------------------------------------
# Normalizing names and values
# ---------------------------------------------------------------------------


def resolve_subject(mention: str) -> Optional[str]:
    """Link a mention to one entity ID, or None when it is unknown or ambiguous."""
    words = re.sub(r"[^a-z0-9]+", " ", mention.lower()).split()
    if words:
        last = words[-1]
        if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
            words[-1] = last[:-1]
    name = " ".join(words)
    for entity, aliases in REGISTRY.items():
        if name in aliases or name == entity.replace("_", " "):
            return entity
    hits = {
        entity
        for entity, aliases in REGISTRY.items()
        if any(f" {alias} " in f" {name} " for alias in aliases)
    }
    return hits.pop() if len(hits) == 1 else None


def parse_value(attribute: str, raw: Any) -> Any:
    """An int, or a version string with at least two parts. ValueError if neither."""
    kind = SCHEMA[attribute][0]
    if isinstance(raw, bool):
        raise ValueError(f"a true/false value is not a {attribute}")
    pattern = r"\d+" if kind == "int" else r"\d+(?:\.\d+)*"
    match = re.search(pattern, str(raw))
    if match is None:
        raise ValueError(f"no number in {raw!r}")
    if kind == "int":
        return int(match.group(0))
    parts = match.group(0).split(".")
    while len(parts) > 2 and parts[-1] == "0":
        parts.pop()
    parts += ["0"] * (2 - len(parts))
    return ".".join(parts)


def _iso_date(text: str) -> Optional[date]:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def to_facts(
    sid: str, extraction: dict, sources: dict = SOURCES
) -> tuple[list[Fact], list[str]]:
    """Turn one source's extraction into Facts, plus a list of problems.

    An item is dropped, with a problem line, when its subject cannot be linked,
    the attribute does not fit that entity, or the value has no number. A
    missing effective date means the publication date; an unreadable one means
    the publication date too, and is reported.
    """
    facts: list[Fact] = []
    problems: list[str] = []
    for item in extraction.get("facts", []):
        mention = str(item.get("subject", ""))
        subject = resolve_subject(mention)
        attribute = item.get("attribute")
        if subject is None:
            problems.append(f"{sid}: unresolved subject {mention!r}")
            continue
        if attribute not in SCHEMA or subject not in SCHEMA[attribute][1]:
            problems.append(f"{sid}: {attribute!r} does not apply to {subject}")
            continue
        try:
            value = parse_value(attribute, item.get("value"))
        except ValueError:
            problems.append(
                f"{sid}: unreadable {attribute} value {item.get('value')!r}"
            )
            continue
        valid_from = sources[sid]["published"]
        given = str(item.get("effective_date") or "").strip()
        if given.lower() not in ("", "null", "none"):
            parsed = _iso_date(given)
            if parsed is None:
                problems.append(
                    f"{sid}: bad effective_date {given!r}; used the publication date"
                )
            else:
                valid_from = parsed
        facts.append(Fact(subject, attribute, value, valid_from, sid))
    return facts, problems


def extract_facts(
    llm: Any, sid: str, retries: int = 0, cache: Optional[bool] = None
) -> dict:
    """Ask the model for the facts in one source (one call, plus any retries)."""
    source = SOURCES[sid]
    prompt = EXTRACTION_PROMPT.format(
        sid=sid, published=source["published"].isoformat(), text=source["text"]
    )
    return llm.generate_json(prompt, EXTRACTION_SCHEMA, retries=retries, cache=cache)


def diff_from_recorded(extractions: dict) -> dict[str, int]:
    """Per source: how many facts differ from the recorded extraction."""

    def claims(facts: list[Fact]) -> dict:
        out: dict = {}
        for f in facts:
            out.setdefault((f.subject, f.attribute), []).append(
                (str(f.value), f.valid_from)
            )
        return {key: sorted(found) for key, found in out.items()}

    recorded = load_fixtures()
    diffs = {}
    for sid, extraction in extractions.items():
        if sid not in recorded:
            continue
        got_facts, got_problems = to_facts(sid, extraction)
        want_facts, want_problems = to_facts(sid, recorded[sid])
        got, want = claims(got_facts), claims(want_facts)
        changed = sum(got.get(key) != want.get(key) for key in {*got, *want})
        diffs[sid] = changed + abs(len(got_problems) - len(want_problems))
    return diffs


# ---------------------------------------------------------------------------
# The naive store and similarity search (We Do)
# ---------------------------------------------------------------------------


def naive_rows(extractions: dict, sources: dict = SOURCES) -> list[Fact]:
    """Every extracted fact appended to one list: no merging, no history."""
    return [
        fact
        for sid, extraction in extractions.items()
        for fact in to_facts(sid, extraction, sources)[0]
    ]


def naive_latest(
    rows: list[Fact], subject: str, attribute: str, sources: dict = SOURCES
) -> Any:
    """'Newest wins': the value from the most recently published source."""
    matches = [r for r in rows if (r.subject, r.attribute) == (subject, attribute)]
    if not matches:
        return None
    return max(
        matches, key=lambda r: (sources[r.source_id]["published"], r.source_id)
    ).value


def naive_report() -> list[Fact]:
    """Print what the naive store holds and what 'newest wins' would answer."""
    rows = naive_rows(load_fixtures())
    print(f"Naive store: {len(rows)} rows appended; no merging, dates, or authority")
    print(f"{'subject.attribute':<34}{'claims, oldest first':<24}newest wins")
    for subject, attribute in dict.fromkeys((r.subject, r.attribute) for r in rows):
        found = [r for r in rows if (r.subject, r.attribute) == (subject, attribute)]
        found.sort(key=lambda r: (SOURCES[r.source_id]["published"], r.source_id))
        claims = ", ".join(str(r.value) for r in found)
        latest = found[-1].source_id
        print(
            f"{subject + '.' + attribute:<34}{claims:<24}"
            f"{naive_latest(rows, subject, attribute)} (from {latest}, "
            f"{SOURCES[latest]['kind']}, {SOURCES[latest]['published']})"
        )
    return rows


def _index() -> TfidfIndex:
    return TfidfIndex({sid: source["text"] for sid, source in SOURCES.items()})


def show_similarity(query: str, k: int = 4) -> list[tuple[str, float]]:
    """Print the k most similar sources and what each one claims."""
    hits = _index().search(query, k)
    asked = {
        (q["subject"], q["attribute"]) for q in QUESTIONS.values() if q["text"] == query
    }
    recorded = load_fixtures()
    print(f"Top {len(hits)} sources for: {query}")
    print(f"{'ID':<4}{'score':<7}{'published':<12}{'kind':<8}claims")
    for sid, score in hits:
        facts = to_facts(sid, recorded[sid])[0]
        claims = [
            str(f.value) if asked else f"{f.subject}={f.value}"
            for f in facts
            if not asked or (f.subject, f.attribute) in asked
        ]
        source = SOURCES[sid]
        print(
            f"{sid:<4}{score:<7.3f}{source['published'].isoformat():<12}"
            f"{source['kind']:<8}{', '.join(claims) or '(none)'}"
        )
    return hits


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def print_store(store: FactStore) -> None:
    """Print the records, then the outcome of the last build_store() run."""
    print(store.table())
    if store.last_outcomes:
        counts = Counter(store.last_outcomes)
        parts = [f"{o} {counts[o]}" for o in OUTCOMES if counts[o] or o != "duplicate"]
        print(" · ".join([*parts, f"problems {len(store.last_problems)}"]))
        for problem in store.last_problems:
            print(f"  problem: {problem}")
    if store.last_diff is not None:
        total = sum(store.last_diff.values())
        where = ", ".join(sid for sid, n in store.last_diff.items() if n)
        note = f" (inspect {where})" if total else ""
        print(f"diff vs recorded extraction: {total} differences{note}")


def print_sources() -> None:
    """The source list: what each ID in the store refers to."""
    print(f"{'ID':<4}{'kind':<8}{'reputation':<12}{'published':<12}title")
    for sid, s in SOURCES.items():
        print(
            f"{sid:<4}{s['kind']:<8}{s['reputation']:<12}"
            f"{s['published'].isoformat():<12}{s['title']}"
        )


# ---------------------------------------------------------------------------
# Answering
# ---------------------------------------------------------------------------


def chunks_prompt(question: str, k: int = 3) -> str:
    """Passage grounding: the k most similar documents, with ID, title, and date."""
    passages = []
    for sid, _score in _index().search(question, k):
        s = SOURCES[sid]
        passages.append(
            f"[{sid} | {s['title']} | published {s['published'].isoformat()}]\n"
            f"{s['text']}"
        )
    return CHUNKS_PROMPT.format(
        today=TODAY.isoformat(), passages="\n\n".join(passages), question=question
    )


def render_fact(
    subject: str, attribute: str, result: dict, when: date, sources: dict = SOURCES
) -> str:
    """One line of fact grounding, built from an as_of() result."""
    name = f"FACT {subject}.{attribute}"
    if result["status"] == "unknown":
        return f"{name} UNKNOWN on {when.isoformat()}"
    disputed = result["status"] == "disputed"
    label = "" if disputed else "reputation "
    cited = "; ".join(
        f"{sid} {sources[sid]['title']} "
        f"({sources[sid]['kind']}, {label}{sources[sid]['reputation']})"
        for sid in result["sources"]
    )
    if disputed:
        values = "; ".join(str(v) for v in result["values"])
        end = f" to {result['valid_to']}" if result["valid_to"] else ""
        return (
            f"{name} DISPUTED | values {values} | valid from {result['valid_from']}"
            f"{end} | sources: {cited} | needs review"
        )
    return (
        f"{name} = {result['value']} | status {result['status']} | valid "
        f"{result['valid_from']} to {result['valid_to'] or 'open'} | sources: {cited}"
    )


_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|"
    "December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# Dates are removed before checking, so "published June 16, 2025" is not read as
# an answer of 16.
_DATE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    rf"|\b(?:{_MONTHS})\b\.? \d{{1,2}}(?:st|nd|rd|th)?\b(?:,? \d{{4}})?"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)? (?:{_MONTHS})\b\.?(?:,? \d{{4}})?"
)


def check_answer(qid: str, text: str) -> bool:
    """A keyword check of one answer (not a judge: read the answers too)."""
    low = _DATE.sub(" ", text).lower()

    def found(pattern: str) -> bool:
        return re.search(pattern, low) is not None

    if qid == "Q1":
        return found(r"\b14\b") and not found(r"\b16\b")
    if qid == "Q2":
        return "4.2" in low
    if qid == "Q3":
        return found(r"\b4\b|\bfour\b")
    if qid == "Q4":
        both = found(r"\b20\b") and found(r"\b30\b")
        return both or found(r"conflict|disput|review|inconsistent")
    raise ValueError(f"unknown question {qid!r}")


# ---------------------------------------------------------------------------
# `python3 starter.py`
# ---------------------------------------------------------------------------


def walkthrough(lab: Any) -> None:
    """We Do 1 and 3 offline, the TODO status, then one live extraction if able.

    `lab` is the starter or solution module that is being run.
    """
    print("We Do 1: similarity is not truth\n")
    show_similarity(QUESTIONS["Q1"]["text"])
    print("\nWe Do 3: the naive store (recorded extraction)\n")
    naive_report()
    print()
    checks = [
        ("TODO 1 (upsert)", lambda: lab.upsert(FactStore(), PROBE_FACT)),
        ("TODO 2 (as_of)", lambda: lab.as_of(FactStore(), "x", "y", TODAY)),
        ("TODO 3 (stale_facts)", lambda: lab.stale_facts(FactStore(), TODAY)),
    ]
    done = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done:
        print("\nThe store built from the recorded extraction\n")
        store = lab.build_store(load_fixtures())[0]
        print_store(store)
        print(f"stale: {lab.stale_facts(store, TODAY)}")
    print("\nWe Do 2: extract one source with a model\n")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    if llm is None:
        print("SKIP: no live extraction without a model backend")
        return
    try:
        facts, problems = to_facts("S5", extract_facts(llm, "S5"))
    except JSONError as exc:
        print(f"The model reply was not usable JSON: {exc}")
    else:
        for fact in facts:
            print(fact)
        print(f"problems: {problems or 'none'}")
    labkit.report()
