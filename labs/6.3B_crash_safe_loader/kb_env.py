"""
Chapter 6.3B Lab: the world your loader runs in. Read it; do not edit it.

It holds a synthetic knowledge-base feed, a hashing embedder, two stores that
share no transaction, and deterministic failure injection:

    VectorStore  a dict with Milvus-like upsert, insert, and delete
    MetaStore    sqlite3: one version pointer per document, dead letters, and
                 the watermark
    FaultPlan    makes one chosen write fail, and chosen upserts time out

Standard library only. Every document is made up.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

DIM = 64
STOP = frozenset(
    "the and for you your may are with within any can has have how many what that "
    "this from per every each under more than when into all".split()
)

Row = Dict[str, Any]
Doc = Dict[str, Any]


# ---------------------------------------------------------------- embedding
def tokenize(text: str) -> List[str]:
    """Lowercase words and numbers of 3+ characters, without stop words."""
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) >= 3 and token not in STOP
    ]


def embed(text: str) -> List[float]:
    """A unit-length hashing embedding; text with no tokens gives [] (malformed)."""
    tokens = tokenize(text)
    if not tokens:
        return []
    vector = [0.0] * DIM
    for token in tokens:
        vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    return [round(x / norm, 6) for x in vector]


def cosine(a: List[float], b: List[float]) -> float:
    """Dot product of two unit vectors."""
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------- source feed
def _doc(
    doc_id: str,
    version: int,
    updated_at: str,
    title: str,
    *paragraphs: str,
    deleted: bool = False,
) -> Doc:
    return {
        "doc_id": doc_id,
        "version": version,
        "updated_at": updated_at,
        "title": title,
        "body": "\n\n".join(paragraphs),
        "deleted": deleted,
    }


_APPEAL = (
    "You may appeal a benefits decision within {} days of the date on your notice."
)
_SUBMIT = (
    "Submit the appeal form through the online portal or mail it to the Appeals Unit."
)

SOURCE_DOCS: Tuple[Doc, ...] = (
    _doc(
        "KB-101",
        1,
        "2026-03-01T09:00:00Z",
        "Filing an appeal",
        _APPEAL.format(30),
        _SUBMIT,
    ),
    _doc(
        "KB-102",
        1,
        "2026-03-01T10:00:00Z",
        "Income limits",
        "Household income limits are updated every April based on federal poverty "
        "guidelines.",
        "A household of three may earn up to 2,850 dollars per month and still "
        "qualify.",
    ),
    _doc(
        "KB-103",
        1,
        "2026-03-01T11:00:00Z",
        "Uploading documents",
        "Upload pay stubs and identity documents as PDF or JPG files under 10 "
        "megabytes each.",
    ),
    _doc(
        "KB-104",
        1,
        "2026-03-01T12:00:00Z",
        "Winter heating pilot",
        "The winter heating assistance pilot pays up to 300 dollars toward heating "
        "bills.",
        "Apply between November 1 and February 28 at any county office.",
    ),
    _doc(
        "KB-105",
        1,
        "2026-03-01T13:00:00Z",
        "Office hours",
        "County benefits offices are open Monday to Friday from 8 a.m. to 5 p.m.",
    ),
    # Written while the first nightly run (as_of 02:00) is still working.
    _doc(
        "KB-106",
        1,
        "2026-03-02T02:04:00Z",
        "Fee waivers",
        "Applicants with no income can request a waiver of the document copy fee.",
    ),
    _doc(
        "KB-101",
        2,
        "2026-03-02T15:00:00Z",
        "Filing an appeal",
        _APPEAL.format(45),
        _SUBMIT,
    ),
    _doc(
        "KB-104",
        2,
        "2026-03-02T16:00:00Z",
        "Winter heating pilot",
        deleted=True,
    ),
    _doc(
        "KB-107",
        1,
        "2026-03-02T17:00:00Z",
        "Language access",
        "Free interpreters are available in more than 40 languages at every office.",
        "Ask for an interpreter when you book an appointment or call the help line.",
    ),
    _doc(
        "KB-108",
        1,
        "2026-03-02T18:00:00Z",
        "Childcare subsidy",
        "Childcare subsidies cover up to 80 percent of approved provider costs.",
        "| | |\n|---|---|",  # an empty table: no tokens, so a malformed vector
    ),
)

RUNS: Tuple[Tuple[str, str], ...] = (
    ("R1", "2026-03-02T02:00:00Z"),
    ("R2", "2026-03-03T02:00:00Z"),
    ("R3", "2026-03-04T02:00:00Z"),
)
R2_TRANSIENT = (1, 2)  # in R2 the first two upsert attempts time out
APPEAL_QUESTION = "How many days do I have to file an appeal?"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def hours_before(timestamp: str, hours: int) -> str:
    """The timestamp `hours` earlier, in the same fixed UTC format."""
    earlier = datetime.strptime(timestamp, TIME_FORMAT) - timedelta(hours=hours)
    return earlier.strftime(TIME_FORMAT)


class SourceFeed:
    """The system of record. Fixed-format UTC timestamps compare as strings."""

    def __init__(self, docs: Iterable[Doc]) -> None:
        self.docs = [dict(doc) for doc in docs]

    def changed_since(self, since: str, as_of: str) -> List[Doc]:
        """Latest version of each document with since < updated_at <= as_of."""
        latest: Dict[str, Doc] = {}
        for doc in self.docs:
            if since < doc["updated_at"] <= as_of:
                seen = latest.get(doc["doc_id"])
                if seen is None or doc["version"] > seen["version"]:
                    latest[doc["doc_id"]] = doc
        return sorted(latest.values(), key=lambda d: (d["updated_at"], d["doc_id"]))

    def truth(self, as_of: str) -> Dict[str, Doc]:
        """What the source says at `as_of`, deletions (tombstones) included."""
        return {doc["doc_id"]: doc for doc in self.changed_since("", as_of)}


def chunk_rows(doc: Doc, run_id: str) -> List[Row]:
    """One row per paragraph, with a stable, version-scoped chunk ID."""
    if doc["deleted"]:
        return []
    paragraphs = [p.strip() for p in doc["body"].split("\n\n") if p.strip()]
    return [
        {
            "chunk_id": f"{doc['doc_id']}@v{doc['version']}#{i}",
            "source_id": doc["doc_id"],
            "version": doc["version"],
            "ordinal": i,
            "text": text,
            "vector": embed(text),
            "run_id": run_id,
        }
        for i, text in enumerate(paragraphs)
    ]


# ---------------------------------------------------------------- failures
class TransientError(Exception):
    """A timeout that is worth retrying."""


class RejectedBatch(Exception):
    """The store refused the whole batch and did not say which row was bad."""


class LoadAborted(Exception):
    """The retries ran out."""


class StoreError(Exception):
    """An injected, ordinary failure of one write (a dropped connection)."""


class SimulatedCrash(BaseException):
    """The process died. Not an Exception, so `except Exception` cannot catch it."""


MODES = ("before", "torn", "after")


class FaultPlan:
    """Deterministic failure injection for one run.

    Every store write is numbered 1, 2, 3, ... (`ops`). The write numbered
    `crash_at_op` fails at one of three points:

    - mode="before": nothing of the write happens;
    - mode="torn":   the first half of a multi-row vector write happens (a
                     metadata write is one SQLite transaction, so it rolls back);
    - mode="after":  the whole write happens, and then the failure.

    The failure is a crash (SimulatedCrash): the process is dead, so every later
    write fails too, even one in a `finally` block. With error=True it is instead
    a one-off StoreError that ordinary code could catch.
    `transient_upserts` lists the upsert attempts (1, 2, ...) that time out.
    """

    def __init__(
        self,
        crash_at_op: Optional[int] = None,
        transient_upserts: Iterable[int] = (),
        *,
        mode: str = "before",
        error: bool = False,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.crash_at_op = crash_at_op
        self.transient_upserts = frozenset(transient_upserts)
        self.mode = mode
        self.error = error
        self.ops = 0
        self.upsert_attempts = 0
        self.log: List[str] = []
        self.fired = False

    def tick(self, name: str) -> None:
        """Count one write that is about to start."""
        if self.fired and not self.error:
            raise SimulatedCrash(f"the process is dead; {name} never ran")
        self.ops += 1
        self.log.append(name)
        if self.mode == "before":
            self.settle()

    def settle(self) -> None:
        """Fail now if the current write is the one chosen to fail."""
        if self.ops == self.crash_at_op and not self.fired:
            self.fired = True
            kind = StoreError if self.error else SimulatedCrash
            raise kind(f"failure at write {self.ops} ({self.log[-1]}, {self.mode})")

    def landed(self, items: List[Any]) -> List[Any]:
        """The part of a multi-item write that reaches the store."""
        if self.mode == "torn" and self.ops == self.crash_at_op and not self.fired:
            return items[: len(items) // 2]
        return items

    def times_out(self) -> bool:
        """Count one upsert attempt and say whether it times out."""
        self.upsert_attempts += 1
        return self.upsert_attempts in self.transient_upserts


@contextlib.contextmanager
def _write(
    faults: Optional[FaultPlan], name: str
) -> Iterator[Callable[[List[Any]], List[Any]]]:
    """Wrap one store write; yields the filter for what actually lands."""
    if faults is None:
        yield lambda items: items
        return
    faults.tick(name)
    try:
        yield faults.landed
    finally:
        faults.settle()


# ---------------------------------------------------------------- stores
class VectorStore:
    """A dict standing in for a vector database server.

    It outlives a crashed loader, as a server would. A batch with one malformed
    vector is rejected whole.
    """

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.faults: Optional[FaultPlan] = None
        self.upsert_calls = 0
        self._rows: Dict[str, Row] = {}
        self._auto = 0

    def _check(self, rows: List[Row]) -> None:
        if any(len(row["vector"]) != self.dim for row in rows):
            raise RejectedBatch(f"batch of {len(rows)} rejected: malformed vector")

    def upsert(self, rows: List[Row]) -> None:
        """Write rows under their chunk_id, replacing any row with that ID."""
        with _write(self.faults, "vector.upsert") as landed:
            self.upsert_calls += 1
            if self.faults is not None and self.faults.times_out():
                raise TransientError("vector store timed out")
            self._check(rows)
            for row in landed(list(rows)):
                self._rows[row["chunk_id"]] = dict(row)

    def insert(self, rows: List[Row]) -> None:
        """Append rows under new auto IDs; nothing checks for duplicates."""
        with _write(self.faults, "vector.insert") as landed:
            self._check(rows)
            for row in landed(list(rows)):
                self._auto += 1
                self._rows[f"auto-{self._auto}"] = dict(row)

    def delete(self, ids: Iterable[str]) -> None:
        """Delete the listed keys; keys that are not there are ignored."""
        self._remove("vector.delete", [key for key in ids if key in self._rows])

    def delete_source(self, source_id: str, keep: Iterable[str] = ()) -> None:
        """Delete every row of one document except the keys in `keep`."""
        kept = set(keep)
        self._remove(
            "vector.delete_source",
            [k for k in self.ids_for_source(source_id) if k not in kept],
        )

    def _remove(self, name: str, keys: List[str]) -> None:
        with _write(self.faults, name) as landed:
            for key in landed(keys):
                self._rows.pop(key, None)

    def get(self, key: str) -> Optional[Row]:
        row = self._rows.get(key)
        return None if row is None else dict(row)

    def rows(self) -> List[Tuple[str, Row]]:
        return [(key, dict(row)) for key, row in self._rows.items()]

    def count(self) -> int:
        return len(self._rows)

    def ids_for_source(self, source_id: str) -> List[str]:
        return sorted(
            k for k, row in self._rows.items() if row["source_id"] == source_id
        )


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS documents(doc_id TEXT PRIMARY KEY, version INTEGER, "
    "status TEXT, chunk_ids TEXT, run_id TEXT)",
    "CREATE TABLE IF NOT EXISTS dead_letter(doc_id TEXT, version INTEGER, "
    "chunk_id TEXT, reason TEXT, run_id TEXT, "
    "PRIMARY KEY(doc_id, version, chunk_id))",
    "CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT)",
)


class MetaStore:
    """The relational side: each write is one SQLite transaction."""

    def __init__(self, path: str = ":memory:") -> None:
        self.faults: Optional[FaultPlan] = None
        self.db = sqlite3.connect(path)
        with self.db:
            for statement in _SCHEMA:
                self.db.execute(statement)

    def close(self) -> None:
        self.db.close()

    def _commit(self, name: str, sql: str, params: Tuple[Any, ...]) -> None:
        with _write(self.faults, name) as landed:
            with self.db:
                self.db.execute(sql, params)
                if self.faults is not None and not landed([sql]):
                    self.faults.settle()  # fail inside the transaction: rolls back

    def commit_document(
        self,
        doc_id: str,
        version: int,
        status: str,
        chunk_ids: List[str],
        run_id: str,
    ) -> None:
        """Move the document's pointer: this is what readers trust."""
        self._commit(
            "meta.commit_document",
            "INSERT INTO documents(doc_id, version, status, chunk_ids, run_id) "
            "VALUES(?, ?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET "
            "version = excluded.version, status = excluded.status, "
            "chunk_ids = excluded.chunk_ids, run_id = excluded.run_id",
            (doc_id, version, status, json.dumps(chunk_ids), run_id),
        )

    def dead_letter(
        self, doc_id: str, version: int, chunk_id: str, reason: str, run_id: str
    ) -> None:
        """Set one bad chunk aside for a person; a repeat changes nothing."""
        self._commit(
            "meta.dead_letter",
            "INSERT OR IGNORE INTO dead_letter(doc_id, version, chunk_id, reason, "
            "run_id) VALUES(?, ?, ?, ?, ?)",
            (doc_id, version, chunk_id, reason, run_id),
        )

    def set_watermark(self, timestamp: str) -> None:
        self._commit(
            "meta.set_watermark",
            "INSERT INTO state(key, value) VALUES('watermark', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (timestamp,),
        )

    def documents(self) -> Dict[str, Dict[str, Any]]:
        found = self.db.execute(
            "SELECT doc_id, version, status, chunk_ids, run_id FROM documents "
            "ORDER BY doc_id"
        ).fetchall()
        return {
            doc_id: {
                "version": version,
                "status": status,
                "chunk_ids": json.loads(chunk_ids),
                "run_id": run_id,
            }
            for doc_id, version, status, chunk_ids, run_id in found
        }

    def current(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """The committed record for one document, or None."""
        return self.documents().get(doc_id)

    def get_watermark(self) -> Optional[str]:
        row = self.db.execute(
            "SELECT value FROM state WHERE key = 'watermark'"
        ).fetchone()
        return None if row is None else row[0]

    def dead_letters(self) -> List[Tuple[str, int, str, str]]:
        """(doc_id, version, chunk_id, reason), in a fixed order."""
        return self.db.execute(
            "SELECT doc_id, version, chunk_id, reason FROM dead_letter "
            "ORDER BY doc_id, version, chunk_id"
        ).fetchall()


# ---------------------------------------------------------------- inspection
AUDIT_KEYS = ("DUPLICATE", "STALE", "ORPHAN", "MISSING")


def audit(source: SourceFeed, vstore: VectorStore, as_of: str) -> Dict[str, int]:
    """Compare the whole index with the source of record at `as_of`.

    A document is loadable when it is live and every chunk embeds correctly.
    ORPHAN: a row of a deleted, unknown, or unloadable document. STALE: a row of
    an old version. DUPLICATE: extra copies of a chunk. MISSING: expected chunks
    that are not there.
    """
    truth = source.truth(as_of)
    expected = set()
    loadable = set()
    for doc_id, doc in truth.items():
        rows = chunk_rows(doc, "audit")
        if not doc["deleted"] and all(len(r["vector"]) == DIM for r in rows):
            loadable.add(doc_id)
            expected |= {(doc_id, doc["version"], r["ordinal"]) for r in rows}
    counts = dict.fromkeys(AUDIT_KEYS, 0)
    seen: Counter = Counter()
    for _, row in vstore.rows():
        if row["source_id"] not in loadable:
            counts["ORPHAN"] += 1
        elif row["version"] != truth[row["source_id"]]["version"]:
            counts["STALE"] += 1
        else:
            seen[(row["source_id"], row["version"], row["ordinal"])] += 1
    counts["DUPLICATE"] = sum(n - 1 for n in seen.values())
    counts["MISSING"] = len(expected - set(seen))
    return counts


def served(vstore: VectorStore, meta: MetaStore) -> Dict[str, Tuple[str, ...]]:
    """What a reader who trusts the pointer can retrieve: doc_id -> chunk texts."""
    rows = dict(vstore.rows())
    return {
        doc_id: tuple(
            f"{key} {rows[key]['text']}" for key in record["chunk_ids"] if key in rows
        )
        for doc_id, record in meta.documents().items()
        if record["status"] == "current"
    }


def fingerprint(vstore: VectorStore, meta: MetaStore, watermark: bool = True) -> str:
    """A short hash of the whole state, ignoring which run wrote it."""
    state = [
        sorted((key, row["text"], row["version"]) for key, row in vstore.rows()),
        [
            (doc_id, r["version"], r["status"], r["chunk_ids"])
            for doc_id, r in meta.documents().items()
        ],
        meta.dead_letters(),
        meta.get_watermark() if watermark else None,
    ]
    return hashlib.sha256(json.dumps(state).encode()).hexdigest()[:16]
