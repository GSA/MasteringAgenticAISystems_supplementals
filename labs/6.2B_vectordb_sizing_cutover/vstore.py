"""
Provided: a small in-memory vector store for the 6.2B lab. You do not edit it.

It has what the lab needs from a production vector database: collections with a
fixed dimension and a recorded embedding model, aliases, and cosine search over
unit vectors. Search is exact (every vector is compared), because approximate
indexes are Lab 6.2A's topic. Method names are this lab's, not any vendor's API.
Every method that takes a target accepts an alias or a collection name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from kb_env import LATENT, MODELS, Embedder


class SchemaConflict(Exception):
    """The name already exists with a different configuration."""


class DimensionMismatch(Exception):
    """A vector's length does not match the collection's dimension."""


class InUse(Exception):
    """An alias still points at the collection."""


class UnknownModel(Exception):
    """The collection records a model this application cannot run."""


@dataclass
class Collection:
    """One collection: its schema and its vectors."""

    name: str
    dims: int
    model_id: str  # which embedding model produced these vectors
    vectors: dict[str, list[float]] = field(default_factory=dict)


class VectorStore:
    """Collections plus aliases."""

    def __init__(self) -> None:
        self._collections: dict[str, Collection] = {}
        self._aliases: dict[str, str] = {}

    def create_collection(self, name: str, dims: int, model_id: str) -> Collection:
        """Idempotent for the same configuration; SchemaConflict for another one."""
        if name in self._aliases:
            raise SchemaConflict(f"{name} is already an alias")
        if dims < 1:
            raise ValueError("dims must be at least 1")
        existing = self._collections.get(name)
        if existing is None:
            existing = self._collections[name] = Collection(name, dims, model_id)
        elif (existing.dims, existing.model_id) != (dims, model_id):
            raise SchemaConflict(
                f"{name} exists with {existing.dims} dims from {existing.model_id}, "
                f"not {dims} dims from {model_id}"
            )
        return existing

    def resolve(self, target: str) -> str:
        """The collection name behind an alias or a collection name."""
        name = self._aliases.get(target, target)
        if name not in self._collections:
            raise KeyError(f"no collection or alias named {target}")
        return name

    def _get(self, target: str, vec: Sequence[float] | None = None) -> Collection:
        coll = self._collections[self.resolve(target)]
        if vec is not None and len(vec) != coll.dims:
            raise DimensionMismatch(
                f"{coll.name} expects {coll.dims} dims, got {len(vec)}"
            )
        return coll

    def upsert(self, target: str, doc_id: str, vec: Sequence[float]) -> None:
        """Insert or replace one vector."""
        self._get(target, vec).vectors[doc_id] = list(vec)

    def delete(self, target: str, doc_id: str) -> bool:
        """Remove one vector; False if it was not there."""
        return self._get(target).vectors.pop(doc_id, None) is not None

    def query(
        self, target: str, vec: Sequence[float], k: int = 10
    ) -> list[tuple[str, float]]:
        """The k nearest (doc_id, score), best first; ties go to the lower ID."""
        if k < 1:
            raise ValueError("k must be at least 1")
        ranked = sorted(
            (-round(math.fsum(a * b for a, b in zip(vec, other)), 6), doc_id)
            for doc_id, other in self._get(target, vec).vectors.items()
        )
        return [(doc_id, -score) for score, doc_id in ranked[:k]]

    def ids(self, target: str) -> set[str]:
        """The document IDs in a collection (a copy)."""
        return set(self._get(target).vectors)

    def count(self, target: str) -> int:
        """The number of objects in a collection."""
        return len(self._get(target).vectors)

    def info(self, target: str) -> dict:
        """The collection's name, dimension, embedding model and object count."""
        coll = self._get(target)
        return {
            "name": coll.name,
            "dims": coll.dims,
            "model_id": coll.model_id,
            "count": len(coll.vectors),
        }

    def set_alias(self, alias: str, name: str) -> str | None:
        """Point the alias at a collection in one step; return the old target."""
        if alias in self._collections:
            raise SchemaConflict(f"{alias} is already a collection")
        previous = self._aliases.get(alias)
        self._aliases[alias] = self.resolve(name)
        return previous

    def drop_collection(self, name: str) -> None:
        """Delete a collection, unless an alias still points at it."""
        target = self.resolve(name)
        for alias, aliased in self._aliases.items():
            if aliased == target:
                raise InUse(f"{target} is the target of alias {alias}")
        del self._collections[target]


def _model(store: VectorStore, target: str, models: Mapping[str, Embedder]) -> Embedder:
    model_id = store.info(target)["model_id"]
    if model_id not in models:
        raise UnknownModel(f"{target} holds {model_id} vectors; no such model here")
    return models[model_id]


class Retriever:
    """Searches with whatever model the target collection says made its vectors."""

    def __init__(
        self, store: VectorStore, alias: str, models: Mapping[str, Embedder]
    ) -> None:
        self.store, self.alias, self.models = store, alias, models

    def search(self, qid: str, latent: Sequence[float], k: int = 10) -> list[str]:
        name = self.store.resolve(self.alias)  # resolve once per query
        vec = _model(self.store, name, self.models).embed(qid, latent)
        return [doc_id for doc_id, _ in self.store.query(name, vec, k)]


class FixedRetriever:
    """Searches with a model fixed in application configuration (the risky way)."""

    def __init__(self, store: VectorStore, alias: str, embedder: Embedder) -> None:
        self.store, self.alias, self.embedder = store, alias, embedder

    def search(self, qid: str, latent: Sequence[float], k: int = 10) -> list[str]:
        vec = self.embedder.embed(qid, latent)
        return [doc_id for doc_id, _ in self.store.query(self.alias, vec, k)]


def write(
    store: VectorStore,
    target: str,
    doc_id: str,
    latent: Sequence[float],
    models: Mapping[str, Embedder],
) -> None:
    """Embed a chunk with the target collection's own model, then upsert it."""
    vec = _model(store, target, models).embed(doc_id, latent)
    store.upsert(target, doc_id, vec)


def run_migration(
    store: VectorStore,
    source: str,
    new_name: str,
    new_model: str,
    events: Mapping[int, Mapping[str, Sequence[str]]],
    dual_write: bool,
    batch_size: int = 100,
) -> dict:
    """Re-embed `source` into `new_name` in batches while edits keep arriving.

    The backfill lists the IDs once, then copies each batch, skipping IDs that
    are no longer in the source. After batch b, the edits in events[b] are written
    to `source` (pass the alias the application writes through). With dual_write
    they are written to the new collection too. The result compares the new
    collection with the source of truth: the starting IDs plus every edit.
    """
    snapshot = sorted(store.ids(source))
    starts = range(0, len(snapshot), batch_size)
    if any(not 1 <= batch <= len(starts) for batch in events):
        raise ValueError(f"events must be tagged with a batch from 1 to {len(starts)}")
    store.create_collection(new_name, MODELS[new_model].dims, new_model)
    if store.resolve(new_name) == store.resolve(source):
        raise ValueError("the new collection must differ from the source")
    truth = set(snapshot)
    for batch, start in enumerate(starts, start=1):
        live = store.ids(source)
        for doc_id in snapshot[start : start + batch_size]:
            if doc_id in live:
                write(store, new_name, doc_id, LATENT[doc_id], MODELS)
        edits = events.get(batch, {})
        for doc_id in edits.get("upsert", ()):
            truth.add(doc_id)
            write(store, source, doc_id, LATENT[doc_id], MODELS)
            if dual_write:
                write(store, new_name, doc_id, LATENT[doc_id], MODELS)
        for doc_id in edits.get("delete", ()):
            truth.discard(doc_id)
            store.delete(source, doc_id)
            if dual_write:
                store.delete(new_name, doc_id)
    migrated = store.ids(new_name)
    return {
        "source": store.resolve(source),
        "target": new_name,
        "batches": len(starts),
        "source_count": store.count(source),
        "target_count": store.count(new_name),
        "missing_ids": sorted(truth - migrated),
        "extra_ids": sorted(migrated - truth),
    }
