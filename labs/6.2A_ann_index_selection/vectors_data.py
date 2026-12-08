"""
Synthetic vectors for lab 6.2A (provided; read it, don't edit it).

PolicyDesk is a fictional assistant. Its "policy passages" are made here from a
seeded random generator: 2,000 vectors of 32 numbers each, grouped around 20
topic centers, plus 50 query vectors. The vectors come out with very different
lengths, like a service that returns unnormalized embeddings. The length is random
noise here: it carries no meaning.

Every sum of decimals below is an explicit loop, never sum(): Python 3.12 changed
how sum() adds floats, and the lab's numbers should match on every version.
"""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache
from pathlib import Path
from typing import Sequence

SEED = 62
DIM = 32
N_DOCS = 2000
N_CLUSTERS = 20
N_QUERIES = 50
SPREAD = 2.0

# Recall@10 target and share of daily traffic for each kind of query.
QUERY_CLASSES = {
    "autocomplete": {"target": 0.85, "share": 0.60},
    "standard": {"target": 0.95, "share": 0.35},
    "compliance": {"target": 0.99, "share": 0.05},
}

# Graph memory limit (bytes per vector) used to show how a cap changes the answer.
MEMORY_CAP_DEMO = 40.0

TRUTH_FILE = Path(__file__).resolve().parent / "data" / "truth_top10.json"

Vector = Sequence[float]


def dot(a: Vector, b: Vector) -> float:
    """Dot (inner) product of two vectors of the same length."""
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def norm(a: Vector) -> float:
    """Length of a vector."""
    return math.sqrt(dot(a, a))


def normalize(a: Vector) -> list[float]:
    """The same direction with length 1 (a zero vector stays zero)."""
    length = norm(a)
    if not length:
        return list(a)
    return [x / length for x in a]


def normalized(vectors: Sequence[Vector]) -> list[list[float]]:
    """Every vector scaled to length 1."""
    return [normalize(v) for v in vectors]


def make_corpus() -> tuple[list[list[float]], list[list[float]]]:
    """Return (raw_docs, raw_queries). The same numbers every time."""
    # A seeded generator, so every learner gets the same data. Not for secrets.
    rng = random.Random(SEED)  # nosec B311

    def noise() -> float:
        return rng.random() + rng.random() + rng.random() - 1.5

    centers = [[rng.random() * 2 - 1 for _ in range(DIM)] for _ in range(N_CLUSTERS)]
    docs = []
    for i in range(N_DOCS):
        center = centers[i % N_CLUSTERS]
        magnitude = 0.5 + 1.5 * rng.random()  # drawn before the coordinates
        docs.append([(center[j] + SPREAD * noise()) * magnitude for j in range(DIM)])
    queries = []
    for q in range(N_QUERIES):
        center = centers[(q * 7) % N_CLUSTERS]
        queries.append([center[j] + SPREAD * noise() for j in range(DIM)])
    return docs, queries


@lru_cache(maxsize=None)
def normalized_corpus() -> tuple[list[list[float]], list[list[float]]]:
    """(docs, queries) scaled to length 1, as a database would store them."""
    docs, queries = make_corpus()
    return normalized(docs), normalized(queries)


def load_truth() -> list[list[int]]:
    """The exact cosine top 10 (document numbers, best first) for each query."""
    return json.loads(TRUTH_FILE.read_text(encoding="utf-8"))
