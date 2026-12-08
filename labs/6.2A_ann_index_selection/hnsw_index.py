"""
A small HNSW index for lab 6.2A (provided; read it, don't edit it).

This is a TEACHING implementation in pure Python. It follows the idea of
Malkov and Yashunin's HNSW so you can see layers, ef and the number of distance
computations. It is not a library to use in production, and its numbers will not
match hnswlib, FAISS or a vector database.

How to read it:
- Vectors must already have length 1. Distance is 1 minus the dot product.
- A new node reaches layer L with probability (1/M)^L, up to layer 4.
- A node keeps up to M links on the upper layers and 2*M on layer 0.
- efConstruction is how many candidates are kept while linking a new node.
- ef is how many candidates are kept while searching. It must be at least k.
- Every distance computed is counted in dist_count: that is the lab's cost.
"""

from __future__ import annotations

import heapq
import random
from typing import Sequence, Union

from vectors_data import dot

MAX_LEVEL = 4
BYTES_PER_LINK = 4  # one neighbor number


class HNSWIndex:
    """Layered neighbor graph with greedy descent and a layer-0 search."""

    def __init__(
        self,
        M: int,  # pylint: disable=invalid-name
        ef_construction: int = 100,
        seed: int = 62,
    ) -> None:
        self.M = M  # pylint: disable=invalid-name
        self.ef_construction = ef_construction
        # Seeded so the graph is the same on every run. Not used for secrets.
        self._rng = random.Random(seed)  # nosec B311
        self.vectors: list[Sequence[float]] = []
        self.links: list[list[list[int]]] = []  # links[node][layer] = neighbors
        self.entry: int | None = None
        self.top_layer = -1
        self.dist_count = 0

    def __len__(self) -> int:
        return len(self.vectors)

    def _dist(self, a: Union[int, Sequence[float]], b: int) -> float:
        """Distance from a node number or a query vector to node b."""
        self.dist_count += 1
        first = self.vectors[a] if isinstance(a, int) else a
        return round(1.0 - dot(first, self.vectors[b]), 9)

    def _level(self) -> int:
        level = 0
        while level < MAX_LEVEL and self._rng.random() < 1 / self.M:
            level += 1
        return level

    def _search_layer(
        self, query: Sequence[float], entry_ids: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """The ef closest nodes found on one layer, as (distance, node), best first."""
        visited = set(entry_ids)
        candidates: list[tuple[float, int]] = []  # min-heap: expand closest first
        found: list[tuple[float, int]] = []  # max-heap (negated): the ef best
        for node in entry_ids:
            distance = self._dist(query, node)
            heapq.heappush(candidates, (distance, node))
            heapq.heappush(found, (-distance, -node))
        while candidates:
            distance, node = heapq.heappop(candidates)
            if distance > -found[0][0]:
                break  # the closest unexplored node is worse than all we keep
            for neighbor in self.links[node][layer]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                near = self._dist(query, neighbor)
                if len(found) < ef or near < -found[0][0]:
                    heapq.heappush(candidates, (near, neighbor))
                    heapq.heappush(found, (-near, -neighbor))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted((-distance, -node) for distance, node in found)

    def _select(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        """Pick up to `limit` links that point in different directions."""
        kept: list[int] = []
        for distance, node in candidates:
            if len(kept) >= limit:
                break
            if all(distance < self._dist(node, other) for other in kept):
                kept.append(node)
        return kept

    def add(self, vector: Sequence[float]) -> None:
        """Insert one vector and link it into the graph."""
        new = len(self.vectors)
        self.vectors.append(vector)
        level = self._level()
        self.links.append([[] for _ in range(level + 1)])
        if self.entry is None:
            self.entry, self.top_layer = new, level
            return
        entry_ids = [self.entry]
        for layer in range(self.top_layer, level, -1):
            entry_ids = [self._search_layer(vector, entry_ids, 1, layer)[0][1]]
        for layer in range(min(level, self.top_layer), -1, -1):
            found = self._search_layer(vector, entry_ids, self.ef_construction, layer)
            neighbors = self._select(found, self.M)
            self.links[new][layer] = list(neighbors)
            limit = 2 * self.M if layer == 0 else self.M
            for neighbor in neighbors:
                back = self.links[neighbor][layer]
                back.append(new)
                if len(back) > limit:  # too many links: keep the best spread
                    ranked = sorted((self._dist(neighbor, j), j) for j in back)
                    self.links[neighbor][layer] = self._select(ranked, limit)
            entry_ids = [node for _, node in found]
        if level > self.top_layer:
            self.entry, self.top_layer = new, level

    def build(self, vectors: Sequence[Sequence[float]]) -> "HNSWIndex":
        """Add every vector and return the index."""
        for vector in vectors:
            self.add(vector)
        return self

    def search(self, query: Sequence[float], k: int, ef: int) -> tuple[list[int], int]:
        """Return (ids of up to k near neighbors, distance computations used)."""
        if ef < k:
            raise ValueError(f"ef ({ef}) must be at least k ({k})")
        if self.entry is None:
            return [], 0
        start = self.dist_count
        entry_ids = [self.entry]
        for layer in range(self.top_layer, 0, -1):  # greedy descent
            entry_ids = [self._search_layer(query, entry_ids, 1, layer)[0][1]]
        found = self._search_layer(query, entry_ids, ef, 0)
        return [node for _, node in found[:k]], self.dist_count - start

    def graph_bytes(self) -> int:
        """Memory for the links alone, at 4 bytes per neighbor number."""
        return BYTES_PER_LINK * sum(len(layer) for node in self.links for layer in node)

    def layer_sizes(self) -> list[int]:
        """How many nodes sit on each of layers 0 to 4."""
        return [
            sum(1 for node in self.links if len(node) > layer)
            for layer in range(MAX_LEVEL + 1)
        ]
