"""Stdlib retrieval: tokenize, TF-IDF cosine, and BM25 (exact definitions below).

TF-IDF: weight = raw term count x idf, idf = ln((1+N)/(1+df)) + 1 (smooth IDF).
Score = cosine of the L2-normalized query and document vectors, in [0, 1].
BM25: Lucene idf = ln(1 + (N - df + 0.5)/(df + 0.5)), unique query terms.
Scores are rounded to 6 decimals; results sort by score descending, then doc_id.
search() and bm25() omit zero-score documents; scores() returns every document.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

STOPWORDS = frozenset(
    "a an the and or of to in on for with from by at is was were be been it this "
    "that as are no not after before into than then".split()
)

_NON_WORD = re.compile(r"[^\w\s]")


def tokenize(text: str) -> List[str]:
    """Lowercase, turn punctuation into spaces, split, drop STOPWORDS."""
    return [w for w in _NON_WORD.sub(" ", text.lower()).split() if w not in STOPWORDS]


class TfidfIndex:
    """A small in-memory index over {doc_id: text}."""

    def __init__(self, docs: Dict[str, str]):
        self.doc_ids = list(docs)
        self.tokens = {d: tokenize(t) for d, t in docs.items()}
        self.n = len(self.doc_ids)
        df: Counter = Counter()
        for toks in self.tokens.values():
            df.update(set(toks))
        self.df = dict(df)
        self.idf = {w: math.log((1 + self.n) / (1 + c)) + 1 for w, c in df.items()}
        self._vectors = {d: self._vector(t) for d, t in self.tokens.items()}
        lengths = [len(t) for t in self.tokens.values()]
        self.avgdl = (sum(lengths) / len(lengths)) if lengths else 0.0

    def _vector(self, toks: List[str]) -> Dict[str, float]:
        counts = Counter(t for t in toks if t in self.idf)
        weights = {w: c * self.idf[w] for w, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in weights.values()))
        return {w: x / norm for w, x in weights.items()} if norm else {}

    def scores(self, query: str) -> Dict[str, float]:
        """Cosine score for every document (zeros included), 6 decimals."""
        q = self._vector(tokenize(query))
        out = {}
        for d in self.doc_ids:
            vec = self._vectors[d]
            out[d] = round(sum(w * vec.get(t, 0.0) for t, w in q.items()), 6)
        return out

    @staticmethod
    def _top(scored: Dict[str, float], k: int) -> List[Tuple[str, float]]:
        ranked = sorted(
            ((d, s) for d, s in scored.items() if s > 0), key=lambda ds: (-ds[1], ds[0])
        )
        return ranked[: max(k, 0)]

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """At most k (doc_id, score) pairs with score > 0, best first."""
        return self._top(self.scores(query), k)

    def bm25(
        self, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75
    ) -> List[Tuple[str, float]]:
        """At most k (doc_id, BM25 score) pairs with score > 0, best first."""
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self.df]
        scored = {}
        for d in self.doc_ids:
            counts = Counter(self.tokens[d])
            dl = len(self.tokens[d])
            norm = k1 * (1 - b + b * (dl / self.avgdl if self.avgdl else 0.0))
            total = 0.0
            for t in terms:
                tf = counts.get(t, 0)
                if tf:
                    idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    total += idf * tf * (k1 + 1) / (tf + norm)
            scored[d] = round(total, 6)
        return self._top(scored, k)
