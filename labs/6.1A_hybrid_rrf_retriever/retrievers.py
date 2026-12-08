"""
Chapter 6.1A Lab: the provided retrievers and answer checks (read only).

`starter.py` and `solution.py` import these, so both use exactly the same code.
Read it: the two retrievers are short on purpose.

- Dense (stand-in): a hand-built 11-concept "embedding" compared by cosine.
- Sparse: BM25 keyword search that keeps a code such as PX-4471 as one word.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Optional

from permit_kb import ANSWER_PROMPT, CHUNKS, CONCEPTS, LEXICON, QUESTIONS, STOPWORDS

Ranking = list[tuple[str, float]]
BY_ID = {chunk["id"]: chunk for chunk in CHUNKS}
BY_QID = {q["qid"]: q for q in QUESTIONS}
WORD_DIM = {w: i for i, c in enumerate(CONCEPTS) for w in LEXICON[c].split()}


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords; a code such as px-4471 stays whole."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


def embed(text: str) -> list[float]:
    """The dense stand-in: lexicon hits per concept, scaled to length 1.

    A word outside the lexicon (every form code, for example) adds nothing. A
    text with no lexicon word gets the all-zero vector.
    """
    vector = [0.0] * len(CONCEPTS)
    for word in tokenize(text):
        if word in WORD_DIM:
            vector[WORD_DIM[word]] += 1
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


TOKENS = {cid: tokenize(chunk["text"]) for cid, chunk in BY_ID.items()}
VECTORS = {cid: embed(chunk["text"]) for cid, chunk in BY_ID.items()}
DOC_FREQ = Counter(word for words in TOKENS.values() for word in set(words))
AVG_LEN = sum(map(len, TOKENS.values())) / len(TOKENS)


def _best(scores: dict[str, float], k: int) -> Ranking:
    """Round to 6 decimals, drop zeros, sort by score then ID, keep k."""
    kept = [(d, round(s, 6)) for d, s in scores.items() if round(s, 6) > 0]
    return sorted(kept, key=lambda pair: (-pair[1], pair[0]))[:k]


def dense_search(query: str, k: int = 3) -> Ranking:
    """Cosine similarity between the query vector and each passage vector."""
    q = embed(query)
    return _best({d: sum(a * b for a, b in zip(q, v)) for d, v in VECTORS.items()}, k)


def bm25_search(query: str, k: int = 3, k1: float = 1.5, b: float = 0.75) -> Ranking:
    """BM25 keyword score: rare words count more, long passages count less."""
    scores = {}
    for cid, words in TOKENS.items():
        counts, total = Counter(words), 0.0
        for term in dict.fromkeys(tokenize(query)):
            tf, df = counts[term], DOC_FREQ[term]
            if tf:
                idf = math.log(1 + (len(TOKENS) - df + 0.5) / (df + 0.5))
                norm = k1 * (1 - b + b * len(words) / AVG_LEN)
                total += idf * tf * (k1 + 1) / (tf + norm)
        scores[cid] = total
    return _best(scores, k)


def show_kb() -> None:
    """Print the passages and the labeled questions."""
    print(f"{'ID':<9}{'Doc':<7}{'Words':>5}  Title")
    for chunk in CHUNKS:
        words = len(chunk["text"].split())
        print(f"{chunk['id']:<9}{chunk['doc']:<7}{words:>5}  {chunk['title']}")
    print(f"\n{'QID':<5}{'Kind':<12}{'Gold':<9}Question")
    for q in QUESTIONS:
        print(f"{q['qid']:<5}{q['kind']:<12}{q['gold']:<9}{q['question']}")


def explain(qid: str) -> None:
    """Print the dense and BM25 top 3 for one question."""
    q = BY_QID[qid]
    print(f"{qid} ({q['kind']}, gold {q['gold']}): {q['question']}")
    for name, search in (("dense", dense_search), ("bm25", bm25_search)):
        found = [
            f"{cid} {score:.6f}{' GOLD' if cid == q['gold'] else ''}"
            for cid, score in search(q["question"], 3)
        ]
        print(f"  {name:<6}{'; '.join(found) or '(nothing: no score above zero)'}")


def cited_ids(text: str) -> list[str]:
    """Passage IDs mentioned in an answer, in order, without repeats."""
    return list(dict.fromkeys(re.findall(r"KB-\d{2}#\d+", text)))


def check_answer(answer: str, context_ids: list[str], fact: Optional[str]) -> dict:
    """Check an answer against the passages the model was given.

    "grounded" means the answer is NOT FOUND, or it cites at least one passage
    and every cited passage was in the context. It does not prove the cited
    passage says what the answer claims.
    """
    cited = cited_ids(answer)
    not_found = answer.strip().upper().startswith("NOT FOUND")
    return {
        "cited": cited,
        "grounded": not_found or (bool(cited) and set(cited) <= set(context_ids)),
        "has_fact": fact is not None and fact.lower() in answer.lower(),
        "not_found": not_found,
    }


def answer_with_context(llm: Any, qid: str, ids: list[str]) -> dict:
    """Ask the model one question with only these passages (one model call)."""
    q = BY_QID[qid]
    passages = [f"[{i}] ({BY_ID[i]['title']}) {BY_ID[i]['text']}" for i in ids]
    prompt = ANSWER_PROMPT.format(
        passages="\n".join(passages) or "(none)", question=q["question"]
    )
    answer = llm.generate(prompt).strip()
    return {
        "answer": answer,
        "context_ids": list(ids),
        **check_answer(answer, ids, q["fact"]),
    }
