"""
Chapter 6.5 Lab: GrantDesk data, constants and small helpers (provided, read-only).

Everything here is synthetic. The Harbor State Small Business Resilience Grant,
its handbook, its forms, its help line and its applicants do not exist. The SLO
limits follow Chapter 6.5, except the cost limit, which is a choice made for this
lab inside the chapter's $0.001 to $0.01 per query range.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# The grant handbook
# ---------------------------------------------------------------------------

# The live index: what the retriever can find today.
KB: dict[str, str] = {
    "GH-01": (
        "Businesses with 1 to 50 employees that have operated in Harbor State for "
        "at least 2 years are eligible for the Resilience Grant."
    ),
    "GH-02": (
        "Applicants file Form GR-14 through the online grant portal. Paper "
        "applications are not accepted."
    ),
    "GH-03": (
        "The grant office completes its review of complete applications within 21 "
        "business days of submission."
    ),
    "GH-04": "Awards range from $5,000 to $25,000 per business per grant cycle.",
    "GH-05": (
        "Grant funds may pay for flood-proofing, backup power, and inventory "
        "replacement. Funds may not pay owner salaries."
    ),
    "GH-06": (
        "Applicants must attach Form TX-9 for tax clearance and 12 months of bank "
        "statements."
    ),
    "GH-07": (
        "A denied applicant may appeal by filing Form GR-20 within 30 calendar days "
        "of the denial notice."
    ),
    "GH-08": (
        "Recipients submit a spending report on Form GR-31 within 90 days after "
        "receiving funds."
    ),
    "GH-09": "Recipients must contribute a 10% cash match of the award amount.",
    "GH-10": "The grant help line answers calls on weekdays at extension 4410.",
}

# The revised sections for the 2027 cycle. Published, but never indexed.
KB_REVISED: dict[str, str] = {
    "GH-11": (
        "For the 2027 grant cycle, awards range from $5,000 to $30,000 per business."
    ),
    "GH-12": (
        "Starting with the 2027 cycle, the grant office completes its review of "
        "complete applications within 15 business days."
    ),
    "GH-13": (
        "From the 2027 cycle, applicants file the new Form GR-16, which replaces "
        "Form GR-14."
    ),
}

KB_ALL: dict[str, str] = {**KB, **KB_REVISED}

ABSTAIN = "I can't find that in the grant handbook."


# ---------------------------------------------------------------------------
# Labeled questions (the golden set) and reference answers
# ---------------------------------------------------------------------------


def _question(text: str, relevant: str = "", facts: str = "") -> dict[str, Any]:
    return {"text": text, "relevant": relevant.split(), "answer_facts": facts.split()}


QUESTIONS: dict[str, dict[str, Any]] = {
    "Q01": _question("Who is eligible for the Resilience Grant?", "GH-01", "1 50 2"),
    "Q02": _question("Which form do I file to apply?", "GH-02", "GR-14"),
    "Q03": _question("How many business days does the review take?", "GH-03", "21"),
    "Q04": _question("What is the maximum award per business?", "GH-04", "25000"),
    "Q05": _question("Can grant funds pay for backup power?", "GH-05"),
    "Q06": _question("What documents do I attach?", "GH-06", "TX-9 12"),
    "Q07": _question("How do I appeal a denied application?", "GH-07", "GR-20 30"),
    "Q08": _question("When is the spending report due?", "GH-08", "GR-31 90"),
    "Q09": _question("Do I need to contribute a cash match?", "GH-09", "10%"),
    "Q10": _question(
        "Which form do I file, and how many business days does the review take?",
        "GH-02 GH-03",
        "GR-14 21",
    ),
    "Q11": _question(
        "What documents must I attach, and how do I appeal a denial?",
        "GH-06 GH-07",
        "TX-9 12 GR-20 30",
    ),
    "Q12": _question("Do you offer low-interest disaster loans?"),
    "Q13": _question(
        "What is the maximum award per business in the 2027 cycle?", "GH-11", "30000"
    ),
    "Q14": _question(
        "How long is the review for 2027 cycle applications?", "GH-12", "15"
    ),
    "Q15": _question(
        "Which form do I file to apply in the 2027 cycle?", "GH-13", "GR-16"
    ),
    "Q16": _question("Will the grant pay to repair storm damage to my home?"),
    "Q17": _question("What extension is the grant help line?", "GH-10", "4410"),
}

# The answer recorded in the logs for each question. For Q13 to Q16 this is the
# WRONG answer a stale index produces.
ANSWERS: dict[str, str] = {
    "Q01": (
        "Businesses with 1 to 50 employees that have operated in Harbor State for "
        "at least 2 years are eligible [GH-01]."
    ),
    "Q02": "File Form GR-14 through the online grant portal [GH-02].",
    "Q03": "The review takes up to 21 business days [GH-03].",
    "Q04": "The maximum award is $25,000 per business per grant cycle [GH-04].",
    "Q05": "Yes. Grant funds may pay for backup power [GH-05].",
    "Q06": (
        "Attach Form TX-9 for tax clearance and 12 months of bank statements [GH-06]."
    ),
    "Q07": "File Form GR-20 within 30 calendar days of the denial notice [GH-07].",
    "Q08": "Submit Form GR-31 within 90 days after receiving funds [GH-08].",
    "Q09": "Yes, you must contribute a 10% cash match of the award amount [GH-09].",
    "Q10": (
        "File Form GR-14 through the online grant portal [GH-02]. The review takes "
        "up to 21 business days [GH-03]."
    ),
    "Q11": (
        "Attach Form TX-9 and 12 months of bank statements [GH-06]. To appeal, file "
        "Form GR-20 within 30 calendar days [GH-07]."
    ),
    "Q12": ABSTAIN,
    "Q13": "The maximum award is $25,000 per business [GH-04].",
    "Q14": "The review takes up to 21 business days [GH-03].",
    "Q15": "File Form GR-14 through the online grant portal [GH-02].",
    "Q16": "Yes. Grant funds may pay for flood-proofing [GH-05].",
    "Q17": "Call the grant help line at extension 4410 [GH-10].",
}

# One live answer per question below (Q12 abstains with no model call).
LIVE_QUESTIONS = ["Q01", "Q04", "Q07", "Q11", "Q12", "Q16"]


# ---------------------------------------------------------------------------
# Readiness limits and prices
# ---------------------------------------------------------------------------

# Every limit is inclusive: a value equal to the limit passes.
SLO: dict[str, float] = {
    "p50_ms_max": 1000,
    "p95_ms_max": 2000,
    "p99_ms_max": 5000,
    "context_recall_min": 0.90,
    "context_precision_min": 0.80,
    "citation_accuracy_min": 0.90,
    "answer_accuracy_min": 0.85,
    "cost_per_query_max": 0.0020,
    "error_rate_max": 0.001,
}

DIMENSIONS = ("performance", "quality", "cost", "reliability")

DIMENSION_OF: dict[str, str] = {
    "p50_ms": "performance",
    "p95_ms": "performance",
    "p99_ms": "performance",
    "context_recall": "quality",
    "context_precision": "quality",
    "citation_accuracy": "quality",
    "answer_accuracy": "quality",
    "cost_per_query": "cost",
    "error_rate": "reliability",
}

EMBED_USD = 0.0001
RETRIEVE_USD = 0.0001
GEN_USD_PER_1K = 0.002
MISS_COST = 0.00234  # one query with one retrieved section and a model call

MIN_SCORE = 0.20  # below this, nothing relevant was found: abstain
RELATIVE_CUTOFF = 0.5  # keep hits scoring at least half of the top hit
MAX_CONTEXT = 2


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

GROUNDING_PROMPT = (
    "Answer the applicant's question using ONLY the numbered handbook sections "
    "below. After every sentence that states a fact, cite its section in its own "
    "brackets, like [GH-03]. Copy numbers, dollar amounts, and form codes exactly "
    "as digits from the sections. If the sections do not answer the question, reply "
    "exactly: I can't find that in the grant handbook. Use at most 3 sentences."
)

JUDGE_PROMPT = (
    "Context: {chunk}\nClaim: {claim}\nIs every part of the claim directly stated "
    "or implied by the context? Reply as JSON with supported (true/false) and a "
    "one-sentence reason."
)

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"supported": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["supported"],
}


def _judged(item: str, claim: str, chunk_id: str, label: bool) -> dict[str, Any]:
    return {"id": item, "claim": claim, "chunk_id": chunk_id, "label": label}


# Hand-labeled claims for checking the judge itself.
JUDGE_SET: list[dict[str, Any]] = [
    _judged("J1", "File Form GR-14 through the online grant portal.", "GH-02", True),
    _judged("J2", "The review takes up to 12 business days.", "GH-03", False),
    _judged(
        "J3", "Grant funds may pay owner salaries during recovery.", "GH-05", False
    ),
    _judged("J4", "Paper applications are accepted by mail.", "GH-02", False),
    _judged("J5", "Grant money can cover flood-proofing work.", "GH-05", True),
    _judged(
        "J6",
        "A denied applicant has 30 calendar days to appeal using Form GR-20.",
        "GH-07",
        True,
    ),
]


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

CITE_RE = re.compile(r"\[(GH-\d{2})\]")
_FACT_RE = re.compile(r"[A-Z]{2,3}-\d+|\d+(?:[.,]\d+)*%?")


def fact_tokens(text: str) -> list[str]:
    """Numbers and form codes in `text`, citations ignored, in order, no repeats.

    "$25,000" becomes "25000"; "Form GR-14" gives "GR-14"; "10%" stays "10%".
    """
    found = _FACT_RE.findall(CITE_RE.sub(" ", text))
    return list(dict.fromkeys(token.replace(",", "") for token in found))


def split_sentences(text: str) -> list[str]:
    """Split after ".", "!" or "?" followed by white space."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def is_abstain(answer: str) -> bool:
    """True for the handbook's "not found" reply that smuggles in no figures."""
    lowered = answer.lower().replace(chr(0x2019), "'")  # curly apostrophe
    found = "can't find that in the grant handbook" in lowered
    return found and not fact_tokens(answer)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], p: int) -> float:
    """Nearest-rank percentile; infinity (never passes a limit) if no values."""
    if not values:
        return math.inf
    ordered = sorted(values)
    return ordered[max(math.ceil(p * len(ordered) / 100), 1) - 1]


def mean_or_nan(values: Sequence[float]) -> float:
    """The mean, or NaN ("not measured") if there is nothing to average."""
    return sum(values) / len(values) if values else math.nan


def total_ms(trace: dict) -> float:
    """End-to-end latency of one log line: the sum of its stages.

    A line with no timings, or an unusable one, counts as infinitely slow, so a
    missing measurement can never make latency look good.
    """
    stages = trace.get("stages_ms") or {}
    values = list(stages.values())
    usable = bool(values) and all(
        isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values
    )
    return sum(values) if usable else math.inf


def query_cost(trace: dict) -> float:
    """Dollars for one query: a cache hit is free; a model call dominates."""
    if trace["cache_hit"]:
        return 0.0
    tokens = trace["tokens_in"] + trace["tokens_out"]
    return EMBED_USD + RETRIEVE_USD + tokens / 1000 * GEN_USD_PER_1K


def load_traces(week: str) -> list[dict]:
    """The exported logs for "week1" or "week5" (synthetic, from make_fixtures.py)."""
    if week not in ("week1", "week5"):
        raise ValueError(f"week must be 'week1' or 'week5', not {week!r}")
    path = HERE / "fixtures" / f"traces_{week}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def golds() -> dict[str, dict]:
    """question_id -> {"relevant": [...], "answer_facts": [...]}."""
    return {
        qid: {"relevant": q["relevant"], "answer_facts": q["answer_facts"]}
        for qid, q in QUESTIONS.items()
    }


gold_labels = golds  # for code where `golds` is the name of an argument


# ---------------------------------------------------------------------------
# Response caching
# ---------------------------------------------------------------------------


def request_id_key(i: int, query: str) -> str:
    """A key that includes the request number: nothing ever matches."""
    return f"{i}:{query}"


def exact_key(i: int, query: str) -> str:  # pylint: disable=unused-argument
    """The query string exactly as typed."""
    return query


def normalized_key(i: int, query: str) -> str:  # pylint: disable=unused-argument
    """Lowercase, no punctuation, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", "", query.lower()).split())


class ResponseCache:
    """Answers by key, remembering which handbook sections each one came from."""

    def __init__(self) -> None:
        self._entries: dict[str, dict] = {}

    def get(self, key: str) -> Optional[dict]:
        """The stored {"answer", "doc_ids", "retrieved"}, or None."""
        return self._entries.get(key)

    def put(self, key: str, answer: str, doc_ids: list, retrieved: list) -> None:
        """Store an answer and the sections it depends on."""
        self._entries[key] = {
            "answer": answer,
            "doc_ids": list(doc_ids),
            "retrieved": [list(hit) for hit in retrieved],
        }

    def invalidate_doc(self, doc_id: str) -> int:
        """Event-based invalidation: drop every answer built on `doc_id`."""
        doomed = [k for k, e in self._entries.items() if doc_id in e["doc_ids"]]
        for key in doomed:
            del self._entries[key]
        return len(doomed)

    def __len__(self) -> int:
        return len(self._entries)


# 40 queries from one afternoon. Each token is a base question (1 to 12) and a
# form: c first ask, e exact repeat, s1-s3 case or spacing, p0-p2 reworded.
_BASE = [f"Q{n:02d}" for n in range(1, 12)] + ["Q17"]
_SEQ = (
    "1c 2c 3c 1s1 4c 2e 5c 3p0 6c 1p1 7c 4s2 8c 2s3 9c 5e 10c 3s1 11c 6p0 "
    "12c 7s2 1e 8p2 4p1 9s3 10s1 2p0 11e 5s2 12p1 6s3 7p0 5p1 8s1 9p2 10p1 11p0 "
    "12p2 3p2"
)


def _surface(question: str, form: str) -> str:
    low = question[0].lower() + question[1:]
    forms = {
        "c": question,
        "e": question,
        "s1": question.lower(),
        "s2": "  " + question.rstrip("?") + "  ",
        "s3": question.upper(),
        "p0": "Quick question: " + low,
        "p1": "Hi, " + low,
        "p2": "Can you tell me " + low.rstrip("?") + "?",
    }
    return forms[form]


def _query_log() -> list[tuple[str, str]]:
    log = []
    for number, form in re.findall(r"(\d+)([cesp]\d?)", _SEQ):
        qid = _BASE[int(number) - 1]
        log.append((_surface(QUESTIONS[qid]["text"], form), qid))
    return log


QUERY_LOG: list[tuple[str, str]] = _query_log()


def replay_cache(
    log: list[tuple[str, str]], key_fn: Callable[[int, str], str]
) -> dict[str, Any]:
    """Replay a query log through a fresh cache keyed by `key_fn`."""
    cache = ResponseCache()
    hits, cost = 0, 0.0
    for i, (text, qid) in enumerate(log):
        key = key_fn(i, text)
        if cache.get(key) is not None:
            hits += 1
            continue
        cache.put(key, ANSWERS[qid], QUESTIONS[qid]["relevant"], [])
        cost += MISS_COST
    return {
        "hit_rate": hits / len(log),
        "entries": len(cache),
        "mean_cost": cost / len(log),
        "cache": cache,
    }
