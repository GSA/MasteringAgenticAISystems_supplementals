"""
Synthetic data for lab 8.3 (provided, read-only, no randomness).

Everything is made up: Harborview County, its three program offices, the traffic,
and the prices. FRC-26 is a FICTIONAL rate card. No vendor charges these prices.
Prices are `Decimal` dollars per 1,000,000 tokens, so money is never held in a
binary float.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

RATE_CARD: dict[str, dict[str, Decimal]] = {
    "fict-large": {
        "input": Decimal("2.40"),
        "cache_read": Decimal("0.24"),
        "cache_write": Decimal("3.00"),
        "output": Decimal("12.00"),
    },
    "fict-small": {
        "input": Decimal("0.20"),
        "cache_read": Decimal("0.02"),
        "cache_write": Decimal("0.25"),
        "output": Decimal("0.80"),
    },
}

# Monthly budget per tenant, in dollars.
BUDGETS: dict[str, Decimal] = {
    "permits": Decimal("1.00"),
    "benefits": Decimal("6.00"),
    "records": Decimal("2.5"),
}

TTL_S = 300  # a cached prefix is forgotten after this many idle seconds
MIN_PREFIX = 1024  # shorter prefixes are never cached
DAYS_IN_MONTH = 30
PROMPT_CHANGE_DAY = 9  # the day the benefits office changed its prompt

# (tenant, feature, model, requests per day)
_FEATURES = (
    ("permits", "faq_chat", "fict-small", 40),
    ("benefits", "case_summary", "fict-large", 12),
    ("records", "letter_draft", "fict-large", 6),
)


def _request(day: int, feature: str, k: int) -> tuple[int, int, str]:
    """(input tokens, output tokens, prompt version) for request k of a day."""
    if feature == "faq_chat":
        return 1200 + (53 * k) % 200, 180 + (29 * k) % 60, "v1"
    if feature == "letter_draft":
        return 900 + (41 * k) % 300, 700 + (17 * k) % 100, "v1"
    if day < PROMPT_CHANGE_DAY:
        return 3400 + (37 * k) % 400, 180 + (13 * k) % 40, "v1"
    return 11200 + (37 * k) % 400, 320 + (13 * k) % 40, "v2-fullcatalog"


def make_log(days: int = 14) -> list[dict[str, Any]]:
    """The request log: one row per model call, in time order."""
    rows: list[dict[str, Any]] = []
    for day in range(1, days + 1):
        for tenant, feature, model, count in _FEATURES:
            for k in range(count):
                input_tokens, output_tokens, version = _request(day, feature, k)
                rows.append(
                    {
                        "request_id": f"{feature[:3]}-{day:02d}-{k:02d}",
                        "day": day,
                        "tenant": tenant,
                        "feature": feature,
                        "model": model,
                        "prompt_version": version,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cache_read_tokens": 0,
                        "cache_write_tokens": 0,
                    }
                )
    return rows


LOG = make_log()

# Conversation lengths (turns) of nine chat sessions.
_SESSIONS = (18, 12, 8, 6, 3, 2, 1, 1, 1)
# kind -> (seconds between turns, does the prefix change on every turn?)
_TRACES = {"steady": (45, False), "sparse": (420, False), "volatile": (45, True)}


def make_trace(kind: str) -> list[dict[str, Any]]:
    """Requests with a shared prefix: "steady", "sparse", or "volatile" traffic.

    steady: a turn every 45 s. sparse: a turn every 420 s (longer than the TTL).
    volatile: steady timing, but a timestamp in the prefix makes every prefix new.
    """
    if kind not in _TRACES:
        raise ValueError(f"unknown trace {kind!r}; choose from {sorted(_TRACES)}")
    gap, volatile = _TRACES[kind]
    requests = [
        {
            "t": 7 * session + turn * gap,
            "prefix_key": f"s{session}-t{turn}" if volatile else f"s{session}",
            "prefix_tokens": 5800,
            "suffix_tokens": 3200,
            "output_tokens": 500,
        }
        for session, turns in enumerate(_SESSIONS)
        for turn in range(turns)
    ]
    return sorted(requests, key=lambda r: (r["t"], r["prefix_key"]))


_PROSE = (
    "A resident who wants to place tables on the sidewalk outside a cafe needs a "
    "seasonal permit from the Harborview County permits office. The application "
    "asks for a site sketch, proof of liability insurance, and the hours of "
    "service. Staff review complete applications within ten working days, and the "
    "permit holder must keep a clear walking path beside the tables at all times."
)

_JSON_RECORD = json.dumps(
    {
        "case_id": "HB-2026-004417",
        "program": "utility_assistance",
        "household": {"size": 4, "adults": 2, "children": 2},
        "monthly_income_usd": 3180,
        "documents": ["lease", "pay_stub", "utility_bill"],
        "missing": ["proof_of_residency"],
        "status": "pending_review",
        "assigned_queue": "benefits-intake-b",
        "last_contact": "2026-11-18T14:05:00Z",
        "notes": [],
    }
)

_NUMBER_TABLE = "\n".join(
    [
        "Quarterly counts by office (made-up figures)",
        "office    |   Q1_cases |   Q2_cases |   Q3_cases |   Q4_cases",
        "permits   |      14820 |      15377 |      16902 |      13048",
        "benefits  |       9311 |       9984 |      11276 |      12765",
        "records   |       4056 |       3892 |       4410 |       4633",
        "licensing |       2718 |       3141 |       2236 |       1913",
        "transit   |       8675 |       3099 |       7731 |       6420",
        "parks     |       1204 |       2988 |       3567 |        981",
    ]
)

_PYTHON = "\n".join(
    [
        "def late_fee(days_late: int, base_fee: int = 25) -> int:",
        '    """Return the fictional late fee, in whole dollars."""',
        "    if days_late <= 0:",
        "        return 0",
        "    weeks, extra = divmod(days_late, 7)",
        "    fee = base_fee + weeks * 10",
        "    if extra > 3:",
        "        fee += 5",
        "    cap = base_fee * 4",
        "    if fee > cap:",
        "        fee = cap",
        "    return fee",
    ]
)

_SPANISH = (
    "Aviso del condado ficticio de Harborview: la oficina de registros atenderá "
    "solicitudes de copias de lunes a viernes, de nueve de la mañana a cuatro de "
    "la tarde. Traiga una identificación con fotografía y el número de su "
    "expediente. Las copias certificadas tardan hasta cinco días hábiles. Si "
    "necesita ayuda en otro idioma, pida un intérprete al llegar, sin costo "
    "alguno para usted."
)

_HEX = "Reference IDs in tonight's fictional Harborview sync batch:\n" + "\n".join(
    hashlib.sha256(f"harborview-{i}".encode()).hexdigest()[:12] for i in range(20)
)

TEXTS: list[dict[str, str]] = [
    {"id": "T1", "kind": "English prose", "text": _PROSE},
    {"id": "T2", "kind": "JSON record", "text": _JSON_RECORD},
    {"id": "T3", "kind": "number table", "text": _NUMBER_TABLE},
    {"id": "T4", "kind": "Python code", "text": _PYTHON},
    {"id": "T5", "kind": "Spanish prose", "text": _SPANISH},
    {"id": "T6", "kind": "hex IDs", "text": _HEX},
]

_TOPICS = (
    "renew a sidewalk-café permit",
    "request a records copy",
    "appeal a parking ticket",
    "schedule a building inspection",
    "update a mailing address",
    "register a food truck",
    "reserve a park pavilion",
    "report a streetlight outage",
)

LIVE_PROMPTS: list[str] = [
    f"In about 80 words, explain to a resident how to {topic} in fictional "
    "Harborview County."
    for topic in _TOPICS
]


def load_counts() -> dict[str, Any]:
    """The token counts of TEXTS recorded when this lab was built."""
    path = Path(__file__).resolve().parent / "fixtures" / "recorded_counts.json"
    with path.open(encoding="utf-8") as handle:
        counts: dict[str, Any] = json.load(handle)
    return counts
