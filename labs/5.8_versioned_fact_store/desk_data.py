"""
Chapter 5.8 Lab data: the DeskFacts documents and rules (read-only).

Cedar Ridge County, DeskFacts, and every document here are fictional. Do not edit
this file: the tests and the expected numbers in lab.md depend on it.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

TODAY = date(2026, 6, 1)  # the lab's clock; nothing reads the real date

REPUTATION = {"policy": 0.9, "notice": 0.9, "faq": 0.7, "chat": 0.3}


def _source(title: str, kind: str, published: date, text: str) -> dict[str, Any]:
    return {
        "title": title,
        "kind": kind,
        "reputation": REPUTATION[kind],
        "published": published,
        "text": text,
    }


SOURCES: dict[str, dict[str, Any]] = {
    "S1": _source(
        "ITP-2024-01 IT Security Policy",
        "policy",
        date(2024, 1, 15),
        "Cedar Ridge County IT Security Policy ITP-2024-01, effective January 15, "
        "2024. The minimum password length is 12 characters. The VPN client must be "
        "version 4.2 or later. Standard laptops are refreshed every 4 years; "
        "developer laptops every 3 years. After five failed sign-ins, an account "
        "lockout lasts 15 minutes.",
    ),
    "S2": _source(
        "Service Desk FAQ",
        "faq",
        date(2024, 4, 2),
        "Service Desk FAQ. Q: What is the minimum password length? A: 12 characters, "
        "since January 15, 2024. Q: Which VPN client do I need? A: v4.2 or newer. Q: "
        "How often are laptops replaced? A: Every 4 years.",
    ),
    "S3": _source(
        "ITP-2025-06 IT Policy Update",
        "policy",
        date(2025, 6, 16),
        "IT Policy Update ITP-2025-06, published June 16, 2025. Effective July 1, "
        "2025, the minimum password length rises to 14 characters. Developer laptops "
        "move to a 4-year refresh cycle on the same date.",
    ),
    "S4": _source(
        "CHAT-2025-08 #it-help recap",
        "chat",
        date(2025, 8, 20),
        "#it-help chat recap: someone heard the minimum password length is 16 now. "
        "Also, the VPN client is fine at 4.0.",
    ),
    "S5": _source(
        "ITP-2026-02 Remote Access Update",
        "policy",
        date(2026, 2, 2),
        "Remote Access Update ITP-2026-02. Published February 2, 2026. Starting "
        "March 2, 2026, the VPN client must be version 5.0 or later; older clients "
        "will be blocked at sign-in.",
    ),
    "S6": _source(
        "SEC-N-2026-04 Security Office Notice",
        "notice",
        date(2026, 4, 1),
        "Security Office Notice SEC-N-2026-04. From April 1, 2026, an account lockout "
        "lasts 30 minutes after five failed sign-ins.",
    ),
    "S7": _source(
        "SD-B-2026-04 Service Desk Bulletin",
        "notice",
        date(2026, 4, 3),
        "Service Desk Bulletin SD-B-2026-04. As of April 1, 2026, locked accounts "
        "unlock automatically after 20 minutes.",
    ),
}

# Normalized names each entity is known by. Bare "laptop" is deliberately absent:
# it could mean either laptop entity.
REGISTRY: dict[str, tuple[str, ...]] = {
    "password_policy": (
        "password",
        "password policy",
        "password length",
        "minimum password length",
        "staff password",
    ),
    "vpn_client": ("vpn client", "vpn", "vpn app", "remote access client"),
    "standard_laptop": ("standard laptop", "staff laptop"),
    "developer_laptop": ("developer laptop", "engineering laptop", "dev laptop"),
    "account_lockout": ("account lockout", "lockout", "locked account"),
}

# attribute -> (value type, the entities it can describe)
SCHEMA: dict[str, tuple[str, tuple[str, ...]]] = {
    "min_length_chars": ("int", ("password_policy",)),
    "min_version": ("version", ("vpn_client",)),
    "refresh_years": ("int", ("standard_laptop", "developer_laptop")),
    "lockout_minutes": ("int", ("account_lockout",)),
}

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["facts"],
    "properties": {
        "facts": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "required": ["subject", "attribute", "value", "effective_date"],
                "properties": {
                    "subject": {"type": "string", "minLength": 1},
                    "attribute": {"type": "string", "enum": list(SCHEMA)},
                    "value": {"type": ["string", "integer", "number"]},
                    "effective_date": {"type": ["string", "null"]},
                },
            },
        }
    },
}

EXTRACTION_PROMPT = (
    "Extract IT policy facts from the document below. Return JSON "
    '{{"facts": [...]}}. Each fact has: subject (the thing the fact is about, copied '
    'as written, for example "VPN client"); attribute (one of min_length_chars, '
    "min_version, refresh_years, lockout_minutes); value (the number only, without "
    'units; give versions as a string such as "4.2"); effective_date (the date the '
    "fact takes effect as YYYY-MM-DD, or null if the document gives none; do not use "
    "the publication date unless the document says the fact takes effect then). One "
    "fact per subject and attribute. Skip anything that fits none of the four "
    "attributes.\n\nDocument {sid} (published {published}):\n{text}"
)

CHUNKS_PROMPT = (
    "Answer the staff question using only the passages below. Today is {today}. Cite "
    "the passage ID you used.\n\n{passages}\n\nQuestion: {question}\nAnswer:"
)

FACTS_PROMPT = (
    "Answer the staff question using only the facts below. State the value and cite "
    "the source ID. If a fact is DISPUTED, say the sources conflict, give every "
    "value, and say it needs review. If a fact is UNKNOWN, say you do not know."
    "\n\nFacts:\n{facts}\n\nQuestion: {question}\nAnswer:"
)

QUESTIONS: dict[str, dict[str, Any]] = {
    "Q1": {
        "text": "What is the minimum password length?",
        "subject": "password_policy",
        "attribute": "min_length_chars",
        "when": TODAY,
        "expected": "14",
    },
    "Q2": {
        "text": "Which VPN client version was required on 2026-02-15?",
        "subject": "vpn_client",
        "attribute": "min_version",
        "when": date(2026, 2, 15),
        "expected": "4.2",
    },
    "Q3": {
        "text": "How often are developer laptops refreshed?",
        "subject": "developer_laptop",
        "attribute": "refresh_years",
        "when": TODAY,
        "expected": "4 years",
    },
    "Q4": {
        "text": "How long does an account lockout last?",
        "subject": "account_lockout",
        "attribute": "lockout_minutes",
        "when": TODAY,
        "expected": "disputed: 20 or 30 minutes",
    },
}

# The store that the recorded extraction should produce, in insertion order:
# (subject, attribute, value, valid_from, valid_to, sources, status)
_PW = ("password_policy", "min_length_chars")
_VPN = ("vpn_client", "min_version")
_STD = ("standard_laptop", "refresh_years")
_DEV = ("developer_laptop", "refresh_years")
_LOCK = ("account_lockout", "lockout_minutes")
_JAN24, _JUL25, _AUG25 = date(2024, 1, 15), date(2025, 7, 1), date(2025, 8, 20)
_MAR26, _APR26 = date(2026, 3, 2), date(2026, 4, 1)

EXPECTED_RECORDS: tuple[tuple[Any, ...], ...] = (
    (*_PW, 12, _JAN24, _JUL25, ("S1", "S2"), "superseded"),
    (*_VPN, "4.2", _JAN24, _MAR26, ("S1", "S2"), "superseded"),
    (*_STD, 4, _JAN24, None, ("S1",), "current"),
    (*_DEV, 3, _JAN24, _JUL25, ("S1",), "superseded"),
    (*_LOCK, 15, _JAN24, _APR26, ("S1",), "superseded"),
    (*_PW, 14, _JUL25, None, ("S3",), "current"),
    (*_DEV, 4, _JUL25, None, ("S3",), "current"),
    (*_PW, 16, _AUG25, None, ("S4",), "rejected"),
    (*_VPN, "4.0", _AUG25, None, ("S4",), "rejected"),
    (*_VPN, "5.0", _MAR26, None, ("S5",), "current"),
    (*_LOCK, 30, _APR26, None, ("S6",), "disputed"),
    (*_LOCK, 20, _APR26, None, ("S7",), "disputed"),
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "extractions.json"


def load_fixtures() -> dict[str, dict[str, Any]]:
    """The recorded extraction per source ID (hand-written; see the file's note)."""
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return {key: value for key, value in data.items() if not key.startswith("_")}
