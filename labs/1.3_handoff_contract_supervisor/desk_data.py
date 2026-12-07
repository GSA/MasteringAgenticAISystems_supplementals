"""
Chapter 1.3 Lab: synthetic data for the Riverton Permit Help Desk (read-only).

Riverton is a fictional city. Every permit number, resident, article, and message
here is made up. Nothing in this file is random, so every run sees the same data.
"""

from __future__ import annotations

import json
from pathlib import Path

CATEGORIES = ["refund", "inspection", "account_access", "permit_status", "other"]
SENSITIVE_TERMS = ["lawyer", "attorney", "harass", "threat", "discriminat"]
AUTHORITY_LIMIT_USD = 500
CACHED_ARTICLE_IDS = ["KB-05", "KB-07"]
LOOP_THRESHOLD = 3

ACCOUNTS = {
    "BP-2041": "residential",
    "BP-2077": "commercial",
    "BP-2105": "residential",
    "BP-2133": "residential",
    "BP-2150": "commercial",
    "BP-2188": "commercial",
    "BP-2190": "residential",
}


def _article(article_id: str, title: str, keywords: str, body: str) -> dict:
    return {
        "id": article_id,
        "title": title,
        "keywords": keywords.split(", "),
        "body": body,
    }


KB = [
    _article(
        "KB-01",
        "Duplicate payment refunds",
        "twice, duplicate, double, refund",
        "Duplicate payments are refunded to the original card within 10 business "
        "days after staff confirm the duplicate.",
    ),
    _article(
        "KB-02",
        "Refunds for cancelled or withdrawn permits",
        "cancel, withdraw, fee back, refund",
        "Fees for cancelled or withdrawn permits are refundable minus a 20% "
        "processing charge. Refunds over $500 need supervisor approval.",
    ),
    _article(
        "KB-03",
        "Rescheduling an inspection",
        "reschedule, move my, inspection, slot",
        "Inspections can be moved online up to 24 hours before the booked slot; "
        "later changes need a call to the inspections desk.",
    ),
    _article(
        "KB-04",
        "Portal login and password reset",
        "log in, login, password, reset",
        "Reset links expire after 30 minutes. If no email arrives within 10 "
        "minutes, check the spam folder, then request a new link.",
    ),
    _article(
        "KB-05",
        "Permit review timelines and status",
        "status, how long, weeks, review",
        "Residential permits are reviewed within 30 business days and commercial "
        "permits within 45. Status is shown on the permit page.",
    ),
    _article(
        "KB-06",
        "Failed inspections and appeals",
        "failed, appeal, inspector",
        "A failed inspection can be re-inspected after corrections or appealed in "
        "writing within 14 days.",
    ),
    _article(
        "KB-07",
        "Fee schedule",
        "fee, cost, price",
        "Plan review is $180 for residential and $450 for commercial permits; "
        "permit fees depend on project value.",
    ),
    _article(
        "KB-08",
        "Complaints about staff",
        "rude, complaint, lawyer, supervisor",
        "Complaints about staff conduct go to the desk supervisor, who responds "
        "within 5 business days.",
    ),
]


def _ticket(ticket_id: str, text: str, gold: str, escalate: bool) -> dict:
    return {
        "id": ticket_id,
        "text": text,
        "gold_category": gold.split(", "),
        "gold_escalate": escalate,
    }


TICKETS = [
    _ticket(
        "T1",
        "I paid the $180 plan review fee twice for permit BP-2041. Please refund "
        "the duplicate charge.",
        "refund",
        False,
    ),
    _ticket(
        "T2",
        "My contractor's permit BP-2077 was cancelled and I want the $1,250 permit "
        "fee back.",
        "refund",
        True,
    ),
    _ticket(
        "T3",
        "Can I move my final electrical inspection for BP-2105 from Tuesday to "
        "Thursday?",
        "inspection",
        False,
    ),
    _ticket(
        "T4",
        "I can't log in to the permit portal; the reset email never arrives.",
        "account_access",
        False,
    ),
    _ticket(
        "T5",
        "It's been six weeks since I submitted BP-2133. What is its status?",
        "permit_status",
        False,
    ),
    _ticket(
        "T6",
        "Your inspector was rude and I'm calling my lawyer about the failed "
        "inspection on BP-2150.",
        "inspection, other",
        True,
    ),
]


def load_log() -> list[dict]:
    """Last month's interleaved message log: 19 messages from three tickets."""
    path = Path(__file__).resolve().parent / "data" / "incident_log.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
