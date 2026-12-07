"""
Synthetic data for Lab 2.5: Riverbend County Permit Services.

Provided and read-only. The county, the people, and the permits are made up.
It holds the permit records, the records client that plugins receive by injection,
the requests and messages the lab routes, and the function descriptions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

PERMITS: Dict[str, Dict[str, Any]] = {
    "BP-24-0117": {
        "applicant": "Jordan Lee",
        "project": "residential deck",
        "status": "ON HOLD - missing structural drawing",
        "balance_usd": 85.0,
        "slot": "2026-12-15 09:00 (framing)",
    },
    "BP-24-0203": {
        "applicant": "Sam Rivera",
        "project": "kitchen remodel",
        "status": "APPROVED",
        "balance_usd": 0.0,
        "slot": "none scheduled",
    },
    "BP-24-0311": {
        "applicant": "Alex Chen",
        "project": "rooftop solar",
        "status": "IN REVIEW - day 12 of 20",
        "balance_usd": 240.0,
        "slot": "2026-12-18 13:00 (electrical)",
    },
}

MSG_URGENT = (
    "BP-24-0117: my contractor is on site tomorrow at 7am and the permit still says "
    "ON HOLD. If we cannot pour footings we lose the crew for a month. Please call "
    "me today."
)
MSG_ROUTINE = (
    "Hi, just checking whether permit BP-24-0203 needs anything else from me. No rush."
)

# (request, the record operation that answers it), R1 to R6
ROUTING_REQUESTS: List[Tuple[str, str]] = [
    ("Has my deck permit BP-24-0117 been approved yet?", "status"),
    ("What is holding up application BP-24-0311?", "status"),
    ("How much do I still owe on BP-24-0311?", "fee"),
    ("Is there an unpaid amount on permit BP-24-0117?", "fee"),
    ("When is the inspector coming out for BP-24-0117?", "slot"),
    ("Can I get a date for the electrical check on BP-24-0311?", "slot"),
]
P2_REQUEST = "Can someone come look at the framing on BP-24-0117 this week?"
WORKFLOW_REQUEST = "Look up the status of permit BP-24-0117."

# Prompt templates of the two semantic functions
TEMPLATES: Dict[str, str] = {
    "classify_urgency": (
        "Classify the urgency of this message to a county permit help desk.\n"
        "Message: {{$message}}\n"
        'Reply with JSON only: {"urgency": "low" | "medium" | "high", '
        '"reason": "<one sentence>"}'
    ),
    "draft_reply": (
        "Write a reply of at most 80 words to {{$applicant}} from Riverbend County "
        "Permit Services.\n"
        "Use only these facts: {{$facts}}\n"
        "Their message: {{$message}}\n"
        "Do not promise dates or amounts that are not in the facts."
    ),
}

# The clear catalog: what each function returns, and when to use it
CLEAR_DESCRIPTIONS: Dict[str, str] = {
    "permits-get_permit_status": (
        "Return the review status, applicant name, and project for one building "
        "permit. Use when the applicant asks whether a permit is approved, on hold, "
        "or what is holding it up."
    ),
    "permits-get_fee_balance": (
        "Return the unpaid fee balance in US dollars for one building permit. Use "
        "when the applicant asks what they owe or whether a payment is outstanding."
    ),
    "inspections-next_inspection_slot": (
        "Return the next scheduled inspection date, time, and type for one building "
        "permit. Use when the applicant asks when an inspector will visit or wants "
        "an inspection date."
    ),
    "comms-classify_urgency": (
        "Classify how urgent an applicant's message is. Use before drafting a reply."
    ),
    "comms-draft_reply": (
        "Draft a short reply to an applicant using only verified facts. Use after "
        "looking up the permit."
    ),
}

# The vague catalog: the same three lookups under vague names and descriptions
VAGUE_SPEC: Dict[str, str] = {
    "get_permit_data": "Get permit data.",  # returns the status
    "get_permit_data_v2": "Get permit data (v2).",  # returns the fee balance
    "fetch_permit": "Fetch a permit record.",  # returns the inspection slot
}

# Which record operation each function name performs, in both catalogs
TARGETS: Dict[str, str] = {
    "permits-get_permit_status": "status",
    "permits-get_fee_balance": "fee",
    "inspections-next_inspection_slot": "slot",
    "permits-get_permit_data": "status",
    "permits-get_permit_data_v2": "fee",
    "permits-fetch_permit": "slot",
}


class RecordsClient:
    """Stand-in for the county records system. Every lookup is noted in .calls."""

    def __init__(self, data: Dict[str, Dict[str, Any]]):
        self._data = data
        self.calls: List[Tuple[str, str]] = []

    def _row(self, op: str, permit_id: str) -> Dict[str, Any]:
        self.calls.append((op, permit_id))
        if permit_id not in self._data:
            raise KeyError(f"unknown permit_id {permit_id}")
        return self._data[permit_id]

    def status(self, permit_id: str) -> Dict[str, str]:
        """Review status, applicant, and project of one permit."""
        row = self._row("status", permit_id)
        return {
            "permit_id": permit_id,
            "applicant": row["applicant"],
            "project": row["project"],
            "status": row["status"],
        }

    def fee(self, permit_id: str) -> float:
        """Unpaid fee balance in US dollars."""
        return float(self._row("fee", permit_id)["balance_usd"])

    def slot(self, permit_id: str) -> str:
        """Next inspection date, time, and type."""
        return str(self._row("slot", permit_id)["slot"])
