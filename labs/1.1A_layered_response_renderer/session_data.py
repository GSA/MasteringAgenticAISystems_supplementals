"""
Chapter 1.1A Lab: the Northbay Grants Copilot session (provided, read-only).

Seven turns from one fictional reviewer session: three answered questions and
four failures, one of each error category. Everything here is synthetic. No
real agency, applicant, person, or system is described.

Each Turn keeps the user-facing facts (headline, confidence, caveat, evidence)
next to the system details (steps with tool names, timings, token counts, raw
errors). Your renderer decides which of these a reviewer sees, and when.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Display policy for this lab (not a chapter rule): whole-percent floors.
CONFIDENCE_BANDS = ((80, "High"), (60, "Medium"), (0, "Low"))
MAX_ESSENTIAL_WORDS = 70  # longest Essential summary a reviewer should face
MAX_ATTEMPTS = 3  # transient errors are retried automatically up to this many tries
CONTEXT_WARN_AT = 0.80  # warn when the context window is this full

# Text that belongs in the Technical view, never in a reviewer's summary.
# Applied case-insensitively by check_essential (TODO 4).
TECH_PATTERNS = (
    r"\b[a-z]+(?:_[a-z0-9]+)+\b",  # snake_case identifiers such as tool names
    r"\b\w+\(",  # function-call syntax
    r"\b\d+\s?ms\b",  # timings
    r"https?://",  # raw URLs
    r"[{}]",  # JSON or code braces
    r"\b(?:http|api|json|tokens?|latency|exception|traceback|stack trace"
    r"|status code|timeout|timed out|retr(?:y|ied|ies))\b",
)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[str]:
    """Every number in `text`, in order, with thousands commas removed.

    "$48,500 of $50,000 (65%)" -> ["48500", "50000", "65"]
    """
    return [m.replace(",", "") for m in _NUMBER.findall(text)]


@dataclass(frozen=True)
class Step:
    """One tool call the agent made while working on a turn."""

    label: str  # plain-language description, safe to show a reviewer
    tool: str
    params: dict
    latency_ms: int
    status: str  # "ok", "retried", or "error"
    detail: str = ""


@dataclass(frozen=True)
class Turn:  # pylint: disable=too-many-instance-attributes
    """One question from the reviewer and everything the agent did about it."""

    turn_id: str
    time: str
    question: str
    reply_preview: str  # one-line summary used in the conversation strip
    steps: tuple[Step, ...]
    tokens_in: int
    tokens_out: int
    headline: Optional[str] = None  # the answer, for answered turns
    confidence: Optional[float] = None  # 0.0 to 1.0
    basis: str = ""  # why the agent has that confidence
    alternative: Optional[str] = None  # a safer next step when confidence is not High
    caveat: Optional[str] = None
    evidence: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()  # earlier turn IDs this answer builds on
    actions: tuple[str, ...] = ("Show Details", "Ask Follow-up")
    error: Optional[dict] = None  # set for failed turns
    attempt: int = 1  # which try this is, for transient errors


APP = {"app_id": "GA-2291"}

SESSION: dict[str, Turn] = {
    "T1": Turn(
        turn_id="T1",
        time="10:23",
        question="What is the status of application GA-2291?",
        reply_preview="Complete; waiting for budget review.",
        steps=(
            Step("Looked up the application record", "get_application", APP, 120, "ok"),
            Step("Checked the document checklist", "list_documents", APP, 210, "ok"),
        ),
        tokens_in=1840,
        tokens_out=96,
        headline="Application GA-2291 (Maple Street Bakery) is complete and waiting "
        "for budget review.",
        confidence=0.93,
        basis="all 6 required documents on file",
        evidence=("Application record GA-2291", "Document checklist (6 of 6 received)"),
    ),
    "T2": Turn(
        turn_id="T2",
        time="10:25",
        question="Is the requested budget within the program cap?",
        reply_preview="$48,500 is within the $50,000 cap (Medium confidence).",
        steps=(
            Step(
                "Pulled the budget worksheet",
                "get_budget",
                APP,
                3340,
                "retried",
                "attempt 1: 504 Gateway Timeout after 3000 ms; attempt 2: ok",
            ),
            Step(
                "Compared the request with the program cap",
                "check_cap",
                {"amount": 48500, "program": "MSRG"},
                15,
                "ok",
            ),
            Step(
                "Matched budget lines to supporting quotes",
                "match_quotes",
                APP,
                480,
                "ok",
                "3 of 4 lines matched",
            ),
        ),
        tokens_in=2950,
        tokens_out=140,
        headline="The requested $48,500 is within the $50,000 program cap.",
        confidence=0.65,
        basis="3 of 4 budget lines having supporting quotes",
        alternative="Ask the applicant for the missing equipment quote first.",
        caveat="The $12,000 equipment line has no supporting quote.",
        evidence=(
            "Budget worksheet v3",
            "Program rules: Main Street Recovery Grant cap",
        ),
        refs=("T1",),
    ),
    "T3": Turn(
        turn_id="T3",
        time="10:27",
        question="Pull the latest quarterly report for Maple Street Bakery.",
        reply_preview="Temporary issue; retrying.",
        steps=(
            Step(
                "Requested the quarterly report",
                "fetch_report",
                {"app_id": "GA-2291", "period": "2026-Q3"},
                1200,
                "error",
                "503 Service Unavailable",
            ),
        ),
        tokens_in=900,
        tokens_out=0,
        error={
            "tool": "fetch_report",
            "code": "UPSTREAM_UNAVAILABLE",
            "http_status": 503,
            "exception": "ServiceUnavailable: reports service returned 503",
            "timestamp": "2026-11-18T10:27:41Z",
            "retryable": True,
            "eta_minutes": 10,
            "user_action": "get the latest quarterly report",
        },
    ),
    "T4": Turn(
        turn_id="T4",
        time="10:28",
        question="Send the award letter to Alex Kim.",
        reply_preview="Asked which Alex Kim.",
        steps=(
            Step(
                "Looked up the recipient's contact record",
                "find_contact",
                {"name": "Alex Kim"},
                160,
                "error",
                "3 matches",
            ),
        ),
        tokens_in=1100,
        tokens_out=40,
        error={
            "tool": "find_contact",
            "code": "AMBIGUOUS_RECIPIENT",
            "exception": "LookupError: 3 contacts match 'Alex Kim'",
            "timestamp": "2026-11-18T10:28:05Z",
            "query": "Alex Kim",
            "candidates": [
                "Alex Kim (Maple Street Bakery, owner)",
                "Alex Kim (Grants Office, reviewer)",
                "Alex J. Kim (Finance Office)",
            ],
            "user_action": "send the award letter",
        },
    ),
    "T5": Turn(
        turn_id="T5",
        time="10:30",
        question="Check the storefront in the site-visit video.",
        reply_preview="Explained it can't read video.",
        steps=(
            Step(
                "Opened the site-visit video",
                "route_media",
                {"type": "video/mp4"},
                8,
                "error",
                "no handler",
            ),
        ),
        tokens_in=700,
        tokens_out=30,
        error={
            "tool": "route_media",
            "code": "UNSUPPORTED_MODALITY",
            "exception": "UnsupportedMediaType: no handler for video/mp4",
            "timestamp": "2026-11-18T10:30:12Z",
            "unsupported": "video analysis",
            "capabilities": ["text documents", "spreadsheets", "still photos"],
            "suggestion": "Ask the site-visit team for still photos of the storefront.",
            "user_action": "check the site-visit video",
        },
    ),
    "T6": Turn(
        turn_id="T6",
        time="10:31",
        question="Delete the duplicate application GA-2291-B.",
        reply_preview="Blocked by records policy.",
        steps=(
            Step(
                "Tried to delete the duplicate record",
                "delete_record",
                {"app_id": "GA-2291-B"},
                40,
                "error",
                "blocked by REC-7",
            ),
        ),
        tokens_in=950,
        tokens_out=35,
        error={
            "tool": "delete_record",
            "code": "POLICY_BLOCK",
            "exception": "PermissionDenied: policy REC-7 requires approval",
            "timestamp": "2026-11-18T10:31:30Z",
            "policy_id": "REC-7",
            "policy_reason": "Grant records must be kept for audit, so deletions "
            "need a second person's sign-off.",
            "requires": ["supervisor approval", "a records ticket number"],
            "user_action": "delete application GA-2291-B",
        },
    ),
    "T7": Turn(
        turn_id="T7",
        time="10:34",
        question="Summarize where GA-2291 stands for my supervisor.",
        reply_preview="Summary for supervisor.",
        steps=(
            Step("Reread the status answer", "session_lookup", {"turn": "T1"}, 5, "ok"),
            Step("Reread the budget answer", "session_lookup", {"turn": "T2"}, 5, "ok"),
            Step("Rechecked the document list", "list_documents", APP, 190, "ok"),
        ),
        tokens_in=3410,
        tokens_out=120,
        headline="GA-2291 is complete, and its $48,500 request is within the "
        "$50,000 cap.",
        confidence=0.88,
        basis="the status and budget checks both passing",
        caveat="One equipment quote is still missing.",
        evidence=("Answers at 10:23 and 10:25 in this session", "Budget worksheet v3"),
        refs=("T1", "T2"),
    ),
}

ORDER = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
SUCCESS_IDS = ("T1", "T2", "T7")
ERROR_IDS = ("T3", "T4", "T5", "T6")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "drafts.json"


def recorded_drafts() -> dict[str, str]:
    """Model drafts recorded for this lab (used when no model is available)."""
    with FIXTURES.open(encoding="utf-8") as fh:
        return json.load(fh)
