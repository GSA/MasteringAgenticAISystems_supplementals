"""
Chapter 8.2A Lab: PermitPal's month of traffic (synthetic, read-only).

PermitPal, its traffic, its failures, and its releases are all made up. The
month is built by fixed integer rules with no randomness, so every learner and
every machine gets the same numbers. Nothing here was recorded from a real
system.

Time is a count of 5-minute buckets: bucket 0 is Day 1 00:00. Each bucket
holds 240 requests and a count of failed requests per error signature.
"""

from __future__ import annotations

from typing import Optional

BUCKET_MIN = 5
PER_DAY = 288  # buckets per day
DAYS = 30
N = PER_DAY * DAYS  # buckets in the month
REQ = 240  # requests per bucket

TIERS = ("planning", "execution", "verification")

# Log error codes that only a plan validator raises.
PLANNING_CODES = {"ToolSelectionError", "PlanOrderViolation", "ToolArgumentError"}

# The two promises. 99.9% is the chapter's; 99.5% task success is this lab's.
SLOS = {"availability": 0.999, "task_success": 0.995}

# Which failure tiers count against each service level indicator (SLI).
SLI_TIERS = {
    "availability": ("planning", "execution"),
    "task_success": ("planning", "execution", "verification"),
}

# Alert levels from least to most severe.
RANK = {"none": 0, "log": 1, "ticket": 2, "page": 3}


def _rule(severity: str, burn: float, long_min: int, short_min: Optional[int]) -> dict:
    return {
        "severity": severity,
        "burn": burn,
        "long_min": long_min,
        "short_min": short_min,
    }


# The chapter's tiers: critical, warning, info, each over a single window.
CHAPTER_RULES = [
    _rule("page", 10.0, 5, None),
    _rule("ticket", 2.0, 60, None),
    _rule("log", 1.5, 360, None),
]

# Google SRE Workbook, "Alerting on SLOs": multiwindow, multi-burn-rate rules.
# A rule fires only when the long AND the short window are over the threshold.
WORKBOOK_RULES = [
    _rule("page", 14.4, 60, 5),
    _rule("page", 6.0, 360, 30),
    _rule("ticket", 3.0, 1440, 120),
    _rule("ticket", 1.0, 4320, 360),
]

REMEDIATION = {
    "planning": (
        "Fix the reasoning: better prompts, few-shot examples, or constraints "
        "that enforce dependency order."
    ),
    "execution": (
        "Fix the infrastructure: retries with backoff, circuit breakers, graceful "
        "degradation, or more capacity."
    ),
    "verification": (
        "Validate the output: semantic checks, output schemas, confidence "
        "scoring, or safety filters."
    ),
}


def idx(day: int, hh: int, mm: int = 0) -> int:
    """The bucket that starts at hh:mm on a day (Day 1 is the first)."""
    return (day - 1) * PER_DAY + (hh * 60 + mm) // BUCKET_MIN


def label(i: int) -> str:
    """A bucket's start time, for example "D05 13:40"."""
    day, bucket = divmod(i, PER_DAY)
    hh, mm = divmod(bucket * BUCKET_MIN, 60)
    return f"D{day + 1:02d} {hh:02d}:{mm:02d}"


def _signature(
    http_status: int, error_code: Optional[str], check_failed: Optional[str] = None
) -> dict:
    return {
        "http_status": http_status,
        "error_code": error_code,
        "exception": None,
        "check_failed": check_failed,
        "complaint": None,
    }


# The six kinds of failed request in the month, as the logs record them.
SIGNATURES = {
    "S01": _signature(504, "PaymentAPITimeout"),
    "S02": _signature(503, "UpstreamUnavailable"),
    "S03": _signature(422, "ToolSelectionError"),
    "S04": _signature(422, "PlanOrderViolation"),
    "S05": _signature(200, None, "refund_amount_mismatch"),
    "S06": _signature(200, None, "unsupported_claim"),
}

SIGNATURE_TIERS = {
    "S01": "execution",
    "S02": "execution",
    "S03": "planning",
    "S04": "planning",
    "S05": "verification",
    "S06": "verification",
}


def bucket_failures(i: int) -> dict[str, int]:
    """Failed requests per signature in bucket i (the rules add up)."""
    failures: dict[str, int] = {}

    def add(signature: str, count: int) -> None:
        failures[signature] = failures.get(signature, 0) + count

    # Everyday background failures.
    if i % 40 == 0:
        add("S01", 1)
    if i % 40 == 20:
        add("S03", 1)
    if i % 10 == 5:
        add("S05", 1)
    # E1: a five-minute blip.
    if i == idx(4, 10):
        add("S02", 4)
    # E2: the payment API is slow for two days.
    if idx(8, 0) <= i < idx(10, 0) and (i - idx(8, 0)) % 5 in (0, 2, 4):
        add("S01", 1)
    # E3: the v2.4 prompt states wrong amounts and unsupported claims.
    if idx(12, 9) <= i < idx(13, 15):
        add("S05", 2)
        add("S06", 1)
    # E4: a tool-catalog update confuses the planner.
    if idx(17, 8) <= i < idx(17, 14):
        add("S03", 1)
        if (i - idx(17, 8)) % 2 == 0:
            add("S04", 1)
    # E5: the fee ledger is down for an hour.
    if idx(20, 13) <= i < idx(20, 14):
        add("S02", 120)
    return failures


def month_reports(
    lost: Optional[tuple[int, int]] = None,
) -> list[tuple[int, int, dict[str, int]]]:
    """(bucket, requests, failures) reports for the month.

    lost=(start, end) drops the reports for buckets start to end-1, as if the
    telemetry collector had been down.
    """
    return [
        (i, REQ, bucket_failures(i))
        for i in range(N)
        if lost is None or not lost[0] <= i < lost[1]
    ]


# name -> (first bucket, bucket after the last one)
INCIDENTS = {
    "E1": (idx(4, 10), idx(4, 10, 5)),
    "E2": (idx(8, 0), idx(10, 0)),
    "E3": (idx(12, 9), idx(13, 15)),
    "E4": (idx(17, 8), idx(17, 14)),
    "E5": (idx(20, 13), idx(20, 14)),
}

INCIDENT_NOTES = {
    "E1": "5-minute blip",
    "E2": "slow payment API, 2 days",
    "E3": "v2.4 prompt, 30 hours",
    "E4": "tool-catalog update, 6 hours",
    "E5": "fee-ledger outage, 1 hour",
}

# (id, bucket the release asks to ship at, kind)
RELEASES = (
    ("R1", idx(3, 10), "feature"),
    ("R2", idx(4, 10, 5), "feature"),
    ("R3", idx(8, 15), "feature"),
    ("R4", idx(12, 9), "feature"),  # the v2.4 prompt
    ("R5", idx(13, 15), "reliability_fix"),  # roll the prompt back
    ("R6", idx(17, 13, 45), "feature"),
    ("R7", idx(20, 13, 30), "reliability_fix"),  # ledger failover
    ("R8", idx(24, 9), "feature"),
)


def _record(rid: str, message: str, status: Optional[int], **fields: object) -> dict:
    record: dict[str, object] = {
        "id": rid,
        "http_status": status,
        "error_code": None,
        "exception": None,
        "check_failed": None,
        "complaint": None,
        "retries": 0,
        "message": message,
    }
    record.update(fields)
    return record


# 24 single log records to triage. A model sees only "id" and "message".
TRIAGE_SAMPLE = [
    _record(
        "T01",
        "plan validator rejected plan: create_return chosen for a cancel request",
        422,
        error_code="ToolSelectionError",
    ),
    _record(
        "T02",
        "plan validator: cancel_order scheduled before refund_payment",
        422,
        error_code="PlanOrderViolation",
    ),
    _record(
        "T03",
        "fee_lookup called without required argument permit_id",
        400,
        error_code="ToolArgumentError",
    ),
    _record(
        "T04",
        "unhandled PlanOrderViolation surfaced as HTTP 500",
        500,
        error_code="PlanOrderViolation",
    ),
    _record(
        "T05",
        "inspection_schedule tool chosen for a fee refund question",
        None,
        error_code="ToolSelectionError",
        exception="ToolSelectionError",
    ),
    _record(
        "T06",
        "validator blocked plan; resident later wrote: it never cancelled my request",
        422,
        error_code="ToolSelectionError",
        complaint="It never cancelled my request",
    ),
    _record(
        "T07",
        "payment-gateway call timed out after 30000 ms",
        504,
        error_code="PaymentAPITimeout",
    ),
    _record(
        "T08",
        "fee-ledger returned 503 Service Unavailable",
        503,
        error_code="UpstreamUnavailable",
    ),
    _record(
        "T09",
        "model endpoint rate limit reached; retry after 20 s",
        429,
        error_code="RateLimited",
    ),
    _record(
        "T10",
        "permit-db query exceeded 10 s; connection dropped",
        None,
        exception="TimeoutError",
    ),
    _record(
        "T11",
        "document store rejected an expired service credential",
        401,
        error_code="AuthError",
    ),
    _record("T12", "bad gateway from address-validation service", 502),
    _record(
        "T13",
        "fee-ledger 503; resident wrote: got an error page twice today",
        503,
        error_code="UpstreamUnavailable",
        complaint="Got an error page twice today",
    ),
    _record(
        "T14",
        "notify-svc connection reset by peer",
        500,
        exception="ConnectionResetError",
    ),
    _record(
        "T15",
        "reply stated refund $127.00; ledger shows $83.50",
        200,
        check_failed="refund_amount_mismatch",
    ),
    _record(
        "T16",
        "reply cited a tracking number absent from the carrier response",
        200,
        check_failed="unsupported_claim",
    ),
    _record(
        "T17",
        "Assistant said my permit was approved but the portal shows pending",
        200,
        complaint="Assistant said my permit was approved but the portal shows pending",
    ),
    _record(
        "T18",
        "reply disclosed another applicant's case number",
        200,
        check_failed="policy_violation",
    ),
    _record(
        "T19",
        "after 2 retries, answer quoted a fee schedule not in the source documents",
        200,
        retries=2,
        check_failed="unsupported_claim",
    ),
    _record(
        "T20",
        "The bot quoted the 2025 fee instead of the 2026 fee",
        200,
        complaint="The bot quoted the 2025 fee instead of the 2026 fee",
    ),
    _record("T21", "permit status answered; output check passed", 200),
    _record(
        "T22",
        "succeeded after 2 retries (first two attempts returned 503)",
        200,
        retries=2,
    ),
    _record("T23", "output check ran; no findings", 200, check_failed=""),
    _record("T24", "answered from cache; output check passed", 200, error_code=""),
]
