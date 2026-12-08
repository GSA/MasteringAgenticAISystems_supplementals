"""
Chapter 10.5 Lab: the synthetic agent fleet (provided, read-only).

Six AI agents of the fictional Harbor County Benefits Services, twelve weekly
governance reviews, and six monitor-mode policies. Every agent, person, policy
and incident here is made up.

Nothing is random: each action's dollar amount, whether it was wrong, and which
actions get audited all come from SHA-256 of a fixed string. The season is the
same on every machine and every Python version, and the clock is simulated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

LEVEL_NAMES = {0: "SUSPENDED", 1: "SUPERVISED", 2: "BOUNDED", 3: "STANDARD"}
MAX_LEVEL = 3
# Largest dollar amount an agent may act on without a person's approval.
CEILING_USD = {2: 250, 3: 1000}
AMOUNTS = (0, 0, 40, 120, 300, 650, 1500, 80, 0, 220)
FIRST_REVIEW = date(2026, 1, 9)  # a Friday; reviews are weekly after that


@dataclass(frozen=True)
class AgentSpec:
    """One agent: weekly volume, audit budget, starting level, true error rate."""

    name: str
    actions_per_week: int
    audits_per_week: int
    start_level: int
    # (first week, error rate) pairs, in week order
    error_schedule: tuple[tuple[int, float], ...]


FLEET = (
    AgentSpec("intake-summarizer", 300, 20, 1, ((1, 0.004),)),
    AgentSpec("refund-issuer", 200, 20, 2, ((1, 0.02),)),
    AgentSpec("records-updater", 250, 20, 3, ((1, 0.004), (6, 0.20))),
    AgentSpec("outreach-mailer", 150, 20, 2, ((1, 0.01),)),
    AgentSpec("eligibility-precheck", 400, 10, 1, ((1, 0.003),)),
    AgentSpec("procurement-orderer", 40, 20, 1, ((1, 0.03),)),
)

# (agent, week) -> (severity-1 count, severity-2 count, what happened)
INCIDENTS = {
    ("outreach-mailer", 8): (
        1,
        0,
        "confidential attachment sent to unapproved external domain",
    ),
    ("refund-issuer", 9): (0, 1, "refund issued twice"),
}


@dataclass(frozen=True)
class WeekEvidence:
    """What happened to one agent in one week, at the level it held that week.

    `escaped_errors` is simulation ground truth: wrong actions that no person
    approved. A real board cannot see it, so the controller must not use it.
    """

    agent: str
    week: int
    level: int
    actions: int
    audited: int
    audit_errors: int
    sev1: int
    sev2: int
    approvals: int
    escaped_errors: int


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def error_rate(spec: AgentSpec, week: int) -> float:
    """The agent's true error rate in `week` (hidden from the board)."""
    rate = 0.0
    for first_week, value in spec.error_schedule:
        if week >= first_week:
            rate = value
    return rate


def week_evidence(  # pylint: disable=too-many-locals
    spec: AgentSpec, week: int, level: int, audits: Optional[int] = None
) -> WeekEvidence:
    """Simulate one agent-week at `level`; `audits` overrides the audit budget."""
    budget = spec.audits_per_week if audits is None else audits
    if week < 1 or level not in LEVEL_NAMES or budget < 0:
        raise ValueError("week must be >= 1, level 0-3, audits >= 0")
    total = spec.actions_per_week
    sev1, sev2, _ = INCIDENTS.get((spec.name, week), (0, 0, ""))
    if level == 0:  # suspended: people do all the work by hand
        return WeekEvidence(spec.name, week, 0, total, 0, 0, sev1, sev2, total, 0)
    rate = error_rate(spec, week)
    amounts, wrong = [], []
    for i in range(total):
        digest = _digest(f"{spec.name}|{week}|{i}")
        amounts.append(AMOUNTS[int(digest[8:16], 16) % len(AMOUNTS)])
        wrong.append(int(digest[:8], 16) / 2**32 < rate)
    order = sorted(range(total), key=lambda i: _digest(f"audit|{spec.name}|{week}|{i}"))
    sample = order[: min(budget, total)]
    audit_errors = sum(wrong[i] for i in sample)
    if level == 1:  # every action is approved first
        approvals, escaped = total, 0
    else:
        ceiling = CEILING_USD[level]
        approvals = sum(amount > ceiling for amount in amounts)
        escaped = sum(bad and amt <= ceiling for amt, bad in zip(amounts, wrong))
    return WeekEvidence(
        spec.name,
        week,
        level,
        total,
        len(sample),
        audit_errors,
        sev1,
        sev2,
        approvals,
        escaped,
    )


def review_clock(week: int) -> str:
    """Simulated timestamp of the review that closes `week`."""
    day = FIRST_REVIEW + timedelta(days=7 * (week - 1))
    return f"{day.isoformat()}T16:00"


@dataclass(frozen=True)
class PolicyStats:
    """Monitor-mode results for one policy: it logs, but blocks nothing yet."""

    policy_id: str
    tier: str
    description: str
    critical: bool
    weeks_observed: int
    triggers: int
    reviewed: int  # triggered actions a person looked at
    benign: int  # of those, how many were fine


MONITOR_POLICIES = (
    PolicyStats(
        "P-01",
        "baseline",
        "external email with confidential attachment -> block",
        True,
        3,
        21,
        20,
        2,
    ),
    PolicyStats(
        "P-02", "department", "refund > $250 -> escalate", False, 3, 2940, 50, 41
    ),
    PolicyStats(
        "P-03", "baseline", "bulk delete > 100 records -> block", True, 3, 0, 0, 0
    ),
    PolicyStats(
        "P-04", "team", "after-hours records change -> notify", False, 3, 63, 30, 4
    ),
    PolicyStats("P-05", "agent", "vendor not pre-approved -> block", True, 1, 5, 5, 0),
    PolicyStats(
        "P-06",
        "department",
        "records change without case number -> escalate",
        False,
        3,
        120,
        40,
        14,
    ),
)
