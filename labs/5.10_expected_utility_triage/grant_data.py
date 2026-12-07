"""
Chapter 5.10 Lab: the fictional GrantDesk data (provided; no randomness).

Every application, cost, and audit rate here is made up. Dollar results are
written from the program's point of view, so a cost is a negative number.
`p_ref` is the fictional share of 1,200 audited past applications with the same
verification pattern that turned out to be valid.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------

# Ends of the utility scale, in dollars. Choosing them is part of the utility design.
WORST = -5000.0
BEST = 0.0

DELAY_COST_PER_DAY = 15.0

# What each action costs, by what the applicant turns out to be.
OUTCOME_PARTS: dict[tuple[str, str], dict[str, float]] = {
    ("APPROVE", "valid"): {"payment_loss": 0, "staff": 0, "delay_days": 0},
    ("APPROVE", "invalid"): {"payment_loss": 3000, "staff": 0, "delay_days": 0},
    ("ESCALATE", "valid"): {"payment_loss": 0, "staff": 100, "delay_days": 10},
    ("ESCALATE", "invalid"): {"payment_loss": 0, "staff": 100, "delay_days": 0},
}
# Asking for documents costs this much whatever happens next.
DOCS_PARTS: dict[str, float] = {"staff": 30, "delay_days": 6}


def dollars(parts: dict[str, float]) -> float:
    """The dollar result of one outcome: minus (payment loss + staff + delay)."""
    delay = parts["delay_days"] * DELAY_COST_PER_DAY
    # 0.0 - x rather than -x, so a free outcome prints as 0 and not -0.
    return 0.0 - float(parts.get("payment_loss", 0) + parts["staff"] + delay)


OUTCOMES: dict[tuple[str, str], float] = {
    key: dollars(parts) for key, parts in OUTCOME_PARTS.items()
}
DOC_COST = dollars(DOCS_PARTS)

# How often the document check says PASS (otherwise it says FLAG).
DOC_CHECK: dict[str, float] = {"p_pass_if_valid": 0.90, "p_pass_if_invalid": 0.15}

# ---------------------------------------------------------------------------
# Policy settings
# ---------------------------------------------------------------------------

# Exponent rho of the utility function: below 1 risk-averse, above 1 risk-seeking.
PROFILES: dict[str, float] = {"averse": 0.5, "neutral": 1.0, "seeking": 2.0}

# Tie-break and fallback order, safest first.
CONSERVATIVE_ORDER = ("ESCALATE", "REQUEST_DOCS", "APPROVE")

THRESHOLD = 0.80  # the old rule: auto-approve at or above this probability
BAND = 0.03  # how wrong we assume the probability could be, either way

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One application: its id, its audit rate, and the intake note."""

    id: str
    p_ref: float
    text: str


CASES: tuple[Case, ...] = (
    Case(
        "G-101",
        0.99,
        "Bakery operating since 2014. Business registry matches name and address. "
        "Bank account name matches the registered owner. County damage survey "
        "confirms the address flooded. Repair receipts for $11,200 attached. "
        "Received and fully reported a 2022 county grant.",
    ),
    Case(
        "G-102",
        0.95,
        "Hardware store since 2009. Registry and bank names match. Address is inside "
        "the surveyed flood area. Repair invoices attached, but the contractor "
        "license number on one invoice is unreadable in the scan.",
    ),
    Case(
        "G-103",
        0.90,
        "Food truck since 2019. Registry matches. Payments go to a personal account "
        "in the owner's name rather than a business account. The flooded parking "
        "location is self-reported; the county survey does not cover vehicles.",
    ),
    Case(
        "G-104",
        0.85,
        "Nail salon opened 2021. Registry matches. Damage photos attached but "
        "undated. Lease shows the flood-area address; the landlord letter is "
        "missing. Claimed revenue loss is 40 percent of last year's reported "
        "revenue, at the top of the usual range.",
    ),
    Case(
        "G-105",
        0.70,
        "Home-based consulting firm. Registry matches, but the registered address is "
        "outside the surveyed flood area; the owner says equipment was stored in a "
        "relative's flooded garage. No receipts yet.",
    ),
    Case(
        "G-106",
        0.88,
        "Barber shop since 2016. Registry matches and the county survey confirms "
        "flooding. The bank account was opened two weeks ago under 'J&R Cuts LLC'; "
        "the registry lists 'JR Cuts'.",
    ),
    Case(
        "G-107",
        0.55,
        "Online retailer registered in 2023. Registry lists a mail-drop address "
        "inside the flood area. No physical premises described. Inventory loss "
        "claimed with no purchase records. The contact phone went to voicemail "
        "twice.",
    ),
    Case(
        "G-108",
        0.15,
        "Business registered three days after the flood. Bank account name does not "
        "match the applicant. Address is a mailbox store. The same email address "
        "appears on two other applications this month. No damage evidence attached.",
    ),
)

CLEAR_VALID = "G-101"
CLEAR_INVALID = "G-108"

# We Do 1: the chapter's three portfolios as (probability, final value) pairs.
PORTFOLIOS: dict[str, list[tuple[float, float]]] = {
    "A": [(0.25, 150000.0), (0.50, 110000.0), (0.25, 85000.0)],
    "B": [(0.30, 120000.0), (0.60, 108000.0), (0.10, 95000.0)],
    "C": [(0.20, 106000.0), (0.70, 104000.0), (0.10, 102000.0)],
}

# ---------------------------------------------------------------------------
# The optional model estimate. The prompt carries the note only: no audit rate,
# no costs, no thresholds.
# ---------------------------------------------------------------------------

ESTIMATE_PROMPT = (
    "This is a training exercise with a fictional small-business flood-recovery "
    "grant application.\n"
    "Estimate the probability that the application is VALID (eligible and "
    "accurately described), as a number from 0 to 1.\n"
    "Use only the facts below. Do not recommend an action.\n\n"
    "Application {id}:\n{text}\n\n"
    'Reply with JSON: {{"p_valid": <number from 0 to 1>, '
    '"evidence": [up to 3 short phrases]}}'
)

ESTIMATE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "p_valid": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["p_valid"],
}
