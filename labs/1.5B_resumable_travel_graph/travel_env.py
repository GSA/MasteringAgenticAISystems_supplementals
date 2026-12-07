"""
The TravelDesk world for Lab 1.5B. Read it; do not edit it.

Four requests, a fare table with fictional carriers, and a fare service that
rate-limits on a fixed schedule, so every run fails in the same place. All data
is synthetic.
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Optional

REQUESTS: list[dict] = [
    {
        "id": "R1",
        "text": "Please book my inspection trip: fly Sacramento to Denver on "
        "2027-03-08, then Denver to Chicago on 2027-03-10.",
        "expected_route": "extract_itinerary",
    },
    {
        "id": "R2",
        "text": "I paid a $42 hotel parking fee on my last trip. How do I get that "
        "reimbursed?",
        "expected_route": "answer_reimbursement",
    },
    {
        "id": "R3",
        "text": "What is the meal per-diem rule when I travel to Denver for two days?",
        "expected_route": "answer_policy",
    },
    {
        "id": "R4",
        "text": "This is the third time my travel claim was denied. I am filing a "
        "formal grievance and contacting legal.",
        "expected_route": "human_review",
    },
]

EXPECTED_ITINERARY_R1: list[dict] = [
    {"origin": "Sacramento", "destination": "Denver", "date": "2027-03-08"},
    {"origin": "Denver", "destination": "Chicago", "date": "2027-03-10"},
]

FARES: dict[tuple[str, str], list[dict]] = {
    ("sacramento", "denver"): [
        {"airline": "Aero North", "price": 289, "hours": 2.3},
        {"airline": "Bluebird Air", "price": 244, "hours": 3.9},
        {"airline": "Cascade Jet", "price": 312, "hours": 2.2},
    ],
    ("denver", "chicago"): [
        {"airline": "Aero North", "price": 198, "hours": 2.6},
        {"airline": "Bluebird Air", "price": 171, "hours": 4.8},
        {"airline": "Cascade Jet", "price": 226, "hours": 2.5},
    ],
}

ALIASES = {"sac": "sacramento", "den": "denver", "ord": "chicago", "chi": "chicago"}

# How many of the first calls for a route are answered with a 429 error.
FAIL_PLAN_DEMO: dict[tuple[str, str], int] = {("denver", "chicago"): 2}
FAIL_PLAN_OUTAGE: dict[tuple[str, str], int] = {("denver", "chicago"): 5}

# Synthetic policy text for the fictional Northvale Department of Field Services.
FAQ = {
    "reimbursement": "Submit form TR-7 with the receipt within 30 days; parking up "
    "to $50 per day is reimbursable.",
    "policy": "Meals per diem is $64 per full travel day and $48 on the first and "
    "last day.",
}


class TransientAPIError(Exception):
    """A failure that may succeed if tried again (here: rate limiting)."""


class UnknownRouteError(LookupError):
    """The fare service has no such route. Trying again cannot help."""


def city_key(text: str) -> str:
    """'Chicago, IL', ' chicago ' and 'ORD' all become 'chicago'."""
    name = text.split(",")[0].strip().lower()
    return ALIASES.get(name, name)


class FareAPI:
    """A pretend fare service that counts calls and fails on schedule."""

    def __init__(self, fail_plan: Optional[dict[tuple[str, str], int]] = None):
        self.fail_plan = dict(fail_plan or {})
        self.calls = 0
        self.calls_by_route: Counter = Counter()

    def search(self, origin: str, destination: str, date: str) -> list[dict]:
        """Fare options for one leg (the pretend fares do not vary by date)."""
        key = (city_key(origin), city_key(destination))
        self.calls += 1
        self.calls_by_route[key] += 1
        if key not in FARES:
            raise UnknownRouteError(f"no fares for {origin}->{destination} on {date}")
        if self.calls_by_route[key] <= self.fail_plan.get(key, 0):
            raise TransientAPIError(
                f"429 rate limited (simulated) for {origin}->{destination}"
            )
        return copy.deepcopy(FARES[key])
