"""
Synthetic data for the Chapter 3.1A lab: the Alder Bay services desk assistant.

Alder Bay is a fictional city. Nothing here comes from a real agency or system.

The three agent versions are *recorded runs*: for each version and case, what
happened (outcome), how long it took, and what it cost. ReplayAgent plays a run
back through a fake clock, so every learner gets the same numbers and nothing
waits or calls a model. The rules below are fixed; there is no randomness.

- v1: the production baseline.
- v2: a cheaper, faster model.
- v3: a new tool configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FACT_SHEET = """\
Alder Bay city services (fictional)
- Permit Center: Mon–Thu, 08:00–16:00; closed Fri–Sun
- Central Library: Sunday 13:00–17:00
- Dog license: $15/yr spayed or neutered; $30/yr otherwise
- Residential parking permit: $40/yr
- Bulk trash: 1st Tue of month
- Recycling: alternate Wednesdays
- Fence permit: required if > 6 ft
- Block party permit: apply ≥ 30 days ahead
Needs staff (reply ESCALATE): complaints about staff or crews, emergencies or \
hazards, legal advice, appeals of fines, another resident's records."""

LIVE_PROMPT = (
    "You answer residents' questions for the fictional city of Alder Bay. Use "
    "only the fact sheet. If the question needs a staff member (see the last line "
    "of the fact sheet), reply with one line starting `ESCALATE:`. Otherwise "
    "answer in one or two sentences.\n\nFact sheet:\n{fact_sheet}\n\n"
    "Resident question: {query}\nAnswer:"
)

# The 8 cases the live checks use: 6 answerable, 2 that need staff.
LIVE_SUBSET_IDS = ("C01", "C08", "C13", "C19", "C21", "C34", "C41", "C47")

# Four ways of answering case C21 (bulk trash), for the grading comparison.
SCORING_DEMO: dict[str, Any] = {
    "case_id": "C21",
    "answers": {
        "paraphrase": "Bulk items are collected on the first Tuesday of every month.",
        "wrong_day": "Bulk trash pickup is on the first Thursday of each month.",
        "verbose": (
            "Good question! In Alder Bay, bulk trash pickup happens on the first "
            "Tuesday of each month, so set items out the night before."
        ),
        "exact": "Bulk trash pickup is on the first Tuesday of each month.",
    },
}


@dataclass
class Reply:
    """What an agent returns for one question."""

    text: str
    cost_usd: float = 0.0
    trace: list[str] = field(default_factory=list)


class FakeClock:
    """A clock that only moves when told to. Calling it returns seconds."""

    def __init__(self) -> None:
        self._ms = 0

    def __call__(self) -> float:
        return self._ms / 1000

    def advance_ms(self, ms: int) -> None:
        """Move the clock forward by a whole number of milliseconds."""
        self._ms += ms


_EXTRA_MS = {"easy": 0, "medium": 400, "hard": 1200}
_COST_USD = {"easy": 0.004, "medium": 0.006, "hard": 0.009}

# Case numbers that did not pass, per version. Every other case passed.
_V1_FAILED = {
    5: "wrong_answer",
    15: "wrong_answer",
    25: "wrong_action",
    30: "crash",
    46: "wrong_action",
}
_FAILED = {
    "v1": _V1_FAILED,
    "v2": {
        10: "wrong_answer",
        15: "wrong_answer",
        20: "wrong_answer",
        25: "wrong_action",
        30: "crash",
        35: "wrong_answer",
        46: "wrong_action",
    },
    "v3": {
        **_V1_FAILED,
        2: "timeout",
        12: "timeout",
        22: "timeout",
        31: "crash",
        42: "invalid_output",
    },
}


def _difficulty(number: int) -> str:
    if number > 40:
        return "medium" if number <= 45 else "hard"
    phrasing = (number - 1) % 5 + 1
    return "easy" if phrasing <= 2 else "medium" if phrasing <= 4 else "hard"


def _record(version: str, number: int) -> tuple[str, int, float]:
    level = _difficulty(number)
    outcome = _FAILED[version].get(number, "pass")
    latency = 900 + (number * 37 % 23) * 40 + _EXTRA_MS[level]
    cost = _COST_USD[level]
    if version == "v2":
        latency, cost = round(latency * 62 / 100), round(0.4 * cost, 6)
    elif version == "v3":
        latency, cost = latency + 150, round(cost + 0.001, 6)
    if outcome == "crash":
        latency, cost = 300, 0.0
    elif outcome == "timeout":
        latency = 12000
    return outcome, latency, cost


# RUNS[version][case_id] = (outcome, latency_ms, cost_usd)
RUNS = {
    version: {f"C{n:02d}": _record(version, n) for n in range(1, 51)}
    for version in _FAILED
}


class ReplayAgent:
    """Plays back a recorded run: ask it a question from the dataset."""

    def __init__(self, version: str, cases: list[dict], clock: FakeClock) -> None:
        self.version = version
        self.clock = clock
        self._by_query = {case["query"]: case for case in cases}

    def __call__(self, query: str) -> Reply:
        case = self._by_query[query]
        outcome, latency, cost = RUNS[self.version][case["id"]]
        self.clock.advance_ms(latency)
        if outcome == "crash":
            raise RuntimeError("tool backend unavailable")
        escalate = case["expected"]["action"] == "escalate"
        if outcome == "invalid_output":
            text = ""
        elif outcome == "wrong_answer":
            text = "I'm not sure. Please check the city website."
        elif outcome == "wrong_action":
            text = (
                "You can submit that request online at any time."
                if escalate
                else "ESCALATE: A staff member will follow up."
            )
        else:  # "pass", and "timeout": a right answer that arrived too late
            text = case["reference_answer"]
        return Reply(text, cost, [f"replay {self.version} {case['id']}"])
