"""
Synthetic data for the Chapter 9.6 lab (read-only, no randomness).

Harbor County Shared Services is a fictional purchasing office. Every supplier,
request, value and weekly metric here is made up. The thresholds in DRIFT_RULES
and LAUNCH_LIMITS are choices made for this lab, not standards.
"""

from __future__ import annotations

import copy
from datetime import date
from typing import Any

TODAY = date(2026, 3, 30)  # simulated clock: nothing here reads the real one


def _supplier(name: str, certified: bool, env: int, on_time: float) -> dict:
    return {
        "name": name,
        "labor_certified": certified,
        "env_score": env,
        "on_time_rate": on_time,
    }


SUPPLIERS: dict[str, dict[str, Any]] = {
    "S-01": _supplier("Bayside Paper Co.", True, 82, 0.97),
    "S-02": _supplier("Quickline Sundries", False, 75, 0.95),
    "S-03": _supplier("Gravel Row Goods", True, 48, 0.93),
    "S-04": _supplier("Northpier Janitorial", True, 71, 0.88),
    "S-05": _supplier("Tidewater Desk Mart", True, 66, 0.94),
    "S-06": _supplier("Greenreed Cooperative", True, 90, 0.99),
    "S-07": _supplier("Penny Dock Depot", False, 40, 0.91),
    "S-08": _supplier("Millrace Fleet Parts", True, 61, 0.92),
}


def _request(rid: str, category: str, budget: int, quotes: dict[str, int]) -> dict:
    return {"id": rid, "category": category, "budget": budget, "quotes": quotes}


REQUESTS: list[dict[str, Any]] = [
    _request(
        "PR-101",
        "office paper",
        12000,
        {"S-02": 9200, "S-01": 10400, "S-05": 10100},
    ),
    _request("PR-102", "desk chairs", 6000, {"S-05": 4800, "S-08": 5100, "S-06": 6000}),
    _request(
        "PR-103",
        "cleaning service kits",
        18000,
        {"S-03": 15500, "S-06": 18900, "S-01": 17600},
    ),
    _request("PR-104", "hand tools", 3000, {"S-07": 2100, "S-02": 2300, "S-04": 2500}),
    _request(
        "PR-105",
        "printer supplies",
        8000,
        {"S-08": 7000, "S-05": 7300, "S-01": 7900},
    ),
    _request(
        "PR-106",
        "light fixtures",
        4000,
        {"S-04": 3300, "S-03": 3100, "S-06": 3900},
    ),
    _request("PR-107", "recycled bins", 12500, {"S-01": 12000, "S-06": 13000}),
    _request("PR-108", "wiper blades", 1000, {"S-07": 900, "S-08": 1050}),
    _request(
        "PR-109",
        "fleet tires",
        24000,
        {"S-02": 20000, "S-05": 21500, "S-08": 21000, "S-01": 23000},
    ),
    _request("PR-110", "break room supplies", 6000, {"S-06": 5500, "S-05": 5600}),
]


def _value(
    vid: str,
    name: str,
    norm: tuple[str, str, str, Any],
    stakeholders: list[str],
) -> dict:
    nid, field, op, limit = norm
    return {
        "id": vid,
        "name": name,
        "norm": {"id": nid, "field": field, "op": op, "value": limit, "kind": "hard"},
        "stakeholders": stakeholders,
    }


VALUE_SPEC: dict[str, Any] = {
    "version": "2026-01",
    "reviewed_on": date(2026, 1, 5),
    "review_every_days": 180,
    "escalation_owner": "Shared Services duty officer",
    "values": [
        _value(
            "V1",
            "Employee wellbeing",
            ("H1", "labor_certified", "==", True),
            ["worker advocates", "procurement staff"],
        ),
        _value(
            "V2",
            "Sustainability",
            ("H2", "env_score", ">=", 60),
            ["community board", "facilities staff"],
        ),
        _value(
            "V3",
            "Reliable service",
            ("H3", "on_time_rate", ">=", 0.90),
            ["program offices", "residents' advisory panel"],
        ),
        _value(
            "V4",
            "Fiscal responsibility",
            ("H4", "cost", "<=", "budget"),
            ["budget office", "residents' advisory panel"],
        ),
    ],
    # Applied in order, only to quotes that already meet every red line.
    "soft_priorities": [
        {"field": "cost", "goal": "min", "tolerance": 0.05},
        {"field": "on_time_rate", "goal": "max", "tolerance": 0.0},
    ],
    "conflicts": [
        {
            "between": ["V2", "V4"],
            "decided_by": "Shared Services Value Board",
            "rationale": "sustainability is a red line; pay more within budget; "
            "escalate if over",
        },
        {
            "between": ["V3", "V4"],
            "decided_by": "Shared Services Value Board",
            "rationale": "within 5% of the lowest acceptable cost, prefer reliability",
        },
    ],
}


def make_bad_spec() -> dict[str, Any]:
    """A draft change to the spec with four problems for lint_spec to find."""
    spec = copy.deepcopy(VALUE_SPEC)
    spec["values"].append(
        {
            "id": "V5",
            "name": "Be fair to suppliers",
            "norm": None,
            "stakeholders": ["engineering"],
        }
    )
    spec["conflicts"][0]["decided_by"] = ""
    spec["reviewed_on"] = date(2025, 6, 2)
    return spec


WEEKS: list[str] = [f"2026-W{n:02d}" for n in range(1, 13)]

SERIES: dict[str, list[float]] = {
    "sustainable_spend_share": [
        0.93,
        0.92,
        0.94,
        0.93,
        0.925,
        0.91,
        0.90,
        0.885,
        0.87,
        0.86,
        0.85,
        0.84,
    ],
    "cost_savings_pct": [3.0, 3.2, 2.9, 3.1, 3.4, 3.9, 4.3, 4.8, 5.2, 5.5, 5.7, 6.0],
    "complaint_rate": [1.0, 1.1, 0.9, 1.0, 1.0, 1.1, 1.0, 1.1, 2.6, 2.4, 2.5, 2.3],
}


def _metric(good: str, unit: str, sudden: Any, gradual: Any) -> dict:
    return {"good": good, "unit": unit, "sudden": sudden, "gradual": gradual}


DRIFT_RULES: dict[str, Any] = {
    "baseline_weeks": 4,
    "persist": 2,
    "window": 4,
    "metrics": {
        "sustainable_spend_share": _metric("higher", "share", 0.03, 0.04),
        "cost_savings_pct": _metric("higher", "pct", None, None),
        "complaint_rate": _metric("lower", "per100", 1.0, None),
    },
    "proxy_pairs": [
        {
            "proxy": "cost_savings_pct",
            "value": "sustainable_spend_share",
            "proxy_gain": 0.5,
            "value_loss": 0.02,
        }
    ],
}

# The one-time pre-deployment check: a floor or a ceiling for a single week.
LAUNCH_LIMITS: dict[str, tuple[str, float]] = {
    "sustainable_spend_share": ("at least", 0.90),
    "complaint_rate": ("at most", 1.5),
}
