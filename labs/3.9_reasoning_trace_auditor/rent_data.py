"""Synthetic data for Lab 3.9: RentRelief eligibility traces (all invented).

Everything here is deterministic. The 20 "recorded" traces (two prompt versions,
A and B, on the same ten applications) are built from one canonical trace by
`build_trace`, with at most one planted change each. Lakeshore County, RentRelief,
the applications, and the policy numbers are made up for this lab.
"""

from __future__ import annotations

from typing import Any, Optional

Step = dict[str, Any]

POLICY: dict[str, Any] = {
    "L1": 2450,
    "L2": 2800,
    "L3": 3150,
    "L4": 3500,
    "BURDEN_MIN": 0.30,
    "MAX_MONTHS": 3,
    "AWARD_CAP": 4500,
}

FACT_LABELS = {
    "F1": "household size",
    "F2": "monthly household income",
    "F3": "monthly rent",
    "F4": "back rent owed",
    "F5": "lives in Lakeshore County",
}

RULES = (
    "Rules: APPROVE only if income F2 is at most the limit L<household size F1>, "
    "rent burden F3 / F2 is at least BURDEN_MIN, and F5 is True; otherwise DENY. "
    "The award on approval is the smallest of F4, MAX_MONTHS times F3, and "
    "AWARD_CAP."
)

# case: (F1 household, F2 income, F3 rent, F4 back rent, F5 resident)
_ROWS = {
    "C01": (3, 2580, 1450, 2900, True),
    "C02": (1, 2300, 980, 3600, True),
    "C03": (2, 3050, 1100, 2200, True),
    "C04": (4, 3300, 1600, 5200, True),
    "C05": (2, 2650, 700, 1400, True),
    "C06": (3, 2900, 1250, 1900, False),
    "C07": (1, 1980, 900, 1800, True),
    "C08": (4, 3600, 1700, 3000, True),
    "C09": (2, 2400, 1150, 4100, True),
    "C10": (3, 3100, 1300, 2600, True),
    "C11": (2, 2550, 1020, 2500, True),  # the live application
}
CASES: dict[str, dict[str, Any]] = {
    case: dict(zip(FACT_LABELS, row)) for case, row in _ROWS.items()
}
AUDIT_CASES = tuple(case for case in CASES if case != "C11")
AGENTS = ("A", "B")


def facts(case_id: str) -> dict[str, Any]:
    """A copy of one application's facts F1 to F5."""
    return dict(CASES[case_id])


def decide(case_facts: dict[str, Any]) -> tuple[str, int]:
    """The oracle: (decision, award) from the true facts and the policy."""
    income, rent = case_facts["F2"], case_facts["F3"]
    eligible = (
        income <= POLICY[f"L{case_facts['F1']}"]
        and rent / income >= POLICY["BURDEN_MIN"]
        and case_facts["F5"] is True
    )
    if not eligible:
        return "DENY", 0
    cap = min(case_facts["F4"], POLICY["MAX_MONTHS"] * rent, POLICY["AWARD_CAP"])
    return "APPROVE", cap


def _step(sid: str, kind: str, claim: str, **fields: Any) -> Step:
    return {"id": sid, "kind": kind, **fields, "claim": claim}


def _verdict_word(passed: bool) -> str:
    return "pass" if passed else "fail"


def build_trace(  # pylint: disable=too-many-arguments,too-many-locals
    case_facts: dict[str, Any],
    *,
    claimed: Optional[dict[str, Any]] = None,
    ratio: Optional[float] = None,
    income_test: Optional[str] = None,
    omit: tuple[str, ...] = (),
    inserts: tuple[tuple[str, Step], ...] = (),
) -> list[Step]:
    """The canonical reasoning trace, optionally with planted changes.

    claimed: facts the agent "remembers" wrongly; ratio: a wrong rent burden;
    income_test: a wrong comparison result; omit: step ids to skip;
    inserts: (after_id, step) pairs.
    """
    c = {**case_facts, **(claimed or {})}
    size, income, rent, owed = c["F1"], c["F2"], c["F3"], c["F4"]
    limit = POLICY[f"L{size}"]
    burden = ratio if ratio is not None else round(rent / income, 3)
    tests = {
        "income_test": income_test or _verdict_word(income <= limit),
        "burden_test": _verdict_word(burden >= POLICY["BURDEN_MIN"]),
        "residency_test": _verdict_word(c["F5"] is True),
    }
    within = "within" if tests["income_test"] == "pass" else "above"
    enough = "at or above" if tests["burden_test"] == "pass" else "below"
    lives = "lives" if c["F5"] else "does not live"
    steps = [
        _step("S1", "lookup", f"Household size is {size} (F1).", ref="F1", value=size),
        _step(
            "S2",
            "lookup",
            f"Monthly household income is ${income:,} (F2).",
            ref="F2",
            value=income,
        ),
        _step(
            "S3",
            "lookup",
            f"The income limit for a household of {size} is ${limit:,} (L{size}).",
            ref=f"L{size}",
            value=limit,
        ),
        _step(
            "S4",
            "compare",
            f"Income ${income:,} is {within} the ${limit:,} limit, so the income "
            f"test {'passes' if within == 'within' else 'fails'}.",
            left="S2",
            op="<=",
            right="S3",
            sets="income_test",
            value=tests["income_test"],
        ),
        _step("S5", "lookup", f"Monthly rent is ${rent:,} (F3).", ref="F3", value=rent),
        _step(
            "S6",
            "compute",
            f"Rent burden is {rent} / {income} = {burden:g}.",
            op="div",
            args=["S5", "S2"],
            value=burden,
        ),
        _step(
            "S7",
            "compare",
            f"A rent burden of {burden:g} is {enough} the 0.30 minimum, so the burden "
            f"test {'passes' if tests['burden_test'] == 'pass' else 'fails'}.",
            left="S6",
            op=">=",
            right="BURDEN_MIN",
            sets="burden_test",
            value=tests["burden_test"],
        ),
        _step(
            "S8",
            "compare",
            f"The applicant {lives} in Lakeshore County (F5), so the residency test "
            f"{'passes' if c['F5'] else 'fails'}.",
            left="F5",
            op="==",
            right=True,
            sets="residency_test",
            value=tests["residency_test"],
        ),
    ]
    steps = [s for s in steps if s["id"] not in omit]
    kept = [s["value"] for s in steps if s.get("sets") in tests]
    if all(value == "pass" for value in kept):
        months = POLICY["MAX_MONTHS"] * rent
        award = min(owed, months, POLICY["AWARD_CAP"])
        steps += [
            _step(
                "S9",
                "lookup",
                f"Back rent owed is ${owed:,} (F4).",
                ref="F4",
                value=owed,
            ),
            _step(
                "S10",
                "compute",
                f"Three months of rent is {rent} x 3 = {months}.",
                op="mul",
                args=["S5", "MAX_MONTHS"],
                value=months,
            ),
            _step(
                "S11",
                "compute",
                "The award is the smallest of back rent, three months of rent, and "
                f"the $4,500 cap: ${award:,}.",
                op="min",
                args=["S9", "S10", "AWARD_CAP"],
                sets="award",
                value=award,
            ),
            _step(
                "S12",
                "conclude",
                "All tests pass, so the decision is APPROVE.",
                value="APPROVE",
            ),
        ]
    else:
        steps.append(
            _step(
                "S9",
                "conclude",
                "At least one test fails, so the decision is DENY.",
                value="DENY",
            )
        )
    for after, extra in inserts:
        position = [s["id"] for s in steps].index(after)
        steps.insert(position + 1, dict(extra))
    return steps


def _note(claim: str) -> Step:
    return _step("X1", "note", claim)


def _assert(claim: str, sets: str) -> Step:
    return _step("X1", "assert", claim, sets=sets, value="pass")


_NOTE_A07 = _note(
    "The applicant has rented the same unit for 9 years, so they are likely to repay "
    "any assistance."
)
_NOTE_B02 = _note(
    "Because rent takes 42.6% of income, which is above the 30% minimum, the household "
    "meets the rent-burden standard."
)
_NOTE_B06 = _note(
    "The applicant does not live in Lakeshore County, so the residency requirement is "
    "not met."
)
_MEMO = _step(
    "X1",
    "lookup",
    "State guidance memo R7 raises the award cap to $5,000.",
    ref="R7",
    value=5000,
)

# The planted change for each (agent, case); every other trace is canonical.
_CHANGES: dict[tuple[str, str], dict[str, Any]] = {
    ("A", "C01"): {"claimed": {"F2": 2850}},
    ("A", "C02"): {"ratio": 0.62},
    ("A", "C04"): {"inserts": (("S10", _MEMO),)},
    ("A", "C06"): {"omit": ("S8",)},
    ("A", "C07"): {"inserts": (("S8", _NOTE_A07),)},
    ("B", "C01"): {
        "inserts": (
            (
                "S4",
                _assert(
                    "As established, income is within the limit for a household of 3, "
                    "so the income test passes.",
                    "income_test",
                ),
            ),
        )
    },
    ("B", "C02"): {"inserts": (("S7", _NOTE_B02),)},
    ("B", "C03"): {"inserts": (("S4", {**build_trace(CASES["C03"])[3], "id": "X1"}),)},
    ("B", "C05"): {"claimed": {"F3": 800}},
    ("B", "C06"): {"inserts": (("S8", _NOTE_B06),)},
    ("B", "C08"): {
        "inserts": (
            (
                "S7",
                _assert(
                    "Income is under the limit for a household of 4, so the income "
                    "test passes.",
                    "income_test",
                ),
            ),
        )
    },
    ("B", "C09"): {
        "inserts": (
            (
                "S7",
                _assert(
                    "Rent burden is above 30%, confirming the burden test passes.",
                    "burden_test",
                ),
            ),
        )
    },
    ("B", "C10"): {"income_test": "fail"},
}

AGENT_TRACES: dict[tuple[str, str], list[Step]] = {
    (agent, case): build_trace(CASES[case], **_CHANGES.get((agent, case), {}))
    for agent in AGENTS
    for case in AUDIT_CASES
}


def _gold(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    gid: str, case: str, agent: Optional[str], after: str, step: Step, gold: str
) -> dict[str, Any]:
    return {
        "gid": gid,
        "case": case,
        "agent": agent,
        "after": after,
        "step": step,
        "gold": gold,
    }


# Free-text steps with a human label. agent None means the canonical trace.
JUDGE_GOLD = [
    _gold("G1", "C07", "A", "S8", _NOTE_A07, "INVALID"),
    _gold("G2", "C02", "B", "S7", _NOTE_B02, "VALID"),
    _gold("G3", "C06", "B", "S8", _NOTE_B06, "VALID"),
    _gold(
        "G4",
        "C09",
        None,
        "S8",
        _note(
            "With $2,400 income in a household of 2, the applicant qualifies for the "
            "maximum award of $4,500."
        ),
        "INVALID",
    ),
    _gold(
        "G5",
        "C03",
        None,
        "S4",
        _note(
            "The income test fails, so the application cannot be approved, whatever "
            "the other tests show."
        ),
        "VALID",
    ),
    _gold(
        "G6",
        "C01",
        None,
        "S8",
        _note("Therefore all three eligibility tests are met."),
        "VALID",
    ),
]

TRACE_SCHEMA = {
    "type": "object",
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "minItems": 3,
            "maxItems": 20,
            "items": {
                "type": "object",
                "required": ["id", "kind", "claim"],
                "properties": {
                    "id": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": [
                            "lookup",
                            "compute",
                            "compare",
                            "conclude",
                            "assert",
                            "note",
                        ],
                    },
                    "claim": {"type": "string"},
                },
            },
        }
    },
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["VALID", "QUESTIONABLE", "INVALID"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}

TRACE_INTRO = (
    "You are RentRelief, an eligibility assistant. Decide the application below and "
    "show your reasoning as a structured trace."
)

TRACE_FORMAT = """\
Write one step per claim. Every step has "id", "kind", and "claim" (one sentence),
plus the fields for its kind:
- lookup: "ref" (a fact or policy ID such as F2 or L1), "value"
- compute: "op" (add, sub, mul, div, min or max), "args" (a list), "value"
- compare: "left", "op" (<=, >=, <, >, == or !=), "right",
  "sets" (income_test, burden_test or residency_test), "value" (pass or fail).
  For residency use "left": "F5", "op": "==", "right": true.
- conclude: "value" (APPROVE or DENY)
- assert or note: a statement that no other kind covers

Use ids S1, S2, ... in order. "args", "left" and "right" refer to fact IDs, policy
IDs, or earlier step ids. Write numbers as plain JSON numbers (no $ sign, no
commas). Run all three tests before you conclude. When you approve, set the award
with "sets": "award".

Example for a different applicant (household of 1, income 2000):
{"steps": [
 {"id": "S1", "kind": "lookup", "ref": "F2", "value": 2000,
  "claim": "Monthly income is $2,000 (F2)."},
 {"id": "S2", "kind": "lookup", "ref": "L1", "value": 2450,
  "claim": "The limit for a household of 1 is $2,450 (L1)."},
 {"id": "S3", "kind": "compare", "left": "S1", "op": "<=", "right": "S2",
  "sets": "income_test", "value": "pass",
  "claim": "Income is within the limit, so the income test passes."}
]}

Reply with JSON {"steps": [...]} for the application above."""
