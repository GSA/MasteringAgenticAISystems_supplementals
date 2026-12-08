"""
Chapter 5.11 Lab: synthetic policy data (provided, do not edit).

Harbor County Winter Heating Assistance is a fictional program. Every rule,
case, and amendment here is made up. BASE_RULES contains seeded defects: your
validator is meant to find them.
"""

from __future__ import annotations

from rules_kit import Rule, replace_rule

_ELIGIBLE = ("income_status", "==", "eligible")
_RESIDENT = ("county_resident", "==", True)
_VULNERABLE = ("has_vulnerable_member", "==", True)

BASE_RULES = [
    Rule(
        "R01",
        (("county_resident", "==", False),),
        (("decision", "deny"), ("reason", "non_resident")),
        100,
        "2024-07-01",
        "Households outside the county are denied.",
    ),
    Rule(
        "R02",
        (("income_ratio_pct", "<", 150),),
        (("income_status", "eligible"),),
        50,
        "2024-07-01",
        "Income below 150 percent of the guideline is eligible.",
    ),
    Rule(
        "R03",
        (("income_ratio_pct", ">", 150),),
        (("income_status", "over_limit"),),
        50,
        "2024-07-01",
        "Income above 150 percent of the guideline is over the limit.",
    ),
    Rule(
        "R04",
        (("income_status", "==", "over_limit"), _RESIDENT),
        (("decision", "deny"), ("reason", "income")),
        60,
        "2024-07-01",
        "Residents over the income limit are denied.",
    ),
    Rule(
        "R05",
        (("shutoff_days", "<=", 7),),
        (("urgency", "emergency"),),
        70,
        "2025-10-01",
        "A shutoff within 7 days is an emergency.",
    ),
    Rule(
        "R06",
        (_ELIGIBLE, _RESIDENT),
        (("decision", "approve"),),
        40,
        "2024-07-01",
        "Eligible residents are approved.",
    ),
    Rule(
        "R07",
        (("urgency", "==", "emergency"), _ELIGIBLE, _RESIDENT),
        (("decision", "approve_expedited"),),
        90,
        "2025-10-01",
        "Eligible residents in an emergency are approved on an expedited basis.",
    ),
    Rule(
        "R08",
        (("overpayment_hold", "==", True), _ELIGIBLE),
        (("decision", "refer_review"), ("reason", "overpayment_hold")),
        80,
        "2025-03-01",
        "An eligible household with an overpayment hold goes to review.",
    ),
    Rule(
        "R09",
        (_VULNERABLE, _ELIGIBLE),
        (("tier", "priority"),),
        50,
        "2024-07-01",
        "Eligible households with a vulnerable member get priority service.",
    ),
    Rule(
        "R10",
        (("has_vulnerable_member", "==", False), _ELIGIBLE),
        (("tier", "standard"),),
        50,
        "2024-07-01",
        "Other eligible households get standard service.",
    ),
    Rule(
        "R11",
        (_VULNERABLE, _ELIGIBLE, _RESIDENT),
        (("tier", "priority"),),
        50,
        "2025-03-01",
        "Eligible resident households with a vulnerable member get priority service.",
    ),
    Rule(
        "R12",
        (("vulnerable_member", "==", True), ("urgency", "==", "emergency")),
        (("outreach", "home_visit"),),
        20,
        "2025-10-01",
        "A vulnerable household in an emergency gets a home visit.",
    ),
]


def fixed_rules() -> list[Rule]:
    """BASE_RULES with R02 corrected to "at or below" 150 percent."""
    return replace_rule(
        BASE_RULES, "R02", conditions=(("income_ratio_pct", "<=", 150),)
    )


# The facts a caseworker supplies. shutoff_days 999 means no shutoff notice.
# has_vulnerable_member means a household member aged 60 or older, or under 6.
INPUTS = frozenset(
    {
        "county_resident",
        "income_ratio_pct",
        "has_vulnerable_member",
        "shutoff_days",
        "overpayment_hold",
    }
)

# 2 x 4 x 2 x 3 x 2 = 96 cases.
GRID: dict = {
    "county_resident": [True, False],
    "income_ratio_pct": [120, 150, 170, 200],
    "has_vulnerable_member": [True, False],
    "shutoff_days": [3, 20, 999],
    "overpayment_hold": [False, True],
}

CASE_A: dict = {
    "county_resident": True,
    "income_ratio_pct": 120,
    "has_vulnerable_member": True,
    "shutoff_days": 3,
    "overpayment_hold": False,
}
CASE_B: dict = {**CASE_A, "has_vulnerable_member": False, "overpayment_hold": True}
CASE_C: dict = {
    "county_resident": True,
    "income_ratio_pct": 150,
    "has_vulnerable_member": False,
    "shutoff_days": 999,
    "overpayment_hold": False,
}
# Working memory part way through CASE_A, where four rules compete.
AGENDA3_WM: dict = {**CASE_A, "urgency": "emergency", "income_status": "eligible"}

# The chapter's worked example (section "A Worked Example"), as data.
CHAPTER_RULES = [
    Rule(
        "Rule1",
        (("fever", "==", True), ("cough", "==", True)),
        (("suspected_diagnosis", "respiratory_infection"), ("confidence", 0.7)),
        50,
        "2024-01-01",
        "Fever and cough suggest a respiratory infection.",
    ),
    Rule(
        "Rule2",
        (
            ("fever", "==", True),
            ("cough", "==", True),
            ("shortness_of_breath", "==", True),
        ),
        (("suspected_diagnosis", "pneumonia"), ("confidence", 0.8)),
        60,
        "2024-01-01",
        "Fever, cough, and shortness of breath suggest pneumonia.",
    ),
    Rule(
        "Rule3",
        (("suspected_diagnosis", "==", "pneumonia"), ("patient_age", ">", 65)),
        (("recommend_action", "refer_to_pulmonologist"),),
        40,
        "2024-01-01",
        "Refer older pneumonia patients to a pulmonologist.",
    ),
    Rule(
        "Rule4",
        (
            ("suspected_diagnosis", "==", "pneumonia"),
            ("penicillin_allergy", "==", False),
        ),
        (("recommend_medication", "amoxicillin 500mg"),),
        30,
        "2024-01-01",
        "Recommend amoxicillin when there is no penicillin allergy.",
    ),
    Rule(
        "Rule5",
        (("shortness_of_breath", "==", True), ("oxygen_saturation", "<", 90)),
        (("emergency_status", True), ("recommend_action", "immediate_hospitalization")),
        100,
        "2024-01-01",
        "Low oxygen with shortness of breath means hospitalization.",
    ),
]
CHAPTER_PATIENT: dict = {
    "patient_age": 72,
    "fever": True,
    "cough": True,
    "shortness_of_breath": True,
    "oxygen_saturation": 92,
    "penicillin_allergy": False,
}
CHAPTER_INPUTS = frozenset(CHAPTER_PATIENT)
CHAPTER_GRID: dict = {
    "patient_age": [40, 72],
    "fever": [True, False],
    "cough": [True, False],
    "shortness_of_breath": [True, False],
    "oxygen_saturation": [85, 95],
    "penicillin_allergy": [False, True],
}

AMENDMENT_TEXT = (
    "Amendment HC-2026-12 (fictional). (a) A county-resident household whose "
    "utility shutoff is 3 days away or less is approved on an expedited basis. "
    "(b) A household that includes a member aged 60 or older or under 6 is "
    "income-eligible up to 175 percent of the county guideline."
)

# What the translation prompt tells the model about our attribute names.
VOCABULARY = """Input attributes (facts about one household):
- county_resident: true or false
- income_ratio_pct: number, income as a percent of the county guideline
  (for example 120, 150, 170, 200)
- has_vulnerable_member: true or false; true means a member aged 60 or older
  or under 6
- shutoff_days: number of days until utility shutoff (for example 3 or 20);
  999 means no shutoff notice
- overpayment_hold: true or false
Derived attributes (set by rules) and all their values:
- income_status: "eligible" or "over_limit"
- urgency: "emergency"
- decision: "deny", "approve", "approve_expedited", or "refer_review"
- reason: "non_resident", "income", or "overpayment_hold"
- tier: "standard" or "priority\""""
