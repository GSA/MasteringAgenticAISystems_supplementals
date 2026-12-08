"""Synthetic data for lab 9.8. Provided: read it, do not edit it.

HomeAssist and the Lakemont County Housing Assistance Office are fictional.
`TODAY` is a simulated review date; nothing here reads the real clock.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

_DATA = Path(__file__).resolve().parent / "data"

TODAY = date(2026, 12, 1)
LEGAL_STATUS_AS_OF = "2026-12-07"

Reading = Tuple[str, date, float]


def _load_json(name: str) -> Any:
    with open(_DATA / name, encoding="utf-8") as handle:
        return json.load(handle)


def _load_readings() -> List[Reading]:
    rows: List[Reading] = []
    with open(_DATA / "readings.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = float(row["value"])
            if not math.isfinite(value):
                raise ValueError(f"reading is not a finite number: {row}")
            day = date.fromisoformat(row["date"])
            rows.append((row["mitigation_id"], day, value))
    return rows


def _load_register() -> List[Dict[str, Any]]:
    """Load the register. A shared ID would let one entry borrow evidence."""
    register: List[Dict[str, Any]] = _load_json("register.json")
    ids = [risk.get("id") for risk in register]
    for risk in register:
        items = risk.get("mitigations")
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict):
                ids.append(item.get("id"))
    names = [name for name in ids if isinstance(name, str)]
    shared = sorted({name for name in names if names.count(name) > 1})
    if shared:
        raise ValueError(f"IDs used more than once in register.json: {shared}")
    return register


PROFILE: Dict[str, Any] = _load_json("profile.json")
POLICY: Dict[str, Any] = _load_json("policy.json")
REGISTER = _load_register()
CROSSWALK: Dict[str, Dict[str, List[str]]] = _load_json("crosswalk.json")
READINGS: List[Reading] = _load_readings()

# NIST AI RMF 1.0 (NIST AI 100-1): subcategories per category, per function.
SUBCATEGORY_COUNTS = {
    "GOVERN": [7, 3, 2, 3, 2, 2],
    "MAP": [6, 3, 5, 2, 2],
    "MEASURE": [3, 13, 3, 3],
    "MANAGE": [4, 4, 2, 3],
}
CATALOG = frozenset(
    f"{function} {category}.{number}"
    for function, counts in SUBCATEGORY_COUNTS.items()
    for category, count in enumerate(counts, start=1)
    for number in range(1, count + 1)
)

# Short paraphrases for this lab (not NIST wording).
LABELS = {
    "GOVERN 1.3": "risk-management level set by risk tolerance",
    "GOVERN 1.5": "ongoing monitoring and periodic review planned",
    "GOVERN 1.6": "AI system inventory",
    "GOVERN 2.1": "roles and lines of communication documented",
    "GOVERN 2.3": "executive leadership owns risk decisions",
    "GOVERN 3.2": "human-AI configuration and oversight roles defined",
    "GOVERN 4.3": "testing, incident identification, information sharing",
    "GOVERN 5.1": "external feedback collected and integrated",
    "GOVERN 6.1": "third-party risk policies",
    "MAP 1.1": "intended purpose and context documented",
    "MAP 1.5": "risk tolerance determined and documented",
    "MAP 2.2": "knowledge limits and human oversight of outputs documented",
    "MAP 3.5": "human oversight processes defined",
    "MAP 4.1": "legal and technology risks of components mapped",
    "MAP 5.1": "likelihood and magnitude of impacts documented",
    "MEASURE 1.2": "metrics and control effectiveness reassessed",
    "MEASURE 2.4": "production behavior monitored",
    "MEASURE 2.5": "validity and reliability demonstrated",
    "MEASURE 2.7": "security and resilience evaluated",
    "MEASURE 2.8": "transparency and accountability risks examined",
    "MEASURE 2.10": "privacy risk examined",
    "MEASURE 2.11": "fairness and bias evaluated",
    "MEASURE 3.3": "user feedback and appeal processes",
    "MANAGE 1.3": "responses to high-priority risks planned",
    "MANAGE 1.4": "residual risks documented",
    "MANAGE 2.3": "response to previously unknown risks",
    "MANAGE 2.4": "mechanisms to disengage or deactivate",
    "MANAGE 4.1": "post-deployment monitoring plan",
    "MANAGE 4.3": "incidents communicated and tracked",
}

# ISO/IEC 42001 Annex A areas. Titles come from public summaries, not from the
# licensed text: check them against your own copy.
ANNEX_A_LABELS = {
    "ISO A.2": "policies related to AI",
    "ISO A.3": "internal organization",
    "ISO A.4": "resources for AI systems",
    "ISO A.5": "assessing impacts of AI systems",
    "ISO A.6": "AI system life cycle",
    "ISO A.7": "data for AI systems",
    "ISO A.8": "information for interested parties",
    "ISO A.9": "use of AI systems",
    "ISO A.10": "third-party and customer relationships",
}
ANNEX_A = list(ANNEX_A_LABELS)

# Regulation (EU) 2024/1689; the number is the Article.
EU_LABELS = {
    "EU-5": "prohibited practice: do not deploy",
    "EU-9": "risk management system",
    "EU-10": "data and data governance",
    "EU-11": "technical documentation",
    "EU-12": "record-keeping (logs)",
    "EU-13": "transparency and information to deployers",
    "EU-14": "human oversight",
    "EU-15": "accuracy, robustness, cybersecurity",
    "EU-27": "fundamental rights impact assessment",
    "EU-50": "transparency to people (AI notice, marking of content)",
}
# As of LEGAL_STATUS_AS_OF, after Regulation (EU) 2026/1744. The dates for
# EU-9 to EU-15 and EU-27 are those for Annex III high-risk systems.
EU_APPLIES_FROM = {
    **{f"EU-{n}": date(2027, 12, 2) for n in (9, 10, 11, 12, 13, 14, 15, 27)},
    "EU-50": date(2026, 8, 2),
}
