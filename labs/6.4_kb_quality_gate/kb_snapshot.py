"""
Chapter 6.4 Lab: tonight's knowledge-base snapshot and the gate's configuration.

Provided and read-only. Lakeshore County Benefits is a fictional office, and every
document, address (the reserved .example domain), and phone number here is made
up. The defects are planted on purpose.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

NOW = date(2026, 12, 1)  # fixed clock, so freshness results never drift

_LEGACY = "legacy.import@lakeshore.example"
_WIKI = "help.wiki@lakeshore.example"
_ELIGIBILITY = "eligibility.policy@lakeshore.example"


def _doc(head: str, dates: str, title: str, body: str, **extra: Any) -> Dict[str, Any]:
    """One document. head: "id source topic sensitivity"; dates: "published|updated"."""
    doc_id, source, topic, sensitivity = head.split()
    published, updated = dates.split("|")
    owner: str = extra.get("owner", _WIKI)
    facts: Dict[str, str] = extra.get("facts", {})
    expires: Optional[str] = extra.get("expires")
    return {
        "id": doc_id,
        "title": title,
        "source": source,
        "topic": topic,
        "sensitivity": sensitivity,
        "published": published,
        "updated": updated or None,
        "expires": expires,
        "owner_email": owner,
        "body": body,
        "facts": facts,
    }


DOCS: List[Dict[str, Any]] = [
    _doc(
        "KB-01 policy_cms fees regulatory",
        "2026-10-01|2026-10-15",
        "Penalty for filing a renewal after the deadline",
        "When the annual benefits renewal arrives late, after the deadline, the "
        "county charges a late filing penalty of $60. The penalty is waived for "
        "households below the program income limit. Pay online or in person at the "
        "service center by card or check.",
        facts={"late_fee": "$60"},
        owner="fees.policy@lakeshore.example",
    ),
    _doc(
        "KB-02 legacy_export fees regulatory",
        "2023-01-10|2026-11-02",
        "Late filing fee",
        "Late filing fee: the late filing fee for a late benefits renewal is $45. "
        "The late filing fee is charged when the renewal form is filed late. "
        "Pay the late filing fee at the service center.",
        facts={"late_fee": "$45"},
        owner=_LEGACY,
    ),
    _doc(
        "KB-03 legacy_export fees regulatory",
        "2023-01-10|2026-11-02",
        "Late filing fee",
        "Late filing fee: the late filing fee for a late benefit renewal is $45. "
        "The late filing fee is charged when the renewal form is filed late. "
        "Pay the late filing fee at the service centre.",
        facts={"late_fee": "$45"},
        owner=_LEGACY,
    ),
    _doc(
        "KB-04 faq_wiki fees regulatory",
        "2024-05-01|2026-11-03",
        "Late filing fee",
        "LATE FILING FEE:  the late filing fee for a late benefits renewal is $45.\n"
        "The late filing fee is charged when the renewal form is filed late.  "
        "Pay the late filing fee at the service center.",
        facts={"late_fee": "45.00 USD"},
    ),
    _doc(
        "KB-05 policy_cms appeals regulatory",
        "2026-08-15|2026-09-01",
        "Appeal deadline",
        "If you disagree with a benefits decision, you may request a fair hearing. "
        "Submit the hearing request within 30 days of the date on the notice. "
        "Complete form AP-7, attach the notice, and mail or upload it.",
        facts={"appeal_window_days": "30 days"},
        owner="appeals.policy@lakeshore.example",
    ),
    _doc(
        "KB-06 faq_wiki appeals standard",
        "2026-06-01|2026-06-10",
        "How many days do I have to appeal?",
        "How many days do I have to file an appeal of a benefits decision? You have "
        "60 days to file an appeal. File the appeal online or at the service center.",
        facts={"appeal_window_days": "60 days"},
    ),
    _doc(
        "KB-07 policy_cms hours standard",
        "2026-08-20|2026-08-20",
        "Service center hours",
        "The Lakeshore service center is open Monday through Friday from 8:00 am - "
        "4:30 pm. It is closed on county holidays. Walk-in help ends 30 minutes "
        "before closing.",
        facts={"office_hours": "8:00 am - 4:30 pm"},
        owner="facilities@lakeshore.example",
    ),
    _doc(
        "KB-08 faq_wiki hours standard",
        "2026-11-15|2026-11-15",
        "Holiday office hours",
        "Holiday office hours: what are the service center office hours this week? "
        "During the holiday week the service center office hours are 10:00 am - "
        "2:00 pm.",
        facts={"office_hours": "10:00 am - 2:00 pm"},
        expires="2026-11-30",
    ),
    _doc(
        "KB-09 policy_cms contact standard",
        "2026-03-01|2026-09-15",
        "Contact the benefits office",
        "Call the benefits office at 555-010-4471 from 8:00 am to 4:30 pm on "
        "weekdays. Use the secure message center for document questions. Do not "
        "send documents by email.",
        facts={"contact_phone": "555-010-4471"},
        owner="contact.policy@lakeshore.example",
    ),
    _doc(
        "KB-10 faq_wiki contact standard",
        "2026-04-01|2026-10-01",
        "Phone number for benefits questions",
        "What phone number do I call with benefits questions? Call (555) 010-4471 "
        "on weekdays. Have your case number ready before you call.",
        facts={"contact_phone": "(555) 010-4471"},
    ),
    _doc(
        "KB-11 legacy_export documents standard",
        "March 3, 2025|2026-07-01",
        "Proof of income",
        "Proof of income can be a recent pay stub, an employer letter, or a benefits "
        "award letter. Upload copies through the document portal. Keep the originals "
        "until your case is approved.",
        owner=_LEGACY,
    ),
    _doc(
        "KB-12 legacy_export eligibility regulatory",
        "2024-02-01|",
        "Household size rules",
        "A household includes everyone who lives together and buys and prepares food "
        "together. Children under 22 who live with a parent are part of the parent's "
        "household.",
        owner=_LEGACY,
    ),
    _doc(
        "KB-13 faq_wiki documents standard",
        "2026-05-01|2026-05-02",
        "Uploading documents",
        "You can upload documents through the document portal as PDF or JPG files. "
        "Each file must be under 10 MB. You will get a confirmation number after "
        "each upload.",
        owner="benefits.help(at)lakeshore.example",
    ),
    _doc(
        "KB-14 legacy_export documents standard",
        "2025-12-01|2026-01-15",
        "Proof of identity",
        "Applicants must bring a photo ID such as",
        owner=_LEGACY,
    ),
    _doc(
        "KB-15 faq_wiki renewals standard",
        "2026-07-01|2026-07-01",
        "Renewal fee",
        "There is no charge to renew online. The renewal fee is -25 dollars for "
        "paper forms, which are processed in 10 business days.",
        facts={"renewal_fee": "-25 dollars"},
    ),
    _doc(
        "KB-16 policy_cms eligibility regulatory",
        "2026-11-20|2027-02-01",
        "Income limits for 2027",
        "Income limits for the 2027 program year will be published in January. Until "
        "then, the 2026 limits apply to all new applications and renewals.",
        owner=_ELIGIBILITY,
    ),
    _doc(
        "KB-17 faq_wiki eligibility standard",
        "2026-09-10|2026-03-10",
        "Who can apply",
        "Any adult resident of Lakeshore County can apply for benefits for their "
        "household. Students and part-time workers may also qualify. Apply online or "
        "at the service center.",
    ),
    _doc(
        "KB-18 policy_cms documents standard",
        "2026-02-01|2026-09-01",
        "Proof of residency",
        "Proof of residency can be a lease or utility bill dated within the last two "
        "months. A letter from a shelter or a landlord also counts. Upload one "
        "document per household.",
        facts={"residency_proof": "Lease or utility bill"},
        owner=_ELIGIBILITY,
    ),
    _doc(
        "KB-19 legacy_export eligibility regulatory",
        "2024-11-01|2025-02-10",
        "Work requirements",
        "Adults without dependents must work or volunteer 20 hours per week to keep "
        "benefits. Exemptions apply for medical reasons and for caregivers.",
        owner=_LEGACY,
    ),
    _doc(
        "KB-20 policy_cms eligibility regulatory",
        "2026-05-01|2026-06-04",
        "Asset limits",
        "Households may hold up to $3,000 in countable assets, or $4,500 if a member "
        "is over 60 or disabled. A home and one car are not counted.",
        owner=_ELIGIBILITY,
    ),
]

AUTHORITY = {"policy_cms": 3, "faq_wiki": 2, "legacy_export": 1}

FACT_TYPES = {
    "late_fee": "money",
    "renewal_fee": "money",
    "appeal_window_days": "days",
    "office_hours": "text",
    "contact_phone": "phone",
    "residency_proof": "text",
}

REQUIRED_TOPICS = [
    "fees",
    "appeals",
    "hours",
    "contact",
    "documents",
    "eligibility",
    "renewals",
]

# The rule suite is data: what to check. POLICY below says what to do about it.
_ISO_PATTERN = r"\d{4}-\d{2}-\d{2}"
SUITE: List[Dict[str, Any]] = [
    {
        "id": "C1",
        "kind": "required",
        "dimension": "completeness",
        "severity": "ERROR",
        "fields": ["title", "source", "topic", "body", "updated"],
    },
    {
        "id": "C2",
        "kind": "min_words",
        "dimension": "completeness",
        "severity": "WARNING",
        "field": "body",
        "min": 20,
    },
    {
        "id": "V1",
        "kind": "pattern",
        "dimension": "validity",
        "severity": "ERROR",
        "field": "updated",
        "regex": _ISO_PATTERN,
        "fixable": True,
    },
    {
        "id": "V2",
        "kind": "pattern",
        "dimension": "validity",
        "severity": "ERROR",
        "field": "published",
        "regex": _ISO_PATTERN,
        "fixable": True,
    },
    {
        "id": "V3",
        "kind": "pattern",
        "dimension": "validity",
        "severity": "WARNING",
        "field": "owner_email",
        "regex": r"[a-z0-9._-]+@[a-z0-9-]+(\.[a-z0-9-]+)+",
    },
    {
        "id": "V4",
        "kind": "range",
        "dimension": "validity",
        "severity": "ERROR",
        "field": "updated",
        "min": "2015-01-01",
        "max": "$now",
    },
    {
        "id": "V5",
        "kind": "after",
        "dimension": "validity",
        "severity": "ERROR",
        "field": "updated",
        "other": "published",
    },
    {
        "id": "A1",
        "kind": "range",
        "dimension": "accuracy",
        "severity": "ERROR",
        "field": "fact:late_fee",
        "min": 1,
        "max": 500,
    },
    {
        "id": "A2",
        "kind": "range",
        "dimension": "accuracy",
        "severity": "ERROR",
        "field": "fact:renewal_fee",
        "min": 1,
        "max": 500,
    },
    {
        "id": "T1",
        "kind": "freshness",
        "dimension": "timeliness",
        "severity": "ERROR",
        "max_age_days": {"regulatory": 180, "standard": 365},
    },
]

POLICY = {
    "completeness": "reject",
    "validity": "reject",
    "uniqueness": "reject",
    "accuracy": "quarantine",
    "timeliness": "quarantine",
    "consistency": "quarantine",
}

# metric -> (comparison, target). The conflict and coverage targets are lab
# targets; the others follow the chapter's example SLA.
SLA = {
    "completeness_pct": (">=", 98.0),
    "validity_pct": (">=", 99.9),
    "duplicate_rate_pct": ("<=", 0.5),
    "timeliness_pct": (">=", 95.0),
    "open_conflicts": ("<=", 0),
    "smoke_accuracy_pct": (">=", 99.0),
    "topic_coverage": (">=", 7),
}

GOLDEN: List[Dict[str, Any]] = [
    {
        "gid": "G1",
        "question": "What is the late filing fee?",
        "fact": "late_fee",
        "expected": 60.0,
    },
    {
        "gid": "G2",
        "question": "How many days do I have to file an appeal?",
        "fact": "appeal_window_days",
        "expected": 30.0,
    },
    {
        "gid": "G3",
        "question": "What are the service center office hours?",
        "fact": "office_hours",
        "expected": "8:00 am - 4:30 pm",
    },
    {
        "gid": "G4",
        "question": "What documents prove residency?",
        "fact": "residency_proof",
        "expected": "lease or utility bill",
    },
]

STOPWORDS = frozenset(
    """a an the of to for in on at by is are was be it its i my me we you your do
    does did can how what when which who will if and or with this that as from
    after before about any per all have has there""".split()
)

ANSWER_PROMPT = (
    "You answer questions for a county benefits help desk. Use only the passages "
    "below. Cite the passage ID in square brackets after each fact, like [KB-01]. "
    "If the passages do not contain the answer, reply exactly: NOT FOUND\n"
    "\n"
    "Passages:\n"
    "{passages}\n"
    "\n"
    "Question: {question}\n"
    "Answer:"
)

# How a live answer is checked: is the current value there, is the stale one?
LIVE_PATTERNS = {
    "G1": {"current": r"\b60\b", "stale": r"\b45\b"},
    "G2": {"current": r"\b30\b|\bthirty\b", "stale": r"\b60\b|\bsixty\b"},
    "G3": {
        "current": r"4:30|16:30",
        "stale": r"2:00|14:00|\b2 ?pm\b|\b10(:00)? ?am\b",
    },
}
