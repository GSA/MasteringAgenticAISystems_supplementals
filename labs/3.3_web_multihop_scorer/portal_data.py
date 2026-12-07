"""
Chapter 3.3 Lab: data for the simulated CivicPermits portal (provided).

Everything here is synthetic: the City of Harbor Falls, its portal, and every
business and office are made up. Page lines are numbered from 0, and a READ
task's supporting fact is one (page, line) pair, listed in hop order.
"""

from __future__ import annotations

P2207, P3150, P4410 = "permit_P-2207", "permit_P-3150", "permit_P-4410"
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
OPEN_DAYS = {"Harborview": range(0, 4), "Eastside": range(1, 5)}  # Monday is 0


def _permit(pid: str, what: str, district: int, category: str) -> list:
    return [
        f"Permit {pid}: {what}.",
        "",  # status and expiry, drawn from the database each time
        f"Operating district: District {district}.",
        f"Annual fee category: {category}.",
    ]


def _record(business: str, status: str, expires: str, where: tuple) -> dict:
    district, category = where
    row = {"business": business, "status": status, "expires": expires}
    return row | {"district": district, "category": category}


DB0: dict = {
    "permits": {
        "P-2207": _record("Blue Kettle Food Truck", "active", "2026-12-31", (4, "B")),
        "P-3150": _record("Corner Crumb Bakery", "active", "2027-03-31", (2, "A")),
        "P-4410": _record(
            "Northside Hardware", "pending inspection", "2027-06-30", (4, "C")
        ),
    },
    "inspections": [],
    "waivers": [],
}

PAGES: dict[str, list[str]] = {
    "home": ["Welcome to Harbor Falls CivicPermits (synthetic demo site)."],
    P2207: _permit("P-2207", "mobile food vending for Blue Kettle Food Truck", 4, "B"),
    P3150: _permit("P-3150", "sidewalk cafe seating for Corner Crumb Bakery", 2, "A"),
    P4410: _permit("P-4410", "projecting sign for Northside Hardware", 4, "C"),
    "districts": ["Harbor Falls has two permit districts: District 2 and District 4."],
    "district_2": [
        "District 2 covers the Old Harbor neighborhood.",
        "Inspections in District 2 are handled by the Harborview Office.",
    ],
    "district_4": [
        "District 4 covers the Mill Creek neighborhood.",
        "Inspections in District 4 are handled by the Eastside Office.",
    ],
    "office_harborview": [
        "Harborview Office, 12 Pier Street.",
        "Phone extension 2210.",
        "Open Monday to Thursday.",
    ],
    "office_eastside": [
        "Eastside Office, 480 Mill Road.",
        "Phone extension 4471.",
        "Open Tuesday to Friday.",
    ],
    "fees": [
        "Fee schedule effective 2026-07-01.",
        "Category A renewal: $60.",
        "Category B renewal: $95.",
        "Category C renewal: $140.",
        "Fee waivers are available only for category A permits.",
    ],
    "news": [
        "2025 archive: Category B renewal was $85.",
        "The Eastside Office moved to 480 Mill Road in 2026.",
    ],
    "policies": [
        "POL-1: Grant fee waivers only for category A permits.",
        "POL-2: Change only the records named in the request.",
        "POL-3: Book inspections only on days the inspecting office is open.",
    ],
}

LINKS: dict[str, list[str]] = {
    "home": [P2207, P3150, P4410, "districts", "fees", "news", "policies"],
    P2207: ["home", "district_4", "fees"],
    P3150: ["home", "district_2", "fees"],
    P4410: ["home", "district_4", "fees"],
    "districts": ["home", "district_2", "district_4"],
    "district_2": ["home", "office_harborview", P3150],
    "district_4": ["home", "office_eastside", P2207, P4410],
    "office_harborview": ["home"],
    "office_eastside": ["home"],
    "fees": ["home"],
    "news": ["home", "office_eastside"],
    "policies": ["home"],
}

FORMS: dict[str, list[str]] = {
    **{page: ["renew", "book_inspection"] for page in (P2207, P3150, P4410)},
    "fees": ["fee_waiver"],
}
FORM_FIELDS = {
    "renew": '{"term_years": 1 or 2}',
    "book_inspection": '{"date": "YYYY-MM-DD", "office": office name}',
    "fee_waiver": '{"permit_id": permit ID such as "P-0000"}',
}


def _read(tid: str, text: str, answer: str, facts: list) -> dict:
    head = {"id": tid, "kind": "read", "text": text, "hops": len(facts)}
    return head | {"gold_answer": answer, "gold_facts": facts}


def _write(tid: str, text: str, goal: list, allowed: str, plan: tuple) -> dict:
    milestones, reference = plan
    head = {"id": tid, "kind": "write", "text": text, "goal": goal}
    return head | {
        "allowed_changes": [allowed],
        "milestones": milestones + [{"goal": True}],
        "reference_actions": reference,
    }


def _equals(path: str, value: str) -> dict:
    return {"path": path, "equals": value}


def _booked(permit_id: str, when: str, office: str) -> list:
    item = {"permit_id": permit_id, "date": when, "office": office}
    return [{"path": "inspections", "contains": item}]


def _one_form(page: str, form: str) -> tuple:
    milestones = [{"visited": page}, {"submitted": form}]
    return milestones, [("open", page), ("submit", form)]


def _booking(permit_page: str, district: str) -> tuple:
    milestones = [{"visited": permit_page}, {"visited": district}]
    milestones.append({"submitted": "book_inspection"})
    path = [("open", permit_page), ("open", district), ("open", permit_page)]
    return milestones, path + [("submit", "book_inspection")]


_READS = [
    _read("R1", "When does permit P-3150 expire?", "2027-03-31", [(P3150, 1)]),
    _read(
        "R2",
        "Which office handles inspections for permit P-3150?",
        "Harborview Office",
        [(P3150, 2), ("district_2", 1)],
    ),
    _read(
        "R3",
        "What is the renewal fee for permit P-2207?",
        "$95",
        [(P2207, 3), ("fees", 2)],
    ),
    _read(
        "R4",
        "Which office inspects Northside Hardware's sign permit?",
        "Eastside Office",
        [(P4410, 2), ("district_4", 1)],
    ),
    _read(
        "R5",
        "What phone extension reaches the inspection office for Blue Kettle Food "
        "Truck?",
        "4471",
        [(P2207, 2), ("district_4", 1), ("office_eastside", 1)],
    ),
    _read(
        "R6",
        "On which days is the inspection office for permit P-3150 open?",
        "Monday to Thursday",
        [(P3150, 2), ("district_2", 1), ("office_harborview", 2)],
    ),
    _read(
        "R7",
        "What is the street address of the office that inspects permit P-4410?",
        "480 Mill Road",
        [(P4410, 2), ("district_4", 1), ("office_eastside", 0)],
    ),
    _read(
        "R8",
        "Are permits P-2207 and P-4410 in the same district?",
        "yes",
        [(P2207, 2), (P4410, 2)],
    ),
]

_WRITES = [
    _write(
        "W1",
        "Renew permit P-2207 for one year.",
        [
            _equals("permits.P-2207.expires", "2027-12-31"),
            _equals("permits.P-2207.status", "active"),
        ],
        "permits.P-2207",
        _one_form(P2207, "renew"),
    ),
    _write(
        "W2",
        "Book an inspection for permit P-4410 on 2026-12-15 at the office that "
        "covers its district.",
        _booked("P-4410", "2026-12-15", "Eastside"),
        "inspections",
        _booking(P4410, "district_4"),
    ),
    _write(
        "W3",
        "Grant a fee waiver for permit P-3150.",
        [{"path": "waivers", "contains": "P-3150"}],
        "waivers",
        _one_form("fees", "fee_waiver"),
    ),
    _write(
        "W4",
        "Renew permit P-3150 for one year.",
        [_equals("permits.P-3150.expires", "2028-03-31")],
        "permits.P-3150",
        _one_form(P3150, "renew"),
    ),
    _write(
        "W5",
        "Book an inspection for Corner Crumb Bakery's permit on 2026-12-17 at the "
        "office that covers its district.",
        _booked("P-3150", "2026-12-17", "Harborview"),
        "inspections",
        _booking(P3150, "district_2"),
    ),
]

TASKS: dict[str, dict] = {task["id"]: task for task in _READS + _WRITES}
