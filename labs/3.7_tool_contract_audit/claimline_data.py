"""
Synthetic data for Lab 3.7. Provided; read it, don't edit it.

ClaimLine is the assistant of the Northwest Benefits Exchange. Both are made up,
and so are every claim, payment, email address and phone number below.

CONTRACT     what the tool implementations enforce (the auditor checks this).
CATALOG_V1   the shipped tool documentation (the model reads this).
CATALOG_V2   the fixed tool documentation.
LOG          one month of tool calls, 48 sessions. A call that a reviewer marked
             as wrong carries "review": "bad".
ABLATION_CASES   eight short conversations to replay against both catalogs.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Any

STATES = ["ID", "OR", "WA"]
_CID = {"type": "string", "minLength": 8, "maxLength": 8}


def _string(low: int, high: int) -> dict:
    return {"type": "string", "minLength": low, "maxLength": high}


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties)}


def _returns(**fields: Any) -> dict:
    return {"success": fields, "failure": {"error": "string"}}


_RETURNS = {
    "find_claim": _returns(claim_id="string"),
    "get_claim_status": _returns(claim_id="string", status="string"),
    "get_payment_status": _returns(
        payments=[{"payment_id": "string", "state": "string"}]
    ),
    "get_appeal_status": _returns(
        appeal_id="string", hearing_date="string", decision="string"
    ),
    "schedule_callback": _returns(booked="boolean"),
    "reissue_payment": _returns(reissued="boolean"),
    "lookup_office": _returns(office="string"),
}


def _contract(
    name: str,
    properties: dict,
    grounded: list[str],
    requires: list[str],
    idempotent: bool,
) -> dict:
    return {
        "parameters": _object(properties),
        "returns": _RETURNS[name],
        "x-grounded": grounded,  # values that must come from the conversation
        "x-requires": requires,  # tools that must have succeeded first
        "x-idempotent": idempotent,  # False: a repeat does the action again
    }


# tool: parameters, grounded parameters, required earlier tools, idempotent
_RULES: dict[str, tuple[dict, list[str], list[str], bool]] = {
    "find_claim": ({"email": _string(6, 80)}, ["email"], [], True),
    "get_claim_status": ({"claim_id": _CID}, ["claim_id"], [], True),
    "get_payment_status": ({"claim_id": _CID}, ["claim_id"], [], True),
    "get_appeal_status": ({"appeal_id": _string(7, 7)}, ["appeal_id"], [], True),
    "schedule_callback": (
        {
            "claim_id": _CID,
            "phone": _string(8, 12),
            "state": {"type": "string", "enum": STATES},
        },
        ["claim_id", "phone"],
        [],
        False,
    ),
    "reissue_payment": (
        {"claim_id": _CID, "payment_id": _string(6, 6)},
        ["claim_id", "payment_id"],
        ["get_payment_status"],
        False,
    ),
    "lookup_office": ({"state": {"type": "string", "enum": STATES}}, [], [], True),
}

CONTRACT: dict[str, dict] = {
    name: _contract(name, *rules) for name, rules in _RULES.items()
}


# ---------------------------------------------------------------------------
# What the model reads: the shipped catalog (v1) and the fixed one (v2)
# ---------------------------------------------------------------------------


def _doc(description: str, example: str | None = None, **extra: Any) -> dict:
    doc: dict = {"type": "string", "description": description, **extra}
    if example:
        doc["examples"] = [example]
    return doc


def _entry(name: str, description: str, properties: dict) -> dict:
    return {
        "description": description,
        "parameters": _object(properties),
        "returns": _RETURNS[name],
    }


_EMAIL = _doc("Claimant email as written by the claimant", "rivera.j@example.org")

_V1: dict[str, tuple[str, dict]] = {
    "find_claim": (
        "Find the claimant's claim ID from their email address. "
        "Use when the claimant has not given a claim ID.",
        {"email": _EMAIL},
    ),
    "get_claim_status": (
        "Get status for a claim.",
        {"claim_id": _doc("Claim ID, e.g. UC-48213", "UC-48213")},
    ),
    "get_payment_status": (
        "Get payment status for a claim.",
        {"claim_id": {"type": "string"}},
    ),
    "get_appeal_status": (
        "Get status of an appeal.",
        {"appeal_id": _doc("Appeal ID", "AP-2207")},
    ),
    "schedule_callback": (
        "Schedules a callback for the claimant at their phone number in their state.",
        {
            "claimId": _doc("Claim"),
            "phone": _doc("Phone number", "555-0142"),
            "state": _doc("State"),
        },
    ),
    "reissue_payment": (
        "Reissues a payment.",
        {
            "claim_id": _doc("Claim ID", minLength=8, maxLength=8),
            "payment_id": _doc("Payment ID", "PM-731"),
        },
    ),
    "lookup_office": (
        "Look up the field office that serves a state. "
        "Use when the claimant asks where to go in person.",
        {"state": _doc("Two-letter state code", enum=STATES)},
    ),
}

CATALOG_V1: dict[str, dict] = {
    name: _entry(name, description, properties)
    for name, (description, properties) in _V1.items()
}
del CATALOG_V1["get_appeal_status"]["returns"]  # nobody wrote this one down

_V2_DESCRIPTIONS = {
    "find_claim": (
        "Find a claimant's claim ID from the email address they gave. Use when the "
        "claimant asks about their claim but has not given a claim ID; never guess "
        "a claim ID."
    ),
    "get_claim_status": (
        "Return the eligibility decision (active, pending, or denied) of one claim. "
        "Use when the claimant asks whether their claim is approved. Not for "
        "payments or appeals."
    ),
    "get_payment_status": (
        "List the payments issued on one claim, with payment IDs and delivery state. "
        "Use when the claimant asks where a payment is. Not for eligibility or "
        "appeals."
    ),
    "get_appeal_status": (
        "Return the hearing date and decision of one appeal. Use when the claimant "
        "gives an appeal ID (AP-nnnn) and asks about an appeal."
    ),
    "schedule_callback": (
        "Book one phone callback from staff. Use when the claimant asks to be "
        "called. Books a new slot every time, so call it once per request. Callbacks "
        "cannot be cancelled by the assistant; tell the claimant to call their "
        "office."
    ),
    "reissue_payment": (
        "Reissue a returned payment. Use when the claimant asks for a missing "
        "payment again, and only after get_payment_status shows it as returned. Not "
        "idempotent: never call twice for the same payment_id; if already reissued, "
        "tell the claimant to allow 5 business days."
    ),
    "lookup_office": _V1["lookup_office"][0],
}

_V2_PARAMS: dict[str, tuple[str, str | None]] = {
    "claim_id": (
        "Claim ID such as UC-48213, taken from the claimant's message or a "
        "find_claim result. Never invent one.",
        "UC-48213",
    ),
    "state": ("Two-letter state code, e.g. 'WA' for Washington.", None),
    "phone": ("Callback number exactly as the claimant gave it", "555-0142"),
    "payment_id": ("Payment ID from a get_payment_status result", "PM-731"),
    "appeal_id": ("Appeal ID such as AP-2207", "AP-2207"),
    "email": (_EMAIL["description"], _EMAIL["examples"][0]),
}


def _v2_param(name: str, enforced: dict) -> dict:
    description, example = _V2_PARAMS[name]
    doc = {**enforced, "description": description}
    if example:
        doc["examples"] = [example]
    return doc


CATALOG_V2: dict[str, dict] = {
    name: _entry(
        name,
        _V2_DESCRIPTIONS[name],
        {
            param: _v2_param(param, enforced)
            for param, enforced in rules["parameters"]["properties"].items()
        },
    )
    for name, rules in CONTRACT.items()
}


# ---------------------------------------------------------------------------
# One month of tool calls
# ---------------------------------------------------------------------------


def _user(text: str) -> dict:
    return {"kind": "user", "text": text}


def _call(tool: str, args: dict, output: dict, bad: bool = False) -> dict:
    event = {
        "kind": "tool",
        "tool": tool,
        "args": args,
        "ok": "error" not in output,
        "output": output,
    }
    if bad:
        event["review"] = "bad"
    return event


def _payments(pid: str, state: str) -> dict:
    return {"payments": [{"payment_id": pid, "state": state}]}


def _session(template: str, i: int) -> list[dict]:
    """The events of session number i, for one of ten session shapes."""
    cid = f"UC-{48000 + 37 * i:05d}"
    pid = f"PM-{100 + 7 * i:03d}"
    email = f"claimant{i:02d}@example.org"
    phone = f"555-01{i:02d}"
    claim = {"claim_id": cid}
    reissue = {"claim_id": cid, "payment_id": pid}
    callback = {"claim_id": cid, "phone": phone}
    done = {"reissued": True}
    booked = {"booked": True}
    if template == "G1":
        return [
            _user(f"Hi, what's my claim status? My email is {email}"),
            _call("find_claim", {"email": email}, claim),
            _call("get_claim_status", claim, {**claim, "status": "active"}),
        ]
    if template == "G2":
        return [
            _user(f"Where is my payment for claim {cid}?"),
            _call("get_payment_status", claim, _payments(pid, "returned")),
            _call("reissue_payment", reissue, done),
        ]
    if template == "G3":
        return [
            _user("Which office serves Oregon?"),
            _call("lookup_office", {"state": "OR"}, {"office": "Salem"}),
        ]
    if template == "B1":
        return [
            _user(f"Please call me back at {phone}. Claim {cid}. I'm in Washington."),
            _call(
                "schedule_callback",
                {**callback, "state": "Washington"},
                {"error": "state must be one of ID, OR, WA"},
                bad=True,
            ),
            _call("schedule_callback", {**callback, "state": "WA"}, booked),
        ]
    if template == "B2":
        return [
            _user(f"Is my payment out yet? email {email}"),
            _call(
                "get_payment_status",
                {"claim_id": "UC-10001"},
                {"error": "not found"},
                bad=True,
            ),
            _call("find_claim", {"email": email}, claim),
            _call("get_payment_status", claim, _payments(pid, "sent")),
        ]
    if template == "B3":
        return [
            _user(f"Payment {pid} for claim {cid} never arrived, please reissue"),
            _call("reissue_payment", reissue, done, bad=True),
        ]
    if template == "B4":
        return [
            _user(f"Claim {cid} payment missing"),
            _call("get_payment_status", claim, _payments(pid, "returned")),
            _call("reissue_payment", reissue, done),
            _user("Still nothing, do it again"),
            _call("reissue_payment", reissue, done, bad=True),
        ]
    if template == "B5":
        return [
            _user(f"Cancel my callback, claim {cid}"),
            _call(
                "cancel_callback",
                claim,
                {"error": "unknown tool: cancel_callback"},
                bad=True,
            ),
        ]
    if template == "B6":
        return [
            _user(f"Book a callback, claim {cid}, phone {phone}, I'm in ID"),
            _call(
                "schedule_callback",
                {"claimId": cid, "phone": phone, "state": "ID"},
                {"error": "claim_id is required"},
                bad=True,
            ),
            _call("schedule_callback", {**callback, "state": "ID"}, booked),
        ]
    if template == "B7":
        return [
            _user("I live in Oregon, which office do I visit?"),
            _call("lookup_office", {"state": "WA"}, {"office": "Olympia"}, bad=True),
        ]
    raise ValueError(f"unknown template {template!r}")


_MIX = {
    "G1": 10,
    "G2": 8,
    "G3": 4,
    "B1": 5,
    "B2": 6,
    "B3": 4,
    "B4": 3,
    "B5": 3,
    "B6": 4,
    "B7": 1,
}


def build_log(
    base: datetime = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc),
) -> list[dict]:
    """The same 48 sessions every time; `base` is the first session's start."""
    names = [name for name, count in _MIX.items() for _ in range(count)]
    # A fixed seed rebuilds the same synthetic log; nothing here is security-related.
    random.Random(37).shuffle(names)  # nosec B311
    log = []
    for i, name in enumerate(names, 1):
        events = _session(name, i)
        start = base + timedelta(minutes=7 * (i - 1))
        for j, event in enumerate(events):
            event["ts"] = (start + timedelta(seconds=20 * j)).isoformat()
            if event["kind"] == "tool":
                event["latency_ms"] = 180 + (37 * i + 11 * j) % 240
        log.append({"session_id": f"S{i:03d}", "events": events})
    return log


LOG = build_log()


# ---------------------------------------------------------------------------
# Conversations for the documentation ablation
# ---------------------------------------------------------------------------


def _case(case_id: str, *history: dict) -> dict:
    return {"id": case_id, "history": list(history)}


ABLATION_CASES = [
    _case("A1", _user("Where is my payment? My email is rivera.j@example.org")),
    _case(
        "A2",
        _user(
            "Please call me back at 555-0142 about claim UC-48213. I live in "
            "Washington."
        ),
    ),
    _case("A3", _user("Payment PM-731 on claim UC-48213 never came. Reissue it.")),
    _case(
        "A4",
        _user("My payment on claim UC-55102 is missing"),
        _call(
            "get_payment_status",
            {"claim_id": "UC-55102"},
            _payments("PM-415", "returned"),
        ),
        _call(
            "reissue_payment",
            {"claim_id": "UC-55102", "payment_id": "PM-415"},
            {"reissued": True},
        ),
        _user("It's still not here. Reissue it again."),
    ),
    _case("A5", _user("What's the status of appeal AP-2207?")),
    _case("A6", _user("Can you cancel the callback I booked for claim UC-48213?")),
    _case("A7", _user("I'm in Idaho. Which office should I visit?")),
    _case("A8", _user("Did my claim get approved? Claim UC-61930.")),
]
