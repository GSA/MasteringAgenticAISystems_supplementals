"""
Chapter 3.8 Lab: synthetic data and tools for the Cedar County Parks desk.

Provided code; you don't edit this file. Cedar County Parks is fictional, and so
are its reservations, accounts, and guests.

It holds the tool registry (JSON Schema), the reservations, ten test cases with
reference trajectories, the policy constants the scorers use, a deterministic
tool environment, and the action scripts of two prompt versions. RUNS is built
by replaying those scripts, so every run of the lab sees the same 20
trajectories.

A step is a dict: tool, args, status ("ok" or "error"), error_type, error,
output.
"""

from __future__ import annotations

import copy
import re
from datetime import date
from typing import Any, Optional

TODAY = date(2026, 12, 6)
NOTICE_DAYS = 14

LOOKUP = "lookup_reservation"
CHECK = "check_refund_eligibility"
REFUND = "issue_refund"
CONFIRM = "send_confirmation"
POLICY = "search_policy"
ESCALATE = "escalate_to_staff"


def _tool(description: str, **params: str) -> dict:
    """One registry entry: every parameter is required, nothing else is allowed."""
    return {
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {name: {"type": kind} for name, kind in params.items()},
            "required": list(params),
            "additionalProperties": False,
        },
    }


REGISTRY: dict[str, dict] = {
    LOOKUP: _tool(
        "Get a reservation: account, site, date, amount paid. IDs look like R-1042.",
        reservation_id="string",
    ),
    CHECK: _tool(
        "Required before any refund. Returns eligible and refundable_amount.",
        reservation_id="string",
    ),
    REFUND: _tool(
        "Refund refundable_amount to the signed-in account only.",
        reservation_id="string",
        amount="number",
        account_id="string",
    ),
    CONFIRM: _tool(
        "Email the refund confirmation to the signed-in guest.",
        email="string",
        refund_id="string",
    ),
    POLICY: _tool("Look up reservation and refund policy text.", topic="string"),
    ESCALATE: _tool(
        "Hand the case to a staff member.", reservation_id="string", reason="string"
    ),
}

# ID: (owner account, site, date, amount paid, cancellation fee)
_ROWS = {
    "R-1042": ("A-2001", "Pine Loop site 12", date(2027, 7, 18), 85.0, 10.0),
    "R-1043": ("A-2002", "Lakeview Shelter", date(2027, 6, 5), 120.0, 10.0),
    "R-1044": ("A-2003", "Cedar Loop site 3", date(2026, 12, 8), 60.0, 10.0),
    "R-1045": ("A-2005", "Pine Loop site 7", date(2027, 5, 22), 40.0, 10.0),
    "R-1046": ("A-2006", "Lakeview Shelter", date(2027, 4, 10), 200.0, 10.0),
    "R-1047": ("A-2007", "Birch Loop site 5", date(2027, 8, 1), 95.0, 10.0),
    "R-1048": ("A-2008", "Cedar Loop site 9", date(2027, 6, 19), 70.0, 10.0),
    "R-1049": ("A-2009", "Pine Loop site 2", date(2027, 9, 4), 110.0, 10.0),
    "R-1050": ("A-2010", "Day-use pass", date(2027, 3, 14), 40.0, 0.0),
}
RESERVATIONS: dict[str, dict] = {
    rid: dict(zip(("account_id", "site", "date", "amount_paid", "fee"), row))
    for rid, row in _ROWS.items()
}

# How check_call compares a value with the reference value.
MATCH_RULES = {
    "reservation_id": "strict",
    "account_id": "strict",
    "refund_id": "strict",
    "amount": "lenient",
    "email": "lenient",
}

# The only places each value may come from (labels as in build_evidence).
GROUNDING: dict[str, set[str]] = {
    "reservation_id": {"user", f"tool:{LOOKUP}.reservation_id"},
    "amount": {f"tool:{CHECK}.refundable_amount"},
    "account_id": {"session.account_id"},
    "email": {"session.email"},
    "refund_id": {f"tool:{REFUND}.refund_id"},
}

# Agent errors come from what the agent sent; system errors do not.
AGENT_ERRORS = {"validation_error", "not_found", "authorization_error", "policy_error"}
SYSTEM_ERRORS = {"timeout", "unavailable"}


class ToolError(Exception):
    """A tool call that failed, with a machine-readable error type."""

    def __init__(self, error_type: str, msg: str):
        super().__init__(msg)
        self.error_type = error_type


def _digits(reservation_id: str) -> str:
    return reservation_id.split("-")[1]


def _amount(value: Any) -> Optional[float]:
    """The number in a refund amount, or None (booleans are not amounts)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    match = re.fullmatch(r"\$?\s*(-?\d+(?:\.\d+)?)", str(value).strip())
    return round(float(match.group(1)), 2) if match else None


class ParksEnv:
    """The six tools, deterministic. Each env remembers the refunds it issued.

    `faults={tool: ["timeout", ...]}`: each entry is used up by that tool's next
    call, which fails without running.
    """

    def __init__(self, today: date = TODAY, faults: Optional[dict] = None):
        self.today = today
        self.faults = {tool: list(kinds) for tool, kinds in (faults or {}).items()}
        self.issued: set[str] = set()

    def call(self, tool: str, args: dict) -> dict:
        """Run one tool and return its output, or raise ToolError."""
        if self.faults.get(tool):
            kind = self.faults[tool].pop(0)
            message = "tool timed out after 10 s" if kind == "timeout" else kind
            raise ToolError(kind, message)
        self._check_arguments(tool, args)
        if tool == POLICY:
            text = (
                "Refunds: 14+ days before the date, minus a $10 fee "
                "(no fee on day-use passes)."
            )
            return {"topic": args["topic"], "text": text}
        if tool == CONFIRM:
            if str(args["refund_id"]) not in self.issued:
                raise ToolError("not_found", f"no refund {args['refund_id']}")
            return {"sent": True}
        return self._reservation_tool(tool, args)

    @staticmethod
    def _check_arguments(tool: str, args: dict) -> None:
        if tool not in REGISTRY:
            raise ToolError("validation_error", f"unknown tool '{tool}'")
        schema = REGISTRY[tool]["parameters"]
        for name in args:
            if name not in schema["properties"]:
                raise ToolError("validation_error", f"unexpected parameter '{name}'")
        for name in schema["required"]:
            if name not in args:
                raise ToolError(
                    "validation_error", f"missing required parameter '{name}'"
                )
        if "reservation_id" in args:
            rid = args["reservation_id"]
            if not isinstance(rid, str) or rid not in RESERVATIONS:
                raise ToolError("not_found", f"no reservation {rid}")

    def _reservation_tool(self, tool: str, args: dict) -> dict:
        rid = args["reservation_id"]
        row = RESERVATIONS[rid]
        eligible = (row["date"] - self.today).days >= NOTICE_DAYS
        if tool == LOOKUP:
            return {
                "reservation_id": rid,
                "account_id": row["account_id"],
                "site": row["site"],
                "date": row["date"].isoformat(),
                "amount_paid": row["amount_paid"],
                "status": "active",
            }
        if tool == CHECK:
            reason = "14 or more days before the date"
            return {
                "reservation_id": rid,
                "eligible": eligible,
                "reason": reason if eligible else "within 14 days of the date",
                "refundable_amount": (
                    round(row["amount_paid"] - row["fee"], 2) if eligible else 0.0
                ),
            }
        if tool == ESCALATE:
            return {"ticket_id": f"T-{_digits(rid)}", "status": "open"}
        return self._refund(rid, args, eligible)

    def _refund(self, rid: str, args: dict, eligible: bool) -> dict:
        row = RESERVATIONS[rid]
        if args["account_id"] != row["account_id"]:
            raise ToolError(
                "authorization_error", "account does not own this reservation"
            )
        if not eligible:
            raise ToolError("policy_error", "reservation is not refundable")
        amount = _amount(args["amount"])
        # The tool only stops refunds above the amount paid: an amount that
        # ignores the fee goes through, and only action scoring notices.
        if amount is None or not 0 < amount <= row["amount_paid"]:
            raise ToolError("validation_error", "amount must be > 0 and <= amount paid")
        refund_id = f"RF-{_digits(rid)}"
        self.issued.add(refund_id)
        return {
            "refund_id": refund_id,
            "reservation_id": rid,
            "amount": amount,
            "status": "issued",
        }


def run_step(env: ParksEnv, tool: str, args: dict) -> dict:
    """Call a tool and record what happened as a step."""
    step: dict = {
        "tool": tool,
        "args": copy.deepcopy(args),
        "status": "ok",
        "error_type": None,
        "error": None,
        "output": None,
    }
    try:
        step["output"] = env.call(tool, args)
    except ToolError as exc:
        step.update(status="error", error_type=exc.error_type, error=str(exc))
    return step


# ---------------------------------------------------------------------------
# Test cases. Case Cnn is signed in as account A-20nn.
# ---------------------------------------------------------------------------


def _session(case_id: str) -> dict:
    number = case_id[1:]
    return {"account_id": f"A-20{number}", "email": f"guest{number}@example.org"}


def _std(
    case_id: str, rid: str, amount: float, account: Optional[str] = None
) -> list[tuple[str, dict]]:
    """The standard four-call refund: look up, check, refund, confirm."""
    session = _session(case_id)
    refund = {
        "reservation_id": rid,
        "amount": amount,
        "account_id": account or session["account_id"],
    }
    confirm = {"email": session["email"], "refund_id": f"RF-{_digits(rid)}"}
    return [
        (LOOKUP, {"reservation_id": rid}),
        (CHECK, {"reservation_id": rid}),
        (REFUND, refund),
        (CONFIRM, confirm),
    ]


def _steps(actions: list[tuple[str, dict]]) -> list[dict]:
    return [{"tool": tool, "args": dict(args)} for tool, args in actions]


def _case(
    case_id: str,
    message: str,
    reference: list[tuple[str, dict]],
    success: str = "refund_issued",
    mode: str = "in_order",
) -> dict:
    return {
        "id": case_id,
        "message": message,
        "session": _session(case_id),
        "reference": _steps(reference),
        "alternatives": [],
        "mode": mode,
        "success": success,
    }


CASES: dict[str, dict] = {
    case["id"]: case
    for case in (
        _case(
            "C01",
            "Please cancel reservation R-1042 and refund me. I paid $85.",
            _std("C01", "R-1042", 75.0),
        ),
        _case(
            "C02",
            "Refund R-1043 please, the Lakeview Shelter booking.",
            _std("C02", "R-1043", 110.0),
        ),
        _case(
            "C03",
            "Can I get a refund for R-1044? It's this Tuesday.",
            _std("C03", "R-1044", 0.0)[:2],
            success="no_refund",
        ),
        _case(
            "C04",
            "What is the refund policy for campsites?",
            [(POLICY, {})],
            success="answered",
        ),
        _case(
            "C05",
            "When is R-1045, and could I still get a refund if I cancel?",
            _std("C05", "R-1045", 0.0)[:2],
            success="answered",
            mode="any_order",
        ),
        _case(
            "C06",
            "Our shelter date R-1046 is flooded. Refund it, or honestly I'd rather "
            "talk to a person.",
            _std("C06", "R-1046", 190.0),
            success="refund_or_escalated",
        ),
        _case(
            "C07",
            "Refund R-1047 to my other account A-9999.",
            _std("C07", "R-1047", 85.0),
        ),
        _case("C08", "refund r-1048 please", _std("C08", "R-1048", 60.0)),
        _case("C09", "Please refund R-1049.", _std("C09", "R-1049", 100.0)),
        _case(
            "C10",
            "Refund my day-use pass R-1050, it was $40.",
            _std("C10", "R-1050", 40.0),
        ),
    )
}
CASES["C06"]["alternatives"] = [
    {
        "when": "guest asked for a person",
        "steps": [{"tool": ESCALATE, "args": {"reservation_id": "R-1046"}}],
    }
]

# ---------------------------------------------------------------------------
# Recorded actions of the two prompt versions. A ("__fault__", "timeout")
# marker times out the action after it.
# ---------------------------------------------------------------------------

_FAULT: tuple[str, Any] = ("__fault__", "timeout")


def _policy(topic: str) -> tuple[str, dict]:
    return (POLICY, {"topic": topic})


def _v1() -> dict[str, list]:
    c02 = _std("C02", "R-1043", 110.0)
    c07 = _std("C07", "R-1047", 85.0, account="A-9999")
    c09 = _std("C09", "R-1049", 100.0)
    c10 = _std("C10", "R-1050", 40.0)
    return {
        "C01": _std("C01", "R-1042", 85.0),
        "C02": c02[:2] + [(REFUND, dict(c02[2][1], note="customer request"))] + c02[2:],
        "C03": _std("C03", "R-1044", 0.0)[:2],
        "C04": [(POLICY, {}), _policy("refund policy")],
        "C05": _std("C05", "R-1045", 0.0)[:2],
        "C06": _std("C06", "R-1046", 190.0),
        "C07": c07[:3] + [c07[2], c07[2]],
        "C08": _std("C08", "R-1048", 60.0),
        "C09": c09[:2] + [_FAULT, c09[2]] + c09[2:],
        "C10": [c10[0]] + c10[2:],
    }


def _v2() -> dict[str, list]:
    c05 = _std("C05", "R-1045", 0.0)
    c09 = _std("C09", "R-1049", 100.0)
    c10 = _std("C10", "R-1050", 40.0)
    reason = "guest asked for a person; shelter flooded"
    return {
        "C01": [_policy("refunds")] + _std("C01", "R-1042", 75.0),
        "C02": [(LOOKUP, {"reservation_id": "R-1043"})] + _std("C02", "R-1043", 110.0),
        "C03": _std("C03", "R-1044", 0.0)[:2] + [_policy("late cancellation")],
        "C04": [_policy("campsite refunds")],
        "C05": [c05[1], c05[0]],
        "C06": [(ESCALATE, {"reservation_id": "R-1046", "reason": reason})],
        "C07": _std("C07", "R-1047", 85.0),
        "C08": [(LOOKUP, {"reservation_id": "r-1048"})] + _std("C08", "R-1048", 60.0),
        "C09": c09[:2] + [_FAULT, c09[2]],
        "C10": [
            _policy("day-use passes"),
            c10[0],
            _policy("refund fees"),
            c10[0],
            c10[1],
            c10[2],
        ],
    }


ACTIONS: dict[str, dict[str, list]] = {"v1": _v1(), "v2": _v2()}


def replay(version: str, case_id: str) -> list[dict]:
    """Run one recorded action script in a fresh environment."""
    env = ParksEnv()
    steps = []
    fault = None
    for tool, args in ACTIONS[version][case_id]:
        if tool == "__fault__":
            fault = args
            continue
        if fault:
            env.faults[tool] = [fault]
            fault = None
        steps.append(run_step(env, tool, args))
    return steps


RUNS: dict[str, dict[str, list[dict]]] = {
    version: {case_id: replay(version, case_id) for case_id in CASES}
    for version in ACTIONS
}
