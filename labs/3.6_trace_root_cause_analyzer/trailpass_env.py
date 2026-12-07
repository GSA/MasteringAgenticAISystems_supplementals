"""
Provided: the fictional TrailPass records and the three tools that read them.

Every reservation, park, and amount here is made up. The tools only look values
up in these dictionaries; nothing is sent anywhere.
"""

from __future__ import annotations

from typing import Any, Callable

# Error kinds that a retry may fix.
TRANSIENT = {"timeout", "rate_limited", "unavailable"}


class ToolError(Exception):
    """A tool call failed. `.kind` becomes the span's `error.type`."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


def _reservation(number: str, park: str, paid: float) -> dict[str, Any]:
    return {
        "reservation_id": number,
        "park_id": park,
        "paid_usd": paid,
        "status": "cancelled",
    }


RESERVATIONS = {
    "R-4471": _reservation("R-4471", "P-12", 64.0),
    "R-9001": _reservation("R-9001", "P-12", 64.0),
    "R-5120": _reservation("R-5120", "P-07", 30.0),
}

POLICIES = {"P-12": {"park_id": "P-12", "refund_pct": 75, "window_days": 14}}

# One entry per successive check; the last one repeats. R-5120's refund is
# issued between the first and the second check.
REFUNDS: dict[str, list[dict[str, Any]]] = {
    "R-4471": [{"reservation_id": "R-4471", "status": "issued", "amount_usd": 48.0}],
    "R-9001": [{"status": "not_found"}],  # the call works; there is no refund
    "R-5120": [
        {"reservation_id": "R-5120", "status": "pending"},
        {"reservation_id": "R-5120", "status": "issued", "amount_usd": 30.0},
    ],
}


def lookup_reservation(reservation_id: str) -> dict[str, Any]:
    """The reservation record, or ToolError("not_found")."""
    if reservation_id not in RESERVATIONS:
        raise ToolError("not_found")
    return dict(RESERVATIONS[reservation_id])


def check_refund_status(reservation_id: str, *, check: int = 1) -> dict[str, Any]:
    """The refund record as of the `check`-th look, or ToolError("not_found")."""
    if reservation_id not in REFUNDS:
        raise ToolError("not_found")
    history = REFUNDS[reservation_id]
    return dict(history[min(check, len(history)) - 1])


def get_refund_policy(park_id: str) -> dict[str, Any]:
    """The park's refund policy, or ToolError("not_found")."""
    if park_id not in POLICIES:
        raise ToolError("not_found")
    return dict(POLICIES[park_id])


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_reservation": lookup_reservation,
    "check_refund_status": check_refund_status,
    "get_refund_policy": get_refund_policy,
}
