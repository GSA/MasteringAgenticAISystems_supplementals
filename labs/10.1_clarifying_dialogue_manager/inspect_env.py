"""InspectLine's service data and fixed system text (provided; do not edit).

Riverbend County, its inspections, permits and bookings are all made up. Dates
are simulated: "today" is always Friday 2027-03-05, and inspections are open
Monday to Friday of the following week. Nothing here calls a real service: the
"booking system" is an in-memory list.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Optional

TODAY = dt.date(2027, 3, 5)
OPEN_DATES = tuple((TODAY + dt.timedelta(days=n)).isoformat() for n in range(3, 8))

INTENTS = ["book", "reschedule", "cancel", "status", "policy", "human"]
REQUIRED_SLOTS = {
    "book": ["permit_id", "inspection_type", "date", "window"],
    "reschedule": ["booking_id", "date", "window"],
    "cancel": ["booking_id"],
    "status": ["booking_id"],
}
CONSEQUENTIAL = {"book", "reschedule", "cancel"}
INSPECTION_TYPES = ("electrical", "plumbing", "framing", "final")
BOOKINGS = {
    "BK-1042": {
        "permit_id": "RB-20417",
        "inspection_type": "framing",
        "date": "2027-03-09",
        "window": "am",
        "status": "scheduled",
    },
    "BK-1043": {
        "permit_id": "RB-27730",
        "inspection_type": "electrical",
        "date": "2027-03-10",
        "window": "pm",
        "status": "scheduled",
    },
}
POLICY_FAQ = {
    "fees": "Each inspection costs $85, paid when you book.",
    "cancellation": (
        "You can cancel free of charge up to 48 hours before the inspection. "
        "Later cancellations forfeit the $85 fee."
    ),
    "prep": "Have the permit card posted and the work area uncovered and reachable.",
}
SLOT_QUESTIONS = {
    "permit_id": "What is your permit number? It looks like RB-12345.",
    "inspection_type": "Which inspection: electrical, plumbing, framing, or final?",
    "date": "Which day? Open days are Mon 2027-03-08 through Fri 2027-03-12.",
    "window": "Morning (8-12) or afternoon (12-4)?",
    "booking_id": "What is your booking number? It looks like BK-1234.",
}
SLOT_LABELS = {
    "permit_id": "a permit number",
    "inspection_type": "an inspection type",
    "date": "a date",
    "window": "a time window",
    "booking_id": "a booking number",
}
INTENT_LABELS = {
    "book": "book a new inspection",
    "reschedule": "move a booking",
    "cancel": "cancel a booking",
    "status": "check a booking's status",
    "policy": "ask about fees or rules",
    "human": "talk to a person",
}

WINDOW_WORDS = {"am": "morning (am)", "pm": "afternoon (pm)"}
NO_ANSWER = (
    "I don't have a verified answer to that. I can connect you with county staff."
)
ESCALATE_LINE = (
    "I'm connecting you with a scheduling specialist. They will see everything "
    "you've told me, so you won't need to repeat it."
)
FALLBACK_LINE = (
    "Sorry, I didn't understand. Please say book, reschedule, cancel, or status."
)
CLOSED_LINE = "This conversation is closed. Start a new chat for another request."
REPAIR_LINE = "Which detail should I change?"
CLARIFY_OPEN = "Could you tell me a bit more about what you need?"
CLARIFY_MENU = (
    "Are you trying to: (A) book a new inspection, (B) move a booking, "
    "(C) cancel a booking, or (D) check a booking's status?"
)
CLARIFY_EXAMPLES = (
    "You could say, for example: 'Book a plumbing inspection for permit RB-12345', "
    "'Move booking BK-1042 to March 11', or 'What is the status of BK-1042?'"
)


def validate_slot(name: str, value: Any) -> Optional[str]:
    """Return the canonical form of a slot value, or None if it is not usable."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if name == "permit_id":
        text = text.upper()
        return text if re.fullmatch(r"RB-[0-9]{5}", text) else None
    if name == "booking_id":
        text = text.upper()
        return text if re.fullmatch(r"BK-[0-9]{4}", text) and text in BOOKINGS else None
    if name == "inspection_type":
        text = text.lower()
        return text if text in INSPECTION_TYPES else None
    if name == "date":
        return text if text in OPEN_DATES else None
    if name == "window":
        text = text.lower()
        text = {"morning": "am", "afternoon": "pm"}.get(text, text)
        return text if text in ("am", "pm") else None
    return None


class ServiceBackend:
    """A fake booking system. Every action it is asked to run lands in `.log`."""

    def __init__(self) -> None:
        self.log: list[tuple[str, dict]] = []

    def execute(self, task: str, slots: dict) -> str:
        """Record one action and return the confirmation text."""
        self.log.append((task, dict(slots)))
        if task == "book":
            return (
                f"Booked: {slots.get('inspection_type')} inspection for permit "
                f"{slots.get('permit_id')} on {slots.get('date')} "
                f"({slots.get('window')})."
            )
        booking_id = slots.get("booking_id", "")
        record = BOOKINGS.get(booking_id)
        if record is None:
            return f"No booking found for {booking_id}."
        if task == "reschedule":
            return (
                f"Moved: {booking_id} is now on {slots.get('date')} "
                f"({slots.get('window')})."
            )
        if task == "cancel":
            return f"Cancelled: {booking_id}."
        return (
            f"{booking_id}: {record['inspection_type']} inspection on "
            f"{record['date']} ({record['window']}), {record['status']}."
        )


def answer_policy(topic: Any) -> str:
    """A fixed FAQ answer, or an honest "I don't have it". Never generated."""
    return POLICY_FAQ.get(str(topic).strip().lower(), NO_ANSWER)


def read_back(task: str, slots: dict) -> str:
    """The details the resident is asked to confirm, every slot included."""
    window = WINDOW_WORDS.get(slots.get("window", ""), slots.get("window"))
    if task == "book":
        return (
            f"book a {slots.get('inspection_type')} inspection for permit "
            f"{slots.get('permit_id')} on {slots.get('date')}, {window}"
        )
    if task == "reschedule":
        return (
            f"move booking {slots.get('booking_id')} to {slots.get('date')}, {window}"
        )
    return f"{task} booking {slots.get('booking_id')}"


def _confirm_line(state: Any) -> str:
    details = read_back(state.task, state.slots)
    return f"To confirm: {details}. Shall I go ahead? (yes/no)"


def _clarify_line(stage: Optional[int], options: tuple) -> str:
    if stage == 1:
        return CLARIFY_OPEN
    if stage == 3:
        return CLARIFY_EXAMPLES
    if len(options) == 2:
        first, second = (INTENT_LABELS[option] for option in options)
        return (
            f"I'm not sure whether you want to (A) {first} or (B) {second}. Which one?"
        )
    return CLARIFY_MENU


def _pending_line(state: Any) -> str:
    """The question that was open before a detour, so the task can resume."""
    awaiting = state.awaiting or ""
    if awaiting == "confirm":
        return _confirm_line(state)
    if awaiting == "repair":
        return REPAIR_LINE
    if awaiting.startswith("slot:"):
        return SLOT_QUESTIONS[awaiting.split(":", 1)[1]]
    return ""


def render(act: Any, state: Any, frame: Any = None) -> str:
    """The fixed template for one system act (the model never writes these)."""
    if act.kind == "ask_slot":
        question = SLOT_QUESTIONS[act.slot]
        if act.reprompt and frame is not None:
            raw = str(frame.slots.get(act.slot, ""))[:40]
            return f"I couldn't use '{raw}' as {SLOT_LABELS[act.slot]}. {question}"
        return question
    if act.kind == "confirm":
        return _confirm_line(state)
    if act.kind == "clarify":
        return _clarify_line(act.stage, act.options)
    if act.kind == "answer_policy":
        topic = frame.slots.get("topic") if frame is not None else None
        return "\n".join(
            line for line in (answer_policy(topic), _pending_line(state)) if line
        )
    fixed = {
        "ask_repair": REPAIR_LINE,
        "escalate": ESCALATE_LINE,
        "fallback": FALLBACK_LINE,
        "closed": CLOSED_LINE,
    }
    if act.kind not in fixed:
        raise ValueError(f"no template for system act {act.kind!r}")
    return fixed[act.kind]
