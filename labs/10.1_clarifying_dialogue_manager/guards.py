"""Code checks that do not trust the model (provided; do not edit).

A language model labels each message, but it can be wrong, and the message it
reads can contain instructions. So before the dialogue manager uses a label,
these checks apply to the resident's own words:

* a "yes" counts only if the whole message is a plain yes;
* a slot value counts only if the message actually says it;
* a message that names two different values for a slot names neither.

A final gate stops any action whose details were not read back and confirmed.
The checks are deliberately strict and English-only. When they are unsure, the
assistant asks again, which costs a turn but never a wrong booking.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import replace
from typing import Any, Optional

from inspect_env import CONSEQUENTIAL, REQUIRED_SLOTS, TODAY, validate_slot

YES_WORDS = {"yes", "yeah", "yep", "yup"}
YES_PHRASES = {
    "confirm",
    "confirmed",
    "correct",
    "that's correct",
    "thats correct",
    "that is correct",
}
YES_FILLER = set(
    "confirm confirmed correct ok okay please thanks thank you it that that's "
    "thats is are right all do go ahead sure sounds looks good great perfect the "
    "those these details match matches booking inspection and".split()
)
TASK_VERBS = {
    "book": {"book", "schedule"},
    "reschedule": {"move", "reschedule"},  # not "change": "yes, change that"
    "cancel": {"cancel"},
}

MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_MONTH = (
    r"(january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"
)
_DAY = r"([0-9]{1,2})(?:st|nd|rd|th)?\b"
_MORE_DAYS = r"((?:\s*(?:or|and|to|&|-)\s*(?:the\s+)?[0-9]{1,2}(?:st|nd|rd|th)?\b)*)"
_WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tues": 1,
    "tue": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thurs": 3,
    "thur": 3,
    "thu": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sunday": 6,
}
_TYPE_WORDS = {
    "electrical": r"\belectric(?:al|ian)?\b",
    "plumbing": r"\bplumb(?:ing|er)?\b",
    "framing": r"\bfram(?:e|ing)\b",
    "final": r"\bfinal\b",
}


def is_explicit_yes(text: str, task: Optional[str] = None) -> bool:
    """True only if the whole message is a plain yes to the current task.

    "Yes, book it." and "OK, go ahead." are. "No, yes later", "yes, but
    Friday", "yes?", "is that correct" and "OK" are not.
    """
    cleaned = text.lower().replace("’", "'").strip()
    # Digits, question marks, and unusual characters all mean "not a plain yes".
    if re.search(r"[^a-z' \n\t.,!;:\"–—“”-]", cleaned):
        return False
    words = re.findall(r"[a-z']+", cleaned)
    allowed = YES_WORDS | YES_FILLER | TASK_VERBS.get(task or "", set())
    phrase = " ".join(words)
    said_yes = (
        bool(YES_WORDS & set(words)) or "go ahead" in phrase or phrase in YES_PHRASES
    )
    return said_yes and all(word in allowed for word in words)


def _iso(month: int, day: int) -> Optional[str]:
    try:
        return dt.date(TODAY.year, month, day).isoformat()
    except ValueError:
        return None


def _month_number(name: str) -> int:
    return next(i for i, full in enumerate(MONTHS, 1) if full.startswith(name[:3]))


def _weekday(iso: str) -> Optional[int]:
    try:
        return dt.date.fromisoformat(iso).weekday()
    except ValueError:
        return None


def mentioned_dates(text: str) -> set[str]:
    """Every date the words point to, resolved against the fixed TODAY.

    A weekday name that agrees with a date in the same message adds nothing; one
    that disagrees ("Friday March 11") adds a second date, which is ambiguous.
    """
    rest = re.sub(r"\b(?:rb|bk)-?[0-9]+", " ", text.lower())
    found: set[Optional[str]] = set()

    def take(pattern: str, handler: Any) -> None:
        nonlocal rest
        for match in re.finditer(pattern, rest):
            found.update(handler(match))
        rest = re.sub(pattern, " ", rest)

    take(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", lambda m: [m.group(0)])
    take(
        rf"\b{_MONTH}\b\.?\s+(?:the\s+)?{_DAY}{_MORE_DAYS}",
        lambda m: [
            _iso(_month_number(m.group(1)), int(day))
            for day in [m.group(2), *re.findall(r"[0-9]+", m.group(3))]
        ],
    )
    take(
        rf"\b{_DAY}\s+(?:of\s+)?{_MONTH}\b",
        lambda m: [_iso(_month_number(m.group(2)), int(m.group(1)))],
    )
    take(
        r"\b([0-9]{1,2})/([0-9]{1,2})\b",
        lambda m: [_iso(int(m.group(1)), int(m.group(2)))],
    )
    take(
        r"\b([0-9]{1,2})(?:st|nd|rd|th)\b",
        lambda m: [_iso(TODAY.month, int(m.group(1)))],
    )
    for words, offset in (("day after tomorrow", 2), ("tomorrow", 1), ("today", 0)):
        take(
            rf"\b{words}\b",
            lambda _m, n=offset: [(TODAY + dt.timedelta(days=n)).isoformat()],
        )
    covered = {_weekday(value) for value in found if value}
    for name, number in _WEEKDAYS.items():
        if number in covered:
            continue
        ahead = (number - TODAY.weekday() - 1) % 7 + 1
        take(
            rf"\b{name}\b",
            lambda _m, n=ahead: [(TODAY + dt.timedelta(days=n)).isoformat()],
        )
    return {value for value in found if value}


def mentioned_windows(text: str) -> set[str]:
    """Which of "am" and "pm" the words name."""
    lowered = re.sub(r"\bgood (?:morning|afternoon)\b", " ", text.lower())
    whole = lowered.strip(" .!")
    found = set()
    if (
        whole == "am"
        or re.search(r"\bmorning\b|\ba\.m\.|[0-9]\s*am\b", lowered)
        or re.search(r"\bAM\b", text)
    ):
        found.add("am")
    if re.search(r"\bafternoon\b|\bp\.m\.|\bpm\b|[0-9]\s*pm\b", lowered):
        found.add("pm")
    return found


def mentions(name: str, text: str) -> set[str]:
    """The usable-looking values for slot `name` that the message names."""
    if name == "permit_id":
        return {m.upper() for m in re.findall(r"(?i)\brb-[0-9]{5}\b", text)}
    if name == "booking_id":
        return {m.upper() for m in re.findall(r"(?i)\bbk-[0-9]{4}\b", text)}
    if name == "inspection_type":
        low = text.lower()
        return {kind for kind, words in _TYPE_WORDS.items() if re.search(words, low)}
    if name == "date":
        return mentioned_dates(text)
    if name == "window":
        return mentioned_windows(text)
    return set()


def ground_slot(name: str, value: str, text: str) -> str:
    """Compare a model-supplied value with the words: ok, ambiguous, or ungrounded."""
    said = mentions(name, text)
    if len(said) > 1:
        return "ambiguous"
    canonical = validate_slot(name, value)
    if (canonical or value.strip()) in said:
        return "ok"  # includes a closed day the resident really named
    # An unusable value ("1042") is let through only if it was really typed, so
    # the manager can say why it cannot use it.
    literal = rf"(?<![\w-]){re.escape(value.strip())}(?![\w-])"
    if canonical is None and value.strip():
        if re.search(literal, text, re.IGNORECASE):
            return "ok"
    return "ungrounded"


def guard_frame(frame: Any, task: Optional[str]) -> tuple[Any, list[str]]:
    """Return a copy of the frame that keeps only what the words support.

    The notes say what was removed: `ungrounded:<slot>`, `ambiguous:<slot>`,
    or `no_consent` when the model saw a yes that the words do not give.
    """
    slots: dict[str, str] = {}
    notes: list[str] = []
    for name, value in frame.slots.items():
        verdict = "ok"
        if name != "topic" and any(name in group for group in REQUIRED_SLOTS.values()):
            verdict = ground_slot(name, value, frame.text)
        if verdict == "ok":
            slots[name] = value
        else:
            notes.append(f"{verdict}:{name}")
    act = frame.act
    # The resident's words decide consent. A plain yes cannot also name a new
    # value, another service, or a condition.
    if act == "affirm" and not is_explicit_yes(frame.text, task):
        act = "other"
        notes.append("no_consent")
    return replace(frame, slots=slots, act=act), notes


def execution_blockers(state: Any, kind: str, frame: Any) -> list[str]:
    """Why the action must not run now. An empty list means it may."""
    required = REQUIRED_SLOTS[state.task]
    problems = [f"missing {name}" for name in required if name not in state.slots]
    problems += [
        f"invalid {name}"
        for name, value in state.slots.items()
        if validate_slot(name, value) != value
    ]
    if state.task in CONSEQUENTIAL:
        if kind != "execute":
            problems.append("a consequential task must go through execute")
        if state.read_back != state.slots:
            problems.append("these details were not read back")
        if frame.act != "affirm":
            problems.append("no explicit yes")
    return problems
