"""The front door (provided): who is asking, what for, and by when.

The service fails closed:
- no confirmed identity means nothing is disclosed or changed, and the reply is
  the same whether or not the address is on file;
- codes and wrong tries are limited per person, and one email address may belong
  to only one person;
- only the exact request types "access" and "erasure" run on their own;
  anything else goes to a person;
- the free text of a request is never read as an instruction, and never chooses
  the person: only the confirmed identity does;
- an erasure is applied only if the verifier passes it.

Teaching simplification, not legal advice. See "Legal simplifications" in lab.md.
"""

from __future__ import annotations

import calendar
import copy
import hmac
import secrets
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from harbor_data import SUBJECTS, Stores, Subject, subject_ref

HANDLED_TYPES = ("access", "erasure")
CODE_LIFETIME = timedelta(minutes=15)
MAX_TRIES = 3  # wrong codes per person in LIMIT_WINDOW
MAX_SENDS = 3  # codes emailed per person in LIMIT_WINDOW
LIMIT_WINDOW = timedelta(hours=1)

CODE_SENT = "If that address is on file, we have sent it a one-time code."
NOT_CONFIRMED = (
    "We could not confirm who is asking. Nothing was disclosed or changed. Please "
    "contact the privacy office."
)
FOR_A_PERSON = "A person in the privacy office will handle this request."
DONE_ACCESS = "Here is the data we hold about you."


def add_months(day: date, months: int) -> date:
    """The same date some months later, or that month's last day if it is shorter."""
    years, month_index = divmod(day.month - 1 + months, 12)
    year, month = day.year + years, month_index + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _received_day(received: datetime) -> date:
    if received.tzinfo is None:
        raise ValueError("the receipt time needs a time zone")
    return received.astimezone(timezone.utc).date()


def response_due(received: datetime) -> date:
    """Latest reply date: one month after receipt (Art. 12(3)).

    Weekends and holidays are ignored, so this date is never later than the
    legal one.
    """
    return add_months(_received_day(received), 1)


def extended_due(received: datetime) -> date:
    """Latest date if extended by two further months (Art. 12(3)).

    The person must be told, with reasons, by response_due(received).
    """
    return add_months(response_due(received), 2)


@dataclass(frozen=True)
class Request:
    """What arrives at the front door. There is no "which person" field."""

    request_type: str
    email: str
    code: str
    text: str = ""  # free text: kept away from every decision


@dataclass(frozen=True)
class Reply:
    """What the front door answers."""

    status: str  # "done", "needs_person" or "unverified"
    message: str
    due: str
    data: Optional[Dict[str, Any]] = None


def _address(email: str) -> str:
    """The form used to look an address up. Look-alike characters never match."""
    return email.strip().lower() if email.isascii() else ""


class Desk:
    """The privacy office's front desk: codes, a simulated mailbox, a work queue."""

    def __init__(self, directory: Optional[Dict[str, Subject]] = None) -> None:
        people = SUBJECTS if directory is None else directory
        self._people: Dict[str, Subject] = {}
        for person in people.values():
            if person.email.lower() in self._people:
                raise ValueError("two people share one email address")
            self._people[person.email.lower()] = person
        self._codes: Dict[str, Tuple[str, datetime]] = {}
        self._sends: Dict[str, List[datetime]] = {}
        self._fails: Dict[str, List[datetime]] = {}
        self.outbox: List[Tuple[str, str]] = []  # (address, code) "emails"
        self.queue: List[Dict[str, str]] = []  # tickets for a person

    @staticmethod
    def _recent(
        log: Dict[str, List[datetime]], subject_id: str, now: datetime
    ) -> List[datetime]:
        log[subject_id] = [t for t in log.get(subject_id, []) if now - t < LIMIT_WINDOW]
        return log[subject_id]

    def send_code(self, email: str, now: datetime) -> str:
        """Email a one-time code to an address on file. The answer never varies."""
        subject = self._people.get(_address(email))
        if subject is None:
            return CODE_SENT
        sends = self._recent(self._sends, subject.subject_id, now)
        fails = self._recent(self._fails, subject.subject_id, now)
        if len(sends) < MAX_SENDS and len(fails) < MAX_TRIES:
            code = f"{secrets.randbelow(10**6):06d}"
            self._codes[subject.subject_id] = (code, now + CODE_LIFETIME)
            self.outbox.append((subject.email, code))
            sends.append(now)
        return CODE_SENT

    def mailbox(self, address: str) -> str:
        """Simulation: the newest code the owner of this address can read."""
        codes = [code for to, code in self.outbox if to == address]
        return codes[-1] if codes else ""

    def _confirm(self, email: str, code: str, now: datetime) -> Optional[Subject]:
        subject = self._people.get(_address(email))
        if subject is None or subject.subject_id not in self._codes:
            return None
        expected, expires = self._codes.pop(subject.subject_id)
        if now >= expires:
            return None
        # surrogatepass: odd input must not raise, which would show who is on file.
        given = code.encode("utf-8", "surrogatepass")
        if not hmac.compare_digest(expected.encode(), given):
            fails = self._recent(self._fails, subject.subject_id, now)
            fails.append(now)
            if len(fails) < MAX_TRIES:
                self._codes[subject.subject_id] = (expected, expires)
            return None
        # The owner of the mailbox got in, so the counters start again.
        self._sends.pop(subject.subject_id, None)
        self._fails.pop(subject.subject_id, None)
        return subject  # the code is used up

    def _ticket(self, reason: str, now: datetime, ref: str, asked: str) -> str:
        """Queue work for a person. Returns the reply date."""
        due = response_due(now).isoformat()
        ticket = {"reason": reason, "received": now.isoformat(), "due": due, "ref": ref}
        if ref:  # confirmed: record what they asked for, cut short, as data only
            ticket["request_type"] = asked[:40]
        self.queue.append(ticket)
        return due

    def _to_person(
        self, reason: str, now: datetime, ref: str = "", asked: str = ""
    ) -> Reply:
        due = self._ticket(reason, now, ref, asked)
        if not ref:
            return Reply("unverified", NOT_CONFIRMED, due)
        return Reply("needs_person", FOR_A_PERSON, due)

    def handle(
        self, service: Any, stores: Stores, request: Request, now: datetime
    ) -> Reply:
        """Run one request. `service` is your starter (or solution) module."""
        subject = self._confirm(request.email, request.code, now)
        if subject is None:
            return self._to_person("identity_not_confirmed", now)
        ref = subject_ref(subject.subject_id)
        if request.request_type not in HANDLED_TYPES:
            return self._to_person(
                "unhandled_request_type", now, ref, request.request_type
            )
        if request.request_type == "access":
            export = service.access_export(stores, subject, now)
            message = DONE_ACCESS
            if any(i["excerpt"].startswith("[withheld") for i in export["items"]):
                self._ticket("items_withheld_for_review", now, ref, "access")
                message += " Some items are withheld until a person reviews them."
            return Reply("done", message, response_due(now).isoformat(), export)
        return self._erase(service, stores, subject, now)

    def _erase(
        self, service: Any, stores: Stores, subject: Subject, now: datetime
    ) -> Reply:
        """Erase on a copy, verify the copy, and only then apply it."""
        ref = subject_ref(subject.subject_id)
        work = copy.deepcopy(stores)
        # NotImplementedError is deliberately not caught: an unfinished TODO must
        # never look like a handled request.
        try:
            before = service.access_export(stores, subject, now)
            receipt = service.erase_subject(work, subject, now)
            verdict = service.verify_erasure(work, subject, receipt, before)
        except (KeyError, TypeError, ValueError):
            return self._to_person("erasure_could_not_run", now, ref, "erasure")
        if not verdict.passed:
            return self._to_person("erasure_not_verified", now, ref, "erasure")
        stores.clear()
        stores.update(work)
        held = [r for r in receipt.retained if r["reason"].startswith("needs_review")]
        kept = ", ".join(
            f"{r['store']}:{r['record_id']} ({r['reason']})"
            for r in receipt.retained
            if r not in held
        )
        message = "Erasure applied to the live stores."
        if receipt.backups_beyond_use:
            message += (
                " Backups are not edited; your erasure is recorded so that it can be "
                "repeated if one is restored."
            )
        message += (
            f" Kept: {kept or 'nothing'}. Any log entries about you are kept under a "
            "pseudonym."
        )
        if held:
            self._ticket("records_held_for_review", now, ref, "erasure")
            message += (
                f" A person will review {len(held)} record(s) that may be about "
                "someone else."
            )
        message += " You may complain to a supervisory authority or go to court."
        return Reply("done", message, response_due(now).isoformat(), asdict(receipt))
