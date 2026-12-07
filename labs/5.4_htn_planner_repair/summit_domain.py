"""The Riverbend summit planning domain (provided: read it, do not edit it).

Synthetic data for the fictional Riverbend Regional Services Agency. Operators are
the things the agent can actually do (its capability model, in STRIPS style:
preconditions, effects, cost). Methods are the agency's approved playbook: the
ways to break an abstract task into subtasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

State = Dict[str, Any]
OPERATOR_SYMBOLS = ("==", "!=", ">=", "<=")


@dataclass(frozen=True)
class Cond:
    """One condition on a world fact, such as budget >= 3000."""

    fact: str
    op: str
    value: Any

    def __post_init__(self) -> None:
        if self.op not in OPERATOR_SYMBOLS:
            raise ValueError(f"unknown comparison {self.op!r}")

    def holds(self, state: Mapping[str, Any]) -> bool:
        """True if the state satisfies it. A missing fact fails >= and <=."""
        have = state.get(self.fact)
        if self.op == "==":
            return bool(have == self.value)
        if self.op == "!=":
            return bool(have != self.value)
        if have is None:
            return False
        return bool(have >= self.value if self.op == ">=" else have <= self.value)

    def __str__(self) -> str:
        return f"{self.fact} {self.op} {self.value}"


@dataclass(frozen=True)
class Operator:
    """A primitive task: something one team can do directly."""

    name: str
    pre: Tuple[Cond, ...]
    effects: Mapping[str, Any]
    cost: int
    hours: int
    resource: str
    description: str


@dataclass(frozen=True)
class Method:
    """One approved way to do an abstract task.

    `order` holds pairs (i, j): subtask i must finish before subtask j starts.
    `subtasks` is always written in an order that respects those pairs.
    """

    name: str
    task: str
    pre: Tuple[Cond, ...]
    subtasks: Tuple[str, ...]
    order: Tuple[Tuple[int, int], ...]
    description: str


@dataclass(frozen=True)
class Domain:
    """Operators, methods, the goal facts, and the root task."""

    operators: Mapping[str, Operator]
    methods: Mapping[str, Tuple[Method, ...]]
    goal: Tuple[Cond, ...]
    root: str

    def __post_init__(self) -> None:
        # A library with no cycles guarantees that every search over it ends.
        for task in self.methods:
            self._check_task(task, ())

    def _check_task(self, task: str, above: Tuple[str, ...]) -> None:
        if task in self.operators:
            return
        if task not in self.methods:
            raise ValueError(f"unknown subtask {task!r}")
        if task in above:
            raise ValueError(f"recursive method library at {task!r}")
        for method in self.methods[task]:
            size = len(method.subtasks)
            if not all(0 <= i < j < size for i, j in method.order):
                raise ValueError(f"bad order pairs in {method.name}")
            for sub in method.subtasks:
                self._check_task(sub, (*above, task))

    def unmet_conds(self, conds: Iterable[Cond], state: Mapping[str, Any]) -> list[str]:
        """The conditions that do not hold, as strings."""
        return [str(cond) for cond in conds if not cond.holds(state)]

    def unmet(self, name: str, state: Mapping[str, Any]) -> list[str]:
        """Why operator `name` cannot run now: preconditions, then the budget."""
        operator = self.operators[name]
        conds = list(operator.pre)
        if operator.cost > 0:
            conds.append(Cond("budget", ">=", operator.cost))
        return self.unmet_conds(conds, state)

    def apply(self, name: str, state: Mapping[str, Any]) -> State:
        """A new state with the operator's effects and cost. `state` is unchanged."""
        operator = self.operators[name]
        after = dict(state)
        after.update(operator.effects)
        if operator.cost:
            after["budget"] = after.get("budget", 0) - operator.cost
        return after

    def method_named(self, task: str, name: Optional[str]) -> Optional[Method]:
        """The method of `task` called `name`, or None if the library lacks it."""
        return next((m for m in self.methods.get(task, ()) if m.name == name), None)


def _true(*facts: str) -> Tuple[Cond, ...]:
    return tuple(Cond(fact, "==", True) for fact in facts)


def _op(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    name: str,
    pre: Tuple[Cond, ...],
    sets: str,
    cost: int,
    hours: int,
    resource: str,
    description: str,
    clears: str = "",
) -> Operator:
    effects = {sets: True, **({clears: False} if clears else {})}
    return Operator(name, pre, effects, cost, hours, resource, description)


_SEATS_120 = (Cond("headcount", "<=", 120),)
_SEATS_150 = (Cond("headcount", "<=", 150),)

_OPERATORS = (
    # name, preconditions, sets, dollars, hours, staff, description
    _op(
        "request_hall_quote",
        (),
        "hall_quote",
        0,
        1,
        "coordinator",
        "Ask Riverside Hall for a quote",
    ),
    _op(
        "book_riverside_hall",
        _true("hall_quote", "hall_available"),
        "venue_booked",
        3000,
        2,
        "coordinator",
        "Rent Riverside Hall",
    ),
    _op(
        "book_community_center",
        _true("center_available") + _SEATS_150,
        "venue_booked",
        1500,
        2,
        "coordinator",
        "Book the community center (150 seats)",
    ),
    _op(
        "reserve_auditorium",
        _SEATS_120,
        "venue_booked",
        0,
        1,
        "coordinator",
        "Reserve the agency auditorium (120 seats)",
    ),
    _op(
        "schedule_av_crew",
        _true("venue_booked"),
        "venue_ready",
        800,
        3,
        "av_crew",
        "Set up sound and screens at the venue",
    ),
    _op(
        "setup_virtual_room",
        _true("video_license"),
        "venue_ready",
        0,
        2,
        "av_crew",
        "Configure an online event room",
    ),
    _op(
        "confirm_speakers",
        (),
        "speakers_confirmed",
        0,
        4,
        "program_lead",
        "Confirm the speakers",
    ),
    _op(
        "draft_agenda",
        _true("speakers_confirmed"),
        "agenda_final",
        0,
        3,
        "program_lead",
        "Finalize the agenda",
    ),
    _op(
        "open_registration",
        (),
        "registration_open",
        0,
        2,
        "web_team",
        "Open the registration page",
    ),
    _op(
        "send_invitations",
        _true("agenda_final", "registration_open", "venue_ready"),
        "invites_sent",
        0,
        1,
        "web_team",
        "Email the invitations",
    ),
    _op(
        "close_registration",
        _true("invites_sent"),
        "attendees_registered",
        0,
        1,
        "web_team",
        "Close registration and fix the attendee list",
        clears="registration_open",
    ),
    _op(
        "order_catering",
        _true("caterer_available", "venue_booked", "attendees_registered"),
        "attendee_support",
        1400,
        2,
        "coordinator",
        "Order full catering",
    ),
    _op(
        "order_boxed_lunches",
        _true("venue_booked", "attendees_registered"),
        "attendee_support",
        900,
        1,
        "coordinator",
        "Order boxed lunches",
    ),
    _op(
        "send_access_links",
        _true("attendees_registered", "venue_ready"),
        "attendee_support",
        0,
        1,
        "web_team",
        "Email online access links",
    ),
)

_METHODS = (
    # In library order: the planner tries them top to bottom.
    Method(
        "M_in_person",
        "host_summit",
        (Cond("budget", ">=", 3000),),
        ("secure_venue", "prepare_program", "run_outreach", "arrange_catering"),
        ((0, 2), (1, 2), (2, 3), (0, 3)),
        "Meet in person",
    ),
    Method(
        "M_virtual",
        "host_summit",
        _true("video_license"),
        ("setup_virtual_room", "prepare_program", "run_outreach", "send_access_links"),
        ((0, 2), (1, 2), (2, 3)),
        "Meet online",
    ),
    Method(
        "M_auditorium",
        "secure_venue",
        _SEATS_120,
        ("reserve_auditorium", "schedule_av_crew"),
        ((0, 1),),
        "Use the free agency auditorium",
    ),
    Method(
        "M_rent_hall",
        "secure_venue",
        (Cond("budget", ">=", 3800),),
        ("request_hall_quote", "book_riverside_hall", "schedule_av_crew"),
        ((0, 1), (1, 2)),
        "Rent Riverside Hall",
    ),
    Method(
        "M_community_center",
        "secure_venue",
        _SEATS_150,
        ("book_community_center", "schedule_av_crew"),
        ((0, 1),),
        "Book the community center",
    ),
    Method(
        "M_standard_program",
        "prepare_program",
        (),
        ("confirm_speakers", "draft_agenda"),
        ((0, 1),),
        "Speakers first, then the agenda",
    ),
    Method(
        "M_invite_then_close",
        "run_outreach",
        (),
        ("open_registration", "send_invitations", "close_registration"),
        ((0, 1), (1, 2)),
        "Open, invite, close",
    ),
    Method(
        "M_full_catering",
        "arrange_catering",
        (Cond("budget", ">=", 1400),),
        ("order_catering",),
        (),
        "Full catering",
    ),
    Method(
        "M_boxed_lunch",
        "arrange_catering",
        (Cond("budget", ">=", 900),),
        ("order_boxed_lunches",),
        (),
        "Boxed lunches",
    ),
)

DOMAIN = Domain(
    operators={op.name: op for op in _OPERATORS},
    methods={
        task: tuple(m for m in _METHODS if m.task == task)
        for task in dict.fromkeys(m.task for m in _METHODS)
    },
    goal=_true(
        "venue_ready",
        "agenda_final",
        "invites_sent",
        "attendees_registered",
        "attendee_support",
    ),
    root="host_summit",
)


def initial_state() -> State:
    """A fresh copy of the starting facts: 140 attendees and $4,500."""
    state: State = {"headcount": 140, "budget": 4500}
    for fact in (
        "video_license",
        "hall_available",
        "center_available",
        "caterer_available",
    ):
        state[fact] = True
    for fact in (
        "hall_quote",
        "venue_booked",
        "venue_ready",
        "speakers_confirmed",
        "agenda_final",
        "registration_open",
        "invites_sent",
        "attendees_registered",
        "attendee_support",
    ):
        state[fact] = False
    return state


# A failure scenario: when the named step is attempted, it fails and reveals facts.
CATERER_CANCELS = {"order_catering": {"caterer_available": False}}
CENTER_CLOSED = {"book_community_center": {"center_available": False}}
