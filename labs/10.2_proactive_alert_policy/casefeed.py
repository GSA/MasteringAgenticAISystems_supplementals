"""
Chapter 10.2 Lab: rules, policy context, replay harness, reports, and messages.

Provided code: read it, do not edit it. Your work goes in starter.py. The
synthetic week itself is in week_data.py. No network is used, nothing sleeps, and
"sending" an alert appends it to an in-memory list.
"""

from __future__ import annotations

import heapq
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from week_data import (
    BENIGN_CONTACT_CASES,
    CALENDAR,
    CASES,
    CRITICAL_REPEAT_MIN,
    DEDUP_WINDOW_MIN,
    DIGEST_TIMES,
    ENGAGED_MIN,
    FATIGUE_CAP,
    FLYWHEEL_FLAG,
    MAX_INTERRUPTS_PER_DAY,
    OUTAGE,
    RANK,
    RESUME_MIN,
    RULES,
    SURGES,
    USERS,
    VIEWS,
    WEEK,
    T,
    events,
    label,
    sort_events,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

from labkit.errors import LabkitError  # noqa: E402  # pylint: disable=C0411,C0413

__all__ = [
    "CRITICAL_REPEAT_MIN",
    "MAX_INTERRUPTS_PER_DAY",
    "RANK",
    "RULES",
    "USERS",
    "T",
    "events",
    "label",
    "ALARM_WORDS",
    "MAX_CHARS",
    "MESSAGE_ALERTS",
    "REASON_CUES",
    "ConsentError",
    "Context",
    "Decision",
    "DeduperBase",
    "ReplayClock",
    "alert_facts",
    "build_message_prompt",
    "busy_interrupts",
    "calibrate_r1",
    "compare",
    "compare_rows",
    "compose",
    "detect",
    "digest_all",
    "draft_and_repair",
    "draft_message",
    "feed_summary",
    "interrupt_load",
    "known_urgency",
    "push_all",
    "rank_of",
    "replay",
    "route_unknown",
    "run_main",
    "send_alert",
    "show",
    "template_message",
]

Candidate = Dict[str, Any]
Entry = Dict[str, Any]
Truth = Dict[str, Dict[str, Any]]
Views = Sequence[Tuple[int, str, str]]
_SUBJECTS = {"intake_queue": "intake queue", "payments": "payments gateway"}


class ReplayClock:
    """Simulated time. It only moves forward, and nothing ever sleeps."""

    def __init__(self, start: int = 0):
        self._now = start

    def now(self) -> int:
        """The current simulated minute."""
        return self._now

    def advance_to(self, t: int) -> None:
        """Move to `t`; moving backwards is a bug and raises ValueError."""
        if t < self._now:
            raise ValueError(f"clock cannot move back: {t} < {self._now}")
        self._now = t


# ---------------------------------------------------------------- urgency
def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def known_urgency(c: Candidate) -> bool:
    """True only for a candidate whose urgency is one of the RANK words."""
    urgency = c.get("urgency")
    return isinstance(urgency, str) and urgency in RANK


def rank_of(c: Candidate) -> int:
    """RANK of the candidate's urgency, or -1 when it cannot be read."""
    return RANK[c["urgency"]] if known_urgency(c) else -1


# ---------------------------------------------------------------- detection
def _candidate(
    rule: str,
    t: int,
    expires: int,
    issue: str,
    evidence: str,
    actionable: bool,
    *,
    case: Optional[str] = None,
    user: str = "lead",
) -> Candidate:
    return {
        "t": t,
        "rule": rule,
        "user": user,
        "group": RULES[rule]["group"].format(case=case),
        "case": case,
        "expires": expires,
        "urgency": RULES[rule]["urgency"],
        "mandatory": RULES[rule]["mandatory"],
        "actionable": actionable,  # ground truth: policies must not read it
        "issue": issue,  # ground truth: policies must not read it
        "evidence": evidence,
    }


def _viewed(views: Views, uid: str, case: Optional[str], now: int) -> bool:
    return case is not None and any(
        u == uid and c == case and 0 <= now - t <= ENGAGED_MIN for t, u, c in views
    )


def _unreadable(rule: str, t: int, expires: int, evidence: str) -> Candidate:
    """A rule whose reading is broken still produces an alert, with no urgency."""
    bad = _candidate(rule, t, expires, f"unreadable-{rule}-{t}", evidence, False)
    bad["urgency"] = None  # nobody can say how bad it is
    return bad


def _ops_candidates(event: Dict[str, Any], r1_pct: float) -> List[Candidate]:
    """Threshold rules. A missing or non-finite reading is reported, not skipped."""
    t = event["t"]
    outage = OUTAGE[0] <= t <= OUTAGE[1]
    surge = next((k for k, (a, b, _) in SURGES.items() if a <= t <= b), None)
    # rule, reading, evidence text, minutes of usefulness, ground-truth issue
    checks = (
        ("R1", "queue", "queue depth {}", 60, surge or f"queue-noise-{t}"),
        (
            "R5a",
            "p95_ms",
            "payment p95 {} ms",
            30,
            "pay-Wed-latency" if outage else f"pay-blip-{t}",
        ),
        ("R5b", "err_pct", "payment errors {}%", 30, "pay-Wed-errors"),
    )
    found = []
    for rule, key, text, life, issue in checks:
        value: Any = event.get(key)
        if not _is_number(value):
            found.append(_unreadable(rule, t, t + life, text.format("unreadable")))
            continue
        if rule == "R1":
            fired = value >= round(100 * (1 + r1_pct))
        else:
            fired = value > (2000 if rule == "R5a" else 2.0)
        if fired:
            real = surge is not None if rule == "R1" else outage
            found.append(_candidate(rule, t, t + life, issue, text.format(value), real))
    return found


def _tick_candidates(t: int) -> List[Candidate]:
    """Schedule rule R2: decisions due within the next 48 hours."""
    return [
        _candidate(
            "R2",
            t,
            due,
            f"deadline-{case}",
            f"decision due {label(due)}",
            not ready,
            case=case,
            user=owner,
        )
        for case, (owner, due, ready) in sorted(CASES.items())
        if due is not None and 0 < due - t <= 2880
    ]


def _contact_candidates(
    event: Dict[str, Any], seen: Dict[str, List[int]], views: Views
) -> List[Candidate]:
    """Context rule R3: the third or later contact within 7 days."""
    t, case = event["t"], event["case"]
    seen.setdefault(case, []).append(t)
    count = sum(1 for x in seen[case] if t - x < 10080)
    if count < 3:
        return []
    owner = CASES[case][0]
    useful = case not in BENIGN_CONTACT_CASES and not _viewed(views, owner, case, t)
    return [
        _candidate(
            "R3",
            t,
            t + 240,
            f"repeat-{case}-{WEEK[(t // 1440) % 7]}",
            f"{count} contacts in 7 days",
            useful,
            case=case,
            user=owner,
        )
    ]


def _upload_candidate(event: Dict[str, Any], views: Views) -> Candidate:
    """Event rule R4: a document arrived."""
    t, case = event["t"], event["case"]
    owner = CASES[case][0]
    return _candidate(
        "R4",
        t,
        t + 4320,
        f"upload-{case}-{label(t)}",
        "document uploaded",
        not _viewed(views, owner, case, t),
        case=case,
        user=owner,
    )


def detect(evs: Sequence[Dict[str, Any]], r1_pct: float = 0.20) -> List[Candidate]:
    """Turn the event stream into candidate alerts (rules R1 to R5b)."""
    found: List[Candidate] = []
    seen: Dict[str, List[int]] = {}
    views: List[Tuple[int, str, str]] = []
    for event in sort_events(evs):
        kind = event["kind"]
        if kind == "view":
            views.append((event["t"], event["user"], event["case"]))
        elif kind == "ops":
            found += _ops_candidates(event, r1_pct)
        elif kind == "tick":
            found += _tick_candidates(event["t"])
        elif kind == "contact":
            found += _contact_candidates(event, seen, views)
        elif kind == "upload":
            found.append(_upload_candidate(event, views))
    found.sort(key=lambda c: (c["t"], -rank_of(c), c["rule"], c["case"] or ""))
    return found


# ---------------------------------------------------------------- policy tools
class Decision(NamedTuple):
    """What to do with a candidate. `until` is only used by DEFER."""

    action: str  # INTERRUPT, DEFER, DIGEST, or SUPPRESS
    reason: str
    until: Optional[int] = None


class ConsentError(Exception):
    """Data was requested that the user never agreed to share."""


class Context:
    """What a policy may know. Calendar reads are consent-checked and audited."""

    def __init__(
        self,
        users: Optional[Dict[str, Dict[str, Any]]] = None,
        views: Optional[Views] = None,
    ):
        self.users = USERS if users is None else users
        self.views = VIEWS if views is None else views
        self.audit: List[Tuple[int, str, str]] = []
        self.interrupts: Counter = Counter()  # (user, day) -> interrupts sent

    def on_shift(self, uid: str, now: int) -> bool:
        """Is the user working at `now`? Outside the shift is quiet time."""
        start, end = self.users[uid]["shift"]
        minute = now % 1440
        if start <= end:
            return start <= minute < end
        return minute >= start or minute < end  # a shift that crosses midnight

    def busy_until(self, uid: str, now: int) -> Optional[int]:
        """End of the calendar block covering `now`, or None. Needs consent."""
        if "calendar" not in self.users[uid]["scopes"]:
            raise ConsentError(f"{uid} has not granted the calendar scope")
        self.audit.append((now, uid, "calendar"))
        blocks = CALENDAR.get(uid, [])
        return next((end for start, end in blocks if start <= now < end), None)

    def viewed_recently(self, uid: str, case: Optional[str], now: int) -> bool:
        """Did the user open this case in the last 60 minutes?"""
        return _viewed(self.views, uid, case, now)

    def next_digest(self, now: int) -> int:
        """The first digest time strictly after `now`."""
        day = now // 1440
        while True:
            for hour, minute in DIGEST_TIMES:
                if T(day, hour, minute) > now:
                    return T(day, hour, minute)
            day += 1

    def interrupts_today(self, uid: str, now: int) -> int:
        """Every interrupt sent to the user on this day, critical ones included."""
        return self.interrupts[(uid, now // 1440)]


def route_unknown(
    c: Candidate, user: Dict[str, Any], now: int, ctx: Context
) -> Decision:
    """Fail-safe route for an unreadable urgency: a person still gets to see it."""
    if c["rule"] in user["opt_out"] and not c["mandatory"]:
        return Decision("SUPPRESS", "opted_out")
    expires: Any = c.get("expires")
    if _is_number(expires) and expires > ctx.next_digest(now):
        return Decision("DIGEST", "unknown_urgency")
    return Decision("INTERRUPT", "unknown_urgency")


class DeduperBase:
    """Bookkeeping for TODO 1. `last` maps a key to the last admitted candidate."""

    def __init__(self, window_min: int = DEDUP_WINDOW_MIN):
        self.window_min = window_min
        self.last: Dict[Tuple[str, ...], Candidate] = {}

    def admit(self, c: Candidate) -> bool:
        """TODO 1, written in the subclass."""
        raise NotImplementedError("TODO 1")

    def key(self, c: Candidate) -> Tuple[str, ...]:
        """(user, group). Unreadable items never share a key with readable ones."""
        base = (c["user"], c["group"])
        return base if known_urgency(c) else base + ("unreadable",)

    def window_for(self, c: Candidate, prev: Candidate) -> int:
        """Minutes in which `c` counts as a repeat of `prev`."""
        critical = c.get("urgency") == "critical" == prev.get("urgency")
        if critical or not known_urgency(c):
            return min(self.window_min, CRITICAL_REPEAT_MIN)
        return self.window_min

    def release(self, c: Candidate) -> None:
        """Forget `c`: it reached nobody, so it must not hide the next one."""
        if self.last.get(self.key(c)) == c:
            del self.last[self.key(c)]


Policy = Callable[[Candidate, Dict[str, Any], int, Context], Decision]


def push_all(*_: Any) -> Decision:
    """Baseline: interrupt for everything."""
    return Decision("INTERRUPT", "push_all")


def digest_all(*_: Any) -> Decision:
    """Baseline: put everything in the next digest."""
    return Decision("DIGEST", "digest_all")


# ---------------------------------------------------------------- replay
class _Replay:
    """One pass over the candidates. A heap holds what is due next."""

    def __init__(
        self,
        policy: Policy,
        cands: List[Candidate],
        ctx: Context,
        deduper: Optional[DeduperBase],
    ):
        self.policy, self.cands, self.ctx = policy, cands, ctx
        self.deduper = deduper
        # (time, order, index): a digest flush (0) runs before a candidate (1)
        # that is due at the same minute.
        self.heap = [(c["t"], 1, i) for i, c in enumerate(cands)]
        heapq.heapify(self.heap)
        self.queues: Dict[str, List[Tuple[int, str]]] = {}
        self.flushes: Set[int] = set()
        self.defers: Counter = Counter()
        self.log: List[Entry] = []

    def record(
        self, index: int, action: str, reason: str, at: int, **extra: Any
    ) -> None:
        """Write the one final log entry for a candidate."""
        c = self.cands[index]
        self.log.append(dict(c, action=action, reason=reason, at=at, **extra))
        reached_nobody = action in ("SUPPRESS", "EXPIRED") and reason != "duplicate"
        if self.deduper is not None and reached_nobody:
            self.deduper.release(c)

    def queue(self, index: int, reason: str, now: int) -> None:
        """Hold an item for the next digest and make sure that digest happens."""
        self.queues.setdefault(self.cands[index]["user"], []).append((index, reason))
        due = self.ctx.next_digest(now)
        if due not in self.flushes:
            self.flushes.add(due)
            heapq.heappush(self.heap, (due, 0, -1))

    def flush(self, now: int) -> None:
        """Deliver every queued item that is still useful."""
        for uid in sorted(self.queues):
            for index, reason in self.queues[uid]:
                if self.cands[index]["expires"] <= now:
                    extra = {"queued_reason": reason}
                    self.record(index, "EXPIRED", "stale_at_digest", now, **extra)
                else:
                    self.record(index, "DIGEST", reason, now)
        self.queues.clear()

    def handle(self, index: int, now: int) -> None:
        """Dedup (first arrival only), ask the policy, and carry out its answer."""
        c = self.cands[index]
        first = not self.defers[index]
        if self.deduper is not None and first and not self.deduper.admit(c):
            self.record(index, "SUPPRESS", "duplicate", now)
            return
        decision = self.policy(c, self.ctx.users[c["user"]], now, self.ctx)
        if decision.action == "DEFER":
            if decision.until is None or decision.until <= now:
                raise ValueError("DEFER needs an `until` later than now")
            self.defers[index] += 1
            if self.defers[index] < 3:
                heapq.heappush(self.heap, (decision.until, 1, index))
                return
            decision = Decision("DIGEST", "defer_cap")
        if decision.action == "INTERRUPT":
            key = (c["user"], now // 1440)
            self.ctx.interrupts[key] += 1
            nth = self.ctx.interrupts[key]
            self.record(index, "INTERRUPT", decision.reason, now, nth=nth)
        elif decision.action == "DIGEST":
            self.queue(index, decision.reason, now)
        elif decision.action == "SUPPRESS":
            self.record(index, "SUPPRESS", decision.reason, now)
        else:
            raise ValueError(f"unknown action: {decision.action!r}")

    def run(self, clock: ReplayClock) -> List[Entry]:
        """Process the heap in time order."""
        while self.heap:
            now, order, index = heapq.heappop(self.heap)
            clock.advance_to(now)
            if order == 0:
                self.flush(now)
            else:
                self.handle(index, now)
        return self.log


def _feedback(log: List[Entry]) -> None:
    """Add `useful` and `response` (the simulated user's implicit feedback)."""
    log.sort(key=lambda e: (e["at"], e["t"], -rank_of(e), e["rule"], e["case"] or ""))
    delivered: Set[str] = set()
    for entry in log:
        if entry["action"] not in ("INTERRUPT", "DIGEST"):
            entry["useful"], entry["response"] = False, None
            continue
        entry["useful"] = entry["actionable"] and entry["issue"] not in delivered
        delivered.add(entry["issue"])
        fresh = entry["action"] == "DIGEST" or entry["nth"] <= FATIGUE_CAP
        entry["response"] = "acted" if entry["useful"] and fresh else "ignored"


def _truth(cands: Sequence[Candidate], users: Dict[str, Dict[str, Any]]) -> Truth:
    truth: Truth = {}
    for c in cands:
        before = truth.get(c["issue"], {}).get("actionable", False)
        truth[c["issue"]] = {
            "actionable": before or c["actionable"],
            "consented": c["mandatory"] or c["rule"] not in users[c["user"]]["opt_out"],
            "user": c["user"],
            "rule": c["rule"],
        }
    return truth


def replay(
    policy: Policy,
    r1_pct: float = 0.20,
    deduper: Optional[DeduperBase] = None,
    clock: Optional[ReplayClock] = None,
    *,
    evs: Optional[Sequence[Dict[str, Any]]] = None,
    users: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Entry], Truth, Context]:
    """Run one policy over the week and return (log, truth, context).

    Every candidate ends up as exactly one log entry with an action
    (INTERRUPT, DIGEST, SUPPRESS, or EXPIRED), a reason, and a time `at`.
    """
    users = USERS if users is None else users
    evs = events() if evs is None else sort_events(evs)
    clock = ReplayClock() if clock is None else clock
    views = [(e["t"], e["user"], e["case"]) for e in evs if e["kind"] == "view"]
    ctx = Context(users, views)
    cands = detect(evs, r1_pct)
    log = _Replay(policy, cands, ctx, deduper).run(clock)
    _feedback(log)
    return log, _truth(cands, users), ctx


# ---------------------------------------------------------------- measures
def interrupt_load(
    log: Sequence[Entry], n_users: int = 4, n_days: int = 5
) -> Dict[str, Any]:
    """Worked metric: how often people were interrupted."""
    per_day = Counter(
        (e["user"], e["at"] // 1440) for e in log if e["action"] == "INTERRUPT"
    )
    total = sum(per_day.values())
    return {
        "interrupts": total,
        "per_user_day": round(total / (n_users * n_days), 2),
        "max_user_day": max(per_day.values(), default=0),
    }


def busy_interrupts(log: Sequence[Entry]) -> int:
    """Evaluator only: interrupts that landed in a calendar busy block."""
    return sum(
        1
        for e in log
        if e["action"] == "INTERRUPT"
        and any(a <= e["at"] < b for a, b in CALENDAR.get(e["user"], []))
    )


def calibrate_r1(pcts: Sequence[float]) -> List[Tuple[float, int, int, float, int]]:
    """Print and return how the R1 threshold trades noise against missed surges."""
    evs = events()
    rows = []
    print("threshold  fires  true  precision  surges caught (of 2)")
    for pct in pcts:
        fired = [c for c in detect(evs, pct) if c["rule"] == "R1"]
        true = sum(c["actionable"] for c in fired)
        precision = round(true / len(fired), 3) if fired else 0.0
        surges = len({c["issue"] for c in fired if c["actionable"]})
        rows.append((pct, len(fired), true, precision, surges))
        print(f"{pct:>8.0%}  {len(fired):>5}  {true:>4}  {precision:>9.3f}  {surges}")
    return rows


def feed_summary() -> None:
    """Print what is in the feed, who gets alerts, and which rules fire."""
    evs = events()
    kinds = Counter(e["kind"] for e in evs)
    print(
        f"{len(evs)} events: "
        + ", ".join(f"{kinds[k]} {k}" for k in ("ops", "contact", "upload"))
        + f", {kinds['tick']} daily ticks, {kinds['view']} case views"
    )
    print("\nPeople (shift, data scopes granted, rules muted):")
    for uid, user in USERS.items():
        start, end = user["shift"]
        print(
            f"  {uid:<4} {start // 60:02d}:00-{end // 60:02d}:00  "
            f"scopes: {', '.join(sorted(user['scopes'])) or 'none'}  "
            f"muted: {', '.join(sorted(user['opt_out'])) or 'none'}"
        )
    cands = detect(evs)
    counts = Counter(c["rule"] for c in cands)
    print(f"\n{len(cands)} candidate alerts at an R1 threshold of 20%:")
    for rule, spec in RULES.items():
        print(
            f"  {rule:<4} {counts[rule]:>2}  {spec['kind']:<9} "
            f"{spec['urgency']:<8} {spec['what']}"
        )


def show(result: Tuple[List[Entry], Truth, Context]) -> None:
    """Print the outcome of one replay."""
    log = result[0]
    actions = Counter(e["action"] for e in log)
    load = interrupt_load(log)
    print(
        f"{len(log)} candidates -> {actions['INTERRUPT']} interrupts, "
        f"{actions['DIGEST']} in digests, {actions['SUPPRESS']} suppressed, "
        f"{actions['EXPIRED']} expired unseen"
    )
    print(
        f"Interrupts per user-day: {load['per_user_day']}; "
        f"worst single day: {load['max_user_day']}"
    )
    per_day = Counter(
        (e["user"], e["at"] // 1440) for e in log if e["action"] == "INTERRUPT"
    )
    if per_day:
        (uid, day), count = per_day.most_common(1)[0]
        print(f"Busiest: {uid} on {WEEK[day % 7]} with {count} interrupts")
    lost = Counter(e["rule"] for e in log if e["action"] == "EXPIRED")
    if lost:
        print(
            "Expired before any digest, by rule: "
            + ", ".join(f"{rule} {n}" for rule, n in sorted(lost.items()))
        )


def compare_rows(impl: Any) -> List[Tuple[str, Optional[Dict[str, Any]], str]]:
    """(name, metrics or None, note) for the three baselines and your policy."""
    setups: List[Tuple[str, Callable[[], Tuple[Policy, float, Any]]]] = [
        ("naive: 1% threshold, push all", lambda: (push_all, 0.01, None)),
        ("push all (20%)", lambda: (push_all, 0.20, None)),
        ("digest only (20%)", lambda: (digest_all, 0.20, None)),
        ("your policy", lambda: (impl.decide, 0.20, impl.Deduper())),
    ]
    rows: List[Tuple[str, Optional[Dict[str, Any]], str]] = []
    for name, setup in setups:
        try:
            policy, pct, deduper = setup()
            log, truth, _ = replay(policy, pct, deduper)
            metrics = impl.score(log, truth)
        except NotImplementedError as exc:
            rows.append((name, None, f"{exc} not done"))
            continue
        metrics["busy_interrupts"] = busy_interrupts(log)
        rows.append((name, metrics, ""))
    return rows


def compare(impl: Any) -> None:
    """Print the four-policy comparison table, using impl's code."""
    rows = compare_rows(impl)
    print(
        f"{'Policy':<30}{'Intr':>5}{'/user-day':>10}{'Max':>4}{'Precis':>7}"
        f"{'Recall':>7}{'Accept':>7}{'Consent':>8}{'Busy':>5}{'Min/day':>8}  REVIEW"
    )
    for name, m, note in rows:
        if m is None:
            print(f"{name:<30}{note}")
            continue
        flagged = [r for r, v in m["ignore_rate"].items() if v >= FLYWHEEL_FLAG]
        precision, recall, acceptance = (
            "n/a" if m[k] is None else f"{m[k]:.3f}"
            for k in ("precision", "recall", "acceptance")
        )
        print(
            f"{name:<30}{m['interrupts']:>5}{m['per_user_day']:>10.2f}"
            f"{m['max_user_day']:>4}{precision:>7}{recall:>7}{acceptance:>7}"
            f"{m['consent_violations']:>8}{m['busy_interrupts']:>5}"
            f"{RESUME_MIN * m['per_user_day']:>8.0f}  {', '.join(flagged) or 'none'}"
        )
    print(
        "Consent = deliveries of a muted rule. Busy = interrupts during a calendar "
        "block.\nMin/day = interrupts per user-day x 23 minutes. REVIEW = rules "
        "ignored in 65% or more of deliveries."
    )
    scored = [(name, m) for name, m, _ in rows if m is not None]
    if scored:
        print("\nShare of deliveries ignored, by rule:")
        print(f"{'Policy':<30}" + "".join(f"{rule:>6}" for rule in RULES))
        for name, m in scored:
            cells = (
                f"{m['ignore_rate'][r]:>6.0%}" if r in m["ignore_rate"] else "     -"
                for r in RULES
            )
            print(f"{name:<30}" + "".join(cells))


# ---------------------------------------------------------------- messages
MAX_CHARS = 280
ALARM_WORDS = ("urgent", "immediately", "asap", "emergency", "critical")
REASON_CUES = ("because", "based on", "since", "due to")


def alert_facts(entry: Candidate) -> Dict[str, Any]:
    """The only facts a message may use. All are produced by rules, not callers."""
    rule = entry["rule"]
    subject = entry["case"] or _SUBJECTS[entry["group"]]
    due = label(entry["expires"])
    optout = None if entry["mandatory"] else f"Reply MUTE {rule}"
    must = [subject, entry["evidence"], due] + ([optout] if optout else [])
    return {
        "rule": rule,
        "urgency": entry["urgency"],
        "subject": subject,
        "evidence": entry["evidence"],
        "due": due,
        "action": RULES[rule]["action"],
        "data_used": RULES[rule]["data_used"],
        "optout": optout,
        "must_include": must,
    }


def _pick_alerts() -> List[Dict[str, Any]]:
    cands = detect(events())
    wanted = [
        ("R3", T(1, 9, 5), "C-104"),
        ("R1", T(1, 10), None),
        ("R5b", T(2, 13), None),
        ("R2", T(1, 8), "C-101"),
        ("R4", T(1, 9, 50), "C-107"),
    ]
    return [
        alert_facts(
            next(c for c in cands if (c["rule"], c["t"], c["case"]) == identity)
        )
        for identity in wanted
    ]


MESSAGE_ALERTS = _pick_alerts()


def build_message_prompt(alert: Dict[str, Any]) -> str:
    """The drafting prompt. It contains rule facts only, never caller text."""
    tokens = "; ".join(f'"{token}"' for token in alert["must_include"])
    if alert["urgency"] == "critical":
        tone = "Say plainly that this is critical."
    else:
        tone = (
            "Keep a calm tone and do not use the words urgent, immediately, ASAP, "
            "emergency, or critical."
        )
    return (
        "Write one plain-text notification, at most 280 characters, from an office "
        "assistant to a caseworker. Include each of these exact strings: "
        f'{tokens}. Say why you are sending it (use the word "because"), which '
        f"data you used ({alert['data_used']}), and the next step "
        f"({alert['action']}). {tone} No greeting, no sign-off, and no bracketed "
        "placeholders. Reply with the message only."
    )


def draft_message(llm: Any, alert: Dict[str, Any]) -> str:
    """One model call."""
    return str(llm.generate(build_message_prompt(alert))).strip()


def draft_and_repair(
    llm: Any,
    alert: Dict[str, Any],
    check: Callable[[str, Dict[str, Any]], List[str]],
) -> Tuple[str, List[str], int]:
    """Draft, check, and repair at most once: (text, errors, calls). 2 calls max."""
    check("", alert)  # an unfinished check stops here, before a call is spent
    text = draft_message(llm, alert)
    errors = check(text, alert)
    if not errors:
        return text, errors, 1
    repair = (
        f"{build_message_prompt(alert)}\n\nYour previous message failed these "
        f"checks: {'; '.join(errors)}.\nPrevious message: {text}\n"
        "Rewrite it so that it passes every check. Reply with the message only."
    )
    text = str(llm.generate(repair)).strip()
    return text, check(text, alert), 2


def template_message(alert: Dict[str, Any]) -> str:
    """A fixed wording that needs no model and always carries the facts."""
    prefix = "Critical: " if alert["urgency"] == "critical" else ""
    text = (
        f"{prefix}{alert['subject']}: {alert['evidence']}. Sent because a rule "
        f"fired on the {alert['data_used']}. Next step by {alert['due']}: "
        f"{alert['action']}."
    )
    return f"{text} {alert['optout']}" if alert["optout"] else text


def compose(
    llm: Any,
    alert: Dict[str, Any],
    check: Callable[[str, Dict[str, Any]], List[str]],
) -> Dict[str, Any]:
    """Choose the text to send. A model can improve it but can never block it."""
    errors = ["no_model"]
    if llm is not None:
        try:
            text, errors, _ = draft_and_repair(llm, alert, check)
        except LabkitError as exc:  # backend down, quota, timeout, budget
            errors = [f"model_unavailable: {type(exc).__name__}"]
        else:
            if not errors:
                return {"text": text, "source": "model", "errors": []}
    return {"text": template_message(alert), "source": "template", "errors": errors}


def send_alert(outbox: List[Dict[str, str]], user: str, text: str) -> None:
    """Fake delivery: append to a list. Nothing leaves this machine."""
    outbox.append({"to": user, "text": text})


# ---------------------------------------------------------------- walkthrough
def run_main(impl: Any) -> None:
    """The command-line walkthrough shared by starter.py and solution.py."""
    print("== We Do 1: meet the feed ==")
    feed_summary()
    print("\n== We Do 2: calibrate the R1 threshold ==")
    calibrate_r1([0.01, 0.05, 0.10, 0.20, 0.30, 0.40])
    print("\n== Your TODOs ==")
    sample = detect(events())[0]
    user = USERS[sample["user"]]
    probes: List[Tuple[str, Callable[[], Any]]] = [
        ("TODO 1 Deduper.admit", lambda: impl.Deduper().admit(sample)),
        ("TODO 2 decide", lambda: impl.decide(sample, user, sample["t"], Context())),
        ("TODO 3 score", lambda: impl.score([], {})),
        ("TODO 4 check_message", lambda: impl.check_message("x", MESSAGE_ALERTS[0])),
    ]
    for name, probe in probes:
        try:
            probe()
        except NotImplementedError:
            print(f"  {name}: not done yet")
        else:
            print(f"  {name}: implemented (run test_lab.py to check it)")
    print("\n== Compare policies ==")
    compare(impl)
