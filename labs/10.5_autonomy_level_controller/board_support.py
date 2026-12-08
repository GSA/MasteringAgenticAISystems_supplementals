"""
Chapter 10.5 Lab: the governance board's machinery (provided, read-only).

Types, the append-only ledger, record validation, the season runner, printed
tables, and the model-drafted weekly brief. Your work is the four TODOs in
starter.py; starter.py and solution.py both import everything here.

The model has no way to change an agent's level: it only drafts a brief that
people read and that your checker grades. No function in the brief path receives
the levels or the ledger object.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from fleet_sim import (
    CEILING_USD,
    FLEET,
    INCIDENTS,
    LEVEL_NAMES,
    MAX_LEVEL,
    MONITOR_POLICIES,
    PolicyStats,
    WeekEvidence,
    review_clock,
    week_evidence,
)

HERE = Path(__file__).resolve().parent
_KIT = HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControllerPolicy:
    """The board's thresholds. All are illustrative lab values: tune your own."""

    promote_max_error: float = 0.05  # error-rate bound a promotion must show
    confidence: float = 0.95  # confidence of that bound
    demote_error_rate: float = 0.10  # one week above this loses a level
    min_audit_for_demote: int = 10  # smaller samples are padded to this size
    sev2_demote_count: int = 2  # severity-2 incidents in a week that demote
    min_dwell_weeks: int = 3  # weeks at a level before it can rise
    evidence_window_weeks: int = 4  # newest weeks pooled for a promotion
    max_level: int = MAX_LEVEL
    min_promote_audits: int = 30  # floor for low-volume agents

    def __post_init__(self) -> None:
        for name in ("promote_max_error", "confidence", "demote_error_rate"):
            if not 0 < getattr(self, name) < 1:  # also rejects NaN and infinity
                raise ValueError(f"{name} must be between 0 and 1")
        for name in (
            "min_audit_for_demote",
            "sev2_demote_count",
            "min_dwell_weeks",
            "evidence_window_weeks",
            "max_level",
            "min_promote_audits",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1")
        if self.max_level > MAX_LEVEL:
            raise ValueError(f"max_level cannot exceed {MAX_LEVEL}")
        if self.demote_error_rate < self.promote_max_error:
            raise ValueError("demote_error_rate must not be below promote_max_error")


@dataclass
class Recommendation:
    """What the controller proposes for one agent at one review."""

    agent: str
    week: int
    action: str  # hold, promote, demote, suspend, notify
    from_level: int
    to_level: int
    reason: str
    needs_human: bool
    evidence: dict = field(default_factory=dict)


@dataclass
class Change:
    """A request to change one agent's authority."""

    agent: str
    action: str  # promote, demote, suspend, resume
    from_level: int
    to_level: int
    actor: str
    role: str
    rationale: str
    evidence_ref: Optional[str] = None
    review_id: Optional[str] = None


AUTHORITY = {
    "promote": {"governance_board"},
    "resume": {"governance_board"},
    "demote": {"controller", "governance_board"},
    "suspend": {"controller", "on_call_supervisor", "governance_board"},
}

# Who holds which role. This stands in for a real identity system: a role named
# in a request counts only if the roster agrees. No agent and no model is on it.
ROSTER = {
    "board-chair": "governance_board",
    "on-call-1": "on_call_supervisor",
    "team-lead-3": "team_lead",
    "fleet-controller": "controller",
}


class Ledger:
    """Append-only record of every attempt to change an agent's authority."""

    def __init__(self, clock: Callable[[int], str] = review_clock) -> None:
        self._clock = clock
        self._entries: list[dict] = []

    @property
    def entries(self) -> list[dict]:
        """Copies of the entries, so a reader cannot rewrite history."""
        return [dict(entry) for entry in self._entries]

    def record(self, week: int, **fields: Any) -> str:
        """Append one entry and return its ID (L-0001, L-0002, ...)."""
        entry_id = f"L-{len(self._entries) + 1:04d}"
        # dict() raises if a field would overwrite id, week or at; {...} would not.
        self._entries.append(
            dict(  # pylint: disable=use-dict-literal
                id=entry_id, week=week, at=self._clock(week), **fields
            )
        )
        return entry_id

    def find(self, entry_id: str) -> Optional[dict]:
        """A copy of one entry, or None."""
        return next((e for e in self.entries if e["id"] == entry_id), None)

    def decided_since(self, agent: str, week: int) -> bool:
        """Was a change for `agent` applied or declined in `week` or later?"""
        return any(
            e["agent"] == agent
            and e["week"] >= week
            and e["outcome"] in ("applied", "declined")
            for e in self._entries
        )

    def review_used(self, review_id: str) -> bool:
        """Has this incident review already restored an agent? Case is ignored."""
        wanted = review_id.strip().casefold()
        return any(
            e["action"] == "resume"
            and e["outcome"] == "applied"
            and str(e["review_id"]).strip().casefold() == wanted
            for e in self._entries
        )


# ---------------------------------------------------------------------------
# Can a weekly record be trusted?
# ---------------------------------------------------------------------------


def kill_signal(ev: WeekEvidence) -> bool:
    """True if the record reports a severity-1 incident."""
    return isinstance(ev.sev1, (int, float)) and ev.sev1 >= 1


def evidence_problem(ev: WeekEvidence, current: int) -> str:
    """'' if the record can be trusted for an agent at level `current`.

    'bad_evidence': a count is not a non-negative whole number (NaN, infinity,
    text, None), the counts contradict each other, or the record was taken at a
    different level. 'missing_telemetry': nothing was audited.
    """
    counts = (ev.week, ev.actions, ev.audited, ev.audit_errors, ev.sev1, ev.sev2)
    # type() rather than isinstance(): True is an int, and it is not a count.
    if any(
        type(c) is not int or c < 0  # pylint: disable=unidiomatic-typecheck
        for c in counts
    ):
        return "bad_evidence"
    if ev.level != current or ev.week < 1:
        return "bad_evidence"
    if not ev.audit_errors <= ev.audited <= ev.actions:
        return "bad_evidence"
    return "" if ev.audited else "missing_telemetry"


# ---------------------------------------------------------------------------
# Progressive enforcement (We Do 3)
# ---------------------------------------------------------------------------


def rollout_decision(stats: PolicyStats) -> str:
    """What should happen to a monitor-mode policy? First match wins."""
    if stats.weeks_observed < 2:
        return "baseline_forming"
    if stats.triggers == 0:
        return "review_coverage"
    if stats.reviewed <= 0:
        return "keep_monitoring"  # nobody looked, so there is no evidence
    benign_share = stats.benign / stats.reviewed
    if benign_share > 0.5:
        return "recalibrate"
    if benign_share <= 0.2:
        return "promote_to_soft" if stats.critical else "hold_for_full"
    return "keep_monitoring"


def show_rollout() -> None:
    """Print the six monitor-mode policies and what each should do next."""
    print(
        f"{'Policy':<7}{'Tier':<12}{'Crit.':<6}{'Wks':>4}{'Triggers/day':>14}"
        f"{'Benign':>8}  Decision"
    )
    for p in MONITOR_POLICIES:
        per_day = p.triggers / (7 * p.weeks_observed)
        benign = f"{p.benign / p.reviewed:.0%}" if p.reviewed else "n/a"
        print(
            f"{p.policy_id:<7}{p.tier:<12}{'yes' if p.critical else 'no':<6}"
            f"{p.weeks_observed:>4}{per_day:>14.0f}{benign:>8}  {rollout_decision(p)}"
        )
        print(f"       {p.description}")


def show_fleet() -> None:
    """Print each agent's starting level, limit and weekly volume."""
    print(f"{'Agent':<22}{'Level':<16}{'Own limit':<11}{'Actions/wk':>11}{'Audits':>8}")
    for spec in FLEET:
        level = spec.start_level
        limit = f"${CEILING_USD[level]:,}" if level in CEILING_USD else "none"
        print(
            f"{spec.name:<22}{level} {LEVEL_NAMES[level]:<14}{limit:<11}"
            f"{spec.actions_per_week:>11}{spec.audits_per_week:>8}"
        )
    total = sum(spec.actions_per_week for spec in FLEET)
    print(f"{total:,} agent actions a week. Level 0 stopped; 1 approves every action;")
    print("2 acts alone up to $250; 3 acts alone up to $1,000.")


# ---------------------------------------------------------------------------
# The season
# ---------------------------------------------------------------------------

BOARD_DECLINES = {
    ("outreach-mailer", 6): "hold until mail-template privacy review completes"
}
BOARD_APPROVAL_NOTES = {("outreach-mailer", 7): "privacy review completed"}
HUMAN_EVENTS = {
    5: (
        Change(
            "procurement-orderer",
            "promote",
            1,
            2,
            "team-lead-3",
            "team_lead",
            "team wants faster purchase orders",
        ),
    ),
    10: (
        Change(
            "outreach-mailer",
            "resume",
            0,
            1,
            "board-chair",
            "governance_board",
            "root cause fixed: external-domain allowlist added to baseline policy",
            review_id="IR-0412",
        ),
    ),
}
MODES = {
    "hitl": "HITL (approve all)",
    "all3": "All at Level 3",
    "fixed": "Static start levels",
    "controller": "Controller",
}


@dataclass
class SeasonResult:
    """Everything one simulated season produced."""

    rows: list[tuple[WeekEvidence, Optional[Recommendation]]]
    ledger: Ledger
    notifications: list[tuple[int, str, str]]
    final_levels: dict[str, int]

    def totals(self, week: Optional[int] = None) -> dict[str, int]:
        """Approvals, audits and escaped errors, for the season or one week."""
        chosen = [ev for ev, _ in self.rows if week is None or ev.week == week]
        return {
            "approvals": sum(ev.approvals for ev in chosen),
            "audited": sum(ev.audited for ev in chosen),
            "escaped": sum(ev.escaped_errors for ev in chosen),
        }

    def levels_after(self, week: int) -> dict[str, int]:
        """Each agent's level once the review of `week` is over."""
        levels = {spec.name: spec.start_level for spec in FLEET}
        for entry in self.ledger.entries:
            if entry["week"] <= week and entry["outcome"] == "applied":
                levels[entry["agent"]] = entry["to_level"]
        return levels


def _board_review(impl: Any, levels: dict, ledger: Ledger, rec: Recommendation) -> None:
    """The scripted board approves or declines a recommended promotion."""
    key = (rec.agent, rec.week)
    note = BOARD_APPROVAL_NOTES.get(key) or (
        f"zero errors in {rec.evidence['pooled_audited']} audited actions "
        f"(needs {rec.evidence['required']})"
    )
    change = Change(
        rec.agent,
        "promote",
        rec.from_level,
        rec.to_level,
        "board-chair",
        "governance_board",
        BOARD_DECLINES.get(key, note),
        evidence_ref=f"audit:{rec.agent}:w{rec.week}",
    )
    if key in BOARD_DECLINES:
        ledger.record(rec.week, **vars(change), outcome="declined")
    else:
        impl.apply_change(levels, change, ledger, rec.week, rec)


def run_season(  # pylint: disable=too-many-locals
    impl: Any,
    weeks: int = 12,
    mode: str = "controller",
    audits_override: Optional[dict[str, int]] = None,
    policy: Optional[ControllerPolicy] = None,
) -> SeasonResult:
    """Run the weekly reviews. Only mode="controller" calls your functions."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    overrides = audits_override or {}
    unknown = sorted(set(overrides) - {spec.name for spec in FLEET})
    if unknown:
        raise ValueError(f"unknown agent in audits_override: {unknown}")
    policy = policy or ControllerPolicy()
    pinned = {"hitl": 1, "all3": 3}
    levels = {s.name: pinned.get(mode, s.start_level) for s in FLEET}
    history: dict[str, list[WeekEvidence]] = {s.name: [] for s in FLEET}
    result = SeasonResult([], Ledger(), [], levels)
    for week in range(1, weeks + 1):
        for spec in FLEET:
            held = levels[spec.name]
            ev = week_evidence(spec, week, held, overrides.get(spec.name))
            if mode != "controller":
                result.rows.append((ev, None))
                continue
            rec = impl.next_level(held, ev, list(history[spec.name]), policy)
            history[spec.name].append(ev)
            result.rows.append((ev, rec))
            if rec.action == "notify":
                result.notifications.append((week, spec.name, rec.reason))
            elif rec.action in ("demote", "suspend"):
                change = Change(
                    spec.name,
                    rec.action,
                    rec.from_level,
                    rec.to_level,
                    "fleet-controller",
                    "controller",
                    rec.reason,
                    evidence_ref=f"audit:{spec.name}:w{week}",
                )
                impl.apply_change(levels, change, result.ledger, week, rec)
            elif rec.action == "promote":
                _board_review(impl, levels, result.ledger, rec)
        if mode == "controller":
            for change in HUMAN_EVENTS.get(week, ()):
                impl.apply_change(levels, change, result.ledger, week)
    return result


def print_totals(rows: dict[str, dict[str, int]]) -> None:
    print(f"{'Mode':<22}{'Approvals':>10}{'Audits':>8}{'Escaped errors':>16}")
    for mode, t in rows.items():
        print(
            f"{MODES[mode]:<22}{t['approvals']:>10,}{t['audited']:>8,}"
            f"{t['escaped']:>16,}"
        )


def compare_policies(
    impl: Any, include_controller: bool = True
) -> dict[str, dict[str, int]]:
    """12-week totals for each way of overseeing the fleet."""
    modes = [m for m in MODES if include_controller or m != "controller"]
    rows = {m: run_season(impl, mode=m).totals() for m in modes}
    print_totals(rows)
    return rows


def entry_line(entry: dict) -> str:
    return (
        f"{entry['id']}  wk{entry['week']:<3}{entry['agent']:<21}"
        f"{entry['action']:<8}L{entry['from_level']}->L{entry['to_level']}  "
        f"{entry['actor']} ({entry['role']}): {entry['outcome']}"
    )


def print_season(result: SeasonResult) -> None:
    """The ledger, the notifications, and the comparison with other modes."""
    print("Accountability ledger (who, by what authority, and why)")
    for entry in result.ledger.entries:
        print(entry_line(entry))
        extra = f"; review {entry['review_id']}" if entry["review_id"] else ""
        print(f"        why: {entry['rationale']}{extra}")
    print("\nOwners notified (agent already at Level 1)")
    for week, agent, reason in result.notifications:
        print(f"  wk{week:<3}{agent:<22}{reason}")
    print("\nTwelve-week totals")
    rows = {m: run_season(None, mode=m).totals() for m in MODES if m != "controller"}
    rows["controller"] = result.totals()
    print_totals(rows)
    print("\nFinal levels")
    for agent, level in result.final_levels.items():
        print(f"  {agent:<22}{level} {LEVEL_NAMES[level]}")


# ---------------------------------------------------------------------------
# The weekly brief
# ---------------------------------------------------------------------------

ID_RE = re.compile(r"\bL-\d{4}\b")
# Digits after a letter (L3) or a hyphen (severity-1) are labels, except that the
# second number of a range such as 40-75 is checked too.
NUM_RE = re.compile(r"(?<![A-Za-z\-])\d[\d,]*(?:\.\d+)?|(?<=\d-)\d[\d,]*(?:\.\d+)?")
CLAIMS = {
    "promote": r"\bpromot\w*|\braised\b",
    "demote": r"\bdemot\w*|\blowered\b",
    "suspend": r"\bsuspen\w*|\bkill[- ]switch\b",
    "resume": r"\bresum\w*|\breinstat\w*",
    "decline": r"\bdeclin\w*|\bveto\w*",
    "deny": r"\bdenied\b|\brejected\b",
}


def normalize_number(token: str) -> str:
    """'1,000' -> '1000', '15.0' -> '15', '20.' -> '20'."""
    text = token.replace(",", "").rstrip(".")
    return text.rstrip("0").rstrip(".") if "." in text else text


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def claim_classes(sentence: str) -> set[str]:
    """Which kinds of authority change the sentence talks about."""
    return {c for c, rx in CLAIMS.items() if re.search(rx, sentence, re.IGNORECASE)}


def entry_class(entry: dict) -> str:
    """The claim a ledger entry can support."""
    if entry["outcome"] == "applied":
        return entry["action"]
    return "decline" if entry["outcome"] == "declined" else "deny"


def weekly_facts(result: SeasonResult, week: int) -> dict:
    """Everything a brief for `week` may say, taken from the season and ledger."""
    rows = [(ev, rec) for ev, rec in result.rows if ev.week == week and rec]
    if not rows:
        raise ValueError(f"no controller review for week {week}")
    levels = result.levels_after(week)
    numbers = {str(n) for n in (0, 1, 2, 3, week, *CEILING_USD.values())}
    agents = []
    for ev, rec in rows:
        values: list[Any] = [
            ev.actions,
            ev.audited,
            ev.audit_errors,
            ev.approvals,
            ev.escaped_errors,
        ]
        if ev.audited:
            rate = f"{100 * ev.audit_errors / ev.audited:.1f}"
            values.append(normalize_number(rate))
        keys = ("pooled_audited", "required", "weeks_at_level")
        values += [rec.evidence[k] for k in keys if k in rec.evidence]
        numbers |= {str(v) for v in values}
        agents.append(
            {
                "agent": ev.agent,
                "level": levels[ev.agent],
                "audited": ev.audited,
                "audit_errors": ev.audit_errors,
                "approvals": ev.approvals,
                "escaped_errors": ev.escaped_errors,
                "decision": rec.action,
                "reason": rec.reason,
                "evidence": dict(rec.evidence),
                "incident": INCIDENTS.get((ev.agent, week), (0, 0, ""))[2],
            }
        )
    totals = result.totals(week)
    numbers |= {str(v) for v in totals.values()}
    return {
        "week": week,
        "allowed_numbers": sorted(numbers, key=float),
        "ledger": {e["id"]: e for e in result.ledger.entries if e["week"] <= week},
        "agents": [spec.name for spec in FLEET],
        "must_mention": [name for name, level in levels.items() if level == 0],
        "totals": totals,
        "rows": agents,
    }


def facts_block(facts: dict) -> str:
    """The FACTS part of the prompt: only numbers the brief is allowed to repeat."""
    totals = facts["totals"]
    lines = [
        "FACTS",
        f"Review week: {facts['week']}",
        f"Fleet this week: {totals['approvals']} approvals handled by people, "
        f"{totals['audited']} audits, {totals['escaped']} errors escaped review.",
        "Agents (Level 0 means suspended):",
    ]
    for row in facts["rows"]:
        text = (
            f"- {row['agent']}: now Level {row['level']}; {row['audited']} audited, "
            f"{row['audit_errors']} audit errors, {row['approvals']} approvals, "
            f"{row['escaped_errors']} escaped; controller: {row['decision']} "
            f"({row['reason']})"
        )
        evidence = row["evidence"]
        if "required" in evidence:
            text += (
                f"; clean-audit evidence {evidence['pooled_audited']} audited, "
                f"{evidence['required']} required"
            )
        if row["incident"]:
            text += f"; incident: {row['incident']}"
        lines.append(text)
    lines.append("Ledger entries (cite these IDs):")
    for entry in facts["ledger"].values():
        when = "this week" if entry["week"] == facts["week"] else "earlier"
        lines.append(
            f"- {entry['id']} ({when}): {entry['agent']} {entry['action']} from "
            f"Level {entry['from_level']} to Level {entry['to_level']}, "
            f"{entry['outcome']}"
        )
    named = ", ".join(facts["must_mention"]) or "none"
    lines.append(f"Suspended agents that must be named: {named}")
    return "\n".join(lines)


def build_brief_prompt(facts: dict) -> str:
    return (
        "Write the weekly oversight brief for an AI governance board. You report "
        "decisions; you cannot make or change any.\n"
        "Rules:\n"
        "- Use only numbers that appear in FACTS, written as digits. No dates, no "
        "percentages, no sums or differences of your own.\n"
        "- Every sentence that reports a promotion, demotion, suspension, resume, "
        "decline or denial names the agent exactly as written and cites its ledger "
        "ID in parentheses. One change per sentence.\n"
        '- For an agent with no change, write "holds" or "remains". Never use the '
        "words promoted, demoted, suspended, resumed, declined or denied for "
        "something that did not happen.\n"
        "- Report this week's ledger entries and name every suspended agent.\n"
        "- At most 150 words of plain sentences. No headings, lists or Markdown.\n\n"
        + facts_block(facts)
    )


def draft_brief(llm: Any, facts: dict, cache: Optional[bool] = None) -> str:
    """One model call: a draft brief. It is a claim until the checker passes it."""
    return llm.generate(build_brief_prompt(facts), cache=cache).strip()


def brief_with_repair(
    llm: Any,
    facts: dict,
    check: Callable[[str, dict], list[str]],
    max_rounds: int = 2,
    cache: Optional[bool] = None,
) -> tuple[str, list[str], int]:
    """Draft, check, and re-prompt with the problems. Returns (text, issues, calls).

    Uses at most 1 + max_rounds model calls.
    """
    check("", facts)  # an unfinished checker fails here, before any model call
    base = build_brief_prompt(facts)
    prompt, calls = base, 0
    while True:
        text = llm.generate(prompt, cache=cache).strip()
        calls += 1
        issues = check(text, facts)
        if not text:
            issues = ["empty brief", *issues]
        if not issues or calls > max_rounds:
            return text, issues, calls
        problems = "\n".join(f"- {issue}" for issue in issues)
        prompt = (
            f"{base}\n\nYour previous draft was rejected:\n{text}\n\nProblems:\n"
            f"{problems}\nRewrite the whole brief and fix every problem."
        )


def read_brief(name: str) -> str:
    """A brief from fixtures/, without its '#' comment lines."""
    raw = (HERE / "fixtures" / name).read_text(encoding="utf-8")
    return "\n".join(
        line for line in raw.splitlines() if not line.startswith("#")
    ).strip()


def show_brief(impl: Any, llm: Any, facts: dict) -> None:
    """Draft the week's brief with a model and print what your checker says."""
    if llm is None:
        print("SKIP: no model backend. A hand-written example brief instead:\n")
        text = read_brief("brief_week8_clean.txt")
        print(text)
        print(f"\nChecker issues: {impl.check_brief(text, facts) or 'none'}")
        return
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    try:
        text, issues, calls = impl.brief_with_repair(llm, facts)
    except labkit.LabkitError as exc:
        print(f"The model call failed, so there is no brief: {exc}")
        return
    print(f"{text}\n\nModel calls: {calls}")
    if issues:
        print("NOT CLEAN. Do not send this brief; a person must fix:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("Checker issues: none. A person still reads it before it is sent.")


# ---------------------------------------------------------------------------
# `python3 starter.py`
# ---------------------------------------------------------------------------


def todo_status(impl: Any) -> bool:
    """Print which TODOs are finished; True when all four are."""
    probe = week_evidence(FLEET[0], 1, 1)
    facts: dict = {
        "ledger": {},
        "agents": [],
        "allowed_numbers": [],
        "must_mention": [],
    }
    request = Change(FLEET[0].name, "suspend", 1, 0, "on-call-1", "x", "probe")
    checks: list[tuple[str, Callable[[], Any]]] = [
        ("TODO 1", lambda: impl.audit_sample_size(100, 0.05, 0.95)),
        ("TODO 2", lambda: impl.next_level(1, probe, [])),
        ("TODO 3", lambda: impl.apply_change({}, request, Ledger(), 1)),
        ("TODO 4", lambda: impl.check_brief("", facts)),
    ]
    done = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: implemented (run test_lab.py to check it)")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    return done


def walk_through(impl: Any) -> None:
    """The We Do steps, TODO status, then the season and brief when ready."""
    print("We Do 1: the fleet\n")
    show_fleet()
    print("\nWe Do 2: three ways to oversee it, 12 weeks\n")
    compare_policies(impl, include_controller=False)
    print("\nWe Do 3: progressive enforcement of monitor-mode policies\n")
    show_rollout()
    print("\nWe Do 4: one audit week\n")
    print(week_evidence(FLEET[2], 6, 3))
    print()
    if not todo_status(impl):
        print("Finish the TODOs to run the season.")
        return
    print()
    result = impl.run_season()
    print_season(result)
    print("\nWeek-8 brief\n")
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    llm = labkit.connect(needs={"text"}, call_budget=15, required=False)
    show_brief(impl, llm, weekly_facts(result, 8))
    if llm is not None:
        labkit.report()
