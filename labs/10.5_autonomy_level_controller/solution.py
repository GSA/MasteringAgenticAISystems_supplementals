"""Chapter 10.5 Lab: Autonomy-Level Controller and Ledger (reference solution).

The Harbor County governance board cannot approve 1,340 agent actions a week.
It governs from above the loop: weekly audits and incidents move each agent's
autonomy level, people (and only people) loosen limits, every attempt goes in a
ledger, and the AI-drafted brief is checked against that ledger.

The four functions below are the lab. Everything else is in board_support.py and
fleet_sim.py. Run `python3 solution.py` for the whole walk-through.
"""

from __future__ import annotations

import math
import re
import sys
from typing import Any, Optional

import board_support as support
from board_support import (  # noqa: F401  pylint: disable=unused-import
    AUTHORITY,
    ID_RE,
    NUM_RE,
    ROSTER,
    Change,
    ControllerPolicy,
    Ledger,
    Recommendation,
    SeasonResult,
    build_brief_prompt,
    claim_classes,
    draft_brief,
    entry_class,
    evidence_problem,
    kill_signal,
    normalize_number,
    print_season,
    rollout_decision,
    sentences,
    show_fleet,
    show_rollout,
    weekly_facts,
)
from fleet_sim import MAX_LEVEL, WeekEvidence

# pylint: disable=fixme


# ---------------------------------------------------------------------------
# TODO 1
# ---------------------------------------------------------------------------


def audit_sample_size(population: int, max_error_rate: float, confidence: float) -> int:
    """Audits that must all pass to bound the error rate, capped at `population`."""
    if not isinstance(population, int):
        raise ValueError("population must be a whole number")
    if not (0 < max_error_rate < 1 and 0 < confidence < 1):
        raise ValueError("max_error_rate and confidence must be between 0 and 1")
    if population <= 0:
        return 0
    ratio = math.log(1 - confidence) / math.log1p(-max_error_rate)
    return min(population, math.ceil(round(ratio, 9)))


# ---------------------------------------------------------------------------
# TODO 2
# ---------------------------------------------------------------------------


def next_level(  # pylint: disable=too-many-return-statements
    current: int,
    ev: WeekEvidence,
    history: list[WeekEvidence],
    policy: ControllerPolicy = ControllerPolicy(),
) -> Recommendation:
    """Recommend hold, promote, demote, suspend or notify. First match wins."""

    def advise(
        action: str,
        to_level: int,
        reason: str,
        needs_human: bool = False,
        evidence: Optional[dict] = None,
    ) -> Recommendation:
        head = (ev.agent, ev.week, action, current, to_level, reason)
        return Recommendation(*head, needs_human, evidence or {})

    def step_down(reason: str) -> Recommendation:
        if current <= 1:
            return advise("notify", current, reason, needs_human=True)
        return advise("demote", current - 1, reason)

    if current == 0:
        return advise("hold", 0, "suspended")
    if kill_signal(ev):
        return advise("suspend", 0, "kill_switch")
    problem = evidence_problem(ev, current)
    if problem:
        return step_down(problem)
    padded = max(ev.audited, policy.min_audit_for_demote)
    if ev.audit_errors / padded > policy.demote_error_rate:
        return step_down("audit_error_rate")
    if ev.sev2 >= policy.sev2_demote_count:
        return step_down("incidents")
    if current >= policy.max_level:
        return advise("hold", current, "at_max")

    run: list[WeekEvidence] = []
    for past in reversed(history + [ev]):
        if past.level != current:
            break
        run.append(past)
    waited = {"weeks_at_level": len(run)}
    if len(run) < policy.min_dwell_weeks:
        return advise("hold", current, "dwell", evidence=waited)

    # What a promotion rests on must be this agent's unbroken, readable weeks.
    recent = run[: max(policy.evidence_window_weeks, policy.min_dwell_weeks)]
    if any(
        past.agent != ev.agent
        or past.week != ev.week - back
        or evidence_problem(past, current)
        for back, past in enumerate(recent)
    ):
        return advise("hold", current, "stale_evidence", evidence=waited)

    window = run[: policy.evidence_window_weeks]
    bound = audit_sample_size(
        sum(e.actions for e in window), policy.promote_max_error, policy.confidence
    )
    proof = {
        "weeks_at_level": len(run),
        "window_weeks": len(window),
        "pooled_audited": sum(e.audited for e in window),
        "pooled_errors": sum(e.audit_errors for e in window),
        "required": max(bound, policy.min_promote_audits),
    }
    if any(e.sev1 or e.sev2 for e in window):
        return advise("hold", current, "incident_in_window", evidence=proof)
    if proof["pooled_errors"] > 0:
        return advise("hold", current, "errors_in_window", evidence=proof)
    if proof["pooled_audited"] < proof["required"]:
        return advise("hold", current, "insufficient_evidence", evidence=proof)
    return advise("promote", current + 1, "evidence_ok", True, proof)


# ---------------------------------------------------------------------------
# TODO 3
# ---------------------------------------------------------------------------


def apply_change(  # pylint: disable=too-many-return-statements
    levels: dict,
    change: Change,
    ledger: Ledger,
    week: int,
    recommendation: Optional[Recommendation] = None,
) -> str:
    """Apply or refuse a change; record the attempt either way; return its ID."""

    def deny(message: str) -> str:
        return ledger.record(week, **vars(change), outcome=f"denied: {message}")

    action, start, end = change.action, change.from_level, change.to_level
    if change.role not in AUTHORITY.get(action, set()):
        return deny(f"role {change.role} may not {action}")
    if ROSTER.get(change.actor) != change.role:
        return deny(f"actor {change.actor} does not hold role {change.role}")
    if not str(change.rationale or "").strip():
        return deny("rationale required")
    if change.agent not in levels:
        return deny(f"unknown agent {change.agent}")
    if levels[change.agent] != start:
        return deny(f"stale (current L{levels[change.agent]})")
    legal = {
        "promote": end == start + 1 and 1 <= start < MAX_LEVEL,
        "demote": end == start - 1 and end >= 1,
        "suspend": start >= 1 and end == 0,
        "resume": start == 0 and end == 1,
    }
    if not legal[action]:
        return deny(f"invalid transition L{start}->L{end}")
    if action == "promote":
        rec = recommendation
        if rec is None or (
            (rec.action, rec.agent, rec.week, rec.from_level, rec.to_level)
            != ("promote", change.agent, week, start, end)
        ):
            return deny("no controller recommendation")
        if ledger.decided_since(change.agent, week):
            return deny("recommendation already used or overtaken")
    if action == "resume":
        review = str(change.review_id or "").strip()
        if not review:
            return deny("resume needs incident review id")
        if ledger.review_used(review):
            return deny(f"review id {review} already used")
    levels[change.agent] = end
    return ledger.record(week, **vars(change), outcome="applied")


# ---------------------------------------------------------------------------
# TODO 4
# ---------------------------------------------------------------------------


def check_brief(text: str, facts: dict) -> list[str]:
    """Problems in a drafted brief; [] means it matches the record."""
    ledger = facts["ledger"]
    issues = [
        f"unknown ledger entry {i}" for i in ID_RE.findall(text) if i not in ledger
    ]

    scrubbed = ID_RE.sub(" ", text)
    for agent in facts["agents"]:
        scrubbed = re.sub(re.escape(agent), " ", scrubbed, flags=re.IGNORECASE)
    for token in NUM_RE.findall(scrubbed):
        if normalize_number(token) not in facts["allowed_numbers"]:
            issues.append(f"unsupported number {token.rstrip(',.')}")

    for sentence in sentences(text):
        claims = claim_classes(sentence)
        if not claims:
            continue
        cited = ID_RE.findall(sentence)
        if not cited:
            issues.append(f"uncited change claim: {sentence[:60]}")
        for entry_id in cited:
            if entry_id not in ledger:
                continue
            entry = ledger[entry_id]
            if entry["agent"].lower() not in sentence.lower():
                issues.append(
                    f"{entry_id} is about {entry['agent']}, not named in this sentence"
                )
            elif entry_class(entry) not in claims:
                issues.append(
                    f"{entry_id} records {entry_class(entry)}, sentence says "
                    f"{'/'.join(sorted(claims))}"
                )

    for agent in facts["must_mention"]:
        if agent.lower() not in text.lower():
            issues.append(f"omitted: {agent} is suspended")
    return issues


# ---------------------------------------------------------------------------
# Provided: connect the machinery to the functions above
# ---------------------------------------------------------------------------


def _this_module() -> Any:
    return sys.modules[__name__]


def run_season(
    weeks: int = 12,
    mode: str = "controller",
    audits_override: Optional[dict[str, int]] = None,
    policy: Optional[ControllerPolicy] = None,
    impl: Any = None,
) -> SeasonResult:
    """Run the season with this module's functions (see board_support)."""
    return support.run_season(
        impl or _this_module(), weeks, mode, audits_override, policy
    )


def compare_policies(include_controller: bool = True) -> dict:
    """12-week totals for each way of overseeing the fleet."""
    return support.compare_policies(_this_module(), include_controller)


def brief_with_repair(
    llm: Any, facts: dict, max_rounds: int = 2, cache: Optional[bool] = None
) -> tuple[str, list[str], int]:
    """Draft, check and repair with this module's check_brief."""
    return support.brief_with_repair(llm, facts, check_brief, max_rounds, cache)


def show_brief(llm: Any, facts: dict) -> None:
    """Draft the brief and print what the checker says."""
    support.show_brief(_this_module(), llm, facts)


def todo_status() -> bool:
    """Print which TODOs are finished."""
    return support.todo_status(_this_module())


def main() -> None:
    """The whole walk-through (`python3 starter.py` or `solution.py`)."""
    support.walk_through(_this_module())


if __name__ == "__main__":
    main()
