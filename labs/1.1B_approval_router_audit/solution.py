"""
Chapter 1.1B Lab: Approval Router and Card Audit (reference solution)

The Port Alder Water Authority's operations agent ran anything above 85%
confidence unattended, and reviewers clicked "approve" on the rest without
reading. This module routes each action to the right level of human control,
shrinks the review queue where a missed review can be repaired, and checks the
agent's approval cards for accessibility problems.

Run `python3 solution.py` to print the whole lab, or call `report()` for the
analyst summary. No model is needed; `try_model_card(llm)` is optional.
"""

# The TODO markers are the exercise, and some imports are re-exported for the
# notebook and the tests.
# pylint: disable=fixme,unused-import
from __future__ import annotations

from typing import Any

import lab_report
from lab_report import Rule
from lab_support import (  # noqa: F401  (re-exported for the notebook and tests)
    SEVERITY,
    STATUS_WORD,
    El,
    Finding,
    ReviewTask,
    Route,
    check_chapter_colors,
    confidence_gate,
    contrast_ratio,
    draft_card_prompt,
    extract_html,
    parse_html,
    relative_luminance,
    render_request,
    review_load,
    risk_gate,
    rule_contrast,
    rule_timing_default,
    show_queue,
)
from queue_data import POLICY, Action

# ---------------------------------------------------------------------------
# TODO 1: route one action
# ---------------------------------------------------------------------------


def route(  # pylint: disable=dangerous-default-value
    action: Action,
    policy: dict[str, Any] = POLICY,
) -> Route:
    """Combine the confidence gate, the risk gate and reversibility.

    Raise ValueError if confidence is outside [0, 1]. The automation threshold is
    0.95 for an important action (risk score of 3 or more), else 0.85. Reasons,
    in this order: moderate_confidence or low_confidence; risk_monitor or
    risk_approval; irreversible. The pattern is the most severe one any reason
    asks for, or notify when there are no reasons. Details: lab.md, TODO 1.
    """
    if not 0 <= action.confidence <= 1:
        raise ValueError(f"{action.action_id}: confidence must be between 0 and 1")
    score, factors = risk_gate(action, policy)
    level = "important" if score >= policy["important_min_risk"] else "routine"
    threshold = policy[f"auto_threshold_{level}"]
    gate = confidence_gate(action.confidence, threshold, policy["review_threshold"])
    found: list[tuple[str, str]] = []  # (reason, pattern it asks for)
    if gate == "approve":
        found.append(("moderate_confidence", "approve"))
    elif gate == "approve_detailed":
        found.append(("low_confidence", "approve_detailed"))
    if score >= policy["monitor_at"]:
        found.append(("risk_monitor", "monitor"))
    elif score >= policy["approve_at"]:
        found.append(("risk_approval", "approve"))
    if not action.reversible:
        found.append(("irreversible", "approve"))
    pattern = max((p for _, p in found), key=SEVERITY.__getitem__, default="notify")
    reasons = [reason for reason, _ in found]
    return Route(action.action_id, pattern, reasons, score, factors, threshold)


# ---------------------------------------------------------------------------
# TODO 2: plan the review queue
# ---------------------------------------------------------------------------


def plan_reviews(
    actions: list[Action],
    routes: list[Route],
    *,
    batch_min: int = 5,
    sample_size: int = 3,
    default_hours: int = 2,
) -> list[ReviewTask]:
    """Turn routed actions into reviewer decisions, most urgent first.

    Batch low-stakes items of one kind, and give a time-based default only to
    low-stakes items; everything else holds. Raise ValueError if the two lists
    do not match id for id. Details: lab.md, TODO 2.
    """
    if [a.action_id for a in actions] != [r.action_id for r in routes]:
        raise ValueError("actions and routes must list the same ids in the same order")
    tasks: list[ReviewTask] = []
    low_stakes: dict[str, list[str]] = {}
    for action, decision in zip(actions, routes):
        if decision.pattern == "notify":
            continue
        if (
            decision.pattern == "approve"
            and action.reversible
            and decision.risk_score == 0
        ):
            low_stakes.setdefault(action.kind, []).append(action.action_id)
        else:
            ids = [action.action_id]
            tasks.append(ReviewTask("single", decision.pattern, ids, [], "hold"))
    default = f"proceed_after_{default_hours}h"
    for group in low_stakes.values():
        ids = sorted(group)
        if len(ids) >= batch_min:
            sample = ids[:sample_size]
            tasks.append(ReviewTask("batch", "approve", ids, sample, default))
        else:
            tasks += [ReviewTask("single", "approve", [i], [], default) for i in ids]
    return sorted(
        tasks,
        key=lambda t: (-SEVERITY[t.pattern], t.default != "hold", t.action_ids[0]),
    )


# ---------------------------------------------------------------------------
# TODOs 3 to 5: accessibility rules (see rule_contrast in lab_support.py)
# ---------------------------------------------------------------------------


def rule_img_alt(els: list[El]) -> list[Finding]:
    """TODO 3, SC 1.1.1: every img needs alt text; a chart's alt states a figure.

    No alt attribute: "fail". An img with data-kind="chart" whose alt has no
    digit: "advisory". alt="" on any other image marks it decorative and passes.
    Rule id: img-alt.
    """
    findings = []
    for el in els:
        if el.tag != "img":
            continue
        if "alt" not in el.attrs:
            message = "image has no alt attribute"
            findings.append(Finding("img-alt", "1.1.1", "fail", el.line, message))
        elif el.attrs.get("data-kind") == "chart" and not any(
            char.isdigit() for char in el.attrs["alt"]
        ):
            message = "chart alt text states no figure: does it give the insight?"
            findings.append(Finding("img-alt", "1.1.1", "advisory", el.line, message))
    return findings


def rule_use_of_color(els: list[El]) -> list[Finding]:
    """TODO 4, SC 1.4.1: a status is written in words, not shown by color alone.

    An element with data-status whose text does not contain that value (ignoring
    case): "fail". Rule id: use-of-color.
    """
    findings = []
    for el in els:
        status = el.attrs.get("data-status")
        if status is not None and status.lower() not in el.text.lower():
            message = f'status "{status}" is not written in the text (color only)'
            findings.append(Finding("use-of-color", "1.4.1", "fail", el.line, message))
    return findings


def rule_status_live(els: list[El]) -> list[Finding]:
    """TODO 5, SC 4.1.3: streaming updates must reach a screen reader.

    For each element with data-agent-stream: aria-live="polite" passes, and so
    does role="status" or role="log" with no aria-live. aria-live="assertive":
    "advisory", with the word assertive in the message. Anything else, including
    aria-live="off": "fail". Rule id: status-live.
    """
    findings = []
    for el in els:
        if "data-agent-stream" not in el.attrs:
            continue
        live = el.attrs.get("aria-live", "").lower()
        role = el.attrs.get("role", "").lower()
        if live == "assertive":
            message = 'aria-live="assertive" interrupts the reader; use polite'
            findings.append(
                Finding("status-live", "4.1.3", "advisory", el.line, message)
            )
        elif live != "polite" and (live or role not in ("status", "log")):
            message = "streaming area has no live region: updates are not announced"
            findings.append(Finding("status-live", "4.1.3", "fail", el.line, message))
    return findings


# ---------------------------------------------------------------------------
# Provided: these pass your functions to the runners in lab_report.py
# ---------------------------------------------------------------------------

RULES: list[Rule] = [
    rule_img_alt,
    rule_use_of_color,
    rule_contrast,
    rule_status_live,
    rule_timing_default,
]


def compare_gates() -> None:
    """Compare each single gate with your combined policy."""
    lab_report.compare_gates(route)


def audit_html(
    html: str, rules: list[Rule] | None = None, *, skip_todo: bool = False
) -> list[Finding]:
    """Run rules (default: all five) on one card."""
    return lab_report.audit_html(html, RULES if rules is None else rules, skip_todo)


def audit_cards(rules: list[Rule] | None = None) -> None:
    """Print what the rules (default: all five) find on the agent's three cards."""
    lab_report.audit_cards(RULES if rules is None else rules)


def try_model_card(llm: Any, action_id: str = "A28") -> None:
    """Optional, at most two model calls: draft a card, audit it, ask for a fix."""
    lab_report.try_model_card(llm, action_id, route, RULES)


def report() -> None:
    """The analyst summary: gates, review load and card findings."""
    lab_report.report(route, plan_reviews, RULES)


def main() -> None:
    """Print the We Do steps, then the report."""
    print("The queue\n")
    show_queue()
    print("\nThe chapter's color pairs\n")
    check_chapter_colors()
    print()
    report()


if __name__ == "__main__":
    main()
