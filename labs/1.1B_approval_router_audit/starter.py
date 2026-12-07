"""
Chapter 1.1B Lab: Approval Router and Card Audit (starter)

You support operations at the Port Alder Water Authority, a fictional public
utility. Its operations agent runs anything above 85% confidence unattended, and
reviewers click "approve" on the rest without reading. Read lab.md first.

Your job: implement the five functions marked TODO below (TODO 1 to TODO 5). Do
not change their names or signatures, because test_lab.py calls them directly.
The provided building blocks are in lab_support.py and lab_report.py.

Run `python3 starter.py` at any point. It prints the We Do steps and shows which
TODOs are still unfinished. No model is needed.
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODOs 3 to 5: accessibility rules (see rule_contrast in lab_support.py)
# ---------------------------------------------------------------------------


def rule_img_alt(els: list[El]) -> list[Finding]:
    """TODO 3, SC 1.1.1: every img needs alt text; a chart's alt states a figure.

    No alt attribute: "fail". An img with data-kind="chart" whose alt has no
    digit: "advisory". alt="" on any other image marks it decorative and passes.
    Rule id: img-alt.
    """
    raise NotImplementedError("TODO 3")


def rule_use_of_color(els: list[El]) -> list[Finding]:
    """TODO 4, SC 1.4.1: a status is written in words, not shown by color alone.

    An element with data-status whose text does not contain that value (ignoring
    case): "fail". Rule id: use-of-color.
    """
    raise NotImplementedError("TODO 4")


def rule_status_live(els: list[El]) -> list[Finding]:
    """TODO 5, SC 4.1.3: streaming updates must reach a screen reader.

    For each element with data-agent-stream: aria-live="polite" passes, and so
    does role="status" or role="log" with no aria-live. aria-live="assertive":
    "advisory", with the word assertive in the message. Anything else, including
    aria-live="off": "fail". Rule id: status-live.
    """
    raise NotImplementedError("TODO 5")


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
