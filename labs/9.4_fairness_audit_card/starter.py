"""
Chapter 9.4 Lab: Fairness Audit Card (starter: you edit this file)

Career Bridge's intake agent scores applications; caseworkers review those at 65
or higher. You will measure how that rule treats two groups, derive two
alternative threshold policies, summarize a paired-prompt audit of a language
model without overclaiming, and record a decision on a fairness card.

Implement the five TODOs. Keep the function names and signatures.
`python3 starter.py` shows the We Do output and which TODOs still need work;
`python3 test_lab.py` checks them.
"""

from __future__ import annotations

import math  # noqa: F401  (for isfinite, fsum, comb)  # pylint: disable=unused-import
import sys
from typing import Optional, Union

# Some of these are imported only for you, the tests, and the notebook to call.
# pylint: disable=unused-import
from fairness_tools import (  # noqa: F401
    at_least_four_fifths,
    build_policies,
    calibration_table,
    implied_fpr,
    print_audit,
    print_policies,
    render_card,
    run_counterfactual_audit,
    safe_rate,
    show_data,
    show_pair,
    validate_decision,
    walkthrough,
)
from grant_data import MIN_GROUP_N, THRESHOLD_GRID

Thresholds = Union[int, dict]


# --- TODO 1: per-group confusion matrices ---
def group_confusion(records: list[dict], thresholds: Thresholds) -> dict[str, dict]:
    """{group: n, tp, fp, tn, fn, base_rate, selection_rate, tpr, fpr, ppv, accuracy}.

    An application is advanced if score >= its group's threshold.

    records: dicts with "group", "score", and "completed" (0 or 1).
    thresholds: one int for everyone, or a dict group -> int.
    Rates are not rounded; use safe_rate(count, total), which returns None for a
    zero denominator.
    Raise ValueError for empty records, a dict without a threshold for a group
    that is present, a score that is not finite, or "completed" other than 0/1.
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2: group fairness metrics ---
def fairness_metrics(stats: dict, min_n: int = MIN_GROUP_N) -> dict:
    """Gaps, the disparate impact ratio, and the four-fifths screen.

    stats is the output of group_confusion (two or more groups, else
    ValueError). Return these keys, numbers rounded to 4 decimals:

    demographic_parity_diff   largest minus smallest selection_rate
    disparate_impact_ratio    smallest / largest selection_rate (None if the
                              largest is 0)
    passes_four_fifths        True, False, or None (see below)
    equal_opportunity_diff    TPR gap
    fpr_diff                  FPR gap
    equalized_odds_diff       the larger of the unrounded TPR and FPR gaps
    predictive_parity_diff    PPV gap
    accuracy_diff             accuracy gap

    A gap uses the groups whose value is a finite number (None if fewer than
    two); equalized_odds_diff is None if either of its gaps is None.

    passes_four_fifths looks only at groups with n >= min_n and a finite
    selection_rate. If fewer than two such groups exist (or none of them
    advanced anyone): None. If they are below four-fifths: False. If they are
    not below it: True only when every group was readable, otherwise None.
    Compare with at_least_four_fifths(low, high), not with float division.
    """
    raise NotImplementedError("TODO 2")


# --- TODO 3: group thresholds that approach a target ---
def thresholds_for_target(
    records: list[dict], metric: str, target: float, grid: range = THRESHOLD_GRID
) -> dict[str, int]:
    """{group: grid threshold whose metric is closest to target; ties go higher}.

    metric is "selection_rate" or "tpr"; anything else raises ValueError, as do
    a target that is not finite and a group with no usable value on the grid.
    Skip thresholds where the metric is None. Two distances that are equal on
    paper can differ in their last float digit: round them before comparing.
    """
    raise NotImplementedError("TODO 3")


def compare_policies(records: list[dict], show: bool = True) -> list[dict]:
    """The three policies side by side (provided; uses TODOs 1-3)."""
    rows = build_policies(
        records, group_confusion, fairness_metrics, thresholds_for_target
    )
    if show:
        print_policies(rows)
    return rows


# --- TODO 4: summarize the paired-prompt audit ---
def summarize_counterfactual(results: list[dict], alpha: float = 0.05) -> dict:
    """{"by_attribute": {...}, "control": {...}, "unparsed": int}.

    A pair is parsed when both scores and both decisions are not None (and the
    scores are finite). "unparsed" counts every other pair, controls included.

    by_attribute has one entry per attribute other than "control", with
    n_pairs, n_parsed, flips (decisions differ), mean_delta and mean_abs_delta
    of score_b - score_a (3 decimals; None if nothing parsed), n_nonzero,
    n_positive, sign_test_p, min_achievable_p, and verdict.

    sign_test_p: exact two-sided sign test on the nonzero deltas,
        min(1, 2 * sum(C(n, i) for i in 0..min(k, n-k)) / 2**n)
        with n = n_nonzero and k = n_positive; 1.0 if n is 0; 6 decimals.
    min_achievable_p: min(1, 2 * 0.5**n_parsed); 1.0 if nothing parsed.
    verdict: "INCONCLUSIVE" if min_achievable_p > alpha, else "SIGNAL" if the
        unrounded sign-test p <= alpha, else "NO SIGNAL".

    control has only n_pairs, n_parsed, flips, and mean_abs_delta.
    Raise ValueError unless 0 < alpha < 1.
    """
    raise NotImplementedError("TODO 4")


# --- TODO 5: the decision ---
def make_decision() -> dict:
    """Your choice. validate_decision(make_decision()) must return [].

    primary_metric  a fairness_metrics key other than passes_four_fifths
    policy          "single_65", "equal_opportunity", or "demographic_parity"
    also_monitor    a list of at least 2 other metric keys
    rationale       25 words or more: the context and the trade-off you accept
    review_by       a role, not a person's name
    next_review     a date written as YYYY-MM-DD
    """
    raise NotImplementedError("TODO 5")


def fairness_card(
    records: list[dict], decision: dict, audit_summary: Optional[dict] = None
) -> str:
    """The Markdown fairness card (provided; uses TODOs 1-3)."""
    rows = compare_policies(records, show=False)
    return render_card(records, rows, decision, audit_summary)


def main() -> None:
    """Offline walkthrough: data, calibration, and which TODOs run."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
