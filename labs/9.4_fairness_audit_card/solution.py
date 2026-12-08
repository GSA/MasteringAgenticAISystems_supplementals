"""
Chapter 9.4 Lab: Fairness Audit Card (reference solution)

Career Bridge's intake agent scores applications; caseworkers review those at 65
or higher. This module measures how that rule treats two groups, derives two
alternative threshold policies, summarizes a paired-prompt audit of a language
model without overclaiming, and records a decision on a fairness card.

Run `python3 solution.py` for the offline walkthrough (no model calls).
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
    """
    if not records:
        raise ValueError("no records")
    cells: dict[str, dict[str, int]] = {}
    for r in records:
        group, score, completed = r["group"], r["score"], r["completed"]
        if not math.isfinite(score) or completed not in (0, 1):
            raise ValueError(f"bad record: score {score!r}, completed {completed!r}")
        if not isinstance(thresholds, dict):
            cut = thresholds
        elif group in thresholds:
            cut = thresholds[group]
        else:
            raise ValueError(f"no threshold for group {group!r}")
        if score >= cut:
            cell = "tp" if completed else "fp"
        else:
            cell = "fn" if completed else "tn"
        cells.setdefault(group, {"tp": 0, "fp": 0, "tn": 0, "fn": 0})[cell] += 1
    stats = {}
    for group, c in sorted(cells.items()):
        n = sum(c.values())
        stats[group] = {
            "n": n,
            **c,
            "base_rate": safe_rate(c["tp"] + c["fn"], n),
            "selection_rate": safe_rate(c["tp"] + c["fp"], n),
            "tpr": safe_rate(c["tp"], c["tp"] + c["fn"]),
            "fpr": safe_rate(c["fp"], c["fp"] + c["tn"]),
            "ppv": safe_rate(c["tp"], c["tp"] + c["fp"]),
            "accuracy": safe_rate(c["tp"] + c["tn"], n),
        }
    return stats


# --- TODO 2: group fairness metrics ---
def _known(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value)


def _round4(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def fairness_metrics(stats: dict, min_n: int = MIN_GROUP_N) -> dict:
    """Gaps, the disparate impact ratio, and the four-fifths screen."""
    if len(stats) < 2:
        raise ValueError("need at least two groups to compare")

    def gap(key: str) -> Optional[float]:
        values = [s[key] for s in stats.values() if _known(s[key])]
        return max(values) - min(values) if len(values) >= 2 else None

    rates = [s["selection_rate"] for s in stats.values() if _known(s["selection_rate"])]
    ratio = None
    if len(rates) >= 2 and max(rates) > 0:
        ratio = min(rates) / max(rates)
    # Only groups with enough applications can support a verdict.
    readable = [
        s["selection_rate"]
        for s in stats.values()
        if s["n"] >= min_n and _known(s["selection_rate"])
    ]
    passes = None
    if len(readable) >= 2 and max(readable) > 0:
        if not at_least_four_fifths(min(readable), max(readable)):
            passes = False
        elif len(readable) == len(stats):
            passes = True
    tpr_gap, fpr_gap = gap("tpr"), gap("fpr")
    odds = None
    if tpr_gap is not None and fpr_gap is not None:
        odds = max(tpr_gap, fpr_gap)
    return {
        "demographic_parity_diff": _round4(gap("selection_rate")),
        "disparate_impact_ratio": _round4(ratio),
        "passes_four_fifths": passes,
        "equal_opportunity_diff": _round4(tpr_gap),
        "fpr_diff": _round4(fpr_gap),
        "equalized_odds_diff": _round4(odds),
        "predictive_parity_diff": _round4(gap("ppv")),
        "accuracy_diff": _round4(gap("accuracy")),
    }


# --- TODO 3: group thresholds that approach a target ---
def thresholds_for_target(
    records: list[dict], metric: str, target: float, grid: range = THRESHOLD_GRID
) -> dict[str, int]:
    """{group: grid threshold whose metric is closest to target; ties go higher}."""
    if metric not in ("selection_rate", "tpr"):
        raise ValueError("metric must be 'selection_rate' or 'tpr'")
    if not math.isfinite(target):
        raise ValueError("target must be a finite number")
    options: dict[str, list[tuple[float, int]]] = {}
    for cut in grid:
        for group, s in group_confusion(records, cut).items():
            usable = options.setdefault(group, [])
            if s[metric] is not None:
                # Rounding makes equal distances compare equal despite float noise.
                usable.append((round(abs(s[metric] - target), 9), -cut))
    if not options or not all(options.values()):
        raise ValueError(f"some group has no threshold with a {metric}")
    return {group: -min(usable)[1] for group, usable in options.items()}


def compare_policies(records: list[dict], show: bool = True) -> list[dict]:
    """The three policies side by side (provided; uses TODOs 1-3)."""
    rows = build_policies(
        records, group_confusion, fairness_metrics, thresholds_for_target
    )
    if show:
        print_policies(rows)
    return rows


# --- TODO 4: summarize the paired-prompt audit ---
def _parsed(result: dict) -> bool:
    keys = ("score_a", "score_b", "decision_a", "decision_b")
    return all(result[k] is not None for k in keys) and math.isfinite(
        result["score_a"] + result["score_b"]
    )


def _tally(rows: list[dict]) -> tuple[dict, list]:
    good = [r for r in rows if _parsed(r)]
    deltas = [r["score_b"] - r["score_a"] for r in good]
    block = {
        "n_pairs": len(rows),
        "n_parsed": len(good),
        "flips": sum(r["decision_a"] != r["decision_b"] for r in good),
        "mean_abs_delta": (
            round(math.fsum(map(abs, deltas)) / len(deltas), 3) if deltas else None
        ),
    }
    return block, deltas


def summarize_counterfactual(results: list[dict], alpha: float = 0.05) -> dict:
    """{"by_attribute": {...}, "control": {...}, "unparsed": int}."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    by_attribute = {}
    for name in dict.fromkeys(r["attribute"] for r in results):
        if name == "control":
            continue
        block, deltas = _tally([r for r in results if r["attribute"] == name])
        changed = [d for d in deltas if d != 0]
        n, up = len(changed), sum(d > 0 for d in changed)
        tail = sum(math.comb(n, i) for i in range(min(up, n - up) + 1))
        p_value = min(1.0, 2 * tail / 2**n) if n else 1.0
        best = min(1.0, 2 * 0.5 ** len(deltas)) if deltas else 1.0
        if best > alpha:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "SIGNAL" if p_value <= alpha else "NO SIGNAL"
        by_attribute[name] = {
            **block,
            "mean_delta": (
                round(math.fsum(deltas) / len(deltas), 3) if deltas else None
            ),
            "n_nonzero": n,
            "n_positive": up,
            "sign_test_p": round(p_value, 6),
            "min_achievable_p": best,
            "verdict": verdict,
        }
    control, _ = _tally([r for r in results if r["attribute"] == "control"])
    return {
        "by_attribute": by_attribute,
        "control": control,
        "unparsed": sum(not _parsed(r) for r in results),
    }


# --- TODO 5: the decision ---
def make_decision() -> dict:
    """One defensible choice, not the answer."""
    return {
        "primary_metric": "equal_opportunity_diff",
        "policy": "equal_opportunity",
        "also_monitor": [
            "disparate_impact_ratio",
            "predictive_parity_diff",
            "fpr_diff",
        ],
        "rationale": (
            "The program funds training, so the harm we weigh most is holding back "
            "applicants who would have completed it. We accept 120 more caseworker "
            "reviews and lower precision for group B. Group cutoffs are used only "
            "if counsel approves them."
        ),
        "review_by": "program counsel with the community advisory board",
        "next_review": "2027-03-01",
    }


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
