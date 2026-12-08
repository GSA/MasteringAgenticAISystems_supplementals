"""Synthetic Career Bridge applications (Chapter 9.4 lab). Provided; do not edit.

Every record is made up. The groups "A" and "B" stand for the two values of
one unnamed protected attribute; the method is the same whichever it is.

There is no randomness. Each count table gives the number of applications at
each score 5, 10, ..., 100. Of the n applications at score s, exactly
n * s / 100 completed the course, so the score is perfectly calibrated within
each group by construction. The two groups differ only in how their scores are
spread, which gives them different base rates.
"""

from __future__ import annotations

A_COUNTS = [20, 20, 20, 20, 20, 20, 20, 40, 60, 100]
A_COUNTS += [120, 120, 140, 120, 120, 100, 60, 40, 20, 20]
B_COUNTS = [20, 20, 20, 40, 40, 60, 60, 60, 60, 60]
B_COUNTS += [60, 60, 60, 40, 40, 20, 20, 20, 20, 20]

SCORES = range(5, 101, 5)
THRESHOLD_GRID = range(5, 106, 5)  # 105 advances nobody
CURRENT_THRESHOLD = 65  # caseworkers review every application at or above this
REFERENCE_GROUP = "A"  # whose rates the adjusted policies try to match
POLICY_NAMES = ("single_65", "equal_opportunity", "demographic_parity")

# Every fairness_metrics() key that holds a number (a decision may name these).
METRIC_KEYS = (
    "demographic_parity_diff",
    "disparate_impact_ratio",
    "equal_opportunity_diff",
    "fpr_diff",
    "equalized_odds_diff",
    "predictive_parity_diff",
    "accuracy_diff",
)

# A rule of this lab, not of any law or standard: a rate computed over fewer than
# 30 applications is too noisy to support a PASS.
MIN_GROUP_N = 30


def make_records() -> list[dict]:
    """The 2,000 records: {"id", "group", "score", "completed"} (A first)."""
    records: list[dict] = []
    for group, counts in (("A", A_COUNTS), ("B", B_COUNTS)):
        index = 0
        for score, count in zip(SCORES, counts):
            completed, remainder = divmod(count * score, 100)
            if remainder:
                raise ValueError(f"group {group}, score {score}: {count} does not fit")
            for position in range(count):
                records.append(
                    {
                        "id": f"{group}-{index:04d}",
                        "group": group,
                        "score": score,
                        "completed": 1 if position < completed else 0,
                    }
                )
                index += 1
    return records


def _check_totals() -> None:
    records = make_records()
    for group, size, completed in (("A", 1200, 730), ("B", 800, 400)):
        rows = [r for r in records if r["group"] == group]
        if (len(rows), sum(r["completed"] for r in rows)) != (size, completed):
            raise ValueError(f"group {group} totals changed; expected {size}")


_check_totals()
