"""Lab 8.4 starter: a balanced release scorecard. You edit this file.

Run it as it is: `python3 starter.py` walks through the We Do steps and names
the TODOs that are not finished. The rules, the report, the ship verdict and the
summary checker are provided in scorecard_tools.py. lab.md has the full task.
"""

from __future__ import annotations

import sys

import scorecard_tools
from scorecard_tools import (
    PATTERNS,
    SCORECARD,
    Card,
    Row,
    executive_summary,
    facts_from,
    operational,
    operational_table,
    print_rules,
    segment_counts,
    show_dashboard,
    summary_problems,
    unsupported_numbers,
    verdict,
)

__all__ = [
    "PATTERNS",
    "SCORECARD",
    "Card",
    "Row",
    "executive_summary",
    "facts_from",
    "main",
    "metrics",
    "operational",
    "operational_table",
    "print_rules",
    "release_facts",
    "report",
    "satisfaction",
    "scorecard",
    "segment_counts",
    "segment_readout",
    "show_dashboard",
    "summary_problems",
    "unsupported_numbers",
    "verdict",
]

# You will also want these:
#   from scorecard_tools import SURVEY_SCALES, usable
#   from helpline_logs import SEGMENTS


# --- TODO 1 ------------------------------------------------------------------


def satisfaction(records: list[dict]) -> dict:
    """CSAT (top-2-box %), NPS and mean CES, each with its number of answers.

    Return {"csat", "nps", "ces", "n_csat", "n_nps", "n_ces"}. Skip None (no
    answer). A valid answer is a whole number on the question's scale (see
    SURVEY_SCALES); anything else raises ValueError naming the field and the
    record id. Round the metrics to 2 decimals. No answers: value None, n 0.
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2 ------------------------------------------------------------------


def scorecard(  # pylint: disable=dangerous-default-value,redefined-outer-name
    metrics: dict, targets: dict = SCORECARD, patterns: list = PATTERNS
) -> Card:
    """Score one release against the ranges and look for divergence patterns.

    One Row per target, in order. status is "NO DATA" if the value is not
    usable(metric, value), "PASS" if low <= value <= high (a None bound is open),
    else "FAIL". flags names, in order, each pattern whose conditions all hold;
    a pattern with an unusable metric does not fire. An operator other than
    < <= > >= raises ValueError.
    """
    raise NotImplementedError("TODO 2")


# --- TODO 3 ------------------------------------------------------------------


def segment_readout(base: list[dict], cand: list[dict]) -> dict:
    """Compare completion by segment, in total, and at the baseline's mix.

    Return {"segments", "base_rate", "cand_rate", "delta", "adjusted_cand_rate",
    "adjusted_delta", "reversal"}; see lab.md for each. Raise ValueError for an
    empty input, an unknown segment, or a segment found in only one input.
    """
    raise NotImplementedError("TODO 3")


# --- Provided: identical in starter.py and solution.py -----------------------


def metrics(records: list[dict]) -> dict:
    """Operational and survey metrics for one release."""
    return {**operational(records), **satisfaction(records)}


def release_facts() -> dict[str, float]:
    """Every number in the report, for the model-drafted summary."""
    return scorecard_tools.release_facts(sys.modules[__name__])


def report() -> None:
    """Print the release report."""
    scorecard_tools.print_report(sys.modules[__name__])


def main() -> None:
    """We Do 1 to 4, then the report."""
    scorecard_tools.run_lab(sys.modules[__name__])


if __name__ == "__main__":
    main()
