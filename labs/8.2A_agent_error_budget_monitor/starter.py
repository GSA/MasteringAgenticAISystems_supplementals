"""
Chapter 8.2A Lab: Agent Error-Budget Monitor (starter)

You are the reliability lead for PermitPal, a fictional city assistant that
answers permit-status questions and processes fee refunds. Read lab.md first.

Your job: implement the four functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. Everything else
is provided in slo_data.py (the synthetic month) and slo_tools.py (series and
reports).

Run `python3 starter.py` at any point. It prints the We Do steps and says which
TODOs are written.
"""

from __future__ import annotations

# Many names are imported only so the notebook and the tests can reach them here.
# pylint: disable=unused-import
import math  # noqa: F401  (TODO 4 can use it)
import sys
from typing import Any, Optional

from slo_data import (  # noqa: F401  (re-exported for the notebook and tests)
    BUCKET_MIN,
    CHAPTER_RULES,
    INCIDENTS,
    PLANNING_CODES,
    RANK,
    RELEASES,
    SIGNATURE_TIERS,
    SIGNATURES,
    SLI_TIERS,
    SLOS,
    TRIAGE_SAMPLE,
    WORKBOOK_RULES,
    idx,
    label,
    month_reports,
)
from slo_tools import (  # noqa: F401  (re-exported for the notebook and tests)
    Series,
    alert_status,
    budget_minutes,
    budget_remaining,
    burn_rate,
    chapter_walkthrough,
    compare_policies,
    daily_table,
    days_to_exhaustion,
    detect,
    diagnose,
    gate_month,
    llm_triage,
    month_summary,
    run_walkthrough,
    scan,
    triage_report,
)

# ---------------------------------------------------------------------------
# TODO 1: which tier did this failure come from?
# ---------------------------------------------------------------------------


def classify_tier(rec: dict) -> Optional[str]:
    """The failure tier of one log record, or None if nothing failed.

    First match wins:
    1. rec "error_code" is in PLANNING_CODES -> "planning" (a plan validator
       caught it, even if it surfaced as a 500 or drew a complaint);
    2. "http_status" is 400 or more, or "exception" is set -> "execution";
    3. "check_failed" or "complaint" is set -> "verification";
    4. otherwise None (a request that succeeded after retries is a success).
    Missing keys, None, and empty strings never raise and never match.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: burn rate over a trailing window
# ---------------------------------------------------------------------------


def window_burn_rate(
    series: Any, end: int, minutes: int, slo: float, sli: str = "availability"
) -> Optional[float]:
    """Burn rate over the `minutes` that end with bucket `end`.

    Raise ValueError unless minutes is a positive int (not a bool) multiple of
    BUCKET_MIN, and 0 < slo < 1. With n = minutes // BUCKET_MIN, return None if
    the month has fewer than n buckets up to `end` (the window is not full).
    Otherwise use series.window(end, n, sli) and burn_rate(), which also
    returns None when the window has no requests.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: multi-window, multi-burn-rate alerting
# ---------------------------------------------------------------------------


def alert_level(
    series: Any, end: int, slo: float, rules: list[dict], sli: str = "availability"
) -> str:
    """The most severe level any rule fires at bucket `end`, else "none".

    Each rule is a dict: "severity" ("page", "ticket", or "log"), "burn" (the
    threshold), "long_min", and "short_min" (None or minutes). A rule fires
    when the long-window burn rate is >= burn and, if short_min is set, the
    short-window burn rate is too. A None burn rate never fires. page beats
    ticket beats log, whatever order the rules are listed in.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4: the error-budget release gate
# ---------------------------------------------------------------------------


def release_gate(
    kind: str, budgets: dict[str, Optional[float]], alerts: dict[str, str]
) -> tuple[str, str]:
    """("SHIP" | "HOLD" | "FREEZE", reason) for one release request.

    budgets maps SLI -> share of budget left (None if unknown); alerts maps
    SLI -> "none", "log", "ticket", "page", or "no_data". Check the SLIs in
    sorted order, covering every SLI in SLOS even if a dict leaves it out.
    The first of these that applies decides:
    1. kind is not "feature" or "reliability_fix" -> raise ValueError;
    2. "reliability_fix" ->
       ("SHIP", "reliability fix: exempt from freeze and hold");
    3. any budget <= 0 -> ("FREEZE", "error budget exhausted: <sli>");
    4. any alert "page" -> ("HOLD", "page active: <sli>");
    5. any SLI whose budget is missing, None, or not a finite number, or whose
       alert is missing or not a key of RANK -> ("HOLD", "no data: <sli>");
    6. otherwise ("SHIP", "within budget"). A ticket does not block.
    """
    raise NotImplementedError("TODO 4")


def main() -> None:
    """Print We Do 1 and 2, then which TODOs are written."""
    run_walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
