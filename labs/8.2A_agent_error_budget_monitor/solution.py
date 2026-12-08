"""
Chapter 8.2A Lab: Agent Error-Budget Monitor (reference solution)

You are the reliability lead for PermitPal, a fictional city assistant that
answers permit-status questions and processes fee refunds. Read lab.md first.

The four functions marked TODO classify failures, measure burn rate, decide
when to alert, and decide whether a release ships. Everything else is provided
in slo_data.py (the synthetic month) and slo_tools.py (series and reports).

Run `python3 solution.py` to see the finished reports.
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
    """The failure tier of one log record, or None if nothing failed."""
    if rec.get("error_code") in PLANNING_CODES:
        return "planning"
    if (rec.get("http_status") or 0) >= 400 or rec.get("exception"):
        return "execution"
    if rec.get("check_failed") or rec.get("complaint"):
        return "verification"
    return None


# ---------------------------------------------------------------------------
# TODO 2: burn rate over a trailing window
# ---------------------------------------------------------------------------


def window_burn_rate(
    series: Any, end: int, minutes: int, slo: float, sli: str = "availability"
) -> Optional[float]:
    """Burn rate over the `minutes` that end with bucket `end`."""
    if (
        not isinstance(minutes, int)
        or isinstance(minutes, bool)
        or minutes <= 0
        or minutes % BUCKET_MIN
    ):
        raise ValueError(f"minutes must be a positive multiple of 5: {minutes!r}")
    if not 0 < slo < 1:
        raise ValueError(f"slo must be between 0 and 1, got {slo!r}")
    n = minutes // BUCKET_MIN
    if end + 1 < n:
        return None
    bad, total = series.window(end, n, sli)
    return burn_rate(bad, total, slo)


# ---------------------------------------------------------------------------
# TODO 3: multi-window, multi-burn-rate alerting
# ---------------------------------------------------------------------------


def alert_level(
    series: Any, end: int, slo: float, rules: list[dict], sli: str = "availability"
) -> str:
    """The most severe level any rule fires at bucket `end`, else "none"."""
    best = "none"
    for rule in rules:
        long_burn = window_burn_rate(series, end, rule["long_min"], slo, sli)
        if long_burn is None or long_burn < rule["burn"]:
            continue
        if rule["short_min"] is not None:
            short_burn = window_burn_rate(series, end, rule["short_min"], slo, sli)
            if short_burn is None or short_burn < rule["burn"]:
                continue
        best = max(best, rule["severity"], key=RANK.__getitem__)
    return best


# ---------------------------------------------------------------------------
# TODO 4: the error-budget release gate
# ---------------------------------------------------------------------------


def release_gate(
    kind: str, budgets: dict[str, Optional[float]], alerts: dict[str, str]
) -> tuple[str, str]:
    """("SHIP" | "HOLD" | "FREEZE", reason) for one release request."""
    if kind not in ("feature", "reliability_fix"):
        raise ValueError(f"unknown release kind: {kind!r}")
    if kind == "reliability_fix":
        return ("SHIP", "reliability fix: exempt from freeze and hold")
    slis = sorted(set(SLOS) | set(budgets) | set(alerts))
    for sli in slis:
        left = budgets.get(sli)
        if left is not None and left <= 0:
            return ("FREEZE", f"error budget exhausted: {sli}")
    for sli in slis:
        if alerts.get(sli) == "page":
            return ("HOLD", f"page active: {sli}")
    for sli in slis:
        left = budgets.get(sli)
        if left is None or not math.isfinite(left) or alerts.get(sli) not in RANK:
            return ("HOLD", f"no data: {sli}")
    return ("SHIP", "within budget")


def main() -> None:
    """Print We Do 1 and 2, then which TODOs are written."""
    run_walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
