"""
Chapter 9.6 Lab: Value Guard, Drift Monitor and Claim Checker (starter)

You support the Value Board of Harbor County Shared Services, a fictional county
purchasing office. Its procurement agent was tuned to cut cost, and the weekly
dashboard still looks green. Read lab.md first: it explains the scenario and
walks you through the provided functions (in harbor_tools.py).

Your job: implement the three functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
"""

# pylint: disable=unused-import,fixme,duplicate-code

from __future__ import annotations

import math  # noqa: F401  (you will need it in TODO 2)
from typing import Any

from harbor_tools import (  # noqa: F401  (re-exported: the lab's public API)
    ID_RE,
    MONEY_RE,
    NUMBER_RE,
    OVERCLAIM_PHRASES,
    PERCENT_RE,
    WEEK_RE,
    Alert,
    Decision,
    SummaryResult,
    build_alignment_record,
    build_repair_prompt,
    build_summary_prompt,
    check_drift_inputs,
    check_request,
    cost_only_choice,
    failed_norms,
    lint_spec,
    one_time_check,
    plain_words,
    print_report,
    r6,
    render_facts,
    render_record,
    sample_record,
    show_cost_only,
    show_series,
    soft_value,
    walk_through,
)

# ---------------------------------------------------------------------------
# TODO 1: the value guard
# ---------------------------------------------------------------------------


def select_supplier(request: dict, suppliers: dict, spec: dict) -> Decision:
    """Red lines first, then the soft priorities; escalate if nothing passes."""
    # Start with check_request(request, suppliers, spec).
    # Exact rules: lab.md, "TODO 1".
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: the drift monitor
# ---------------------------------------------------------------------------


def detect_drift(weeks: list[str], series: dict, rules: dict) -> list[Alert]:
    """Sudden shifts, persistent drift, and proxy-versus-value divergence."""
    # Start with check_drift_inputs(weeks, series, rules).
    # Exact rules: lab.md, "TODO 2".
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: the claim checker
# ---------------------------------------------------------------------------


def check_summary(text: str, record: dict) -> list[tuple[str, str]]:
    """Sorted (code, detail) problems; [] means every claim checked is on record."""
    # Use record["facts"] and the patterns imported above.
    # Exact rules: lab.md, "TODO 3".
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# Provided: the parts that call your functions
# ---------------------------------------------------------------------------


def run_all(requests: list[dict], suppliers: dict, spec: dict) -> list[Decision]:
    """The guard's decision for every request, in order."""
    return [select_supplier(request, suppliers, spec) for request in requests]


def draft_summary(
    llm: Any, record: dict, max_repairs: int = 2, check: bool = True
) -> SummaryResult:
    """Draft a briefing; with check=True, repair it at most max_repairs times."""
    text = llm.generate(build_summary_prompt(record)).strip()
    if not check:
        return SummaryResult(text, None, 1)
    issues = check_summary(text, record)
    calls = 1
    while issues and calls <= max_repairs:
        text = llm.generate(build_repair_prompt(record, text, issues)).strip()
        calls += 1
        issues = check_summary(text, record)
    return SummaryResult(text, issues, calls)


def report(llm: Any = None) -> None:
    """The analyst summary."""
    print_report(run_all, detect_drift, check_summary, draft_summary, llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    walk_through(select_supplier, detect_drift, check_summary, draft_summary, report)


if __name__ == "__main__":
    main()
