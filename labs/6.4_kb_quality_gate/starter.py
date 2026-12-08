"""
Chapter 6.4 Lab: Knowledge-Base Quality Gate (your working file)

Tonight's snapshot for the Lakeshore County Benefits help desk merges three
sources and carries planted defects. The gate decides which documents are
indexed, which are fixed, which wait for review (quarantine), and which go back
to their owners (reject).

Fill in the three functions marked TODO. Run `python3 starter.py` to walk
through the lab, and `python3 test_lab.py` to check your work. The data is in
kb_snapshot.py and the provided helpers are in gate_helpers.py.
"""

# The TODO banners are the worklist; the default arguments are read-only.
# pylint: disable=fixme,dangerous-default-value,unused-argument,unused-import

from __future__ import annotations

import re  # noqa: F401  (for TODO 1)
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from gate_helpers import (
    ISO,
    Doc,
    Finding,
    answer,
    canonical_order,
    check_answer,
    check_required,
    compare_with,
    content_hash,
    failing_metrics,
    get_value,
    is_unreadable_fact,
    normalize_value,
    p_at_least_one,
    parse_iso,
    profile,
    run_gate_with,
    scorecard_with,
    search,
    show_answer,
    show_decisions,
    show_profile,
    show_smoke,
    show_suite,
    similarity,
    smoke_test,
    walkthrough,
)
from kb_snapshot import DOCS, NOW, POLICY

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

__all__ = [
    # yours (TODO 1 to 3)
    "check_doc",
    "cross_doc_findings",
    "decide_actions",
    # the gate
    "run_gate",
    "scorecard",
    "compare_scorecards",
    # from gate_helpers, for your code
    "ISO",
    "Finding",
    "canonical_order",
    "check_required",
    "content_hash",
    "get_value",
    "is_unreadable_fact",
    "normalize_value",
    "parse_iso",
    "similarity",
    # from gate_helpers, for the walkthrough
    "answer",
    "check_answer",
    "failing_metrics",
    "p_at_least_one",
    "profile",
    "search",
    "show_answer",
    "show_decisions",
    "show_profile",
    "show_smoke",
    "show_suite",
    "smoke_test",
]


# ---------------------------------------------------------------------------
# TODO 1: apply the rule suite to one document
# ---------------------------------------------------------------------------


def check_doc(doc: Doc, suite: List[Dict[str, Any]], now: date) -> List[Finding]:
    """Every finding for one document, sorted by (rule_id, field, message).

    Raise ValueError for an empty suite or an unknown rule kind. A value that is
    stated but cannot be read never passes. See "TODO 1" in lab.md.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: duplicates and conflicts across documents
# ---------------------------------------------------------------------------


def cross_doc_findings(docs: List[Doc], threshold: float = 0.90) -> List[Finding]:
    """U1 for duplicates, K1 for conflicting facts, sorted by (doc, rule, field).

    See "TODO 2" in lab.md.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: turn findings into one action per document
# ---------------------------------------------------------------------------


def decide_actions(
    findings: List[Finding], doc_ids: List[str], policy: Dict[str, str] = POLICY
) -> Dict[str, str]:
    """accept, accept_flagged, fix, quarantine, or reject for every doc ID.

    See "TODO 3" in lab.md.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# Provided: the gate, wired to your three functions (see gate_helpers.py)
# ---------------------------------------------------------------------------


def run_gate(docs: List[Doc] = DOCS, now: date = NOW) -> Dict[str, Any]:
    """Check, auto-fix, check across documents, then decide what gets indexed."""
    return run_gate_with(sys.modules[__name__], docs, now)


def scorecard(docs: List[Doc], now: date = NOW) -> List[Dict[str, Any]]:
    """SLA rows for a set of documents, with every check run over all of them."""
    return scorecard_with(sys.modules[__name__], docs, now)


def compare_scorecards(now: date = NOW) -> Dict[str, List[Dict[str, Any]]]:
    """Print the raw and gated scorecards side by side."""
    return compare_with(sys.modules[__name__], now)


def main() -> None:
    """Print the We Do steps, then run the gate if all three TODOs are finished."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
