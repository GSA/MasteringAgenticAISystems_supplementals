"""
Chapter 6.4 Lab: Knowledge-Base Quality Gate (reference solution)

Tonight's snapshot for the Lakeshore County Benefits help desk merges three
sources and carries planted defects. The gate decides which documents are
indexed, which are fixed, which wait for review (quarantine), and which go back
to their owners (reject).

Run `python3 solution.py` to walk through the lab. The data is in kb_snapshot.py
and the provided helpers are in gate_helpers.py.
"""

# The TODO banners mirror starter.py; the default arguments are read-only.
# pylint: disable=fixme,dangerous-default-value

from __future__ import annotations

import re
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


def check_doc(  # pylint: disable=too-many-branches,too-many-locals
    doc: Doc, suite: List[Dict[str, Any]], now: date
) -> List[Finding]:
    """Every finding for one document, sorted by (rule_id, field, message)."""
    if not suite:
        raise ValueError("empty rule suite: nothing would be checked")
    findings: List[Finding] = []

    def add(rule: Dict[str, Any], field: str, message: str) -> None:
        findings.append(
            Finding(
                doc["id"],
                rule["id"],
                rule["dimension"],
                rule["severity"],
                field,
                message,
                rule.get("fixable", False),
            )
        )

    for rule in suite:
        kind, field = rule["kind"], rule.get("field", "")
        value = get_value(doc, field) if field else None
        if kind == "required":
            findings += check_required(doc, rule)
        elif kind == "min_words":
            if value is not None and len(value.split()) < rule["min"]:
                add(rule, field, f"{len(value.split())} words < {rule['min']}")
        elif kind == "pattern":
            if value is not None and not re.fullmatch(rule["regex"], str(value)):
                add(rule, field, f"'{value}' does not match the required format")
        elif kind == "range":
            low, high = (
                now.isoformat() if bound == "$now" else bound
                for bound in (rule["min"], rule["max"])
            )
            if is_unreadable_fact(doc, field):
                add(rule, field, "stated value cannot be read as a number")
            elif value is None or (isinstance(low, str) and not ISO.fullmatch(value)):
                continue
            elif not low <= value <= high:
                add(rule, field, f"{value} is outside [{low}, {high}]")
        elif kind == "after":
            other = get_value(doc, rule["other"])
            if value and other and ISO.fullmatch(value) and ISO.fullmatch(other):
                if value < other:
                    add(rule, field, f"{value} is before {other}")
        elif kind == "freshness":
            updated = get_value(doc, "updated")
            if updated and ISO.fullmatch(updated):
                day = parse_iso(updated)
                limits = rule["max_age_days"]
                limit = limits.get(doc.get("sensitivity"), min(limits.values()))
                if day is None:
                    add(rule, "updated", f"'{updated}' is not a real date")
                elif (now - day).days > limit:
                    add(rule, "updated", f"age {(now - day).days} days > {limit}")
            expires = get_value(doc, "expires")
            if expires is not None:
                end = parse_iso(expires)
                if end is None:
                    add(rule, "expires", f"unreadable expiry date '{expires}'")
                elif end < now:
                    add(rule, "expires", f"expired on {expires}")
        else:
            raise ValueError(f"unknown rule kind {kind!r}")
    return sorted(findings, key=lambda f: (f.rule_id, f.field, f.message))


# ---------------------------------------------------------------------------
# TODO 2: duplicates and conflicts across documents
# ---------------------------------------------------------------------------


def cross_doc_findings(docs: List[Doc], threshold: float = 0.90) -> List[Finding]:
    """U1 for duplicates, K1 for conflicting facts, sorted by (doc, rule, field)."""
    findings: List[Finding] = []
    kept: List[Doc] = []
    for doc in canonical_order(docs):
        match = next(
            (
                k
                for k in kept
                if content_hash(k) == content_hash(doc)
                or (
                    k["topic"] == doc["topic"]
                    and similarity(k["body"], doc["body"]) >= threshold
                )
            ),
            None,
        )
        if match is None:
            kept.append(doc)
            continue
        exact = content_hash(match) == content_hash(doc)
        score = 1.0 if exact else similarity(match["body"], doc["body"])
        message = (
            f"{'exact' if exact else 'fuzzy'} duplicate of {match['id']} "
            f"(similarity {score:.3f})"
        )
        findings.append(
            Finding(doc["id"], "U1", "uniqueness", "ERROR", "body", message)
        )

    for key in dict.fromkeys(key for doc in kept for key in doc["facts"]):
        holders = [d for d in kept if key in d["facts"]]
        values = {d["id"]: normalize_value(key, d["facts"][key]) for d in holders}
        winner = holders[0]["id"]  # kept is already in trust order
        losers = [i for i in values if values[i] != values[winner]]
        if not losers:
            continue
        for loser in losers:
            message = (
                f"conflicts with {winner} on {key}: "
                f"{values[loser]} vs {values[winner]}"
            )
            findings.append(
                Finding(loser, "K1", "consistency", "ERROR", f"fact:{key}", message)
            )
        message = f"won conflict on {key} against {', '.join(losers)}; confirm"
        findings.append(
            Finding(winner, "K1", "consistency", "WARNING", f"fact:{key}", message)
        )
    return sorted(findings, key=lambda f: (f.doc_id, f.rule_id, f.field))


# ---------------------------------------------------------------------------
# TODO 3: turn findings into one action per document
# ---------------------------------------------------------------------------


def decide_actions(
    findings: List[Finding], doc_ids: List[str], policy: Dict[str, str] = POLICY
) -> Dict[str, str]:
    """accept, accept_flagged, fix, quarantine, or reject for every doc ID."""
    by_doc: Dict[str, List[Finding]] = {doc_id: [] for doc_id in doc_ids}
    for finding in findings:
        if finding.doc_id not in by_doc:
            raise ValueError(f"unknown doc_id {finding.doc_id!r}")
        if finding.dimension not in policy:
            raise ValueError(f"unknown dimension {finding.dimension!r}")
        if finding.severity not in ("ERROR", "WARNING"):
            raise ValueError(f"unknown severity {finding.severity!r}")
        by_doc[finding.doc_id].append(finding)

    strength = {"quarantine": 1, "reject": 2}
    actions = {}
    for doc_id, found in by_doc.items():
        errors = [f for f in found if f.severity == "ERROR"]
        if not errors:
            actions[doc_id] = "accept_flagged" if found else "accept"
        elif all(f.fixable for f in errors):
            actions[doc_id] = "fix"
        else:
            choices = [policy[f.dimension] for f in errors if not f.fixable]
            if not set(choices) <= set(strength):
                raise ValueError(f"policy actions must be {sorted(strength)}")
            actions[doc_id] = max(choices, key=lambda action: strength[action])
    return actions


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
