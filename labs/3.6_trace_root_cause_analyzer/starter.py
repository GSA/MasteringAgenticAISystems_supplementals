"""
Chapter 3.6 Lab: Trace Root-Cause Analyzer (starter)

You support TrailPass, a fictional state-park reservation service whose refund
assistant sometimes says a refund was approved when none exists, while on-call
staff get paged for every red span. Read lab.md first.

Your job: implement the four functions marked TODO below. Keep their names and
signatures, because test_lab.py calls them directly. The types and helpers they
use are in trace_tools.py.

Run `python3 starter.py` at any point. It walks through the We Do steps, shows
which TODOs run, and prints the triage table.
"""

from __future__ import annotations

import json  # noqa: F401  (for TODO 3)
import sys
from collections import defaultdict  # noqa: F401  (for TODO 1)
from typing import Any

from trace_tools import (  # noqa: F401  (most are for the TODOs)
    TRANSIENT,
    Diagnosis,
    Evidence,
    Issue,
    Step,
    TraceError,
    Tree,
    canonical,
    describe,
    filter_spans,
    layer,
    layer_counts,
    load_all,
    load_trace,
    print_tree,
    print_triage,
    same_value,
    save_trace,
    step_owner,
    steps,
    timeline,
    triage_line,
    user_context,
    walkthrough,
)

# ---------------------------------------------------------------------------
# TODO 1: rebuild the tree
# ---------------------------------------------------------------------------


def build_tree(spans: list[dict[str, Any]]) -> Tree:
    """Turn exported spans (any order) into a Tree, without changing the input.

    Raise TraceError unless exactly one span has no parent. Leave out, and report
    in input order: "mixed_trace_id: <id>", "duplicate_span_id: <id>" (the first
    one is kept), and "orphan: <id>" (its parent is absent).
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: expected or unexpected
# ---------------------------------------------------------------------------


def classify_errors(tree: Tree) -> dict[str, str]:
    """Map each ERROR span to "expected" or "unexpected" (OK spans are omitted).

    "expected" needs both: a TRANSIENT `error.type`, and a later sibling with the
    same name whose status is OK (the retry that worked).
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: inspect one step against its evidence
# ---------------------------------------------------------------------------


def inspect_step(step: Step, ev: Evidence) -> list[Issue]:
    """The step's issues, in this order ([] means none).

    (a) state_management: it asks for a slot the user already gave.
    (b) parameter_generation: an `*_id` argument that no user message and no
        earlier tool output contains (arguments in sorted key order).
    (c) per claim: hallucination (no source, unknown source, or the source lacks
        the field); else a different value is response_interpretation for a tool
        source and inconsistency for an earlier claim.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4: diagnose a whole trace
# ---------------------------------------------------------------------------


def diagnose(tree: Tree) -> Diagnosis:
    """Inspect every step in causal order, then summarize the trace.

    Per step: inspect_step with evidence from earlier steps only, then "loop",
    then one "tool_error" per unexpected error span the step owns.
    """
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: the triage summary and the walkthrough
# ---------------------------------------------------------------------------


def triage(traces: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """One row per trace for print_triage; unfinished TODOs show as TODO."""
    rows = []
    for trace_id, spans in traces.items():
        try:
            found = diagnose(build_tree(spans))
        except NotImplementedError:
            found = None
        rows.append({"trace_id": trace_id, "spans": len(spans), "diagnosis": found})
    return rows


if __name__ == "__main__":
    walkthrough(sys.modules[__name__])
