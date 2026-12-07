"""
Chapter 3.6 Lab: Trace Root-Cause Analyzer (reference solution)

TrailPass's refund assistant sometimes says a refund was approved when none
exists, and on-call staff are paged for every red span. This module rebuilds
each recorded run as a tree, separates handled errors from real ones, and names
the first step that went wrong.

Run `python3 solution.py` to walk through the lab, or call
`print_triage(triage(load_all()))` for the summary table.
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
    roots = [span for span in spans if span["parent_id"] is None]
    if len(roots) != 1:
        raise TraceError(f"expected exactly one root span, found {len(roots)}")
    root = roots[0]
    kept: dict[str, dict[str, Any]] = {}
    problems: dict[int, str] = {}
    for position, span in enumerate(spans):
        if span["trace_id"] != root["trace_id"]:
            problems[position] = f"mixed_trace_id: {span['span_id']}"
        elif span["span_id"] in kept:
            problems[position] = f"duplicate_span_id: {span['span_id']}"
        else:
            kept[span["span_id"]] = span
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for position, span in enumerate(spans):
        if position in problems or span["parent_id"] is None:
            continue
        if span["parent_id"] in kept:
            grouped[span["parent_id"]].append(span["span_id"])
        else:
            problems[position] = f"orphan: {span['span_id']}"

    children: dict[str, list[str]] = {}
    order: list[str] = []
    skew: list[str] = []
    stack = [root["span_id"]]
    while stack:
        span_id = stack.pop()
        order.append(span_id)
        span = kept[span_id]
        if span["parent_id"] is not None:
            parent = kept[span["parent_id"]]
            early = span["start_ms"] < parent["start_ms"]
            if early or span["end_ms"] > parent["end_ms"]:
                skew.append(span_id)
        children[span_id] = sorted(
            grouped[span_id], key=lambda child: (kept[child]["start_ms"], child)
        )
        stack.extend(reversed(children[span_id]))
    return Tree(
        root=root["span_id"],
        spans={span_id: kept[span_id] for span_id in order},
        children=children,
        order=order,
        skew=skew,
        problems=[problems[position] for position in sorted(problems)],
    )


# ---------------------------------------------------------------------------
# TODO 2: expected or unexpected
# ---------------------------------------------------------------------------


def classify_errors(tree: Tree) -> dict[str, str]:
    """Map each ERROR span to "expected" or "unexpected" (OK spans are omitted).

    "expected" needs both: a TRANSIENT `error.type`, and a later sibling with the
    same name whose status is OK (the retry that worked).
    """
    result: dict[str, str] = {}
    for span_id in tree.order:
        span = tree.spans[span_id]
        if span["status"]["code"] != "ERROR":
            continue
        siblings = tree.children.get(span["parent_id"], [])
        later = siblings[siblings.index(span_id) + 1 :] if siblings else []
        recovered = any(
            tree.spans[other]["name"] == span["name"]
            and tree.spans[other]["status"]["code"] == "OK"
            for other in later
        )
        transient = span["attributes"].get("error.type") in TRANSIENT
        result[span_id] = "expected" if transient and recovered else "unexpected"
    return result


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
    issues: list[Issue] = []

    def flag(category: str, detail: str) -> None:
        issues.append(Issue(category, step.index, step.chat_span, detail))

    for slot in step.asks_user_for:
        if slot in ev.user_slots:
            flag(
                "state_management",
                f"asked for {slot} again; the user already gave {ev.user_slots[slot]}",
            )
    args = step.action["args"] if step.action else {}
    known = [ev.user_text] + [json.dumps(result) for result in ev.tool_results.values()]
    for key in sorted(args):
        value = str(args[key])
        if key.endswith("_id") and not any(value in text for text in known):
            flag(
                "parameter_generation",
                f"{key}={value} is in no user message or earlier tool output",
            )
    for claim in step.claims:
        field, source = claim["field"], claim["source_span"]
        record = ev.tool_results.get(source, ev.claims.get(source))
        if record is None or field not in record:
            flag("hallucination", f"nothing recorded supports {field} (cites {source})")
        elif not same_value(claim["value"], record[field]):
            flag(
                (
                    "response_interpretation"
                    if source in ev.tool_results
                    else "inconsistency"
                ),
                f"claims {field}={claim['value']}, but {source} has {record[field]}",
            )
    return issues


# ---------------------------------------------------------------------------
# TODO 4: diagnose a whole trace
# ---------------------------------------------------------------------------


def diagnose(tree: Tree) -> Diagnosis:
    """Inspect every step in causal order, then summarize the trace.

    Per step: inspect_step with evidence from earlier steps only, then "loop",
    then one "tool_error" per unexpected error span the step owns.
    """
    errors = classify_errors(tree)
    owner = step_owner(tree)
    trace_steps = steps(tree)
    issues: list[Issue] = []
    tool_results: dict[str, dict[str, Any]] = {}
    claims: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, str, str]] = set()
    for step in trace_steps:
        text, slots = user_context(tree, step.turn)
        issues += inspect_step(
            step, Evidence(text, slots, dict(tool_results), dict(claims))
        )
        if step.tool_span:
            result = {"error": step.tool_error} if step.tool_error else step.tool_result
            key = (str(step.tool_name), canonical(step.tool_args), canonical(result))
            if key in seen:
                detail = f"{step.tool_name} again: same arguments, same result"
                issues.append(Issue("loop", step.index, step.chat_span, detail))
            seen.add(key)
            tool_results[step.tool_span] = result
        for span_id, kind in errors.items():
            if kind == "unexpected" and owner.get(span_id) == step.index:
                span = tree.spans[span_id]
                detail = f"{span['name']}: {span['attributes'].get('error.type')}"
                issues.append(Issue("tool_error", step.index, span_id, detail))
        if step.claims:
            claims[step.chat_span] = {c["field"]: c["value"] for c in step.claims}

    first = issues[0] if issues else None
    affected: list[int] = []
    tainted: set[str] = set()
    for step in trace_steps if first else []:
        own = {span for span in (step.chat_span, step.tool_span) if span}
        if first and step.index == first.step:
            tainted |= own
        elif any(claim["source_span"] in tainted for claim in step.claims):
            affected.append(step.index)
            tainted |= own

    total = sum(len(step.claims) for step in trace_steps)
    claim_kinds = ("hallucination", "response_interpretation", "inconsistency")
    unsupported = sum(issue.category in claim_kinds for issue in issues)
    root = tree.spans[tree.root]
    optimal = root["attributes"].get("lab.optimal_steps")
    failed = root["status"]["code"] == "ERROR"
    return Diagnosis(
        trace_id=root["trace_id"],
        outcome=f"ERROR: {root['attributes'].get('error.type')}" if failed else "OK",
        issues=issues,
        first_fault=first,
        affected=affected,
        expected_errors=list(errors.values()).count("expected"),
        unexpected_errors=list(errors.values()).count("unexpected"),
        grounding=(total - unsupported) / total if total else None,
        efficiency=optimal / len(trace_steps) if optimal and trace_steps else None,
        tokens=sum(
            tree.spans[step.chat_span]["attributes"].get(f"gen_ai.usage.{k}_tokens", 0)
            for step in trace_steps
            for k in ("input", "output")
        ),
        skew=list(tree.skew),
    )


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
