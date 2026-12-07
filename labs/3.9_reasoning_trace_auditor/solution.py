"""
Chapter 3.9 Lab: Reasoning Trace Auditor (reference solution)

RentRelief writes a step-by-step trace for every rental assistance application.
This module checks each step against what was available before it, profiles each
trace, and asks a model to judge only the steps that rules cannot check.

Run `python3 solution.py` to walk through the lab, or call
`audit(use_gold=True)` for the analyst table (no model needed).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import audit_helpers
from audit_helpers import (
    CMP,
    DIMENSIONS,
    FAILS,
    JUDGE_CRITERIA,
    JUDGE_HEADER,
    OPS,
    TESTS,
    Context,
    Ungrounded,
    check_lookup,
    generate_trace,
    is_number,
    new_context,
    outcome_accuracy,
    outcome_correct,
    render_case,
    render_steps,
    resolve,
    same_value,
    show_case,
    show_trace,
    step_signature,
)
from rent_data import JUDGE_SCHEMA

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position,wrong-import-order

__all__ = [
    "CMP", "DIMENSIONS", "FAILS", "JUDGE_CRITERIA", "JUDGE_HEADER", "JUDGE_SCHEMA",
    "OPS", "TESTS", "Context", "Ungrounded", "audit", "audit_rows", "check_lookup",
    "check_step", "check_trace", "compare_context", "generate_trace", "is_number",
    "judge_step", "labkit", "new_context", "outcome_accuracy", "outcome_correct",
    "render_case", "render_steps", "resolve", "same_value", "score_trace",
    "show_case", "show_trace", "step_signature",
]  # fmt: skip


# ---------------------------------------------------------------------------
# TODO 1: one step, given only what came before it
# ---------------------------------------------------------------------------


def check_step(step: dict, ctx: Context) -> str:  # pylint: disable=R0911
    """The intra-step label of one step (rules: lab.md, TODO 1)."""
    kind, op = step.get("kind"), str(step.get("op"))
    try:
        if kind == "lookup":
            return check_lookup(step, ctx)
        if kind == "compute":
            if op not in OPS or not isinstance(step.get("args"), list):
                return "MALFORMED"
            values = [resolve(arg, ctx) for arg in step["args"]]
            if not all(map(is_number, values)):
                return "MALFORMED"
            matches = same_value(OPS[op](values), step.get("value"))
            return "OK" if matches else "ARITH_ERROR"
        if kind == "compare":
            if op not in CMP:
                return "MALFORMED"
            held = CMP[op](resolve(step["left"], ctx), resolve(step["right"], ctx))
            matches = same_value("pass" if held else "fail", step.get("value"))
            return "OK" if matches else "INVALID_INFERENCE"
        if kind == "conclude":
            if any(test not in ctx.tests for test in TESTS):
                return "INVALID_INFERENCE"
            passed = all(same_value(ctx.tests[test], "pass") for test in TESTS)
            matches = same_value("APPROVE" if passed else "DENY", step.get("value"))
            return "OK" if matches else "INVALID_INFERENCE"
        return "UNCHECKED" if kind in ("note", "assert") else "MALFORMED"
    except Ungrounded:
        return "UNGROUNDED"
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return "MALFORMED"  # a step that cannot even be evaluated


# ---------------------------------------------------------------------------
# TODO 2: the whole trace, with accumulated context
# ---------------------------------------------------------------------------


def check_trace(
    trace: list[dict], case_facts: dict, *, with_context: bool = True
) -> list[dict]:
    """[{"id", "label"}] for every step, in order (rules: lab.md, TODO 2)."""
    if not isinstance(trace, list) or not all(isinstance(s, dict) for s in trace):
        raise TypeError("trace must be a list of step dicts")
    ctx = new_context(case_facts)
    labels = []
    for step in trace:
        if not with_context:
            ctx = new_context(case_facts)
        sid, value = str(step.get("id")), step.get("value")
        key = step["sets"] if isinstance(step.get("sets"), str) else None
        signature = step_signature(step)
        label = "MALFORMED" if sid in ctx.ids else check_step(step, ctx)
        if label not in FAILS:
            if key in ctx.sets and not same_value(ctx.sets[key], value):
                label = "CONTRADICTION"
            elif key in ctx.sets or signature in ctx.seen:
                label = "REDUNDANT"
        labels.append({"id": sid, "label": label})
        ctx.ids.add(sid)
        if "value" in step:
            ctx.steps[sid] = value
        if key:
            if step.get("kind") == "compare":
                ctx.tests[key] = value
            ctx.sets.setdefault(key, value)
        if signature is not None:
            ctx.seen.add(signature)
    return labels


# ---------------------------------------------------------------------------
# TODO 3: a profile and a verdict, not one average
# ---------------------------------------------------------------------------


def score_trace(
    trace: list[dict],
    case_facts: dict,
    labels: list[dict],
    judge: Optional[dict] = None,
) -> dict:
    """Dimension profile, process verdict, and quadrant (rules: lab.md, TODO 3)."""
    if not trace or len(labels) != len(trace):
        raise ValueError("need one label for every step of a non-empty trace")
    resolved = {"VALID": "OK", "INVALID": "UNSUPPORTED"}
    final = []
    for row in labels:
        label = row["label"]
        if label == "UNCHECKED":
            label = resolved.get((judge or {}).get(row["id"], ""), label)
        final.append({"id": row["id"], "label": label})
    names = [row["label"] for row in final]
    flawed = (  # same order as DIMENSIONS
        sum(name in FAILS for name in names),
        names.count("CONTRADICTION"),
        names.count("REDUNDANT"),
    )
    profile = {
        dim: round(1 - bad / len(names), 3) for dim, bad in zip(DIMENSIONS, flawed)
    }
    worst = min(DIMENSIONS, key=lambda dim: profile[dim])  # ties: listed order
    unchecked = names.count("UNCHECKED")
    sound: Optional[bool] = None if unchecked else True
    if any(name in FAILS or name == "CONTRADICTION" for name in names):
        sound = False
    right = outcome_correct(trace, case_facts)
    process = {True: "sound", False: "unsound", None: "unknown"}
    return {
        **profile,
        "composite_min": profile[worst],
        "bottleneck": None if profile[worst] == 1.0 else worst,
        "process_sound": sound,
        "outcome_correct": right,
        "quadrant": f"{process[sound]}+{'right' if right else 'wrong'}",
        "steps": len(names),
        "unchecked": unchecked,
        "labels": final,
    }


# ---------------------------------------------------------------------------
# TODO 4: a model judges what rules cannot
# ---------------------------------------------------------------------------


def judge_step(
    llm: Any,
    case_facts: dict,
    prior_steps: list[dict],
    step: dict,
    *,
    with_context: bool = True,
) -> dict:
    """{"verdict", "reason"} for one free-text step (rules: lab.md, TODO 4)."""
    parts = [JUDGE_HEADER]
    if with_context:
        parts.append(render_case(case_facts))
        parts.append("Earlier steps:\n" + render_steps(prior_steps))
    parts.append("Step to check:\n" + render_steps([step]))
    parts.append(JUDGE_CRITERIA)
    try:
        reply = llm.generate_json("\n\n".join(parts), JUDGE_SCHEMA, retries=0)
    except labkit.JSONError:
        return {"verdict": "QUESTIONABLE", "reason": "judge output invalid"}
    return {"verdict": reply["verdict"], "reason": reply["reason"]}


# ---------------------------------------------------------------------------
# Provided: these pass your functions to the report code in audit_helpers.py
# ---------------------------------------------------------------------------


def compare_context(llm: Any) -> None:
    """Judge step G6 with and without its context (2 model calls)."""
    audit_helpers.compare_context(sys.modules[__name__], llm)


def audit_rows(llm: Any = None, use_gold: bool = False) -> list[dict]:
    """One score_trace result per trace, for both agents."""
    return audit_helpers.audit_rows(sys.modules[__name__], llm, use_gold)


def audit(llm: Any = None, use_gold: bool = False) -> list[dict]:
    """Print the version comparison table and every step that is not OK."""
    return audit_helpers.audit(sys.modules[__name__], llm, use_gold)


if __name__ == "__main__":
    audit_helpers.walk_through(sys.modules[__name__])
