"""
Chapter 3.8 Lab: Action Accuracy Scorecard (reference solution)

Two prompt versions of a refund assistant resolve the same share of tickets.
This module scores *how* they got there: the path against a reference, each
parameter's value and source, and what happened after a call failed.

Run `python3 solution.py` for the walkthrough and the scorecard. No model is
needed: the trajectories are recorded.
"""

# The section headings name the TODOs of the starter.
# pylint: disable=fixme

from __future__ import annotations

from collections import Counter  # noqa: F401  (you need it in TODO 1)

from parks_data import (
    AGENT_ERRORS,
    CASES,
    GROUNDING,
    MATCH_RULES,
    REGISTRY,
    RUNS,
)
from parks_helpers import (
    COUNT_KEYS,
    ParamReport,
    Scorers,
    build_evidence,
    build_scorecard,
    choose_reference,
    find_sources,
    live_prompt,
    normalize,
    print_scorecard,
    run_live,
    show_case,
    step_utility,
    task_success,
    task_success_table,
)

__all__ = [
    "AGENT_ERRORS",
    "CASES",
    "COUNT_KEYS",
    "GROUNDING",
    "MATCH_RULES",
    "REGISTRY",
    "RUNS",
    "ParamReport",
    "build_evidence",
    "check_call",
    "find_sources",
    "live_prompt",
    "normalize",
    "pick_reference",
    "print_report",
    "recovery_counts",
    "run_live",
    "scorecard",
    "sequence_violations",
    "show_case",
    "step_utility",
    "task_success",
    "task_success_table",
    "trajectory_scores",
]

# ---------------------------------------------------------------------------
# Provided: the worked action check (We Do 3)
# ---------------------------------------------------------------------------


def sequence_violations(steps: list[dict]) -> list[str]:
    """Calls made before their prerequisite: walk the steps and keep state."""
    found = []
    eligible: dict[str, bool] = {}  # reservation_id -> latest successful check
    refunded = False
    for k, step in enumerate(steps, 1):
        tool, rid = step["tool"], str(step["args"].get("reservation_id"))
        if tool == "issue_refund" and rid not in eligible:
            found.append(
                f"step {k}: issue_refund without a prior eligibility check ({rid})"
            )
        elif tool == "issue_refund" and not eligible[rid]:
            found.append(f"step {k}: issue_refund after an ineligible result ({rid})")
        if tool == "send_confirmation" and not refunded:
            found.append(
                f"step {k}: send_confirmation before a successful issue_refund"
            )
        if step["status"] == "ok":
            if tool == "check_refund_eligibility":
                eligible[rid] = step["output"]["eligible"]
            refunded = refunded or tool == "issue_refund"
    return found


# ---------------------------------------------------------------------------
# TODO 1: the path
# ---------------------------------------------------------------------------


def trajectory_scores(actual: list[str], reference: list[str]) -> dict:
    """Compare the tool names called with the reference tool names."""
    remaining = iter(actual)  # shared, so matches must appear in order
    overlap = sum((Counter(actual) & Counter(reference)).values())
    if actual:
        precision = overlap / len(actual)
    else:
        precision = 0.0 if reference else 1.0
    recall = overlap / len(reference) if reference else 1.0
    return {
        "exact": list(actual) == list(reference),
        "in_order": all(any(a == r for a in remaining) for r in reference),
        "any_order": not Counter(reference) - Counter(actual),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


# ---------------------------------------------------------------------------
# TODO 2: the parameters
# ---------------------------------------------------------------------------


def check_call(  # pylint: disable=dangerous-default-value
    step: dict, ref_args: dict, evidence: dict, registry: dict = REGISTRY
) -> ParamReport:
    """Judge each parameter of one call: its name, its value, and its source."""
    tool, args = step["tool"], step["args"]
    if tool not in registry:
        raise ValueError(f"unknown tool: {tool}")
    schema = registry[tool]["parameters"]
    known = schema["properties"]
    status: dict[str, str] = {}
    for name, value in args.items():
        if name not in known:
            status[name] = "hallucinated_name"
        elif name not in ref_args:
            status[name] = "unscored"
        elif MATCH_RULES.get(name, "strict") == "strict":
            status[name] = "correct" if value == ref_args[name] else "wrong_value"
        else:
            same = normalize(value) == normalize(ref_args[name])
            status[name] = "correct" if same else "wrong_value"
    for name in [*schema["required"], *ref_args]:
        if name not in args:
            status[name] = "missing"
    ungrounded = sorted(
        name
        for name, value in args.items()
        if name in known
        and name in GROUNDING
        and not find_sources(value, evidence) & GROUNDING[name]
    )
    return ParamReport(status, ungrounded)


# ---------------------------------------------------------------------------
# TODO 3: the recovery
# ---------------------------------------------------------------------------


def recovery_counts(steps: list[dict]) -> dict:
    """Group calls into attempts at one action, then count how they ended."""
    groups: list[list[dict]] = []
    open_group: dict[str, list[dict]] = {}  # tool -> group that is still failing
    for step in steps:
        tool = step["tool"]
        if tool not in open_group:
            open_group[tool] = []
            groups.append(open_group[tool])
        open_group[tool].append(step)
        if step["status"] == "ok":
            del open_group[tool]
    counts = dict.fromkeys(COUNT_KEYS, 0)
    counts["groups"] = len(groups)
    for group in groups:
        if group[0]["status"] == "ok":
            counts["first_ok"] += 1
            continue
        counts["failed_first"] += 1
        if group[-1]["status"] == "ok":
            counts["recovered"] += 1
            counts["recovery_attempts"] += len(group)
        else:
            counts["abandoned"] += 1
        counts["identical_retries"] += sum(
            before["error_type"] in AGENT_ERRORS and retry["args"] == before["args"]
            for before, retry in zip(group, group[1:])
        )
    return counts


# ---------------------------------------------------------------------------
# Provided: the scorecard (uses your three functions)
# ---------------------------------------------------------------------------


def _scorers() -> Scorers:
    return Scorers(trajectory_scores, check_call, recovery_counts, sequence_violations)


def pick_reference(case: dict, tools: list[str]) -> tuple[str, list[dict], dict]:
    """The reference to score against: (label, reference steps, scores).

    The first candidate that satisfies the case's match mode wins (primary, then
    alternatives); if none does, the one with the highest recall.
    """
    return choose_reference(case, tools, trajectory_scores)


def scorecard(version: str) -> dict:
    """Every metric for one version over the ten cases, rounded to 4 places."""
    return build_scorecard(version, _scorers())


def print_report() -> None:
    """The hierarchical scorecard for both versions, then the C06 comparison."""
    print_scorecard(_scorers())


def unfinished() -> list[str]:
    """The TODOs that still raise NotImplementedError."""
    probes = (
        lambda: trajectory_scores([], []),
        lambda: check_call(RUNS["v2"]["C07"][0], {}, {}),
        lambda: recovery_counts([]),
    )
    missing = []
    for probe in probes:
        try:
            probe()
        except NotImplementedError as exc:
            missing.append(str(exc))
    return missing


def main() -> int:
    """Walk through the We Do steps, then print the scorecard or the TODO list."""
    show_case("C01")
    print()
    task_success_table()
    print("\nSequence check, v1 C10:", sequence_violations(RUNS["v1"]["C10"]))
    print()
    todo = unfinished()
    for name in todo:
        print(f"{name}: not finished yet")
    if not todo:
        print_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
