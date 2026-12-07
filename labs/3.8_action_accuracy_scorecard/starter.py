"""
Chapter 3.8 Lab: Action Accuracy Scorecard (starter)

Two prompt versions of a refund assistant resolve the same share of tickets.
You score *how* they got there: the path against a reference (TODO 1), each
parameter's value and source (TODO 2), and what happened after a call failed
(TODO 3). Everything else is provided. lab.md has the full task.

Run `python3 starter.py` for the walkthrough, `python3 test_lab.py` to check
your work. No model is needed: the trajectories are recorded.
"""

# The TODO stubs ignore their arguments until you write them.
# pylint: disable=unused-argument,unused-import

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
    """Compare the tool names called with the reference tool names.

    Return exact, in_order, any_order (booleans), precision and recall
    (rounded to 4). Failed calls count as actions.
    Empty reference: recall 1.0. Empty actual, non-empty reference:
    precision 0.0. Both empty: everything True and 1.0.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: the parameters
# ---------------------------------------------------------------------------


def check_call(  # pylint: disable=dangerous-default-value
    step: dict, ref_args: dict, evidence: dict, registry: dict = REGISTRY
) -> ParamReport:
    """Judge each parameter of one call: its name, its value, and its source.

    Unknown tool: raise ValueError("unknown tool: <name>").
    status[name]: "hallucinated_name" (not in the schema), "missing"
    (required or in ref_args, but absent), "correct" or "wrong_value"
    (in ref_args; MATCH_RULES decides how to compare), or "unscored".
    ungrounded: sorted names, in GROUNDING and the schema, whose value
    came from none of the permitted sources.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: the recovery
# ---------------------------------------------------------------------------


def recovery_counts(steps: list[dict]) -> dict:
    """Group calls into attempts at one action, then count how they ended.

    A call joins its tool's open group if that tool's previous call
    failed; otherwise it starts a group. A success closes the group.
    Return the integer counts named in COUNT_KEYS.
    """
    raise NotImplementedError("TODO 3")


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
