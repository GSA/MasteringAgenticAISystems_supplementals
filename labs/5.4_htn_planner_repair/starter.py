"""
Chapter 5.4 Lab: HTN planner with plan checking and local repair (starter)

You support the events copilot at the fictional Riverbend Regional Services Agency.
Read lab.md first. Your job: implement TODO 1 `expansions`, TODO 2 `check_network`,
and TODO 3 `repair`. Keep their names and signatures: test_lab.py calls them.

`python3 starter.py` walks through We Do and lists which TODOs are finished.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Sequence

import htn_report

# Some of these names are only needed once you write the TODOs.
# pylint: disable-next=unused-import
from htn_core import (  # noqa: F401
    ExecResult,
    PlanNode,
    RepairResult,
    UnknownTask,
    leaf_paths,
    leaves,
    node_at,
    propose_plan,
    replace_at,
)
from summit_domain import Domain, State


@dataclass
class GuardResult:
    """The plan to run, where it came from, and why a proposal was rejected."""

    plan: Optional[PlanNode]
    source: str  # "llm" or "htn_fallback"
    issues: list[str]
    raw: str


def sequence(
    tasks: Sequence[str],
    state: Mapping[str, Any],
    domain: Domain,
    trace: Optional[list[str]] = None,
) -> Iterator[tuple[list[PlanNode], State]]:
    """Provided: every way to do `tasks` in order, passing the state along."""
    if not tasks:
        yield [], dict(state)
        return
    for first, after_first in expansions(tasks[0], state, domain, trace):
        for rest, after in sequence(tasks[1:], after_first, domain, trace):
            yield [first, *rest], after


def expansions(
    task: str,
    state: Mapping[str, Any],
    domain: Domain,
    trace: Optional[list[str]] = None,
) -> Iterator[tuple[PlanNode, State]]:
    """TODO 1: yield (subtree, state afterwards) for every way to do `task`.

    - An operator: if domain.unmet(task, state) is empty, yield
      (PlanNode(task), domain.apply(task, state)). Otherwise add
      "dead end <task>: <unmet>" to trace and yield nothing.
    - An abstract task: for each method in domain.methods[task], in order:
      if domain.unmet_conds(method.pre, state) is not empty, add
      "skip <task>/<method.name>: <unmet>"; otherwise add
      "try <task>/<method.name>" and yield
      (PlanNode(task, method.name, kids), after) for every (kids, after) from
      sequence(method.subtasks, state, domain, trace).
    - Anything else: raise UnknownTask(task).
    Join several unmet conditions with "; ". `trace` may be None. Never change
    `state`.
    """
    raise NotImplementedError("TODO 1")


def plan(
    domain: Domain, state: Mapping[str, Any], trace: Optional[list[str]] = None
) -> Optional[PlanNode]:
    """Provided: the first complete decomposition of the root task, or None."""
    found = expansions(domain.root, state, domain, trace)
    return next((node for node, _ in found), None)


def replan_from_root(domain: Domain, state: Mapping[str, Any]) -> Optional[PlanNode]:
    """Provided: the "start over" baseline. It ignores the work already done."""
    return plan(domain, state)


def check_network(
    node: PlanNode, domain: Domain, state: Mapping[str, Any]
) -> list[str]:
    """TODO 2: every reason this plan must not run ([] means valid).

    Walk the tree in pre-order, passing a copy of the state from step to step.
    - Leaf that is an operator: "DUPLICATE <op>" if seen before, then
      "PRECONDITION <op>: <cond>" for each item of domain.unmet(op, state).
      Apply its effects anyway.
    - Leaf naming an abstract task: "UNEXPANDED <task>".
    - Any other leaf: "NO_CAPABILITY <task>".
    - Node with children and a method name:
      "UNKNOWN_METHOD <task>/<method>" if the library lacks it. Otherwise
      "METHOD_MISMATCH <task>/<method>" if the child names differ from
      method.subtasks, then "METHOD_PRECONDITION <task>/<method>: <cond>" for
      each method condition unmet when the node is reached.
    - Node with children and method None: no library check.
    - Last, "GOAL <cond>" for each unmet goal condition, in domain.goal order.
    Never change the inputs.
    """
    raise NotImplementedError("TODO 2")


def repair(  # pylint: disable=redefined-outer-name
    plan: PlanNode, result: ExecResult, domain: Domain
) -> RepairResult:
    """TODO 3: re-decompose the lowest ancestor that leaves a valid remainder.

    Raise ValueError if result.failed_path is None. For each ancestor of the
    failed leaf, from its parent up to the root (path = failed_path[:level]):
      1. Append the ancestor's task to `tried`. If it is not in domain.methods
         (an invented name), move on.
      2. The suffix is every leaf outside the ancestor's subtree whose path
         sorts after failed_path.
      3. For each (sub, state) from expansions(task, result.state, domain), run
         the suffix from that state, step by step, without changing it.
      4. Accept the first sub for which every suffix step can run and the goal
         is met at the end: return RepairResult(replace_at(plan, path, sub),
         task, level, leaves(sub), tried).
    If no ancestor works, return RepairResult(None, None, None, [], tried).
    """
    raise NotImplementedError("TODO 3")


def guarded_plan(
    llm: Any, domain: Domain, state: Mapping[str, Any], mode: str, cache: bool = False
) -> GuardResult:
    """Provided: use the model's plan only if it checks clean (one call)."""
    node, raw, error = propose_plan(llm, domain, state, mode, cache)
    if node is None:
        issues = [f"UNPARSEABLE {error}"]
    else:
        issues = check_network(node, domain, state)
    if not issues:
        return GuardResult(node, "llm", [], raw)
    return GuardResult(plan(domain, state), "htn_fallback", issues, raw)


def compare_proposals(llm: Any, n: int = 2) -> list:
    """Provided: n library and n free proposals through your checker (2n calls)."""
    return htn_report.compare_proposals(sys.modules[__name__], llm, n)


def compare_from_fixture() -> list:
    """Provided: the same table for the saved example replies (no calls)."""
    return htn_report.compare_from_fixture(sys.modules[__name__])


def repair_demo() -> list[dict]:
    """Provided: local repair against a global replan (no calls)."""
    return htn_report.repair_demo(sys.modules[__name__])


def main() -> None:
    """Provided: the We Do walkthrough and your TODO status (no calls)."""
    htn_report.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
