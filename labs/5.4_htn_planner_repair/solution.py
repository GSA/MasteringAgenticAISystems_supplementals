"""
Chapter 5.4 Lab: HTN planner with plan checking and local repair (solution)

You support the events copilot at the fictional Riverbend Regional Services Agency.
Read lab.md first. `python3 solution.py` walks through We Do and the results.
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
    """TODO 1: yield (subtree, state afterwards) for every way to do `task`."""
    trace = [] if trace is None else trace
    if task in domain.operators:
        unmet = domain.unmet(task, state)
        if unmet:
            trace.append(f"dead end {task}: {'; '.join(unmet)}")
        else:
            yield PlanNode(task), domain.apply(task, state)
        return
    if task not in domain.methods:
        raise UnknownTask(task)
    for method in domain.methods[task]:
        unmet = domain.unmet_conds(method.pre, state)
        if unmet:
            trace.append(f"skip {task}/{method.name}: {'; '.join(unmet)}")
            continue
        trace.append(f"try {task}/{method.name}")
        for kids, after in sequence(method.subtasks, state, domain, trace):
            yield PlanNode(task, method.name, kids), after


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
    """TODO 2: every reason this plan must not run ([] means valid)."""
    issues: list[str] = []
    seen: set[str] = set()

    def walk(item: PlanNode, current: State) -> State:
        if not item.children:
            if item.task not in domain.operators:
                code = "UNEXPANDED" if item.task in domain.methods else "NO_CAPABILITY"
                issues.append(f"{code} {item.task}")
                return current
            if item.task in seen:
                issues.append(f"DUPLICATE {item.task}")
            seen.add(item.task)
            for cond in domain.unmet(item.task, current):
                issues.append(f"PRECONDITION {item.task}: {cond}")
            return domain.apply(item.task, current)
        if item.method is not None:
            label = f"{item.task}/{item.method}"
            method = domain.method_named(item.task, item.method)
            if method is None:
                issues.append(f"UNKNOWN_METHOD {label}")
            else:
                if [child.task for child in item.children] != list(method.subtasks):
                    issues.append(f"METHOD_MISMATCH {label}")
                for cond in domain.unmet_conds(method.pre, current):
                    issues.append(f"METHOD_PRECONDITION {label}: {cond}")
        for child in item.children:
            current = walk(child, current)
        return current

    final = walk(node, dict(state))
    return issues + [f"GOAL {cond}" for cond in domain.unmet_conds(domain.goal, final)]


def repair(  # pylint: disable=redefined-outer-name
    plan: PlanNode, result: ExecResult, domain: Domain
) -> RepairResult:
    """TODO 3: re-decompose the lowest ancestor that leaves a valid remainder."""
    failed = result.failed_path
    if failed is None:
        raise ValueError("nothing to repair: the execution did not fail")
    paths = leaf_paths(plan)
    tried: list[str] = []
    for level in range(len(failed) - 1, -1, -1):
        path = failed[:level]
        task = node_at(plan, path).task
        tried.append(task)
        if task not in domain.methods:
            continue  # an invented name: the playbook cannot re-decompose it
        suffix = [
            node_at(plan, p).task for p in paths if p[:level] != path and p > failed
        ]
        for sub, state in expansions(task, result.state, domain):
            for step in suffix:
                if step not in domain.operators or domain.unmet(step, state):
                    break
                state = domain.apply(step, state)
            else:
                if not domain.unmet_conds(domain.goal, state):
                    fixed = replace_at(plan, path, sub)
                    return RepairResult(fixed, task, level, leaves(sub), tried)
    return RepairResult(None, None, None, [], tried)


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
