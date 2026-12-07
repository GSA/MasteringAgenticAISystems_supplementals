"""Provided tables and demos for lab 5.4 (read it, do not edit it).

The demos take your module (`impl`) and call your planner, checker, and repair.
Nothing in this file plans, checks, or repairs by itself.
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional

from htn_core import (
    FIXTURES,
    PROPOSAL_MODES,
    ExecResult,
    PlanNode,
    ProposalError,
    count_decompositions,
    execute,
    leaf_paths,
    leaves,
    load_tree,
    node_at,
    parse_proposal,
    schedule,
)
from summit_domain import (
    CATERER_CANCELS,
    CENTER_CLOSED,
    DOMAIN,
    Domain,
    initial_state,
)

SHARED_COORDINATOR = {"confirm_speakers": "coordinator"}
SCENARIOS = (
    ("caterer cancels", CATERER_CANCELS),
    ("community center closed", CENTER_CLOSED),
)
Row = tuple[str, str, list[str]]  # run, mode, issues


def render(node: PlanNode, depth: int = 0) -> str:
    """The tree as indented text, with each method in square brackets."""
    label = f"{'  ' * depth}{node.task}"
    if node.method:
        label += f"  [{node.method}]"
    return "\n".join([label, *(render(c, depth + 1) for c in node.children)])


def show_domain(domain: Domain = DOMAIN) -> None:
    """Print the capability model (operators) and the playbook (methods)."""
    print(f"Operators ({len(domain.operators)}): what the agent can do")
    for op in domain.operators.values():
        needs = "; ".join(str(cond) for cond in op.pre) or "nothing"
        sets = ", ".join(f"{k}={v}" for k, v in op.effects.items())
        print(
            f"  {op.name}: ${op.cost:,}, {op.hours} h, {op.resource}\n"
            f"      needs {needs} | sets {sets}"
        )
    print("\nMethods: ways to do each abstract task, tried top to bottom")
    for task, methods in domain.methods.items():
        print(f"  {task}")
        for method in methods:
            when = "; ".join(str(cond) for cond in method.pre) or "always"
            print(f"    {method.name} (if {when}): {', '.join(method.subtasks)}")


def search_space_report(domain: Domain = DOMAIN, steps: int = 8) -> dict[str, int]:
    """Compare flat search spaces with the playbook's, and print them."""
    sizes = {
        "sequences": math.perm(len(domain.operators), steps),
        "orderings": math.factorial(steps),
        "decompositions": count_decompositions(domain, domain.root),
    }
    print(
        f"Ordered {steps}-step sequences over {len(domain.operators)} operators: "
        f"{sizes['sequences']:,}\n"
        f"Orderings of one fixed set of {steps} steps: {sizes['orderings']:,}\n"
        f"Complete decompositions in the playbook: {sizes['decompositions']:,}"
    )
    return sizes


def format_schedule(
    rows: list[tuple[str, str, int, int]], makespan: int, serial: int
) -> str:
    """A schedule as a text table, with its length and the one-at-a-time length."""
    lines = [f"  {'Step':<24}{'Staff':<14}{'Start h':>8}{'End h':>7}"]
    for step, who, start, end in rows:
        lines.append(f"  {step:<24}{who:<14}{start:>8}{end:>7}")
    lines.append(f"  Total: {makespan} h (one step at a time: {serial} h)")
    return "\n".join(lines)


def show_schedules(tree: Optional[PlanNode] = None) -> None:
    """The community-center plan scheduled twice (We Do 3)."""
    tree = tree or load_tree("fixtures/plan_community_center.json")
    print("Partial order: each step keeps its usual staff")
    print(format_schedule(*schedule(tree, DOMAIN)))
    print("\nShared person: the coordinator also confirms the speakers")
    print(format_schedule(*schedule(tree, DOMAIN, SHARED_COORDINATOR)))


def show_failure(result: ExecResult, name: Optional[str] = None) -> None:
    """One line about a stopped execution."""
    prefix = f"{name}: " if name else ""
    print(
        f"{prefix}{len(result.done)} steps done; {result.reason}; "
        f"${result.state['budget']:,} left"
    )


def issue_codes(issues: list[str]) -> str:
    """The distinct issue codes, in the order first seen."""
    return ", ".join(dict.fromkeys(i.split()[0] for i in issues)) or "-"


def comparison_table(rows: list[Row]) -> str:
    """One line per plan."""
    lines = [f"{'Run':<5}{'Mode':<9}{'Parsed':<8}{'Accepted':<10}Issue codes"]
    for run, mode, issues in rows:
        codes = issue_codes(issues)
        parsed = "no" if codes.startswith("UNPARSEABLE") else "yes"
        parsed = "-" if mode == "htn" else parsed
        accepted = "no" if issues else "yes"
        lines.append(f"{run:<5}{mode:<9}{parsed:<8}{accepted:<10}{codes}")
    return "\n".join(lines)


def repair_outcome(
    domain: Domain, result: ExecResult, new_plan: PlanNode, to_run: list[str]
) -> dict:
    """What a policy costs after a failure.

    `to_run` is what the agent would do next. Stranded money is what was paid for
    finished steps that the new plan no longer contains.
    """
    remainder = PlanNode("remainder", None, [PlanNode(task) for task in to_run])
    run = execute(remainder, domain, result.state, {})
    reached = run.failed_path is None and not domain.unmet_conds(domain.goal, run.state)
    kept = set(leaves(new_plan))
    return {
        "to_run": len(to_run),
        "repeated": sum(task in result.done for task in to_run),
        "stranded": sum(
            domain.operators[task].cost for task in result.done if task not in kept
        ),
        "goal": "PASS" if reached else "FAIL",
    }


def repair_table(rows: list[dict]) -> str:
    """Local repair against global replanning, one line per scenario and policy."""
    lines = [
        f"{'Scenario':<25}{'Policy':<15}{'Steps to run':>12}{'Repeated':>10}"
        f"{'Stranded':>10}  Goal"
    ]
    for row in rows:
        stranded = f"${row['stranded']:,}"
        lines.append(
            f"{row['scenario']:<25}{row['policy']:<15}{row['to_run']:>12}"
            f"{row['repeated']:>10}{stranded:>10}  {row['goal']}"
        )
    return "\n".join(lines)


def _compare_scenario(impl: Any, original: PlanNode, name: str, failures: Any) -> list:
    result = execute(original, DOMAIN, initial_state(), failures)
    show_failure(result, name)
    if result.failed_path is None:
        print("  your plan never reached the failing step: nothing to repair")
        return []
    local = impl.repair(original, result, DOMAIN)
    fresh = impl.replan_from_root(DOMAIN, result.state)
    if local.plan is None or fresh is None:
        print(f"  no valid plan left (tried {', '.join(local.tried)})")
        return []
    start = result.failed_path[: local.level]
    to_run = [node_at(local.plan, p).task for p in leaf_paths(local.plan) if p >= start]
    print(
        f"  local repair at {local.repaired_at} (level {local.level}), tried "
        f"{', '.join(local.tried)}; new: {', '.join(local.new_leaves)}\n"
        f"  global replan picks {fresh.method}"
    )
    return [
        {
            "scenario": name,
            "policy": policy,
            **repair_outcome(DOMAIN, result, tree, steps),
        }
        for policy, tree, steps in (
            ("local repair", local.plan, to_run),
            ("global replan", fresh, leaves(fresh)),
        )
    ]


def repair_demo(impl: Any) -> list[dict]:
    """Local repair against a global replan, using impl (no model calls)."""
    try:
        original = impl.plan(DOMAIN, initial_state())
        if original is None:
            print("Your planner found no plan from the starting state.")
            return []
        rows = [
            row
            for name, failures in SCENARIOS
            for row in _compare_scenario(impl, original, name, failures)
        ]
    except NotImplementedError as exc:
        print(f"{exc} not finished: repair_demo needs TODO 1 and TODO 3")
        return []
    print("\n" + repair_table(rows))
    return rows


def _htn_row(impl: Any) -> Row:
    own = impl.plan(DOMAIN, initial_state())
    if own is None:
        return "-", "htn", ["NO_PLAN"]
    return "-", "htn", impl.check_network(own, DOMAIN, initial_state())


def compare_proposals(impl: Any, llm: Any, n: int = 2) -> list[Row]:
    """n library and n free proposals through impl's checker (2n model calls)."""
    try:
        baseline = _htn_row(impl)  # raises before any model call if a TODO is open
    except NotImplementedError as exc:
        print(f"{exc} not finished: compare_proposals skipped (no model calls)")
        return []
    rows: list[Row] = []
    if llm is None:
        print("SKIP: no model backend, so only your planner's row is shown")
    else:
        for mode in PROPOSAL_MODES:
            for run in range(1, n + 1):
                guard = impl.guarded_plan(llm, DOMAIN, initial_state(), mode)
                rows.append((str(run), mode, guard.issues))
    print(comparison_table([*rows, baseline]))
    return rows


def compare_from_fixture(impl: Any) -> list[Row]:
    """The same table for the saved example replies (no model calls)."""
    saved = json.loads((FIXTURES / "recorded_proposals.json").read_text("utf-8"))
    print(saved["_note"])
    rows: list[Row] = []
    try:
        baseline = _htn_row(impl)
        for index, item in enumerate(saved["replies"], 1):
            try:
                node = parse_proposal(item["reply"])
                issues = impl.check_network(node, DOMAIN, initial_state())
            except ProposalError as exc:
                issues = [f"UNPARSEABLE {exc}"]
            rows.append((str(index), item["mode"], issues))
    except NotImplementedError as exc:
        print(f"{exc} not finished: compare_from_fixture skipped")
        return []
    print(comparison_table([*rows, baseline]))
    return rows


def main(impl: Any) -> None:
    """Walk through We Do, then show which TODOs are finished (no model calls)."""
    print("We Do 1: capabilities and playbook\n")
    show_domain()
    print("\nWe Do 2: the size of the search\n")
    search_space_report()
    print("\nWe Do 3: schedules for the community-center plan\n")
    tree = load_tree("fixtures/plan_community_center.json")
    show_schedules(tree)
    print("\nWe Do 4: the caterer cancels")
    result = execute(tree, DOMAIN, initial_state(), CATERER_CANCELS)
    show_failure(result)
    print()
    checks = (
        ("TODO 1", lambda: impl.plan(DOMAIN, initial_state())),
        ("TODO 2", lambda: impl.check_network(tree, DOMAIN, initial_state())),
        ("TODO 3", lambda: impl.repair(tree, result, DOMAIN)),
    )
    unfinished = 0
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            unfinished += 1
            print(f"{name}: not finished")
    if not unfinished:
        print("\nRepair demo")
        repair_demo(impl)
        print()
        compare_from_fixture(impl)
