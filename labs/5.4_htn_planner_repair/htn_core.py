"""Provided plumbing for lab 5.4 (read it, do not edit it).

Plan trees, schedules, step-by-step execution, and the prompt and parser for model
proposals. Nothing here searches for, checks, or repairs a plan: that is your part.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from summit_domain import Domain, State

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable-next=import-error,wrong-import-position
from labkit import JSONError, extract_json  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ISSUE_CODES = (
    "DUPLICATE",
    "PRECONDITION",
    "UNEXPANDED",
    "NO_CAPABILITY",
    "UNKNOWN_METHOD",
    "METHOD_MISMATCH",
    "METHOD_PRECONDITION",
    "GOAL",
)
PROPOSAL_MODES = ("library", "free")
MAX_DEPTH, MAX_NODES = 6, 40
TreePath = tuple[int, ...]  # child indexes from the root to a node


@dataclass
class PlanNode:
    """A task in a plan tree. Leaves are the steps that get executed."""

    task: str
    method: Optional[str] = None
    children: list[PlanNode] = field(default_factory=list)


@dataclass
class ExecResult:
    """What happened when a plan ran: steps done, where it stopped, the facts."""

    done: list[str]
    failed_path: Optional[TreePath]
    state: State
    reason: str


@dataclass
class RepairResult:
    """The repaired plan (None if impossible) and where the repair was made."""

    plan: Optional[PlanNode]
    repaired_at: Optional[str]
    level: Optional[int]
    new_leaves: list[str]
    tried: list[str]


class UnknownTask(KeyError):
    """A task that is neither an operator nor in the method library."""


class ProposalError(ValueError):
    """A model reply that is not a usable plan tree."""


def leaf_paths(node: PlanNode, prefix: TreePath = ()) -> list[TreePath]:
    """The path to every leaf, in execution order (paths sort in that order)."""
    if not node.children:
        return [prefix]
    return [
        path
        for index, child in enumerate(node.children)
        for path in leaf_paths(child, (*prefix, index))
    ]


def node_at(node: PlanNode, path: TreePath) -> PlanNode:
    """The node reached by following `path` from `node`."""
    for index in path:
        node = node.children[index]
    return node


def leaves(node: PlanNode) -> list[str]:
    """The task names of the leaves, in execution order."""
    return [node_at(node, path).task for path in leaf_paths(node)]


def replace_at(node: PlanNode, path: TreePath, sub: PlanNode) -> PlanNode:
    """A deep copy of `node` with the subtree at `path` replaced by `sub`."""
    if not path:
        return copy.deepcopy(sub)
    result = copy.deepcopy(node)
    node_at(result, path[:-1]).children[path[-1]] = copy.deepcopy(sub)
    return result


def tree_from_dict(data: Any) -> PlanNode:
    """Build a tree from JSON data. Raise ProposalError on a bad or huge tree."""
    count = 0

    def build(item: Any, depth: int) -> PlanNode:
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_NODES:
            raise ProposalError(f"over {MAX_DEPTH} levels or {MAX_NODES} nodes")
        if not isinstance(item, dict):
            raise ProposalError("every node must be a JSON object")
        task, method = item.get("task"), item.get("method")
        children = item.get("children")
        if not isinstance(task, str) or not task:
            raise ProposalError("every node needs a task name")
        if method is not None and not isinstance(method, str):
            raise ProposalError("method must be a string or null")
        if children is not None and not isinstance(children, list):
            raise ProposalError("children must be a list")
        return PlanNode(task, method, [build(c, depth + 1) for c in children or []])

    return build(data, 1)


def tree_to_dict(node: PlanNode) -> dict:
    """The JSON form of a tree."""
    children = [tree_to_dict(child) for child in node.children]
    return {"task": node.task, "method": node.method, "children": children}


def load_tree(name: str) -> PlanNode:
    """Read a tree from a JSON file. Relative paths start at the lab folder."""
    text = (FIXTURES.parent / name).read_text(encoding="utf-8")
    return tree_from_dict(json.loads(text))


def count_decompositions(domain: Domain, task: str) -> int:
    """How many complete method choices the library allows for `task`."""
    if task in domain.operators:
        return 1
    if task not in domain.methods:
        raise UnknownTask(task)
    return sum(
        math.prod(count_decompositions(domain, sub) for sub in method.subtasks)
        for method in domain.methods[task]
    )


def _predecessors(node: PlanNode, domain: Domain) -> list[set[int]]:
    """For each leaf, the leaves that must finish first (from method order pairs)."""
    paths = leaf_paths(node)
    before: list[set[int]] = [set() for _ in paths]

    def under(prefix: TreePath) -> list[int]:
        return [i for i, path in enumerate(paths) if path[: len(prefix)] == prefix]

    def walk(item: PlanNode, prefix: TreePath) -> None:
        method = domain.method_named(item.task, item.method)
        if method and [c.task for c in item.children] == list(method.subtasks):
            order = method.order
        else:  # no playbook ordering is known, so keep the written order
            order = tuple((i, i + 1) for i in range(len(item.children) - 1))
        for first, then in order:
            for i in under((*prefix, then)):
                before[i].update(under((*prefix, first)))
        for index, child in enumerate(item.children):
            walk(child, (*prefix, index))

    walk(node, ())
    return before


def schedule(
    node: PlanNode, domain: Domain, assign: Optional[Mapping[str, str]] = None
) -> tuple[list[tuple[str, str, int, int]], int, int]:
    """List-schedule the leaves: (rows, makespan, serial hours).

    A step starts once its predecessors are done and its staff are free. `assign`
    moves a step to another staff member. Rows are (step, staff, start, end).
    """
    before = _predecessors(node, domain)
    rows: list[tuple[str, str, int, int]] = []
    free: dict[str, int] = {}
    for index, name in enumerate(leaves(node)):
        operator = domain.operators[name]
        who = (assign or {}).get(name, operator.resource)
        start = max([rows[i][3] for i in before[index]] + [free.get(who, 0)])
        free[who] = start + operator.hours
        rows.append((name, who, start, free[who]))
    makespan = max(row[3] for row in rows)
    return rows, makespan, sum(row[3] - row[2] for row in rows)


def execute(
    node: PlanNode,
    domain: Domain,
    state: Mapping[str, Any],
    failures: Mapping[str, Mapping[str, Any]],
) -> ExecResult:
    """Run the leaves in order until one fails or is blocked. Nothing is mutated."""
    done: list[str] = []
    current = dict(state)
    for path in leaf_paths(node):
        task = node_at(node, path).task
        if task in failures:  # preconditions may hold, and the step still fails
            current.update(failures[task])
            seen = ", ".join(f"{k}={v}" for k, v in failures[task].items())
            return ExecResult(done, path, current, f"FAILED {task}: {seen}")
        if task not in domain.operators:
            return ExecResult(done, path, current, f"BLOCKED {task}: no operator")
        unmet = domain.unmet(task, current)
        if unmet:
            reason = f"BLOCKED {task}: {'; '.join(unmet)}"
            return ExecResult(done, path, current, reason)
        current = domain.apply(task, current)
        done.append(task)
    return ExecResult(done, None, current, "OK")


def build_proposal_prompt(domain: Domain, state: Mapping[str, Any], mode: str) -> str:
    """The prompt that asks a model for a plan tree ("library" or "free" mode)."""
    if mode not in PROPOSAL_MODES:
        raise ValueError(f"mode must be one of {PROPOSAL_MODES}")
    lines = [
        f'Propose a plan, as a tree of tasks, for the task "{domain.root}".',
        "The leaves run once each, from left to right. Spending lowers budget.",
        "",
        "Tools (the only things that can be done):",
    ]
    for op in domain.operators.values():
        needs = "; ".join(str(cond) for cond in op.pre) or "nothing"
        sets = ", ".join(f"{k}={v}" for k, v in op.effects.items())
        lines.append(
            f"- {op.name}: {op.description}. Needs {needs}. Sets {sets}. "
            f"Costs ${op.cost}."
        )
    lines.append("Facts now: " + ", ".join(f"{k}={v}" for k, v in state.items()))
    lines.append("Goal: " + "; ".join(str(cond) for cond in domain.goal))
    if mode == "library":
        lines += ["", "Methods (do each abstract task with exactly one of these):"]
        for task, methods in domain.methods.items():
            for m in methods:
                when = "; ".join(str(cond) for cond in m.pre) or "always"
                lines.append(
                    f"- {task} / {m.name} (only if {when}): {', '.join(m.subtasks)}"
                )
        lines += [
            "",
            'Each node is {"task": ..., "method": ..., "children": [...]}.',
            "An abstract task names its method and lists that method's subtasks "
            "in order. A tool is a leaf with method null and children [].",
        ]
    else:
        lines += [
            "",
            'Each node is {"task": ..., "method": null, "children": [...]}.',
            "You may invent names for groups of steps. Every leaf must be exactly "
            "one tool name, with children [].",
        ]
    return "\n".join([*lines, "Return only one JSON object."])


def parse_proposal(text: str) -> PlanNode:
    """Read a plan tree from a model reply, or raise ProposalError."""
    try:
        data = extract_json(text)
    except (JSONError, RecursionError) as exc:
        raise ProposalError(f"no JSON object in the reply ({exc})") from None
    return tree_from_dict(data)


def propose_plan(
    llm: Any,
    domain: Domain,
    state: Mapping[str, Any],
    mode: str,
    cache: bool = True,
) -> tuple[Optional[PlanNode], str, Optional[str]]:
    """One model call: (tree or None, raw reply, parse error or None)."""
    raw = llm.generate(build_proposal_prompt(domain, state, mode), cache=cache)
    try:
        return parse_proposal(raw), raw, None
    except ProposalError as exc:
        return None, raw, str(exc)
