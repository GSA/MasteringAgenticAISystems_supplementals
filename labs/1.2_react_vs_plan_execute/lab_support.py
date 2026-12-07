"""
Provided code for lab 1.2: the data types, the ReAct prompt, Plan-and-Execute,
and the printing helpers. Read it, but you do not need to change it.

starter.py and solution.py both import from here, so the two files differ only
in the three functions you write.
"""

# The registry and tool defaults are read-only.
# pylint: disable=dangerous-default-value

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ops_env import (
    REGISTRY,
    TASK_INCIDENT,
    TASK_REPORT,
    TOOLS,
    check_incident,
    check_report,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position

PLAN_ATTEMPTS = 3
PLAN_SCHEMA = {
    "type": "array",
    "maxItems": 8,
    "items": {
        "type": "object",
        "properties": {"tool": {"type": "string"}, "args": {"type": "object"}},
        "required": ["tool", "args"],
    },
}


class ParseError(ValueError):
    """A model reply holds neither a usable Action nor a Final Answer."""


@dataclass
class Step:
    """One parsed model reply."""

    kind: str  # "tool" or "final"
    thought: str
    tool: Optional[str] = None
    args: dict = field(default_factory=dict)
    answer: Optional[str] = None


@dataclass
class RunResult:
    """What one agent run did."""

    answer: Optional[str]
    stopped_reason: str  # final, max_steps, loop_detected, plan_invalid
    steps: list[dict]  # each {"thought": str, "action": dict | None, "observation"}
    llm_calls: int
    tool_calls: int


def describe_tools(registry: dict) -> str:
    """One line per tool: name(param: type [allowed values]) - description."""
    lines = []
    for name, spec in registry.items():
        params = ", ".join(
            f"{param}: {rule['type']}"
            + (f" [{'|'.join(rule['enum'])}]" if "enum" in rule else "")
            for param, rule in spec["params"].items()
        )
        lines.append(f"{name}({params}) - {spec['description']}")
    return "\n".join(lines)


def show_tools(registry: dict = REGISTRY) -> None:
    """Print the tool registry the way the model sees it."""
    print(describe_tools(registry))


def build_react_prompt(task: str, registry: dict, history: list[dict]) -> str:
    """The prompt for the next ReAct step: tools, reply format, and the trace."""
    lines = [
        "You are an operations copilot. Work on the task one step at a time.",
        "",
        "Tools:",
        describe_tools(registry),
        "",
        "Reply with exactly one step, in plain text, in one of these two forms.",
        "To use a tool:",
        "Thought: <why you need this step>",
        'Action: {"tool": "<tool name>", "args": {"<parameter>": "<value>"}}',
        "To finish:",
        "Thought: <why the observations are enough>",
        "Final Answer: <the answer>",
        "",
        "Rules: one step per reply; never write Observation lines (the system "
        "adds them after your Action). Use only values found in the task, the "
        "tool list, or an Observation. Do not give a Final Answer until the "
        "observations support every part of it.",
        "",
        f"Task: {task}",
        "",
    ]
    for item in history:
        if item["thought"]:
            lines.append(f"Thought: {item['thought']}")
        if item["action"]:
            lines.append(f"Action: {json.dumps(item['action'])}")
        lines.append(f"Observation: {item['observation']}")
    return "\n".join(lines + ["Thought:"])


def plan_and_execute(
    llm: Any, task: str, registry: dict = REGISTRY, tools: dict = TOOLS
) -> RunResult:
    """One call to plan every step, run the steps, one call to write the answer.

    A reply that is not a valid plan is asked for again, up to PLAN_ATTEMPTS
    times in all; every attempt counts in llm_calls.
    """
    prompt = (
        "Plan the tool calls needed for the task, as a JSON array of steps with "
        '"tool" and "args". All steps run in order before you see any output, so '
        "write every argument now. Use at most 8 steps.\n\n"
        f"Tools:\n{describe_tools(registry)}\n\nTask: {task}"
    )
    plan, attempts = None, 0
    while plan is None and attempts < PLAN_ATTEMPTS:
        attempts += 1
        try:
            plan = llm.generate_json(prompt, PLAN_SCHEMA, retries=0)
        except labkit.JSONError as exc:
            print(f"Plan attempt {attempts} was not a valid plan: {exc}")
    if plan is None:
        return RunResult(None, "plan_invalid", [], attempts, 0)

    steps: list[dict] = []
    tool_calls = 0
    for action in plan:
        name, args = action["tool"], action["args"]
        if name not in tools:
            observation = f"TOOL ERROR: unknown tool '{name}'"
        else:
            tool_calls += 1
            try:
                observation = str(tools[name](**args))
            except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
                observation = f"TOOL ERROR: {exc}"
        steps.append({"thought": "", "action": action, "observation": observation})

    seen = "\n".join(f"{json.dumps(s['action'])} -> {s['observation']}" for s in steps)
    answer = llm.generate(
        "Write the final answer to the task using only the observations below. "
        "Do not guess values or causes that they do not show; say what is "
        f"missing instead.\n\nTask: {task}\n\nObservations:\n{seen}"
    )
    return RunResult(answer.strip(), "final", steps, attempts + 1, tool_calls)


def show_run(result: RunResult, check: Optional[Callable[[str], bool]] = None) -> None:
    """Print a run's steps, its answer, its cost, and PASS or FAIL."""
    for number, step in enumerate(result.steps, 1):
        if step["thought"]:
            print(f"{number}. Thought: {step['thought']}")
        action = json.dumps(step["action"]) if step["action"] else "(unreadable)"
        print(f"{number}. Action: {action}")
        print(f"   Observation: {step['observation']}")
    print(f"Answer: {result.answer}")
    print(
        f"Stopped: {result.stopped_reason} | LLM calls: {result.llm_calls} | "
        f"tool calls: {result.tool_calls}"
    )
    if check is not None:
        print(f"Check: {'PASS' if check(result.answer or '') else 'FAIL'}")


class _Uncached:
    """Wraps an LLM so repeated trials ask the model again instead of replaying."""

    def __init__(self, llm: Any):
        self._llm = llm

    def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._llm.generate(prompt, **{**kwargs, "cache": False})

    def generate_json(self, prompt: str, schema: dict, **kwargs: Any) -> Any:
        return self._llm.generate_json(prompt, schema, **{**kwargs, "cache": False})


def compare_patterns(llm: Any, react: Callable, trials: int = 1) -> list[dict]:
    """Run both patterns on both tickets and print one table row per run."""
    if llm is None:
        print("SKIP: no model backend, so there is nothing to compare")
        return []
    if trials > 1:
        llm = _Uncached(llm)
    print(
        f"{'Pattern':<18}{'Ticket':<10}{'Result':<8}{'LLM calls':>9}"
        f"{'Tool calls':>12}  Stopped"
    )
    rows = []
    tickets = (
        ("report", TASK_REPORT, check_report),
        ("incident", TASK_INCIDENT, check_incident),
    )
    for ticket, task, check in tickets:
        for pattern, run in (("Plan-and-Execute", plan_and_execute), ("ReAct", react)):
            for _ in range(trials):
                try:
                    result = run(llm, task)
                except NotImplementedError as exc:
                    print(f"{pattern:<18}{ticket:<10}{exc} not finished")
                    break
                row = {
                    "pattern": pattern,
                    "ticket": ticket,
                    "result": "PASS" if check(result.answer or "") else "FAIL",
                    "llm_calls": result.llm_calls,
                    "tool_calls": result.tool_calls,
                    "stopped": result.stopped_reason,
                }
                rows.append(row)
                print(
                    f"{pattern:<18}{ticket:<10}{row['result']:<8}"
                    f"{row['llm_calls']:>9}{row['tool_calls']:>12}  {row['stopped']}"
                )
    return rows


def walkthrough(
    llm: Any, parse_step: Callable, check_call: Callable, react: Callable
) -> bool:
    """The We Do steps, then the TODO status. True when all three are written."""
    print("\nWe Do 1: the tools\n")
    show_tools()
    print("\nWe Do 2 and 3: Plan-and-Execute on both tickets")
    if llm is None:
        print("SKIP: no model backend (see labs/_kit/README.md)")
    else:
        for task, check in (
            (TASK_REPORT, check_report),
            (TASK_INCIDENT, check_incident),
        ):
            print(f"\nTask: {task}")
            show_run(plan_and_execute(llm, task), check)
    print("\nWe Do 4: the first ReAct prompt\n")
    print(build_react_prompt(TASK_INCIDENT, REGISTRY, history=[]))
    print()
    # A scripted reply, so that checking TODO 3 never spends a real model call.
    scripted = labkit.testing.ScriptedLLM(["Final Answer: ok"])
    probes = (
        ("TODO 1", lambda: parse_step("Final Answer: ok")),
        ("TODO 2", lambda: check_call(REGISTRY, "list_services", {})),
        ("TODO 3", lambda: react(scripted, "status probe", max_steps=0)),
    )
    done = True
    for name, probe in probes:
        try:
            probe()
            print(f"{name}: written (test_lab.py checks it)")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    return done
