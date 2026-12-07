"""
Chapter 1.2 Lab: ReAct versus Plan-and-Execute (reference solution)

An operations copilot for the fictional BenefitsConnect portal works two
tickets. Plan-and-Execute is provided in lab_support.py. This file adds the
ReAct loop: read the model's step, check the tool call, run it, and stop for a
stated reason.

Run `python3 solution.py` to walk through the lab with a real model, or call
`compare(llm)` for the pattern comparison table.
"""

# The registry and tool defaults are read-only; the TODO headers are intended.
# pylint: disable=dangerous-default-value,fixme

from __future__ import annotations

import json  # noqa: F401  # pylint: disable=unused-import
import sys
from collections import Counter  # noqa: F401  # pylint: disable=unused-import
from pathlib import Path
from typing import Any

from lab_support import (
    ParseError,
    RunResult,
    Step,
    build_react_prompt,
    compare_patterns,
    plan_and_execute,
    show_run,
    show_tools,
    walkthrough,
)
from ops_env import REGISTRY, TOOLS

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position

__all__ = [
    "ParseError",
    "RunResult",
    "Step",
    "build_react_prompt",
    "check_call",
    "compare",
    "parse_step",
    "plan_and_execute",
    "react",
    "show_run",
    "show_tools",
]

FORMAT_HINT = "Reply with one Thought and one Action or Final Answer."
PYTHON_TYPES: dict = {"string": (str,), "number": (int, float)}


# ---------------------------------------------------------------------------
# TODO 1: read one model reply
# ---------------------------------------------------------------------------


def parse_step(text: str) -> Step:
    """Turn a model reply into a tool Step or a final Step.

    Throw away everything from the first line starting with "Observation:" on.
    An "Action:" followed by JSON with "tool" (and "args") gives a tool step and
    beats a "Final Answer:". Raise ParseError when there is neither, or the
    Action JSON is unusable. Exact rules: lab.md, TODO 1.
    """
    kept: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("Observation:"):
            break  # the model invented this: only our code observes
        kept.append(line)

    def after(label: str, *stops: str) -> str | None:
        """Text following the first line that starts with label, up to a stop."""
        for number, line in enumerate(kept):
            if line.lstrip().startswith(label):
                rest = kept[number:]
                found = [rest.pop(0).lstrip().removeprefix(label)]
                for later in rest:
                    if later.lstrip().startswith(stops):
                        break
                    found.append(later)
                return "\n".join(found).strip()
        return None

    thought = after("Thought:", "Action:", "Final Answer:") or ""
    action = after("Action:", "Final Answer:", "Thought:")
    if action is not None:
        try:
            data = labkit.extract_json(action)
        except labkit.JSONError:
            raise ParseError("the Action has no valid JSON") from None
        if not isinstance(data, dict) or not isinstance(data.get("tool"), str):
            raise ParseError('the Action JSON needs a "tool" name')
        args = {} if data.get("args") is None else data["args"]
        if not isinstance(args, dict):
            raise ParseError('"args" must be a JSON object')
        return Step("tool", thought, tool=data["tool"], args=args)
    answer = after("Final Answer:")
    if answer is None:
        raise ParseError("there is no Action or Final Answer line")
    return Step("final", thought, answer=answer)


# ---------------------------------------------------------------------------
# TODO 2: check a tool call against the registry
# ---------------------------------------------------------------------------


def check_call(registry: dict, tool: str, args: dict) -> list[str]:
    """Errors in a tool call ([] means valid).

    Order: unknown tool (the message lists the valid names); then every missing
    required parameter, every unexpected one, every type mismatch, and every
    enum violation. Parameter messages start with the name in single quotes.
    """
    if tool not in registry:
        return [f"unknown tool '{tool}'; valid tools: {', '.join(registry)}"]
    params = registry[tool]["params"]
    errors = [
        f"'{name}' is required"
        for name, rule in params.items()
        if rule["required"] and name not in args
    ]
    errors += [
        f"'{name}' is not a parameter of {tool}" for name in args if name not in params
    ]
    given = [(name, rule, args[name]) for name, rule in params.items() if name in args]
    mistyped = {
        name
        for name, rule, value in given
        # bool is a subclass of int, so True would otherwise pass as a number
        if isinstance(value, bool) or not isinstance(value, PYTHON_TYPES[rule["type"]])
    }
    errors += [
        f"'{name}' must be a {rule['type']}, not {type(value).__name__}"
        for name, rule, value in given
        if name in mistyped
    ]
    errors += [
        f"'{name}' must be one of {', '.join(map(str, rule['enum']))}; got {value!r}"
        for name, rule, value in given
        if name not in mistyped and "enum" in rule and value not in rule["enum"]
    ]
    return errors


# ---------------------------------------------------------------------------
# TODO 3: the ReAct loop
# ---------------------------------------------------------------------------


def react(  # pylint: disable=too-many-locals
    llm: Any,
    task: str,
    registry: dict = REGISTRY,
    tools: dict = TOOLS,
    max_steps: int = 8,
) -> RunResult:
    """Thought, Action, Observation until an answer or a reason to stop.

    stopped_reason is "final", "loop_detected" (the same tool and args asked
    for a third time) or "max_steps". Bad replies and bad tool calls become
    observations. tool_calls counts only calls that reached a tool function.
    """
    history: list[dict] = []
    asked: Counter[str] = Counter()
    tool_calls = 0
    for llm_calls in range(1, max_steps + 1):
        reply = llm.generate(build_react_prompt(task, registry, history))
        try:
            step = parse_step(reply)
        except ParseError as exc:
            observation = f"FORMAT ERROR: {exc}. {FORMAT_HINT}"
            history.append({"thought": "", "action": None, "observation": observation})
            continue
        if step.kind == "final":
            return RunResult(step.answer, "final", history, llm_calls, tool_calls)
        name = step.tool or ""
        action = {"tool": name, "args": step.args}
        key = json.dumps(action, sort_keys=True)
        asked[key] += 1
        if asked[key] == 3:
            return RunResult(None, "loop_detected", history, llm_calls, tool_calls)
        errors = check_call(registry, name, step.args)
        if errors:
            observation = "TOOL ERROR: " + "; ".join(errors)
        else:
            tool_calls += 1
            try:
                observation = str(tools[name](**step.args))
            except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
                observation = f"TOOL ERROR: {exc}"
        history.append(
            {"thought": step.thought, "action": action, "observation": observation}
        )
    return RunResult(None, "max_steps", history, max_steps, tool_calls)


# ---------------------------------------------------------------------------
# Provided: the comparison table and the walkthrough
# ---------------------------------------------------------------------------


def compare(llm: Any, trials: int = 1) -> list[dict]:
    """Both patterns on both tickets: PASS or FAIL, model calls, tool calls."""
    return compare_patterns(llm, react, trials)


def main() -> None:
    """Walk through We Do, then compare the patterns if every TODO is finished."""
    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    if walkthrough(llm, parse_step, check_call, react) and llm is not None:
        print()
        compare(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
