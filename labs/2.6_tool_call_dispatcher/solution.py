"""
Chapter 2.6 Lab, reference solution: a tool-call dispatcher.

The model only proposes tool calls. These three functions sit between any model
and the permit office's tools: check one call, execute one reply's calls, and run
the round trip until the model answers.

Run: python3 solution.py
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.join(HERE, "..", "_kit")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
import toolproto  # noqa: E402
import toolviews  # noqa: E402
from toolproto import (  # noqa: E402
    RunResult,
    ToolCall,
    TurnFn,
    user_message,
)


def check_call(
    call: ToolCall, specs: dict[str, dict]
) -> tuple[Optional[dict], Optional[str]]:
    """TODO 1: decide whether a proposed call may run.

    `specs` is index_specs(TOOLS): tool name -> its `function` object.
    Return (arguments_dict, None), or (None, error_message) for the first of:
    unknown name; arguments are not JSON; not a JSON object; unexpected keys;
    schema errors from labkit.validate. The exact messages are in lab.md.
    """
    if call.name not in specs:
        valid = ", ".join(sorted(specs))
        return None, f"unknown tool '{call.name}'; valid tools: {valid}"
    try:
        args = json.loads(call.arguments)
    except json.JSONDecodeError as exc:
        return None, f"arguments are not valid JSON: {exc}"
    if not isinstance(args, dict):
        return None, f"arguments must be a JSON object, got {type(args).__name__}"
    parameters = specs[call.name]["parameters"]
    extra = sorted(set(args) - set(parameters.get("properties", {})))
    if extra:
        return None, "; ".join(f"unexpected argument '{key}'" for key in extra)
    problems = labkit.validate(args, parameters)
    if problems:
        return None, "invalid arguments: " + "; ".join(problems)
    return args, None


def execute_calls(
    calls: list[ToolCall],
    specs: dict[str, dict],
    registry: dict[str, Callable[..., Any]],
    parallel_safe: dict[str, bool],
) -> list[dict]:
    """TODO 2: run one reply's calls and answer every one of them.

    Return one {"role": "tool", "tool_call_id", "content"} per call, in the
    order of `calls`. Read-only calls run at the same time; then side-effecting
    calls run one at a time, and stop after the first one that fails.
    """
    checked = [check_call(call, specs) for call in calls]
    safe = [parallel_safe.get(call.name, False) for call in calls]

    def failure(message: str) -> tuple[bool, str]:
        return False, json.dumps({"error": message})

    def run(position: int) -> tuple[bool, str]:
        args, problem = checked[position]
        if args is None:
            return failure(str(problem))  # refused calls are never executed
        try:
            result = registry[calls[position].name](**args)
            return True, json.dumps(result)
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            return failure(f"{type(exc).__name__}: {exc}")

    outcomes: dict[int, tuple[bool, str]] = {}
    batch = [i for i in range(len(calls)) if safe[i]]
    if batch:
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            outcomes.update(zip(batch, pool.map(run, batch)))
    failed_id = None
    for i, call in enumerate(calls):
        if safe[i]:
            continue
        if failed_id is not None:
            outcomes[i] = failure(
                f"skipped: earlier side-effecting call {failed_id} failed"
            )
            continue
        outcomes[i] = run(i)
        if not outcomes[i][0]:
            failed_id = call.id
    return [
        {"role": "tool", "tool_call_id": call.id, "content": outcomes[i][1]}
        for i, call in enumerate(calls)
    ]


def run_tool_loop(
    turn_fn: TurnFn,
    question: str,
    specs: dict[str, dict],
    registry: dict[str, Callable[..., Any]],
    parallel_safe: dict[str, bool],
    *,
    tool_choice: Any = "auto",
    max_rounds: int = 6,
) -> RunResult:
    """TODO 3: ask, execute, answer back, until the model stops calling tools.

    `tool_choice` applies to the first model reply only; later ones use "auto".
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    messages = [user_message(question)]
    errors: list[str] = []
    total = widest = 0
    for number in range(1, max_rounds + 1):
        turn = turn_fn(messages, tool_choice if number == 1 else "auto")
        messages.append(turn.assistant_message)  # unchanged: signatures live here
        if not turn.calls:
            answer = turn.text or ""
            return RunResult(answer, "final", number, total, errors, widest, messages)
        replies = execute_calls(turn.calls, specs, registry, parallel_safe)
        messages.extend(replies)
        total += len(turn.calls)
        widest = max(widest, len(turn.calls))
        errors += [r["content"] for r in replies if "error" in json.loads(r["content"])]
    return RunResult(None, "max_rounds", max_rounds, total, errors, widest, messages)


def analyst_report(llm: Any = None, tool_llm: Any = None) -> None:
    """The no-coding report: two scripted runs, then at most 10 model calls."""
    this_module = sys.modules[__name__]
    toolviews.demo_round_trip()
    toolviews.demo_failed_write(this_module)
    toolviews.compare_paths(this_module, llm, tool_llm, one_path=True)


def main() -> None:
    """The We Do steps, then either your TODO list or the comparison."""
    this_module = sys.modules[__name__]
    toolviews.show_tools()
    print()
    toolviews.demo_round_trip()
    print()
    llm = labkit.connect(
        needs={"text"}, call_budget=toolproto.CALL_BUDGET, required=False
    )
    tool_llm = toolproto.connect_tools()
    toolviews.we_do_live(toolproto.available_paths(llm, tool_llm))
    pending = toolviews.todo_status(this_module)
    if pending:
        print(f"\nStill to do: {', '.join(pending)}")
    else:
        toolviews.demo_failed_write(this_module)
        toolviews.compare_paths(this_module, llm, tool_llm)
    labkit.report()
    toolproto.print_native_usage()


if __name__ == "__main__":
    main()
