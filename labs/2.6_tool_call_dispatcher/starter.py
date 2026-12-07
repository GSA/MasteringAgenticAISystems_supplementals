"""
Chapter 2.6 Lab: a tool-call dispatcher. This is the file you edit.

The model only proposes tool calls. Your three functions sit between any model and
the permit office's tools: check one call (TODO 1), execute one reply's calls
(TODO 2), and run the round trip until the model answers (TODO 3). Keep the names
and signatures: test_lab.py calls them. The full rules are in lab.md.

Run: python3 starter.py
"""

from __future__ import annotations

import json  # noqa: F401  (for your TODOs)
import os
import sys
from concurrent.futures import ThreadPoolExecutor  # noqa: F401  (TODO 2)
from typing import Any, Callable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.join(HERE, "..", "_kit")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
import toolproto  # noqa: E402
import toolviews  # noqa: E402
from toolproto import (  # noqa: E402, F401  (user_message: TODO 3)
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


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
    raise NotImplementedError("TODO 3")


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
