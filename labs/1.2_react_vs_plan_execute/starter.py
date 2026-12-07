"""
Chapter 1.2 Lab: ReAct versus Plan-and-Execute (your file)

An operations copilot for the fictional BenefitsConnect portal works two
tickets. Plan-and-Execute is provided in lab_support.py. This file adds the
ReAct loop: read the model's step, check the tool call, run it, and stop for a
stated reason. You write the three functions marked TODO (see lab.md).

Run `python3 starter.py` to walk through the guided steps, and
`python3 test_lab.py` to check your work.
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
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: check a tool call against the registry
# ---------------------------------------------------------------------------


def check_call(registry: dict, tool: str, args: dict) -> list[str]:
    """Errors in a tool call ([] means valid).

    Order: unknown tool (the message lists the valid names); then every missing
    required parameter, every unexpected one, every type mismatch, and every
    enum violation. Parameter messages start with the name in single quotes.
    """
    raise NotImplementedError("TODO 2")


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
    raise NotImplementedError("TODO 3")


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
