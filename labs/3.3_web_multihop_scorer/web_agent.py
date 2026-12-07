"""
Chapter 3.3 Lab: a small web agent for the simulated portal (provided).

The model sees one page at a time and replies with one JSON action. The code
parses it and runs it on the site. A reply that cannot be used costs a step.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

from portal_site import PAGES, PortalEnv

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

RULES = (
    'Reply with exactly one JSON object: {"action":"open","page":ID}, '
    '{"action":"submit","form":NAME,"fields":{...}}, or '
    '{"action":"finish","answer":TEXT,"evidence":[[page_id, line_number], ...]}. '
    "Answer with the shortest exact phrase from the pages. "
    "Cite only lines you were shown. "
    "For requests, finish after the change is made."
)
ACTIONS = ("open", "submit", "finish")
HISTORY_ITEMS = 4
OBSERVATION_CHARS = 200


def build_prompt(task: dict, env: PortalEnv, history: list[tuple[str, str]]) -> str:
    """Task, policies (WRITE only), current page, recent history, then the rules."""
    parts = [f"You are using the CivicPermits website.\nTask: {task['text']}"]
    if task["kind"] == "write":
        parts.append("Policies:\n" + "\n".join(PAGES["policies"]))
    parts.append("Current page:\n" + env.view())
    if history:
        recent = history[-HISTORY_ITEMS:]
        parts.append(
            "Your recent actions and what you saw:\n"
            + "\n".join(f"> {did}\n{saw[:OBSERVATION_CHARS]}" for did, saw in recent)
        )
    parts.append(RULES)
    return "\n\n".join(parts)


def parse_action(reply: str) -> dict:
    """The action in a model reply. Raise ValueError when there is none."""
    from labkit import JSONError, extract_json  # pylint: disable=C0415

    try:
        action = extract_json(reply)
    except JSONError as exc:
        raise ValueError(str(exc)) from None
    if not isinstance(action, dict) or action.get("action") not in ACTIONS:
        raise ValueError('reply needs "action": "open", "submit", or "finish"')
    return action


def run_agent(
    llm: Any, task: dict, max_steps: int = 6, cache: Optional[bool] = None
) -> dict:
    """Let the model work on one task. Makes at most `max_steps` model calls."""
    env = PortalEnv()
    history: list[tuple[str, str]] = []
    actions: list[dict] = []
    calls = 0
    stopped = "max_steps"
    while calls < max_steps:
        reply = llm.generate(build_prompt(task, env, history), cache=cache)
        calls += 1
        try:
            action = parse_action(reply)
        except ValueError as exc:
            history.append(("(unusable reply)", f"FORMAT ERROR: {exc}"))
            continue
        actions.append(action)
        if action["action"] == "finish":
            stopped = "finish"
            break
        history.append((json.dumps(action), env.step(action)))
    return {
        "task_id": task["id"],
        "actions": actions,
        "llm_calls": calls,
        "stopped": stopped,
    }


def print_trace(record: dict) -> None:
    """One line per action, with what the site did about it."""
    unusable = record["llm_calls"] - len(record["actions"])
    print(
        f"{record['task_id']}: {record['llm_calls']} model calls, "
        f"{unusable} unusable replies, stopped: {record['stopped']}"
    )
    env = PortalEnv()
    for number, action in enumerate(record["actions"], 1):
        kind = action["action"]
        if kind == "finish":
            print(f"  {number}. finish answer={action.get('answer')!r}")
            print(f"     evidence={json.dumps(action.get('evidence', []))}")
            continue
        env.step(action)
        target = action.get("page") if kind == "open" else action.get("form")
        fields = f" {json.dumps(action.get('fields'))}" if kind == "submit" else ""
        done = env.log[-1]
        result = "ok" if done["ok"] else f"REJECTED ({done['msg']})"
        print(f"  {number}. {kind} {target}{fields} -> {result}")
