"""
Chapter 2.4 Lab: Group Chat versus Crew (your file)

One public-notice job, two ways to coordinate agents: a group chat that talks
until a FactChecker approves, and a crew whose tasks can be gated by a manager.

Implement TODO 1 to TODO 3 (see lab.md). Run `python3 starter.py`, check with
`python3 test_lab.py`, then call `compare(llm)` for the side-by-side table.
"""

from __future__ import annotations

import re  # noqa: F401  (used by task 1)  # pylint: disable=unused-import
from typing import Any, Optional

from notice_data import AGENT_NAMES
from team_harness import (
    APPROVER,
    PROCESSES,
    STOP_PHRASE,
    ChatResult,
    Crew,
    CrewResult,
    Message,
    Role,
    Task,
    build_selector_prompt,
    build_task_prompt,
    compare_runs,
    last_agent_speaker,
    make_crew,
    print_chat,
    round_robin_next,
    run_chat,
    show_prompts,
    show_team,
    walkthrough,
)

# Names the tests and the notebook use from this module (some come from
# team_harness.py).
# fmt: off
__all__ = [
    "AGENT_NAMES", "PROCESSES", "ChatResult", "Crew", "CrewResult", "Message",
    "Role", "Task",
    "build_selector_prompt", "build_task_prompt", "check_termination", "compare",
    "group_chat", "last_agent_speaker", "make_crew", "print_chat",
    "round_robin_next", "run_crew", "select_speaker_auto", "show_prompts",
    "show_team",
]
# fmt: on


# --- TODO 1: speaker selection -------------------------------------------------------


def select_speaker_auto(
    llm: Any,
    transcript: list[Message],
    agent_names: list[str],
    cache: Optional[bool] = None,
) -> tuple[str, str]:
    """Ask the model who speaks next, but never trust the answer unchecked.

    - `last` is the latest speaker in agent_names (see last_agent_speaker).
    - If no agent has spoken yet, return (agent_names[0], "first") with no call.
    - Otherwise make exactly one call:
      llm.generate(build_selector_prompt(transcript, agent_names), cache=cache)
    - Read the reply: strip the characters *"'.: and spaces from its first line
      and match that against the names, ignoring case. Failing that, accept a
      name only if exactly one distinct name appears as a whole word (ignoring
      case) anywhere in the reply.
    - An accepted name other than `last` returns (name, "llm"). Anything else
      (no name, two names, unknown, or `last`) returns
      (round_robin_next(transcript, agent_names), "fallback").
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2: termination -------------------------------------------------------------


def check_termination(
    transcript: list[Message],
    max_round: int,
    stop_phrase: str = STOP_PHRASE,
    approver: str = APPROVER,
) -> Optional[str]:
    """Why the chat should stop now, or None to keep going.

    - An empty transcript raises ValueError.
    - transcript[0] is the Coordinator's request; the turns are what follows.
    - Check in this order:
      1. "approved": the last message is from `approver` and its stripped text
         starts with stop_phrase (case-sensitive, so NOT APPROVED does not
         count).
      2. "repeat": the last message, with whitespace collapsed and casefolded,
         equals an earlier message from the same speaker.
      3. "max_round": the number of turns is max_round or more.
      4. Otherwise None.
    """
    raise NotImplementedError("TODO 2")


# --- TODO 3: the crew runner ---------------------------------------------------------


# One function, so that a crew run reads from top to bottom.
# pylint: disable-next=too-many-locals
def run_crew(
    llm: Any, crew: Crew, inputs: dict, cache: Optional[bool] = None
) -> CrewResult:
    """Run the crew's tasks in order, sequentially or with manager gates.

    Before any model call, raise ValueError for: a process not in PROCESSES; a
    task agent not in crew.roles; a context entry that is not an earlier task;
    or a missing input in task.description.format(**inputs) (name the key).

    Context: None means the previous task's output (nothing for the first
    task); a list means those tasks' outputs, in that order.

    Each attempt is llm.generate(prompt, system=system, cache=cache), with
    (system, prompt) = build_task_prompt(task, role, description,
    context_outputs, feedback, previous).

    Sequential: one attempt per task, no gates; log
    {"task", "agent", "attempt": 1, "problems": None}.

    Hierarchical: after each attempt, problems = task.gate(output) (no gate
    means no problems) and log it. While problems remain and revisions are left
    (crew.max_revisions), re-delegate with feedback=problems and
    previous=output. If problems survive the last revision, return at once with
    final=None and status="halted:<task name>"; the failed output is not added
    to outputs.

    Return CrewResult(final, outputs, log, llm_calls, status), with status
    "completed" and final = the last task's output on success.
    """
    raise NotImplementedError("TODO 3")


# --- Provided: wire your three decisions into team_harness.py ------------------------


def group_chat(
    llm: Any,
    method: str = "round_robin",
    max_round: int = 4,
    terminate: bool = True,
    cache: Optional[bool] = None,
) -> ChatResult:
    """The chat loop (team_harness.run_chat) using your TODO 1 and TODO 2."""
    return run_chat(
        llm,
        method,
        max_round,
        terminate,
        cache,
        select=select_speaker_auto,
        check=check_termination,
    )


def compare(llm: Any, chat_trials: int = 2) -> list[dict]:
    """Both coordination models on the same job, side by side."""
    return compare_runs(llm, group_chat, run_crew, chat_trials)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    walkthrough(
        select=select_speaker_auto,
        check=check_termination,
        crew_runner=run_crew,
        chat=group_chat,
        compare=compare,
    )


if __name__ == "__main__":
    main()
