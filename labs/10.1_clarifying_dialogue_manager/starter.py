"""
Chapter 10.1 Lab: a dialogue manager that clarifies, confirms, and hands off
(starter: complete the four TODOs)

InspectLine, the chat assistant of the fictional Riverbend County building
department, books, moves, cancels, and checks inspections. The pilot's rigid
form-filler booked the wrong day, cancelled an inspection that should have been
moved, and trapped a resident who asked for a person.

A language model only labels each message. The code decides what to do, and you
write that code. The full task for each TODO is in lab.md, "You Do".

Run `python3 starter.py` for the We Do walk-through, then `python3 test_lab.py`.
"""

from __future__ import annotations

from typing import Any, Optional

from dialogue_kit import (
    Decision,
    Frame,
    GatedManager,
    LinearBot,
    State,
    SystemAct,
    build_handoff,
    build_nlu_prompt,
    compare_bots,
    confirmation_violations,
    drive_chat,
    drive_live,
    llm_nlu,
    nlu_demo,
    replay,
    replay_all,
    report_progress,
    show_conversation,
    show_guards,
    show_service,
    show_transcript,
    simulate_user,
    walk_through,
)
from dialogues import CONVERSATIONS
from guards import guard_frame
from inspect_env import CONSEQUENTIAL, REQUIRED_SLOTS, validate_slot

__all__ = [
    "CONSEQUENTIAL",
    "REQUIRED_SLOTS",
    "Decision",
    "DialogueManager",
    "Frame",
    "LinearBot",
    "State",
    "SystemAct",
    "build_handoff",
    "build_nlu_prompt",
    "chat",
    "clarification_decision",
    "compare",
    "confirmation_violations",
    "llm_nlu",
    "next_action",
    "nlu_demo",
    "replay",
    "replay_all",
    "run_live",
    "score_conversation",
    "show_conversation",
    "show_guards",
    "show_service",
    "show_transcript",
    "simulate_user",
    "summarize",
    "update_state",
    "validate_slot",
]

CONFIDENT = 0.70  # proceed at or above this confidence ...
MARGIN = 0.15  # ... and only if the runner-up is at least this far behind
TIE_FLOOR = 0.30  # a runner-up this likely is worth naming to the resident
MAX_CLARIFY = 3  # failed clarifications in a row before a person takes over
MENU = ("book", "reschedule", "cancel", "status")


# ---------------------------------------------------------------------------
# Your work: four TODOs
# ---------------------------------------------------------------------------


def clarification_decision(
    frame: Frame, attempts: int, active_task: Optional[str] = None
) -> Decision:
    """TODO 1: proceed, ask a clarifying question, or hand off to a person.

    Return Decision("proceed"), Decision("clarify", stage=, options=), or
    Decision("escalate", reason=). Use CONFIDENT, MARGIN, TIE_FLOOR,
    MAX_CLARIFY and MENU. The rules, in order, are in lab.md.
    """
    raise NotImplementedError("TODO 1")


def update_state(state: State, frame: Frame) -> list[str]:
    """TODO 2: fold one frame into the state and report what changed.

    Store only values that pass validate_slot, and return events such as
    "filled:date", "corrected:date", "rejected:date", "ignored:topic",
    "confirmed" and "denied". See lab.md.
    """
    raise NotImplementedError("TODO 2")


def next_action(state: State, events: list[str]) -> SystemAct:
    """TODO 3: choose the next system act and record what it waits for.

    Set state.awaiting and return SystemAct("execute"), ("ask_slot", slot=,
    reprompt=), ("inform_status"), ("ask_repair") or ("confirm"). See lab.md.
    """
    raise NotImplementedError("TODO 3")


def score_conversation(transcript: list, gold: dict) -> dict:
    """TODO 4a: score one transcript against what should have happened.

    Return outcome, user_turns, turns_to_completion, clarifications,
    repair_turns, wrong_actions and success. Definitions are in lab.md.
    """
    raise NotImplementedError("TODO 4")


def summarize(transcripts: dict, golds: dict) -> dict:
    """TODO 4b: rates over many conversations, plus the failed-inference log.

    `transcripts` and `golds` are both keyed by conversation id. See lab.md for
    every key to return.
    """
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: the manager that calls your TODOs, and the entry points
# ---------------------------------------------------------------------------


class DialogueManager(GatedManager):
    """Runs TODOs 1 to 3 once per turn, inside the checks from guards.py."""

    def handle(self, frame: Frame) -> SystemAct:
        """Check the frame, decide, and act only if every check passes."""
        state = self.state
        if state.done or state.escalated:
            return self._finish(frame, frame, SystemAct("closed"), [])
        checked, events = guard_frame(frame, state.task)
        if checked.intent and checked.intent not in state.intents_seen:
            state.intents_seen.append(checked.intent)
        decision = clarification_decision(checked, state.clarify_attempts, state.task)
        if decision.action == "escalate":
            act = SystemAct("escalate", reason=decision.reason)
        elif decision.action == "clarify":
            state.clarify_attempts += 1
            # A later "yes" answers this question, not an earlier read-back.
            state.awaiting = state.read_back = None
            act = SystemAct("clarify", stage=decision.stage, options=decision.options)
        elif decision.action == "proceed":
            state.clarify_attempts = 0
            if checked.intent == "policy":  # a detour: the task stays where it is
                act = SystemAct("answer_policy")
            else:
                if state.task is None:
                    state.task = checked.intent
                for note in list(events):
                    if note.startswith("ambiguous:"):  # two values named: ask again
                        state.slots.pop(note.split(":", 1)[1], None)
                changes = update_state(state, checked)
                events += changes
                act = next_action(state, changes)
        else:
            raise ValueError(f"unknown decision {decision.action!r}")
        return self._finish(frame, checked, act, events)


def run_live(
    llm: Any,
    texts: Optional[list] = None,
    goal: Optional[str] = None,
    max_turns: int = 5,
) -> dict:
    """The model labels each message; with no `texts`, it also plays the resident."""
    return drive_live(DialogueManager(), llm, texts, goal, max_turns)


def chat(llm: Any, max_turns: int = 6, ask: Any = input) -> list:
    """Talk to your manager yourself. Type "quit" or an empty line to stop."""
    return drive_chat(DialogueManager(), llm, max_turns, ask)


def compare() -> dict:
    """Score the rigid bot and your manager on the ten scripted conversations."""
    return compare_bots(DialogueManager, summarize)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    llm = walk_through()
    probe = State(task="cancel", slots={"booking_id": "BK-1043"})
    checks = [
        ("TODO 1", lambda: clarification_decision(Frame(), 0)),
        ("TODO 2", lambda: update_state(State(task="cancel"), Frame())),
        ("TODO 3", lambda: next_action(probe, [])),
        (
            "TODO 4",
            lambda: summarize(
                {"C8": replay(LinearBot(), "C8")}, {"C8": CONVERSATIONS["C8"]["gold"]}
            ),
        ),
    ]
    report_progress(checks, compare, llm)


if __name__ == "__main__":
    main()
