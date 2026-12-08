"""
Chapter 10.1 Lab: a dialogue manager that clarifies, confirms, and hands off
(reference solution)

InspectLine, the chat assistant of the fictional Riverbend County building
department, books, moves, cancels, and checks inspections. The pilot's rigid
form-filler booked the wrong day, cancelled an inspection that should have been
moved, and trapped a resident who asked for a person.

A language model only labels each message. The code decides what to do.

Run `python3 solution.py` to walk through the lab, or call `compare()` for the
analyst table.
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
    """TODO 1: proceed, ask a clarifying question, or hand off to a person."""
    if frame.act == "request_human" or frame.intent == "human":
        return Decision("escalate", reason="user_request")
    if frame.sensitive:
        return Decision("escalate", reason="sensitive_topic")
    if active_task and (frame.act in ("affirm", "deny") or frame.slots):
        return Decision("proceed")
    margin = (
        round(frame.confidence - frame.runner_up_confidence, 6)
        if frame.runner_up
        else None
    )
    clear = margin is None or margin >= MARGIN
    if frame.intent and frame.confidence >= CONFIDENT and clear:
        return Decision("proceed")
    if attempts >= MAX_CLARIFY:
        return Decision("escalate", reason="repeated_clarification_failure")
    pair = (frame.intent, frame.runner_up) if frame.intent and frame.runner_up else None
    tied = not clear and frame.runner_up_confidence >= TIE_FLOOR
    if pair and tied and attempts < 2:
        return Decision("clarify", stage=2, options=pair)
    stage = attempts + 1
    options = (pair or MENU) if stage == 2 else ()
    return Decision("clarify", stage=stage, options=options)


def update_state(state: State, frame: Frame) -> list[str]:
    """TODO 2: fold one frame into the state and report what changed."""
    if state.task is None:
        raise ValueError("update_state needs an active task")
    required = REQUIRED_SLOTS[state.task]
    events: list[str] = []
    for name in required:
        if name not in frame.slots:
            continue
        value = validate_slot(name, frame.slots[name])
        if value is None:
            events.append(f"rejected:{name}")
        elif name not in state.slots:
            state.slots[name] = value
            events.append(f"filled:{name}")
        elif state.slots[name] != value:
            state.slots[name] = value
            events.append(f"corrected:{name}")
    events += [f"ignored:{n}" for n in sorted(frame.slots) if n not in required]
    if state.awaiting == "confirm":
        changed = any(e.startswith(("corrected:", "rejected:")) for e in events)
        if frame.act == "affirm" and not changed:
            events.append("confirmed")
        elif frame.act == "deny":
            events.append("denied")
    if any(e.startswith("corrected:") or e == "denied" for e in events):
        state.repairs += 1
    return events


def next_action(state: State, events: list[str]) -> SystemAct:
    """TODO 3: choose the next system act and record what it waits for."""
    if state.task is None:
        raise ValueError("next_action needs an active task")
    if "confirmed" in events:
        state.awaiting = None
        return SystemAct("execute")
    rejected = [e.split(":", 1)[1] for e in events if e.startswith("rejected:")]
    missing = [n for n in REQUIRED_SLOTS[state.task] if n not in state.slots]
    if rejected or missing:
        name = (rejected or missing)[0]
        state.awaiting = f"slot:{name}"
        return SystemAct("ask_slot", slot=name, reprompt=bool(rejected))
    if state.task not in CONSEQUENTIAL:
        state.awaiting = None
        return SystemAct("inform_status")
    corrected = any(e.startswith("corrected:") for e in events)
    if "denied" in events and not corrected:
        state.awaiting = "repair"
        return SystemAct("ask_repair")
    state.awaiting = "confirm"
    return SystemAct("confirm")


def score_conversation(transcript: list, gold: dict) -> dict:
    """TODO 4a: score one transcript against what should have happened."""
    done = [r for r in transcript if r["act"] in ("execute", "inform_status")]
    escalations = [r for r in transcript if r["act"] == "escalate"]
    outcome = "completed" if done else "escalated" if escalations else "abandoned"
    executed = [r["executed"] for r in transcript if r["executed"]]
    if gold["outcome"] == "completed":
        wrong = sum(action != gold["action"] for action in executed)
        success = bool(executed) and executed[-1] == gold["action"]
    else:
        wrong = len(executed)
        success = outcome == "escalated" and escalations[0]["reason"] == gold["reason"]
    return {
        "outcome": outcome,
        "user_turns": len(transcript),
        "turns_to_completion": done[0]["turn"] if done else None,
        "clarifications": sum(r["act"] == "clarify" for r in transcript),
        "repair_turns": sum(
            any(e.startswith("corrected:") or e == "denied" for e in r["events"])
            for r in transcript
        ),
        "wrong_actions": wrong,
        "success": success,
    }


def summarize(transcripts: dict, golds: dict) -> dict:
    """TODO 4b: rates over many conversations, plus the failed-inference log."""
    scores = [score_conversation(t, golds[cid]) for cid, t in transcripts.items()]
    count = len(scores)
    turns = sum(s["user_turns"] for s in scores)
    if not count or not turns:
        raise ValueError("summarize needs at least one conversation with a turn")
    times = [
        s["turns_to_completion"]
        for s in scores
        if s["success"] and s["outcome"] == "completed"
    ]
    failed = []
    for cid, transcript in transcripts.items():
        for after, rec in enumerate(transcript, start=1):
            if rec["act"] != "clarify":
                continue
            later = [r for r in transcript[after:] if r["act"] != "clarify"]
            if not later:
                resolved = "abandoned"
            elif later[0]["act"] == "escalate":
                resolved = "escalated"
            else:
                resolved = later[0]["task"]
            failed.append(
                {"conversation": cid, "utterance": rec["user"], "resolved": resolved}
            )
            break

    def share(outcome: str) -> float:
        return round(sum(s["outcome"] == outcome for s in scores) / count, 3)

    return {
        "conversations": count,
        "user_turns": turns,
        "success_rate": round(sum(s["success"] for s in scores) / count, 3),
        "completion_rate": share("completed"),
        "escalation_rate": share("escalated"),
        "abandonment_rate": share("abandoned"),
        "wrong_actions": sum(s["wrong_actions"] for s in scores),
        "mean_turns_to_completion": (
            round(sum(times) / len(times), 3) if times else None
        ),
        "clarification_rate": round(
            sum(s["clarifications"] for s in scores) / turns, 3
        ),
        "repair_rate": round(sum(s["repair_turns"] for s in scores) / turns, 3),
        "failed_inferences": failed,
    }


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
