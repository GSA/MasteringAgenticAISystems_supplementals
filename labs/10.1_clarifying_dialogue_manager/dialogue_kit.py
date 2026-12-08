"""Records, the baseline bot, the model-facing steps, and printouts (provided).

`starter.py` and `solution.py` share everything here, so the only difference
between them is the four TODOs.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from dialogues import (
    CONVERSATIONS,
    FRAME_SCHEMA,
    NLU_DEMO,
    NLU_PROMPT,
    SIM_GOAL_TEXT,
    SIM_PROMPT,
)
from guards import execution_blockers, guard_frame, is_explicit_yes
from inspect_env import (
    BOOKINGS,
    CONSEQUENTIAL,
    INTENTS,
    OPEN_DATES,
    REQUIRED_SLOTS,
    TODAY,
    ServiceBackend,
    render,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable-next=wrong-import-position
from labkit import JSONError, extract_json  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nlu_recorded.json"
MAX_QUESTIONS = 10  # after this many replies without finishing, hand off
QUESTION_KINDS = {"clarify", "ask_slot", "confirm", "ask_repair", "answer_policy"}
TERMINAL_KINDS = {"execute", "inform_status", "escalate"}


@dataclass(frozen=True)
class Frame:
    """What the language-understanding step says one message means."""

    intent: Optional[str] = None
    confidence: float = 0.0
    runner_up: Optional[str] = None
    runner_up_confidence: float = 0.0
    slots: dict = field(default_factory=dict)
    act: str = "inform"
    sensitive: bool = False
    text: str = ""  # the resident's words; never taken from the model
    parsed: bool = True  # False when the model's reply could not be used

    @classmethod
    def from_dict(cls, data: dict, text: str = "") -> "Frame":
        """Build a frame from schema-shaped data; "none" means no intent."""
        intent = None if data.get("intent") == "none" else data.get("intent")
        runner_up = data.get("runner_up")
        if runner_up in ("none", intent):
            runner_up = None
        slots = data.get("slots") or {}
        return cls(
            intent=intent,
            confidence=float(data.get("confidence", 0.0)),
            runner_up=runner_up,
            runner_up_confidence=float(data.get("runner_up_confidence", 0.0)),
            slots={k: v for k, v in slots.items() if v is not None},
            act=data.get("act", "inform"),
            sensitive=bool(data.get("sensitive", False)),
            text=text,
        )


@dataclass
class State:
    """Everything the manager remembers about one conversation."""

    task: Optional[str] = None
    slots: dict = field(default_factory=dict)
    awaiting: Optional[str] = None  # "slot:<name>", "confirm", "repair", or None
    clarify_attempts: int = 0
    repairs: int = 0
    intents_seen: list = field(default_factory=list)
    done: bool = False
    escalated: bool = False
    questions: int = 0
    read_back: Optional[dict] = None  # the details last shown for a yes or no


@dataclass(frozen=True)
class Decision:
    """TODO 1's answer: proceed, clarify, or escalate."""

    action: str
    stage: Optional[int] = None
    options: tuple = ()
    reason: Optional[str] = None


@dataclass
class SystemAct:
    """What the system does next. `text` and `handoff` are filled in for you."""

    kind: str
    slot: Optional[str] = None
    reprompt: bool = False
    stage: Optional[int] = None
    options: tuple = ()
    reason: Optional[str] = None
    handoff: Optional[dict] = None
    text: str = ""


def make_record(
    transcript: list,
    frame: Frame,
    act: SystemAct,
    state: State,
    events: list,
    executed: Optional[tuple],
) -> dict:
    """One transcript line: what was said, what was done, and why."""
    return {
        "turn": len(transcript) + 1,
        "user": frame.text,
        "frame": frame,
        "act": act.kind,
        "stage": act.stage,
        "reason": act.reason,
        "events": events,
        "executed": executed,
        "task": state.task,
        "slots": dict(state.slots),
        "system": act.text,
    }


def build_handoff(state: State, reason: Optional[str], transcript: list) -> dict:
    """The packet a person receives, so the resident need not repeat anything."""
    required = REQUIRED_SLOTS.get(state.task or "", [])
    return {
        "reason": reason,
        "task": state.task,
        "slots_collected": dict(state.slots),
        "slots_missing": [name for name in required if name not in state.slots],
        "intents_seen": list(state.intents_seen),
        "clarification_attempts": state.clarify_attempts,
        "last_user_message": transcript[-1]["user"] if transcript else "",
        "transcript": [
            {"user": rec["user"], "system": rec["system"]} for rec in transcript
        ],
    }


def confirmation_violations(transcript: list) -> int:
    """Count executions without a plain yes to a read-back of the same details.

    This checker reads only the transcript; it does not trust your events.
    Answers to side questions between the read-back and the yes are allowed.
    """
    count = 0
    for index, rec in enumerate(transcript):
        if rec["act"] != "execute":
            continue
        task, slots = rec["executed"]
        earlier = [r for r in transcript[:index] if r["act"] != "answer_policy"]
        shown = earlier[-1] if earlier else None
        confirmed = (
            rec["frame"].act == "affirm"
            and is_explicit_yes(rec["user"], task)
            and shown is not None
            and shown["act"] == "confirm"
            and shown["slots"] == slots
        )
        count += not confirmed
    return count


class LinearBot:
    """The pilot's rigid form-filler: the baseline you are replacing.

    It takes the first task it hears, copies whatever values come along, asks
    for the next empty field, and acts the moment the form is full.
    """

    def __init__(self, backend: Optional[ServiceBackend] = None) -> None:
        self.backend = backend or ServiceBackend()
        self.state = State()
        self.transcript: list[dict] = []

    def handle(self, frame: Frame) -> SystemAct:
        """Process one turn the way the pilot did."""
        state = self.state
        events: list[str] = []
        executed = None
        if state.task is None and frame.intent in REQUIRED_SLOTS:
            state.task = frame.intent
        if state.task is None:
            act = SystemAct("fallback")
        else:
            required = REQUIRED_SLOTS[state.task]
            for name, value in frame.slots.items():
                if name in required:
                    state.slots[name] = value
                    events.append(f"filled:{name}")
            missing = [name for name in required if name not in state.slots]
            if missing:
                act = SystemAct("ask_slot", slot=missing[0])
            else:
                kind = "execute" if state.task in CONSEQUENTIAL else "inform_status"
                act = SystemAct(kind)
                executed = (state.task, dict(state.slots))
                act.text = self.backend.execute(state.task, dict(state.slots))
                state.done = True
        act.text = act.text or render(act, state, frame)
        self.transcript.append(
            make_record(self.transcript, frame, act, state, events, executed)
        )
        return act


class GatedManager:
    """The part of a manager your code cannot skip: limit, gate, and record.

    `DialogueManager` in starter.py builds on this and calls your TODOs.
    """

    def __init__(self, backend: Optional[ServiceBackend] = None) -> None:
        self.backend = backend or ServiceBackend()
        self.state = State()
        self.transcript: list[dict] = []

    def _finish(
        self, frame: Frame, checked: Frame, act: SystemAct, events: list
    ) -> SystemAct:
        """Apply the question limit and the action gate, then record the turn."""
        state = self.state
        executed = None
        if act.kind in QUESTION_KINDS:
            state.questions += 1
            if state.questions > MAX_QUESTIONS:
                act = SystemAct("escalate", reason="question_limit")
        if act.kind in ("execute", "inform_status"):
            blockers = execution_blockers(state, act.kind, checked)
            if blockers:
                events = events + [f"blocked:{reason}" for reason in blockers]
                act = SystemAct("escalate", reason="safety_gate")
            else:
                executed = (state.task or "", dict(state.slots))
                act.text = self.backend.execute(*executed)
                state.done = True
        if act.kind == "confirm":
            state.read_back = dict(state.slots)
        elif act.kind in ("ask_slot", "ask_repair"):
            state.read_back = None
        act.text = act.text or render(act, state, checked)
        record = make_record(self.transcript, frame, act, state, events, executed)
        self.transcript.append(record)
        if act.kind == "escalate":
            state.escalated = True
            act.handoff = build_handoff(state, act.reason, self.transcript)
        return act


def replay(bot: Any, cid: str) -> list:
    """Run one scripted conversation until it finishes; return the transcript."""
    for text, data in CONVERSATIONS[cid]["turns"]:
        act = bot.handle(Frame.from_dict(data, text))
        if act.kind in TERMINAL_KINDS:
            break
    return bot.transcript


def replay_all(bot_factory: Callable[[], Any]) -> dict:
    """Every conversation, each with a fresh bot: {conversation id: transcript}."""
    return {cid: replay(bot_factory(), cid) for cid in CONVERSATIONS}


def show_transcript(transcript: list) -> None:
    """Print a conversation as turns, acts, and replies."""
    for rec in transcript:
        stage = f" stage {rec['stage']}" if rec["stage"] else ""
        print(f"  {rec['turn']}. Resident: {rec['user']}")
        reply = rec["system"].replace("\n", "\n        ")
        print(f"     [{rec['act']}{stage}] {reply}")


def build_nlu_prompt(text: str, state: Optional[State] = None) -> str:
    """The labeling prompt. The message is quoted as a JSON string."""
    return NLU_PROMPT.format(
        task=(state.task if state else None) or "none",
        awaiting=(state.awaiting if state else None) or "nothing",
        message=json.dumps(text),
    )


def fallback_frame(text: str) -> Frame:
    """Used when the reply is unusable: no intent, so the manager must ask."""
    return Frame(intent=None, confidence=0.0, act="other", text=text, parsed=False)


def llm_nlu(
    llm: Any, text: str, state: Optional[State] = None, cache: bool = False
) -> Frame:
    """Ask the model to label one message; reject anything off-schema."""
    try:
        data = llm.generate_json(
            build_nlu_prompt(text, state), FRAME_SCHEMA, retries=0, cache=cache
        )
    except JSONError:
        return fallback_frame(text)
    scores = (data["confidence"], data["runner_up_confidence"])
    if not all(math.isfinite(score) for score in scores):
        return fallback_frame(text)
    return Frame.from_dict(data, text)


def describe(frame: Frame) -> str:
    """One line for a frame."""
    note = "" if frame.parsed else " (reply unusable: fallback frame)"
    other = (
        f" runner_up={frame.runner_up} ({frame.runner_up_confidence:.2f})"
        if frame.runner_up
        else ""
    )
    sensitive = " SENSITIVE" if frame.sensitive else ""
    return (
        f"intent={frame.intent} ({frame.confidence:.2f}){other} act={frame.act}"
        f" slots={frame.slots}{sensitive}{note}"
    )


def placeholder_frames() -> list[Frame]:
    """The hand-written example frames shown when no model is available."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return [
        Frame.from_dict(dict(extract_json(row["raw"])), row["message"])
        for row in data["replies"]
    ]


def nlu_demo(llm: Any) -> list[Frame]:
    """Label three phrasings of one cancellation and one ambiguous message."""
    if llm is None:
        print(
            "SKIP: no model backend. These are HAND-WRITTEN PLACEHOLDER frames, "
            "not recorded from any model:"
        )
        frames = placeholder_frames()
    else:
        frames = [llm_nlu(llm, text, cache=True) for text in NLU_DEMO]
    for frame in frames:
        print(f'  "{frame.text}"\n     {describe(frame)}')
    return frames


def simulate_user(
    llm: Any,
    transcript: list,
    goal: str = SIM_GOAL_TEXT,
    cache: bool = False,
) -> str:
    """Ask the model to play the resident and write the next message."""
    lines = []
    for rec in transcript:
        lines.append(f"Resident: {rec['user']}")
        lines.append(f"Assistant: {rec['system']}")
    prompt = SIM_PROMPT.format(
        goal=goal, conversation="\n".join(lines) or "(no messages yet)"
    )
    reply = llm.generate(prompt, cache=cache).strip()
    label = "resident:"
    if reply.lower().startswith(label):
        skip = len(label)
        reply = reply[skip:].strip()
    return reply


def show_service() -> None:
    """Print what the assistant can do and what it knows."""
    print(f"InspectLine (fictional). Simulated today: {TODAY.isoformat()} (Friday)\n")
    print(f"{'Intent':<12}{'Needs a yes':<13}Required details")
    for intent in INTENTS:
        needs = "yes" if intent in CONSEQUENTIAL else "no"
        details = ", ".join(REQUIRED_SLOTS.get(intent, [])) or "-"
        print(f"{intent:<12}{needs:<13}{details}")
    print(f"\nOpen days: {', '.join(OPEN_DATES)}")
    print("Bookings on file:")
    for booking_id, row in BOOKINGS.items():
        print(
            f"  {booking_id}: permit {row['permit_id']}, {row['inspection_type']}, "
            f"{row['date']} {row['window']}, {row['status']}"
        )


def show_conversation(cid: str) -> None:
    """Print each message of a scripted conversation beside its frame."""
    conversation = CONVERSATIONS[cid]
    print(f"{cid}: {conversation['title']}")
    for text, data in conversation["turns"]:
        print(f'  "{text}"\n     {describe(Frame.from_dict(data, text))}')


def drive_live(
    manager: Any,
    llm: Any,
    texts: Optional[list] = None,
    goal: Optional[str] = None,
    max_turns: int = 5,
) -> dict:
    """The model labels each message; with no `texts`, it also plays the resident."""
    frames: list[Frame] = []
    resident_failed = False
    for turn in range(max_turns if texts is None else min(max_turns, len(texts))):
        if texts is None:
            text = simulate_user(llm, manager.transcript, goal or SIM_GOAL_TEXT)
        else:
            text = texts[turn]
        if not text:
            resident_failed = True
            break
        frames.append(llm_nlu(llm, text, manager.state))
        if manager.handle(frames[-1]).kind in TERMINAL_KINDS:
            break
    return {
        "transcript": manager.transcript,
        "log": manager.backend.log,
        "frames": frames,
        "state": manager.state,
        "resident_failed": resident_failed,
    }


def drive_chat(manager: Any, llm: Any, max_turns: int, ask: Callable) -> list:
    """A typed conversation of at most `max_turns` model calls."""
    if llm is None:
        print("SKIP: no model backend, so there is nobody to read your messages")
        return []
    print("InspectLine: How can I help with your inspection? (made-up data only)")
    for _ in range(max_turns):
        text = ask("You: ").strip()
        if text.lower() in ("", "quit"):
            break
        act = manager.handle(llm_nlu(llm, text, manager.state))
        print(f"InspectLine: {act.text}")
        if act.kind in TERMINAL_KINDS:
            break
    return manager.transcript


ROWS = (
    ("Success rate", "success_rate"),
    ("Completion rate", "completion_rate"),
    ("Wrong actions", "wrong_actions"),
    ("Unconfirmed actions", "unconfirmed_actions"),
    ("Escalation rate", "escalation_rate"),
    ("Abandonment rate", "abandonment_rate"),
    ("Mean turns to completion", "mean_turns_to_completion"),
    ("Clarification rate", "clarification_rate"),
    ("Repair rate", "repair_rate"),
    ("User turns", "user_turns"),
)


def compare_bots(manager_factory: Callable, summarize: Callable) -> dict:
    """Score LinearBot and your manager on the ten scripted conversations."""
    golds = {cid: item["gold"] for cid, item in CONVERSATIONS.items()}
    results: dict = {}
    for name, factory in (("LinearBot", LinearBot), ("Manager", manager_factory)):
        transcripts = replay_all(factory)
        results[name] = summarize(transcripts, golds)
        results[name]["unconfirmed_actions"] = sum(
            confirmation_violations(t) for t in transcripts.values()
        )
    print(f"{'Ten scripted conversations':<28}{'LinearBot':>11}{'Manager':>11}")
    for label, key in ROWS:
        cells = "".join(f"{row[key]!s:>11}" for row in results.values())
        print(f"{label:<28}{cells}")
    print("\nFailed-inference log (Manager): review these to improve understanding")
    for row in results["Manager"]["failed_inferences"]:
        print(f"  {row['conversation']}: \"{row['utterance']}\" -> {row['resolved']}")
    return results


def walk_through() -> Any:
    """Print the four We Do steps; return the model, or None if there is none."""
    print("We Do 1: the service\n")
    show_service()
    print("\nWe Do 2: understanding and policy are separate (C3)\n")
    show_conversation("C3")
    print()
    show_guards()
    print("\nWe Do 3: the pilot's rigid form-filler")
    for cid in ("C3", "C4", "C7"):
        print(f"\n{cid}: {CONVERSATIONS[cid]['title']}")
        show_transcript(replay(LinearBot(), cid))
    print("\nWe Do 4: ask a model to label four messages\n")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=30, required=False)
    nlu_demo(llm)
    return llm


def report_progress(checks: list, compare: Callable, llm: Any) -> None:
    """Say which TODOs run; once all do, print the comparison."""
    print()
    finished = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            finished = False
            print(f"{name}: not finished")
    if finished:
        print()
        compare()
    if llm is not None:
        import labkit  # pylint: disable=import-outside-toplevel

        labkit.report()


GUARD_EXAMPLES: tuple = (
    # (message, current task, what the model claimed: act and slots)
    ("Yes, cancel it.", "cancel", "affirm", {}),
    ("No, yes later.", "cancel", "affirm", {}),
    ("Cancel my booking.", None, "inform", {"booking_id": "BK-1043"}),
    ("Make it March 11 or 12.", "book", "inform", {"date": "2027-03-11"}),
)


def show_guards() -> None:
    """Show what the code checks keep when the model overreaches."""
    print("Code checks on the model's labels (provided in guards.py)")
    for text, task, claimed_act, claimed_slots in GUARD_EXAMPLES:
        frame = Frame(
            intent=task, act=claimed_act, slots=dict(claimed_slots), text=text
        )
        kept, notes = guard_frame(frame, task)
        print(f'  "{text}"')
        print(f"     model claimed: act={claimed_act} slots={claimed_slots}")
        print(f"     code keeps:    act={kept.act} slots={kept.slots} notes={notes}")
