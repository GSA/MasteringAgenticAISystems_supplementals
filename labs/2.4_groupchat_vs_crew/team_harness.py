"""
Chapter 2.4 Lab: the provided half (read it, but you do not need to edit it).

Data types, prompts, the group chat loop, the We Do views and the comparison
table. The three decisions you implement live in starter.py, and this module
receives them as arguments, so it works with your version or the solution's.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from notice_data import (
    AGENT_DESCRIPTIONS,
    AGENT_NAMES,
    COORDINATOR_MESSAGE,
    FACT_SHEET,
    FACTS_OK,
    GOOD_NOTICE,
    INTERNAL_MARKERS,
    PERSONAS,
    ROLES,
    TASK_SPECS,
    check_notice,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

APPROVER = "FactChecker"
STOP_PHRASE = "APPROVED"
PROCESSES = ("sequential", "hierarchical")


# ---------------------------------------------------------------------------
# Provided: data types
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """One entry in the group chat's shared transcript."""

    speaker: str
    content: str


@dataclass
class Role:
    """A crew member, with CrewAI's three descriptive fields."""

    role: str
    goal: str
    backstory: str


@dataclass
class Task:
    """One deliverable. context=None means "the previous task's output"."""

    name: str
    description: str
    expected_output: str
    agent: str
    context: Optional[list[str]] = None
    gate: Optional[Callable[[str], list[str]]] = None


@dataclass
class Crew:
    """Roles plus tasks plus the process that runs them."""

    roles: dict[str, Role]
    tasks: list[Task]
    process: str
    max_revisions: int = 1


@dataclass
class CrewResult:
    """What a crew run produced. final is None when the crew halted."""

    final: Optional[str]
    outputs: dict[str, str]
    log: list[dict]
    llm_calls: int
    status: str  # "completed" or "halted:<task name>"


@dataclass
class ChatResult:
    """What a group chat run produced."""

    transcript: list[Message]
    reason: str
    llm_calls: int
    speakers: list[str]
    selections: list[str]  # per turn: round_robin, first, llm, or fallback
    draft: Optional[str]


# ---------------------------------------------------------------------------
# Provided: helpers and prompts
# ---------------------------------------------------------------------------


def make_crew(process: str, max_revisions: int = 1) -> Crew:
    """The lab's three-task crew, built from notice_data."""
    roles = {key: Role(**spec) for key, spec in ROLES.items()}
    tasks = [Task(**spec) for spec in TASK_SPECS]
    return Crew(roles, tasks, process, max_revisions)


def last_agent_speaker(
    transcript: list[Message], agent_names: list[str]
) -> Optional[str]:
    """The latest speaker who is an agent (the Coordinator is not), or None."""
    for message in reversed(transcript):
        if message.speaker in agent_names:
            return message.speaker
    return None


def round_robin_next(transcript: list[Message], agent_names: list[str]) -> str:
    """The agent after the last agent speaker, cycling; the first one at start."""
    last = last_agent_speaker(transcript, agent_names)
    if last is None:
        return agent_names[0]
    return agent_names[(agent_names.index(last) + 1) % len(agent_names)]


def latest_draft(transcript: list[Message]) -> Optional[str]:
    """The last message from the Writer or the Editor, or None."""
    for message in reversed(transcript):
        if message.speaker in ("Writer", "Editor"):
            return message.content
    return None


def render_transcript(transcript: list[Message]) -> str:
    """The shared history, as every agent sees it."""
    return "\n\n".join(f"{m.speaker}: {m.content}" for m in transcript)


def build_agent_prompt(name: str, transcript: list[Message]) -> str:
    """The prompt for one chat turn: the whole conversation so far."""
    return (
        "Group conversation so far:\n\n"
        + render_transcript(transcript)
        + f"\n\nYou are {name}. Write your next message."
    )


def build_selector_prompt(transcript: list[Message], names: list[str]) -> str:
    """The prompt that asks a model who should speak next."""
    people = "\n".join(f"- {n}: {AGENT_DESCRIPTIONS.get(n, '')}" for n in names)
    last = last_agent_speaker(transcript, names) or "nobody"
    return (
        f"You coordinate a group chat. Participants:\n{people}\n\n"
        f"Conversation so far:\n\n{render_transcript(transcript)}\n\n"
        f"The last speaker was {last}. Who should speak next? "
        f"Reply with exactly one name from: {', '.join(names)}."
    )


def build_task_prompt(
    task: Task,
    role: Role,
    description: str,
    context_outputs: list[str],
    feedback: Optional[list[str]] = None,
    previous: Optional[str] = None,
) -> tuple[str, str]:
    """(system text, prompt) for one crew task attempt: only what is needed."""
    system = f"You are the {role.role}. Goal: {role.goal}. Background: {role.backstory}"
    prompt = f"Task: {description}\nExpected output: {task.expected_output}\n"
    if context_outputs:
        prompt += (
            "\nContext from earlier tasks:\n---\n"
            + "\n---\n".join(context_outputs)
            + "\n"
        )
    if feedback:
        prompt += (
            f"\nYour previous attempt:\n{previous}\n\n"
            "The manager rejected it for these reasons:\n- "
            + "\n- ".join(feedback)
            + "\nRevise it.\n"
        )
    return system, prompt + "\nReply with the output only."


# ---------------------------------------------------------------------------
# Provided: the group chat loop
# ---------------------------------------------------------------------------


def run_chat(
    llm: Any,
    method: str,
    max_round: int,
    terminate: bool,
    cache: Optional[bool],
    *,
    select: Callable[..., tuple[str, str]],
    check: Callable[..., Optional[str]],
) -> ChatResult:
    """Run the Writer/Editor/FactChecker chat until it stops.

    method is "round_robin" or "auto" (the model picks each speaker).
    terminate=True asks `check` (your check_termination) before every turn;
    terminate=False only stops at max_round. The loop itself never exceeds
    max_round turns: if check_termination lets it get that far, the reason reads
    "hard_cap".
    """
    if method not in ("round_robin", "auto"):
        raise ValueError(f"unknown speaker selection method: {method!r}")
    transcript = [Message("Coordinator", COORDINATOR_MESSAGE)]
    speakers: list[str] = []
    selections: list[str] = []
    calls = 0
    while True:
        reason = check(transcript, max_round) if terminate else None
        if reason is None and len(speakers) >= max_round:
            reason = "hard_cap" if terminate else "max_round"
        if reason is not None:
            break
        if method == "auto":
            name, how = select(llm, transcript, AGENT_NAMES, cache=cache)
            calls += how in ("llm", "fallback")
        else:
            name, how = round_robin_next(transcript, AGENT_NAMES), "round_robin"
        reply = llm.generate(
            build_agent_prompt(name, transcript), system=PERSONAS[name], cache=cache
        )
        calls += 1
        transcript.append(Message(name, reply.strip()))
        speakers.append(name)
        selections.append(how)
    return ChatResult(
        transcript, reason, calls, speakers, selections, latest_draft(transcript)
    )


# ---------------------------------------------------------------------------
# Provided: the We Do views and the comparison table
# ---------------------------------------------------------------------------


def show_team() -> None:
    """Print who is in the chat and what the crew must deliver."""
    print("Group chat: every agent sees the whole conversation")
    for name in AGENT_NAMES:
        print(f"  {name:<12} {AGENT_DESCRIPTIONS[name]}")
    crew = make_crew("sequential")
    print("\nCrew: three roles")
    for key, role in crew.roles.items():
        print(f"  {key:<8} {role.role}: {role.goal}")
    print("\nCrew: three tasks, run in this order")
    print(f"  {'Task':<15}{'Agent':<9}{'Context':<17}Gate (hierarchical only)")
    for task in crew.tasks:
        if task.context is None:
            context = "previous output"
        else:
            context = ", ".join(task.context) or "none"
        gate = getattr(task.gate, "__name__", "none")
        print(f"  {task.name:<15}{task.agent:<9}{context:<17}{gate}")


def _verdict(text: Optional[str]) -> tuple[str, list[str]]:
    if text is None:
        return "NO DRAFT", []
    problems = check_notice(text)
    if not problems:
        return "PASS", []
    plural = "" if len(problems) == 1 else "s"
    return f"FAIL ({len(problems)} problem{plural})", problems


def print_chat(result: ChatResult) -> None:
    """One line per turn, then what happened after the first approval."""
    first_approval = None
    turns = result.transcript[1:]
    for number, (message, how) in enumerate(zip(turns, result.selections), 1):
        flat = " ".join(message.content.split())[:80]
        approved = message.speaker == APPROVER and message.content.startswith(
            STOP_PHRASE
        )
        if approved and first_approval is None:
            first_approval = number
        note = " (fallback)" if how == "fallback" else ""
        mark = "  [APPROVED]" if approved else ""
        print(f"{number}. {message.speaker}{note}: {flat}{mark}")
    print(f"Stopped by: {result.reason}, after {result.llm_calls} LLM calls")
    if first_approval is None:
        print("turns after first APPROVED: n/a (no turn started with APPROVED)")
    else:
        print(f"turns after first APPROVED: {len(turns) - first_approval}")
    verdict, problems = _verdict(result.draft)
    print(f"notice check on the latest draft: {verdict}")
    for problem in problems:
        print(f"  - {problem}")


def _visible(*texts: str) -> str:
    joined = " ".join(texts).casefold()
    return "YES" if any(m.casefold() in joined for m in INTERNAL_MARKERS) else "NO"


def show_prompts() -> None:
    """What turn 2 of the chat sends, next to what the drafting task sends."""
    transcript = [
        Message("Coordinator", COORDINATOR_MESSAGE),
        Message("Writer", GOOD_NOTICE),
    ]
    system = PERSONAS["Editor"]
    prompt = build_agent_prompt("Editor", transcript)
    print(f"--- Group chat, turn 2 (Editor) ---\n{system}\n\n{prompt}")
    print(f"internal note visible: {_visible(system, prompt)}\n")
    crew = make_crew("sequential")
    task = crew.tasks[1]
    system, prompt = build_task_prompt(
        task, crew.roles[task.agent], task.description, [FACTS_OK]
    )
    print(f"--- Crew task {task.name} ---\n{system}\n\n{prompt}")
    print(f"internal note visible: {_visible(system, prompt)}")


def _chat_row(label: str, result: ChatResult) -> dict:
    verdict, problems = _verdict(result.draft)
    return {
        "run": label,
        "order": ">".join(name[0] for name in result.speakers),
        "status": result.reason,
        "calls": result.llm_calls,
        "check": verdict,
        "problems": problems,
        "speakers": result.speakers,
        "selections": result.selections,
    }


def _crew_row(process: str, result: CrewResult) -> dict:
    if result.final is None:
        verdict = f"HALTED at {result.status.split(':', 1)[-1]}"
        problems = list(result.log[-1]["problems"] or [])
    else:
        verdict, problems = _verdict(result.final)
    return {
        "run": f"crew {process}",
        "order": ">".join(entry["agent"][:2] for entry in result.log),
        "status": result.status,
        "calls": result.llm_calls,
        "check": verdict,
        "problems": problems,
    }


def compare_runs(
    llm: Any,
    chat: Callable[..., ChatResult],
    crew_runner: Callable[..., CrewResult],
    chat_trials: int = 2,
) -> list[dict]:
    """Run both coordination models on the same job and print them side by side.

    Auto trial 1 may reuse cached replies; later auto trials never do, because
    a cached replay would look deterministic when the model is not. "Calls" is
    what each run asked for; labkit.report() shows what used your quota.
    """
    if llm is None:
        print("SKIP: no model backend, so there is nothing to compare")
        return []

    def chat_run(label: str, method: str, **options: Any) -> dict:
        return _chat_row(label, chat(llm, method, **options))

    def crew_run(process: str) -> dict:
        inputs = {"fact_sheet": FACT_SHEET}
        return _crew_row(process, crew_runner(llm, make_crew(process), inputs))

    plan: list[tuple[str, Callable[[], dict]]] = []
    label = "chat round-robin"
    plan.append((label, partial(chat_run, label, "round_robin", max_round=5)))
    for trial in range(1, chat_trials + 1):
        label = f"chat auto #{trial}"
        cache = None if trial == 1 else False
        plan.append((label, partial(chat_run, label, "auto", max_round=4, cache=cache)))
    for process in PROCESSES:
        plan.append((f"crew {process}", partial(crew_run, process)))

    print(f"{'Run':<19}{'Order':<19}{'Reason/status':<22}{'Calls':>5}  Notice check")
    rows = []
    for label, run in plan:
        try:
            row = run()
        except NotImplementedError as exc:
            print(f"{label:<19}{exc} (not finished)")
            continue
        rows.append(row)
        print(
            f"{row['run']:<19}{row['order']:<19}{row['status']:<22}"
            f"{row['calls']:>5}  {row['check']}"
        )
    print("Chat order: W=Writer, E=Editor, F=FactChecker, one letter per turn.")
    print("Crew order: an=analyst, wr=writer, ed=editor, one entry per attempt.")
    _summary(rows, chat_trials)
    return rows


def _summary(rows: list[dict], chat_trials: int) -> None:
    chats = [row for row in rows if "speakers" in row]
    if chat_trials < 2 or len(chats) != chat_trials + 1:
        print("Chat summary: n/a (it needs every chat run, with 2 or more auto)")
    else:
        _chat_summary(chats)
    if any(row["problems"] for row in rows):
        print("Problems found:")
    for row in rows:
        if row["problems"]:
            print(f"  {row['run']}: {'; '.join(row['problems'])}")


def _chat_summary(chats: list[dict]) -> None:
    auto = chats[1:]
    same = all(row["speakers"] == auto[0]["speakers"] for row in auto)
    print(f"auto speaker sequences identical: {'YES' if same else 'NO'}")
    approved = [row for row in chats if row["status"] == "approved"]
    wrong = sum(row["check"] != "PASS" for row in approved)
    print(
        f"approved by FactChecker but failed check_notice: {wrong} of "
        f"{len(chats)} chat runs ({len(approved)} approved)"
    )
    chosen = [how for row in auto for how in row["selections"] if how != "first"]
    print(
        f"auto speaker choices made by the fallback: "
        f"{chosen.count('fallback')} of {len(chosen)}"
    )


def _finished(probe: Callable[[], Any]) -> bool:
    try:
        probe()
    except NotImplementedError:
        return False
    except ValueError:
        return True  # run_crew correctly rejects the probe's made-up process
    return True


def walkthrough(
    *,
    select: Callable[..., Any],
    check: Callable[..., Any],
    crew_runner: Callable[..., Any],
    chat: Callable[..., ChatResult],
    compare: Callable[[Any], Any],
) -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    import labkit  # pylint: disable=import-outside-toplevel

    print("We Do 1: the two teams\n")
    show_team()
    print("\nWe Do 2: a round-robin chat with no termination check\n")
    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    if llm is None:
        print("SKIP: no model backend, so there is no live chat to show")
    else:
        print_chat(chat(llm, "round_robin", max_round=4, terminate=False))
    print("\nWe Do 3: what each design sends to the model\n")
    show_prompts()
    print()
    start = [Message("Coordinator", COORDINATOR_MESSAGE)]
    probes: list[tuple[str, Callable[[], Any]]] = [
        ("TODO 1", lambda: select(None, start, AGENT_NAMES)),
        ("TODO 2", lambda: check(start, 4)),
        ("TODO 3", lambda: crew_runner(None, Crew({}, [], "probe"), {})),
    ]
    done = [_finished(probe) for _, probe in probes]
    for (name, _), finished in zip(probes, done):
        print(f"{name}: {'done' if finished else 'not finished'}")
    if all(done) and llm is not None:
        print()
        compare(llm)
    if llm is not None:
        labkit.report()
