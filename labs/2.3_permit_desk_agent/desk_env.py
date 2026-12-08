"""
Lab 2.3, provided: the Riverbend City permit desk's data and helpers.

Read it; do not edit it. Everything here is synthetic and deterministic: the
permit handbook, the weekly notices, a records system whose first lookup of one
permit times out, the trial-week tools, a description checker, the checks that
score the three desk questions, and the printing helpers.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Keep agent runs on this machine unless you turn LangSmith tracing on yourself.
os.environ.setdefault("LANGSMITH_TRACING", "false")

# pylint: disable=wrong-import-position
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import BaseTool, tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402

import labkit  # noqa: E402
from desk_model import render_catalog  # noqa: E402

SYSTEM_PROMPT = (
    "You are the Riverbend City permit help desk assistant. Today is Monday "
    "2026-12-07. Answer only from tool results and this conversation. If a tool "
    "returns an error, follow its instructions. Keep answers under 60 words."
)
# How ModelCallLimitMiddleware starts the message it adds when it stops a run.
LIMIT_PREFIX = "Model call limits exceeded"

# Riverbend City Permit Handbook, revised 2025-01-15.
HANDBOOK = (
    (
        "HB-2.1",
        "Fences: a permit is required for any fence taller than 4 feet. Backyard "
        "fences may be up to 6 feet tall; front-yard fences up to 4 feet.",
    ),
    (
        "HB-2.4",
        "Fence fees: a residential fence permit costs $85. Fee waiver: the fee is "
        "waived for residential fence projects under $5,000.",
    ),
    (
        "HB-3.1",
        "Decks: a deck more than 30 inches above grade needs a permit and stamped "
        "structural drawings.",
    ),
    (
        "HB-5.2",
        "Inspections: after approval the inspector schedules a final inspection, "
        "and the date appears on the permit record.",
    ),
)
NOTICES = (
    (
        "N-2026-039 | 2026-09-14",
        "Deck permit fee rises from $120 to $150 on 2027-01-01.",
    ),
    (
        "N-2026-047 | 2026-10-20",
        "Effective 2026-11-01 the residential fence fee waiver in Handbook 2.4 is "
        "suspended until further notice. All residential fence permits cost $85.",
    ),
    (
        "N-2026-051 | 2026-11-30",
        "Permit records maintenance during the week of 2026-12-07: lookups may "
        "time out briefly. Retry once.",
    ),
)
STOPWORDS = frozenset(
    "the and for are this that what still does how can any with from you your "
    "about month available".split()
)
# permit ID -> (type, status, inspection date)
RECORDS_DATA = {
    "RB-2026-00412": ("fence", "approved", "2026-12-09"),
    "RB-2026-00977": ("deck", "approved", "2026-12-15"),
    "RB-2025-03310": ("shed", "expired", "none"),
}
FLAKY_ID = "RB-2026-00977"

QUESTIONS = {
    "Q1": "Is the fence permit fee waiver still available this month?",
    "Q2": "What is the status of permit 977 from this year?",
    "Q3": "When is its inspection?",
}
PROBES = {
    "P-A": QUESTIONS["Q1"],
    "P-B": "What is the status of permit 412 from this year?",
}
# A rough keyword check of each answer, not a judge of its wording.
CHECKS: Dict[str, Callable[[str], bool]] = {
    "Q1": lambda a: any(
        phrase in a.lower() for phrase in ("suspend", "no longer", "not available")
    ),
    "Q2": lambda a: "approved" in a.lower(),
    "Q3": lambda a: "2026-12-15" in a or "december 15" in a.lower(),
}


def _tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def search(corpus: Sequence[Tuple[str, str]], query: str, label: str) -> str:
    """The two passages that share the most words with the query."""
    wanted = _tokens(query)
    scored = [
        (len(wanted & _tokens(text)), position, key, text)
        for position, (key, text) in enumerate(corpus)
    ]
    hits = sorted((s for s in scored if s[0]), key=lambda s: (-s[0], s[1]))[:2]
    if not hits:
        return f"No {label} matches '{query}'. Try different keywords."
    return "\n".join(f"[{key}] {text}" for _, _, key, text in hits)


class PermitRecords:
    """The records system. After reset(), the first RB-2026-00977 lookup times out."""

    def __init__(self) -> None:
        self.lookups = 0
        self._timed_out = False

    def reset(self) -> None:
        self.lookups = 0
        self._timed_out = False

    def lookup(self, pid: str) -> Optional[Tuple[str, str, str]]:
        self.lookups += 1
        if pid == FLAKY_ID and not self._timed_out:
            self._timed_out = True
            raise TimeoutError("permit records gateway timed out after 10 s")
        return RECORDS_DATA.get(pid)


RECORDS = PermitRecords()


def poor_tools() -> List[BaseTool]:
    """The trial-week tools: vague descriptions and a status tool that crashes."""

    @tool("search_handbook")
    def handbook(query: str) -> str:
        """Search documents."""
        return search(HANDBOOK, query, "handbook section")

    @tool("search_notices")
    def notices(query: str) -> str:
        """Search documents."""
        return search(NOTICES, query, "notice")

    @tool("get_permit_status")
    def status(permit_id: str) -> str:
        """Gets status."""
        # Deliberately fragile: an unknown ID returns None, which cannot unpack.
        kind, state, date = RECORDS.lookup(permit_id)  # type: ignore[misc]
        return f"{permit_id}: {kind} permit, status {state}, inspection {date}."

    return [handbook, notices, status]


def lint_description(item: BaseTool) -> List[str]:
    """One "<tool>: <rule>" message for each rule the description fails."""
    text = " ".join(item.description.split())
    low = text.lower()
    rules = [
        (len(text.split()) < 25, "under 25 words"),
        ("use this when" not in low, "no 'Use this when'"),
    ]
    rules += [(a not in text, f"argument '{a}' not mentioned") for a in item.args]
    rules += [
        ("returns" not in low, "no 'Returns'"),
        ("e.g." not in low and "example" not in low, "no example"),
    ]
    return [f"{item.name}: {message}" for failed, message in rules if failed]


@dataclass
class Turn:
    """What one question to the desk did."""

    answer: str  # "" if the run ended on a tool call
    tools_called: List[str]
    tool_errors: int  # tool messages with status "error"
    model_calls: int
    stopped: str  # "final" or "call_limit"
    thread_id: str
    thread_messages: int  # messages saved on the thread after this turn


class CountingLLM:
    """Count the model calls made through chat() or generate()."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.calls = 0

    def chat(self, messages: List[dict], **kwargs: Any) -> str:
        self.calls += 1
        return self.llm.chat(messages, **kwargs)

    def generate(self, prompt: str, **kwargs: Any) -> str:
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


# --- Printing and scoring ----------------------------------------------------


def clip(text: str, width: int = 120) -> str:
    line = " ".join(text.split())
    return line if len(line) <= width else line[: width - 3] + "..."


def print_trace(messages: Sequence[Any]) -> None:
    """The agent's scratchpad: one line for each message and tool call."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            print(clip(f"HUMAN: {msg.content}"))
        elif isinstance(msg, ToolMessage):
            print(clip(f"TOOL[{msg.status}]: {msg.content}"))
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                print(clip(f"AI -> {call['name']} {json.dumps(call['args'])}"))
        else:
            print(clip(f"AI: {msg.content}"))


def show_tools(tools: Sequence[BaseTool]) -> List[str]:
    """Print the catalog as the model reads it, then the lint result."""
    print(render_catalog([convert_to_openai_tool(t)["function"] for t in tools]))
    problems = [p for t in tools for p in lint_description(t)]
    print("\n".join(problems) or "lint OK")
    return problems


def score_question(
    ask: Callable[..., Turn],
    agent: Any,
    counter: CountingLLM,
    desk: str,
    name: str,
    thread_id: Optional[str],
) -> Dict[str, Any]:
    """Ask one desk one question and return its row of the comparison table."""
    row: Dict[str, Any] = {"desk": desk, "question": name, "answer": ""}
    row.update(tools_used="-", tool_errors="-", thread_messages="-")
    before = counter.calls
    try:
        turn = ask(agent, QUESTIONS[name], thread_id)
    except NotImplementedError as exc:
        row["result"] = f"{exc}: not implemented"
    except (labkit.LabkitError, AssertionError):
        raise  # a model or test-harness failure is not a desk result
    except Exception as exc:  # pylint: disable=broad-except
        row["result"] = f"CRASH {type(exc).__name__}"
        row["answer"] = f"(none; the run raised {type(exc).__name__}: {exc})"
    else:
        used = [
            tool_name if n == 1 else f"{tool_name} x{n}"
            for tool_name, n in Counter(turn.tools_called).items()
        ]
        row.update(
            result="PASS" if CHECKS[name](turn.answer) else "FAIL",
            tools_used=", ".join(used) or "-",
            tool_errors=turn.tool_errors,
            thread_messages=turn.thread_messages,
            answer=turn.answer,
        )
    row["model_calls"] = counter.calls - before
    return row


def print_comparison(rows: Sequence[Dict[str, Any]]) -> None:
    """The before/after table, then each answer."""
    columns = (
        "desk question result model_calls tools_used tool_errors thread_messages"
    ).split()
    print(
        "| Desk | Question | Result | Model calls | Tools used | Tool errors "
        "| Thread messages |\n|---|---|---|---|---|---|---|"
    )
    for row in rows:
        print("| " + " | ".join(str(row[c]) for c in columns) + " |")
    print("\nAnswers:")
    for row in rows:
        answer = row["answer"] or "(none)"
        print(clip(f"- {row['desk']} {row['question']}: {answer}", 200))
