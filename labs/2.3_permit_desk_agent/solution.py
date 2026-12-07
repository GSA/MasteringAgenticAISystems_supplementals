"""Lab 2.3 reference solution. `python3 solution.py` runs the offline check."""

from __future__ import annotations

import os
import re  # noqa: F401  (TODO 2)
import sys
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

# pylint: disable=wrong-import-position
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_kit")
)

from langchain.agents import create_agent  # noqa: E402
from langchain.agents.middleware import ModelCallLimitMiddleware  # noqa: E402
from langchain_core.messages import (  # noqa: E402, F401  (TODO 3)
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, ToolException, tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from desk_env import LIMIT_PREFIX  # noqa: E402, F401  (TODO 3 uses it)
from desk_env import (  # noqa: E402
    HANDBOOK,
    NOTICES,
    QUESTIONS,
    RECORDS,
    SYSTEM_PROMPT,
    CountingLLM,
    Turn,
    lint_description,
    poor_tools,
    print_comparison,
    print_trace,
    score_question,
    search,
    show_tools,
)
from desk_model import desk_model  # noqa: E402


@tool
def search_handbook(query: str) -> str:
    """Search the Riverbend City Permit Handbook (revised 2025-01-15) for standing
    rules: which projects need a permit, size limits, standard fees, and how
    inspections work. Use this when the question is about a general rule that rarely
    changes. query is a few keywords, e.g. 'fence height limit'. Returns up to two
    matching handbook sections with their section numbers. The handbook can be out
    of date; check search_notices for anything recent."""
    return search(HANDBOOK, query, "handbook section")


@tool
def search_notices(query: str) -> str:
    """Search the desk's weekly notices, which announce recent changes such as
    suspended waivers, new fees, and system outages. Use this when the question is
    about what applies now, this month, or recently, or before quoting any fee or
    waiver, because a notice overrides the handbook. query is a few keywords, e.g.
    'fence fee waiver'. Returns up to two notices with their ID and date."""
    return search(NOTICES, query, "notice")


@tool
def get_permit_status(permit_id: str) -> str:
    """Look up one Riverbend building permit in the permit records system. Use this
    when the user asks about the status or inspection date of a specific permit.
    permit_id must be the full ID in the form RB-YYYY-NNNNN (application year, then
    the 5-digit number zero-padded), e.g. permit 412 from 2026 is RB-2026-00412.
    Returns the permit type, status, and inspection date, or an error that says what
    to fix."""
    pid = permit_id.strip().upper()
    if not re.fullmatch(r"RB-\d{4}-\d{5}", pid):
        raise ToolException(
            f"Invalid permit_id '{permit_id}'. Use the format RB-YYYY-NNNNN, for "
            "example RB-2026-00412. If the user gave only part of the ID, ask for "
            "the year and number."
        )
    try:
        record = RECORDS.lookup(pid)
    except TimeoutError as exc:
        raise ToolException(
            "The permit records system timed out. Retry once with the same "
            "permit_id; if it fails again, tell the user to try again later."
        ) from exc
    if record is None:
        return f"No permit found with ID {pid}. Ask the user to check the number."
    kind, status, inspection = record
    return f"{pid}: {kind} permit, status {status}, inspection {inspection}."


get_permit_status.handle_tool_error = True


def desk_tools() -> List[BaseTool]:
    return [search_handbook, search_notices, get_permit_status]


def build_desk(model: Any, tools: Sequence[Any], max_model_calls: int = 3) -> Any:
    """The agent: a model-and-tools loop, a call limit, and memory per thread."""
    limit = ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end")
    return create_agent(
        model,
        list(tools),
        system_prompt=SYSTEM_PROMPT,
        middleware=[limit],
        checkpointer=InMemorySaver(),
    )


def ask(agent: Any, question: str, thread_id: Optional[str] = None) -> Turn:
    """Put one question to the desk; reuse thread_id to ask a follow-up."""
    if not question.strip():
        raise ValueError("the question is blank")
    tid = thread_id or "oneshot-" + uuid.uuid4().hex[:8]
    result = agent.invoke(
        {"messages": [HumanMessage(question)]}, {"configurable": {"thread_id": tid}}
    )
    messages = result["messages"]
    last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    new = messages[last + 1 :]
    ais = [m for m in new if isinstance(m, AIMessage)]
    answer = str(ais[-1].content) if ais and not ais[-1].tool_calls else ""
    stopped = "call_limit" if answer.startswith(LIMIT_PREFIX) else "final"
    return Turn(
        answer=answer,
        tools_called=[call["name"] for m in ais for call in m.tool_calls],
        tool_errors=sum(
            isinstance(m, ToolMessage) and m.status == "error" for m in new
        ),
        # on call_limit the middleware wrote the last AI message, not the model
        model_calls=len(ais) - (stopped == "call_limit"),
        stopped=stopped,
        thread_id=tid,
        thread_messages=len(messages),
    )


def demo_fragile(llm: Any) -> Optional[str]:
    """Ask the trial-week desk about permit 977; return the crash's type, if any."""
    RECORDS.reset()
    agent = build_desk(desk_model(llm), poor_tools(), max_model_calls=2)
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(QUESTIONS["Q2"])]},
            {"configurable": {"thread_id": "wedo-3"}},
        )
    except (TypeError, TimeoutError) as exc:  # what the fragile tool raises
        print(f"RUN CRASHED: {type(exc).__name__}: {exc}")
        return type(exc).__name__
    print_trace(result["messages"])
    print("No crash this time: the model did something else.")
    return None


def probe_selection(
    llm: Any, tools: Sequence[BaseTool], question: str
) -> Tuple[Optional[str], Dict[str, Any]]:
    """One model call: which tool would it use first, and with what arguments?"""
    model = desk_model(llm).bind_tools(tools)
    reply = model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(question)])
    if not reply.tool_calls:
        return None, {}
    return reply.tool_calls[0]["name"], reply.tool_calls[0]["args"]


def compare(llm: Any) -> List[Dict[str, Any]]:
    """Ask both desks the three questions and print the before/after table."""
    counter = CountingLLM(llm)
    rows: List[Dict[str, Any]] = []
    for desk, tools in (("poor", poor_tools()), ("yours", desk_tools())):
        RECORDS.reset()
        agent = build_desk(desk_model(counter), tools)
        # The trial-week desk forgets; yours keeps one thread for all three.
        thread = None if desk == "poor" else "yours-" + uuid.uuid4().hex[:8]
        for name in QUESTIONS:
            rows.append(score_question(ask, agent, counter, desk, name, thread))
    print_comparison(rows)
    return rows


def unfinished() -> List[str]:
    """Numbers of TODO 2 and TODO 3, if they are not implemented yet."""
    missing = []
    try:
        get_permit_status.invoke({"permit_id": "412"})
    except NotImplementedError:
        missing.append("2")
    except ToolException:
        print("TODO 2: set get_permit_status.handle_tool_error = True")
    try:
        ask(None, " ")  # a finished TODO 3 refuses a blank question
    except NotImplementedError:
        missing.append("3")
    except ValueError:
        pass
    return missing


def main() -> None:
    """Offline: both tool catalogs with their lint, then the TODO status."""
    print("The trial-week tools:")
    show_tools(poor_tools())
    print("\nYour tools:")
    show_tools(desk_tools())
    problems = lint_description(search_notices) + lint_description(get_permit_status)
    print(f"\nTODO 1: {len(problems)} lint problems")
    missing = unfinished()
    if missing:
        print(f"TODO {'/'.join(missing)}: not implemented")
    print("Live runs: use the notebook or `python3 test_lab.py --live`.")


if __name__ == "__main__":
    main()
