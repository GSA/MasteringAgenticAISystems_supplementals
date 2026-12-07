"""
Lab 2.3: a LangChain permit-desk agent whose tools explain themselves, survive
errors, and remember the conversation. Your work: TODO 1 (two docstrings),
TODO 2 (get_permit_status), and TODO 3 (ask).

Provided modules (read them, do not edit them): desk_env.py holds the data, the
records system, the trial-week tools, and the description checker; desk_model.py
lets a text-only model call tools.
Run `python3 starter.py` for the offline tool-catalog check.
"""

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


# TODO 1: replace this docstring. The model reads it, and nothing else about the
# tool: say what it does, when to use it, how it relates to the handbook, what
# `query` is (with an example), and what it returns.
@tool
def search_notices(query: str) -> str:
    """Search documents."""
    return search(NOTICES, query, "notice")


# TODO 1: replace this docstring too. State the ID format RB-YYYY-NNNNN with a
# worked example, when to use the tool, and what it returns.
#
# TODO 2: write the body, then set get_permit_status.handle_tool_error = True on
# the line after the function.
#   - Normalize permit_id with strip().upper().
#   - Not a full match of RB-\d{4}-\d{5}: raise ToolException; the message names
#     the format RB-YYYY-NNNNN and gives an example ID.
#   - RECORDS.lookup(pid) raises TimeoutError: raise ToolException; the message
#     says "Retry".
#   - lookup returns None: return (do not raise)
#     "No permit found with ID <pid>. Ask the user to check the number."
#   - Otherwise lookup returns (type, status, date): return
#     "<pid>: <type> permit, status <status>, inspection <date>."
@tool
def get_permit_status(permit_id: str) -> str:
    """Gets status."""
    raise NotImplementedError("TODO 2")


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
    """Put one question to the desk; reuse thread_id to ask a follow-up.

    TODO 3:
    - A blank question raises ValueError before any model call.
    - Use thread_id, or "oneshot-" + uuid.uuid4().hex[:8] when it is None.
    - Call agent.invoke({"messages": [HumanMessage(question)]},
      {"configurable": {"thread_id": tid}}).
    - Read only the messages after the last HumanMessage, and return a Turn:
      answer: the last AIMessage's content if it has no tool calls, else "";
      tools_called: the names of the tool calls, in order;
      tool_errors: how many ToolMessages have status "error";
      stopped: "call_limit" if answer starts with LIMIT_PREFIX, else "final";
      model_calls: the number of AIMessages, minus 1 on "call_limit" (the
      middleware wrote that last one);
      thread_id: the thread used;
      thread_messages: len(result["messages"]).
    """
    raise NotImplementedError("TODO 3")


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
