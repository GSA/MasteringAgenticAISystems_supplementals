"""
Lab 2.2: repair a library fine rule with a LangGraph agent, then time-travel
from its checkpoints. Reference solution.

Provided modules (read them, do not edit them): fines_env.py holds the tickets,
the policy tests, and the restricted evaluator; repair_graph.py holds the state,
the nodes, the chapter's graph, and the demos.
Run `python3 solution.py` for the offline walk-through.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

# pylint: disable=wrong-import-position
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_kit")
)

import labkit  # noqa: E402

from fines_env import (  # noqa: E402
    CASES_A,
    HINT_A,
    LEGACY_EXPRESSION,
    TICKET_A,
    TICKET_B,
    safe_eval,
    show_tests,
)
from repair_graph import (  # noqa: E402
    RECURSION_LIMIT,
    CountingLLM,
    FixState,
    FlakyLLM,
    analyze_node,
    build_chapter_graph,
    count_checkpoints,
    demo_chapter_loop,
    demo_resume,
    demo_unknown_key,
    describe_graph,
    finalize_node,
    give_up_node,
    make_generate_node,
    measure_checkpoint_overhead,
    new_state,
    print_history,
    print_overhead,
    run_ticket,
    test_node,
    thread_config,
)

# Every name the notebook and test_lab.py reach through this module.
__all__ = [
    "CASES_A",
    "END",
    "HINT_A",
    "LEGACY_EXPRESSION",
    "RECURSION_LIMIT",
    "START",
    "TICKET_A",
    "TICKET_B",
    "CountingLLM",
    "FixState",
    "FlakyLLM",
    "InMemorySaver",
    "StateGraph",
    "analyze_node",
    "build_chapter_graph",
    "build_fix_graph",
    "compare",
    "count_checkpoints",
    "demo_chapter_loop",
    "demo_resume",
    "demo_unknown_key",
    "describe_graph",
    "finalize_node",
    "fork_with_hint",
    "give_up_node",
    "make_generate_node",
    "measure_checkpoint_overhead",
    "new_state",
    "print_history",
    "print_overhead",
    "route_after_test",
    "run_ticket",
    "safe_eval",
    "show_tests",
    "test_node",
    "thread_config",
]


# --- You Do ------------------------------------------------------------------


def route_after_test(state: FixState) -> str:
    """TODO 1: name the node to run after "test". Never change the state.

    "finalize" if nothing failed and something passed, even at the limit.
    "give_up" if no test ran, or iteration >= max_iterations. Else "analyze".
    """
    if state["failed"] == 0 and state["passed"] > 0:
        return "finalize"
    no_tests = state["passed"] + state["failed"] == 0
    if no_tests or state["iteration"] >= state["max_iterations"]:
        return "give_up"
    return "analyze"


def build_fix_graph(llm: Any, checkpointer: Any = None) -> Any:
    """TODO 2: assemble the repair graph over FixState and compile it.

    Nodes "test", "analyze", "generate" (make_generate_node(llm)), "finalize",
    "give_up". Edges: START -> test; a conditional edge from test that uses
    route_after_test, with a path map naming all three targets; analyze ->
    generate -> test; finalize -> END; give_up -> END.
    Return the graph compiled with checkpointer=checkpointer.
    """
    graph = StateGraph(FixState)
    graph.add_node("test", test_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("generate", make_generate_node(llm))
    graph.add_node("finalize", finalize_node)
    graph.add_node("give_up", give_up_node)
    graph.add_edge(START, "test")  # the legacy rule is tested before any call
    graph.add_conditional_edges(
        "test",
        route_after_test,
        {"analyze": "analyze", "finalize": "finalize", "give_up": "give_up"},
    )
    graph.add_edge("analyze", "generate")
    graph.add_edge("generate", "test")  # this edge closes the cycle
    graph.add_edge("finalize", END)
    graph.add_edge("give_up", END)
    return graph.compile(checkpointer=checkpointer)


def fork_with_hint(
    app: Any, config: Dict[str, Any], hint: str, iteration: int = 0
) -> Dict[str, Any]:
    """TODO 3: branch a run from an earlier checkpoint, adding a reviewer's hint.

    Raise ValueError if hint is blank. In app.get_state_history(config), take
    the first snapshot whose .next is ("generate",) and whose iteration equals
    `iteration`; raise LookupError if there is none. Update the state at that
    snapshot's config so that analysis ends with a new line
    "Reviewer hint: <hint>". Continue from the new fork with invoke(None, ...)
    and recursion_limit=RECURSION_LIMIT. Return the final state.
    """
    if not hint.strip():
        raise ValueError("hint must not be blank")
    for snap in app.get_state_history(config):  # newest first
        if snap.next == ("generate",) and snap.values.get("iteration") == iteration:
            break
    else:
        raise LookupError(f"no checkpoint waits to generate at iteration {iteration}")
    analysis = snap.values["analysis"] + "\nReviewer hint: " + hint
    fork_config = app.update_state(snap.config, {"analysis": analysis})
    return app.invoke(None, {**fork_config, "recursion_limit": RECURSION_LIMIT})


# --- Provided: the comparison and the walk-through ----------------------------


def compare(llm: Any) -> List[list]:
    """Run FR-1, FR-2, and a hinted fork of FR-1; print one row for each."""
    saver = InMemorySaver()
    counter = CountingLLM(llm, cache=False)
    jobs = (
        ("FR-1", "graph", "compare-fr-1", TICKET_A),
        ("FR-2", "graph", "compare-fr-2", TICKET_B),
        ("FR-1", "fork @ iteration 0 + hint", "compare-fr-1", None),
    )
    rows: List[list] = []
    for ticket_id, label, thread_id, ticket in jobs:
        config = thread_config(thread_id)
        before = counter.calls
        try:
            app = build_fix_graph(counter, saver)
            if ticket is None:
                final = fork_with_hint(app, config, HINT_A)
            else:
                final = run_ticket(app, ticket, thread_id)
        except NotImplementedError as exc:
            rows.append([ticket_id, label, str(exc), "-", "-", "-", "-"])
            continue
        passed = ", ".join(str(a["passed"]) for a in final["attempts"])
        rows.append(
            [ticket_id, label, final["status"], final["iteration"]]
            + [counter.calls - before, passed, count_checkpoints(app, config)]
        )
    print(
        "| Ticket | Run | Status | Iterations | LLM calls | "
        "Tests passed per attempt | Checkpoints |"
    )
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    return rows


def unfinished() -> List[str]:
    """The TODOs that still raise NotImplementedError."""
    missing = []
    for call in (
        lambda: route_after_test(new_state(TICKET_A)),
        lambda: build_fix_graph(None),
    ):
        try:
            call()
        except NotImplementedError as exc:
            missing.append(str(exc))
    try:
        fork_with_hint(None, {}, " ")  # a finished TODO 3 refuses a blank hint
    except NotImplementedError as exc:
        missing.append(str(exc))
    except ValueError:
        pass
    return missing


def main() -> None:
    """The offline walk-through, then compare() if a model is available."""
    show_tests(LEGACY_EXPRESSION, CASES_A)
    print("\nThe chapter's graph (code_06):")
    for edge in describe_graph(build_chapter_graph(None)):
        print("  " + edge)
    print()
    print_overhead(measure_checkpoint_overhead())
    for todo in unfinished():
        print(f"{todo}: not implemented")
    try:
        llm = labkit.connect(needs={"text"}, call_budget=60)
    except labkit.NoBackend as exc:
        print(f"SKIP model runs: {exc}")
        return
    compare(llm)
    labkit.report()


if __name__ == "__main__":
    main()
