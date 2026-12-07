"""
Provided for Lab 2.2 (read it, do not edit it): the graph's state schema and
nodes, the chapter's version of the graph, and the We Do demos.

starter.py and solution.py import these names. The three functions you write
(the router, the graph, and the fork) live there.
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from fines_env import (
    GENERATE_PROMPT,
    GOOD,
    TICKET_A,
    TICKET_B,
    extract_expression,
    run_tests,
)

RECURSION_LIMIT = 30  # super-steps per run; a 3-iteration repair uses 11
DEFAULT_LIMIT_1_2_25 = 10_007  # what langgraph 1.2.25 allows when you set none


class FixState(TypedDict):
    """The graph's schema. A key that is not declared here is silently dropped."""

    ticket_id: str
    requirements: str
    cases: list[dict]
    expression: str
    passed: int
    failed: int
    failures: list[str]
    analysis: str
    iteration: int
    max_iterations: int
    attempts: Annotated[list[dict], operator.add]  # reducer: updates are appended
    status: str
    final_expression: str


def new_state(ticket: Dict[str, Any], max_iterations: int = 3) -> FixState:
    """The input for a new run, with every key filled in."""
    return FixState(
        ticket_id=ticket["ticket_id"],
        requirements=ticket["requirements"],
        cases=[dict(case) for case in ticket["cases"]],
        expression=ticket["expression"],
        passed=0,
        failed=0,
        failures=[],
        analysis="",
        iteration=0,
        max_iterations=max_iterations,
        attempts=[],
        status="open",
        final_expression="",
    )


class CountingLLM:
    """Wraps a model, counts generate() calls, and can force the cache setting."""

    def __init__(self, llm: Any, cache: Optional[bool] = None):
        self.llm, self.cache, self.calls = llm, cache, 0

    def generate(self, prompt: str, **kwargs: Any) -> str:
        self.calls += 1
        if self.cache is not None:
            kwargs["cache"] = self.cache
        return self.llm.generate(prompt, **kwargs)


class FlakyLLM(CountingLLM):
    """Like CountingLLM, but one call times out before it reaches the model."""

    def __init__(self, llm: Any, fail_on_call: int = 2):
        super().__init__(llm)
        self.fail_on_call = fail_on_call

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls + 1 == self.fail_on_call:
            self.calls += 1
            raise TimeoutError("simulated 504 from the model gateway")
        return super().generate(prompt, **kwargs)


# --- Nodes: each takes the state and returns only what it changes -------------


def test_node(state: FixState) -> Dict[str, Any]:
    """Score the current rule against the ticket's tests. No model call."""
    report = run_tests(state["expression"], state["cases"])
    attempt = {
        "iteration": state["iteration"],
        "expression": state["expression"],
        "passed": report["passed"],
        "failed": report["failed"],
    }
    return {**report, "attempts": [attempt]}  # one item; the reducer appends it


def analyze_node(state: FixState) -> Dict[str, Any]:
    """Summarize the failures for the next prompt. No model call."""
    head = (
        f"{state['ticket_id']} attempt {state['iteration']}: {state['failed']} of "
        f"{len(state['cases'])} policy tests failed."
    )
    return {"analysis": "\n".join([head, *state["failures"][:4]])}


def make_generate_node(llm: Any, cache: Optional[bool] = None) -> Any:
    """The only node that calls the model. It also counts the attempt."""

    def generate_node(state: FixState) -> Dict[str, Any]:
        prompt = GENERATE_PROMPT.format(
            requirements=state["requirements"],
            expression=state["expression"],
            analysis=state["analysis"],
        )
        rule = extract_expression(llm.generate(prompt, cache=cache))
        return {"expression": rule, "iteration": state["iteration"] + 1}

    return generate_node


def finalize_node(state: FixState) -> Dict[str, Any]:
    return {"status": "fixed", "final_expression": state["expression"]}


def give_up_node(state: FixState) -> Dict[str, Any]:
    del state  # nothing to read: the outcome is the same for every ticket
    return {"status": "needs_human", "final_expression": ""}


# --- The chapter's graph (code_06, with code_03's generate node) --------------


def chapter_route(state: FixState) -> str:
    if state["failed"] == 0 or state["iteration"] >= state["max_iterations"]:
        return "finalize"
    return "analyze"


def chapter_finalize(state: FixState) -> Dict[str, Any]:
    ok = state["failed"] == 0
    rule = state["expression"] if ok else ""
    return {"status": "fixed" if ok else "gave_up", "final_expression": rule}


def build_chapter_graph(
    llm: Any, checkpointer: Any = None, count_iterations: bool = False
) -> Any:
    """The chapter's topology. As in code_03, generate does not count by default."""
    generate = make_generate_node(llm)

    def chapter_generate(state: FixState) -> Dict[str, Any]:
        update = generate(state)
        if not count_iterations:
            update["iteration"] = state["iteration"]  # code_03: never moves
        return update

    graph = StateGraph(FixState)
    graph.add_node("generate", chapter_generate)
    graph.add_node("test", test_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("finalize", chapter_finalize)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "test")
    graph.add_conditional_edges(
        "test", chapter_route, {"analyze": "analyze", "finalize": "finalize"}
    )
    graph.add_edge("analyze", "generate")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


# --- Threads and checkpoints --------------------------------------------------


def thread_config(thread_id: str) -> Dict[str, Any]:
    """The config that names a thread (one run's checkpoint history)."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }


def run_ticket(
    app: Any, ticket: Dict[str, Any], thread_id: str, max_iterations: int = 3
) -> Dict[str, Any]:
    """Run one ticket. Use a new thread_id each time, or attempts keeps growing."""
    return app.invoke(new_state(ticket, max_iterations), thread_config(thread_id))


def count_checkpoints(app: Any, config: Dict[str, Any]) -> int:
    return len(list(app.get_state_history(config)))


def print_history(app: Any, config: Dict[str, Any]) -> None:
    """Print a thread's checkpoints, oldest first."""
    print("step | source | next      | iteration | passed | status")
    for snap in reversed(list(app.get_state_history(config))):
        values = snap.values
        print(
            f"{snap.metadata['step']:>4} | {snap.metadata['source']:<6} | "
            f"{', '.join(snap.next) or '(end)':<9} | "
            f"{values.get('iteration', '-')!s:>9} | "
            f"{values.get('passed', '-')!s:>6} | {values.get('status', '-')}"
        )


def describe_graph(app: Any) -> List[str]:
    """Sorted edge list: "-->" is static, "-.->" is conditional."""
    return sorted(
        f"{edge.source} {'-.->' if edge.conditional else '-->'} {edge.target}"
        for edge in app.get_graph().edges
    )


# --- We Do demos --------------------------------------------------------------


def demo_chapter_loop(llm: Any, recursion_limit: int = 12) -> Dict[str, Any]:
    """We Do 2: the chapter's loop on a ticket that no rule can satisfy."""
    counter = CountingLLM(llm)
    app = build_chapter_graph(counter, InMemorySaver())
    config = {**thread_config("fr-2-loop"), "recursion_limit": recursion_limit}
    outcome = "finished"
    try:
        app.invoke(new_state(TICKET_B), config)
    except GraphRecursionError:
        outcome = "GraphRecursionError"
    iteration = app.get_state(config).values["iteration"]
    print(
        f"{outcome} after {counter.calls} model calls; iteration is still {iteration}"
    )
    print(
        f"With no limit set, langgraph 1.2.25 allows {DEFAULT_LIMIT_1_2_25:,} steps "
        f"(about {round(DEFAULT_LIMIT_1_2_25 / 3):,} model calls in this loop)."
    )
    return {"error": outcome, "calls": counter.calls, "iteration": iteration}


class OneField(TypedDict):
    a: int


def demo_unknown_key() -> Dict[str, Any]:
    """We Do 2: what happens to a misspelled key in a node's update."""
    graph = StateGraph(OneField)
    graph.add_node("typo", lambda state: {"iteraton": 1})  # note the spelling
    graph.add_edge(START, "typo")
    graph.add_edge("typo", END)
    result = graph.compile().invoke({"a": 1})
    print(f"The node returned {{'iteraton': 1}}. Final state: {result} (no error)")
    return result


def demo_resume(llm: Any) -> Dict[str, Any]:
    """We Do 3: crash on the second model call, then resume the same thread."""
    backend = CountingLLM(llm)
    flaky = FlakyLLM(backend, fail_on_call=2)
    app = build_chapter_graph(flaky, InMemorySaver(), count_iterations=True)
    config = thread_config("fr-2-demo")
    try:
        app.invoke(new_state(TICKET_B), config)
    except TimeoutError as exc:
        print(f"Crashed: {exc}")
    snap = app.get_state(config)
    crash = {
        "next": snap.next,
        "iteration": snap.values["iteration"],
        "checkpoints": count_checkpoints(app, config),
    }
    print(
        f"Saved at the crash: next {crash['next']}, iteration {crash['iteration']}, "
        f"{crash['checkpoints']} checkpoints"
    )
    final = app.invoke(None, config)  # None means: continue this thread
    result = {
        "crash": crash,
        "status": final["status"],
        "iteration": final["iteration"],
        "model_calls": backend.calls,
        "calls_tried": flaky.calls,
        "test_runs": len(final["attempts"]),
        "checkpoints": count_checkpoints(app, config),
    }
    print(
        f"Resumed: {result['status']} after {result['model_calls']} model calls, "
        f"{result['test_runs']} test runs, {result['checkpoints']} checkpoints"
    )
    print_history(app, config)
    return result


class CannedFix:
    """Not a model: returns one fixed rule, so that only the graph is timed."""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        del prompt, kwargs  # same answer every time
        return GOOD


def measure_checkpoint_overhead(runs: int = 50) -> Dict[str, Any]:
    """We Do 4: time the same short run with and without a checkpointer."""
    timings = []
    for saver in (None, InMemorySaver()):
        app = build_chapter_graph(CannedFix(), saver, count_iterations=True)
        app.invoke(new_state(TICKET_A), thread_config("warm-up"))
        start = time.perf_counter()
        for run in range(runs):
            app.invoke(new_state(TICKET_A), thread_config(f"timing-{run}"))
        timings.append(1000 * (time.perf_counter() - start) / runs)
    return {
        "ms_without": timings[0],
        "ms_with": timings[1],
        "ratio": timings[1] / timings[0],
        "checkpoints_per_run": count_checkpoints(app, thread_config("timing-0")),
    }


def print_overhead(result: Dict[str, Any]) -> None:
    print(
        f"Per run: {result['ms_without']:.2f} ms without a checkpointer, "
        f"{result['ms_with']:.2f} ms with InMemorySaver "
        f"({result['ratio']:.1f}x), {result['checkpoints_per_run']} checkpoints per run"
    )
