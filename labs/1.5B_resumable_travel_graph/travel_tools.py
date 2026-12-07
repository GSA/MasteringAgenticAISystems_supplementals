"""
Demos and reports for Lab 1.5B. Read it if you like; do not edit it.

The stateless agent (the prototype you are replacing), the We Do demos, and the
stateless-versus-stateful comparison.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional

from minigraph import END, MiniGraph
from travel_agent import (
    DEMO_STATE,
    CountingLLM,
    RunResult,
    TravelState,
    answer_policy,
    answer_reimbursement,
    build_graph,
    classify,
    compare_fares,
    extract_itinerary,
    human_review,
    initial_state,
    recommend,
    route_naive,
    search_next_leg_shallow,
    value_score,
)
from travel_env import (
    FAIL_PLAN_DEMO,
    FAIL_PLAN_OUTAGE,
    FARES,
    REQUESTS,
    FareAPI,
    TransientAPIError,
    city_key,
)


def run_stateless(
    llm: Any, request: dict, api: FareAPI, max_attempts: int = 3
) -> RunResult:
    """The prototype: local variables only, so a rate limit restarts from the top."""
    step_log: list[str] = []
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        local = initial_state(request)  # everything starts again, every time
        try:
            label = classify(local, llm)["raw_label"].lower()
            step_log.append("classify")
            if "book" in label:
                legs = extract_itinerary(local, llm)["itinerary"]
                step_log.append("extract")
                fares = []
                for number, leg in enumerate(legs, 1):
                    options = api.search(leg["origin"], leg["destination"], leg["date"])
                    fares.append({"leg": number, **leg, "options": options})
                    step_log.append(f"leg_{number}")
                local.update(itinerary=legs, flight_results=fares)
                local.update(compare_fares(local))
                local.update(recommend(local))
            elif "reimburs" in label:
                local.update(answer_reimbursement(local))
            elif "escalat" in label:
                local.update(human_review(local))
            else:
                local.update(answer_policy(local))
        except TransientAPIError as error:
            errors.append(f"{type(error).__name__}: {error}")
        except Exception as error:  # pylint: disable=broad-except
            # Reported in the result and never retried.
            errors.append(f"{type(error).__name__}: {error}")
            return RunResult(
                "failed_permanent", None, attempt, errors=errors, step_log=step_log
            )
        else:
            return RunResult(
                "completed", local, attempt, errors=errors, step_log=step_log
            )
    return RunResult("failed", None, max_attempts, errors=errors, step_log=step_log)


def repeated_steps(result: RunResult) -> int:
    """How many completed steps were completed again."""
    done: list[Any] = list(result.step_log)
    if not done:
        done = [(entry["node"], entry["current_step"]) for entry in result.trace]
    return len(done) - len(set(done))


# ---------------------------------------------------------------------------
# We Do demos
# ---------------------------------------------------------------------------


def show_data() -> None:
    """Print the requests, the fares, and the failure plans."""
    print("Requests (all synthetic)")
    for request in REQUESTS:
        print(f"  {request['id']} -> should go to {request['expected_route']}")
        print(f"     {request['text']}")
    print("\nFares (fictional carriers)")
    for (origin, destination), options in FARES.items():
        shown = "; ".join(
            f"{o['airline']} ${o['price']} {o['hours']} h" for o in options
        )
        print(f"  {origin.title()} -> {destination.title()}: {shown}")
    print("\nFailure plans")
    for name, plan in (("demo", FAIL_PLAN_DEMO), ("outage", FAIL_PLAN_OUTAGE)):
        for (origin, destination), times in plan.items():
            print(
                f"  {name}: the fare API rate-limits {origin.title()} -> "
                f"{destination.title()} for its first {times} calls"
            )


def _print_attempts(result: RunResult) -> None:
    groups: list[list[str]] = []
    for step in result.step_log:
        if step == "classify" or not groups:
            groups.append([])
        groups[-1].append(step)
    for number in range(result.attempts):
        parts = list(groups[number]) if number < len(groups) else []
        if number < len(result.errors):
            parts.append(f"stopped: {result.errors[number]}")
        print(f"attempt {number + 1}: " + " -> ".join(parts))


def _print_trace(result: RunResult) -> None:
    print("Trace (completed nodes only)")
    print(f"  {'step':<5}{'node':<22}{'current_step':<22}next")
    for entry in result.trace:
        following = "END" if entry["next"] == END else entry["next"]
        print(
            f"  {entry['step']:<5}{entry['node']:<22}"
            f"{str(entry['current_step']):<22}{following}"
        )
    print("Checkpoints (state saved + next node)")
    print(f"  {'step':<5}{'after':<22}{'legs held':<11}next")
    for mark in result.checkpoints:
        following = "END" if mark["next"] == END else mark["next"]
        held = len(mark["state"]["flight_results"])
        print(f"  {mark['step']:<5}{mark['node']:<22}{held:<11}{following}")
    for number, error in enumerate(result.errors, 1):
        print(f"attempt {number} stopped: {error}")
    if result.resumed_from:
        print(f"resumed from checkpoint(s): {result.resumed_from}")


def print_result(
    result: RunResult,
    llm: Optional[CountingLLM] = None,
    api: Optional[FareAPI] = None,
) -> None:
    """Print how a run went: attempts or trace, then one summary line."""
    if result.step_log:
        _print_attempts(result)
    elif result.trace:
        _print_trace(result)
    else:
        for error in result.errors:
            print(f"stopped: {error}")
    summary = [result.status, f"attempts {result.attempts}"]
    if llm is not None:
        summary.append(f"LLM calls {llm.calls}")
    if api is not None:
        summary.append(f"fare-API calls {api.calls}")
    summary.append(f"repeated steps {repeated_steps(result)}")
    print(" · ".join(summary))
    if result.state and result.state.get("response"):
        print("\n" + result.state["response"])


def demo_shallow_copy() -> dict:
    """Run the booking branch with the chapter-style node and show the damage."""
    api = FareAPI()
    graph = build_graph(None, api, search_next_leg_shallow, route_naive)
    final = graph.run_from("search_next_leg", copy.deepcopy(DEMO_STATE), [], [])
    legs = [result["leg"] for result in final["flight_results"]]
    total = sum(row["best_value"]["price"] for row in final["comparison"])
    correct = sum(
        min(
            FARES[(city_key(leg["origin"]), city_key(leg["destination"]))],
            key=value_score,
        )["price"]
        for leg in DEMO_STATE["itinerary"]
    )
    verdict = "PASS" if legs == [1, 2] and total == correct else "FAIL"
    print(final["response"])
    print(
        f"\nlegs searched: {legs} · fare-API calls: {api.calls} · best-value total: "
        f"${total} (correct: ${correct}) · {verdict}"
    )
    return final


def demo_routing(llm: Any) -> None:
    """Show real model labels, then what an exact-lookup router does with variants."""
    if llm is None:
        print("SKIP live labels: no model backend")
    else:
        counter = CountingLLM(llm)
        print("Labels from your model (one request each)")
        for request in REQUESTS:
            state = initial_state(request)
            raw = classify(state, counter)["raw_label"]
            print(
                f"  {request['id']} should go to {request['expected_route']:<21}"
                f"raw label: {raw[:60]!r}"
            )
    print("\nThe exact-lookup router (route_naive) on four possible labels")
    for raw in ("booking", "Booking.", "escalation", "I am not sure"):
        print(f"  {raw!r:<17} -> {route_naive({'raw_label': raw})}")


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def unfinished_todos(
    search_node: Callable, router: Callable, recover: Callable
) -> list[int]:
    """Which TODOs still raise NotImplementedError (no model calls)."""
    noop = MiniGraph(TravelState)
    noop.add_node("noop", lambda state: {})
    noop.add_edge("noop", END)
    noop.set_entry_point("noop")
    probes = (
        lambda: search_node(copy.deepcopy(DEMO_STATE), FareAPI()),
        lambda: router({"raw_label": "booking"}),
        lambda: recover(noop, initial_state(REQUESTS[0])),
    )
    missing = []
    for number, probe in enumerate(probes, 1):
        try:
            probe()
        except NotImplementedError:
            missing.append(number)
    return missing


def _pair(  # pylint: disable=too-many-locals
    llm: Any, build: Callable, recover: Callable, request: dict, plan: dict
) -> list[tuple[dict, RunResult]]:
    """One request through both designs, each with its own fare service."""
    plain_llm, plain_api = CountingLLM(llm), FareAPI(plan)
    plain = run_stateless(plain_llm, request, plain_api)
    graph_llm, graph_api = CountingLLM(llm), FareAPI(plan)
    graph = recover(build(graph_llm, graph_api), initial_state(request))
    route = graph.trace[0]["next"] if graph.trace else "-"
    rows = []
    for design, result, model, api in (
        ("stateless", plain, plain_llm, plain_api),
        ("stateful", graph, graph_llm, graph_api),
    ):
        row = {
            "request": request["id"],
            "route": route,
            "design": design,
            "status": result.status,
            "attempts": result.attempts,
            "llm_calls": model.calls,
            "api_calls": api.calls,
            "repeated": repeated_steps(result),
        }
        rows.append((row, result))
    return rows


def _print_table(rows: list[dict]) -> None:
    print(
        "| Request | Route (graph) | Design | Status | Attempts | LLM calls "
        "| Fare-API calls | Repeated steps |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(value) for value in row.values()) + " |")


def _print_errors(pairs: list[tuple[dict, RunResult]]) -> None:
    for row, result in pairs:
        if result.status != "completed" and result.errors:
            print(f"{row['request']} {row['design']} stopped: {result.errors[-1]}")


def _handover(result: RunResult) -> str:
    if not result.state or not result.checkpoints:
        return "none (nothing survived the failure)"
    mark = result.checkpoints[-1]
    legs = [entry["leg"] for entry in result.state["flight_results"]]
    return (
        f"current_step={result.state['current_step']} · resume point checkpoint "
        f"{mark['step']} (next: {mark['next']}) · legs requested "
        f"{len(result.state['itinerary'])} · fares held for leg(s) {legs}"
    )


def compare(
    llm: Any,
    build: Callable,
    recover: Callable,
    missing: list[int],
    show_outage: bool = True,
) -> list[dict]:
    """Stateless versus stateful on every request, then during an outage."""
    if missing:
        todos = ", ".join(f"TODO {number}" for number in missing)
        print(f"{todos}: not implemented, so compare() made no model calls")
        return []
    if llm is None:
        print("SKIP: no model backend, so there is nothing to compare")
        return []
    pairs: list[tuple[dict, RunResult]] = []
    for request in REQUESTS:
        pairs += _pair(llm, build, recover, request, FAIL_PLAN_DEMO)
    print("Demo failure plan (the second leg is rate-limited twice)\n")
    _print_table([row for row, _ in pairs])
    _print_errors(pairs)
    rows = [row for row, _ in pairs]
    if show_outage:
        outage = _pair(llm, build, recover, REQUESTS[0], FAIL_PLAN_OUTAGE)
        print("\nOutage: the second leg keeps failing (request R1)\n")
        _print_table([row for row, _ in outage])
        _print_errors(outage)
        print("\nHandover to a human coordinator")
        for row, result in outage:
            print(f"- {row['design']}: {_handover(result)}")
        rows += [row for row, _ in outage]
    return rows
