"""
Chapter 1.5B Lab: Resumable Travel-Desk Graph

TravelDesk routes an employee's request, prices a two-leg trip through a fare
service that rate-limits, and hands grievances to a person. This file holds the
three functions that make it resumable: the leg-search node (TODO 1), the router
(TODO 2), and checkpoint recovery (TODO 3). starter.py has them unfinished;
solution.py is the reference answer. Everything else is provided in
travel_env.py, minigraph.py, travel_agent.py, and travel_tools.py.

Run `python3 starter.py` (or `python3 solution.py`) to walk through the lab.
"""

from __future__ import annotations

import copy  # noqa: F401  # pylint: disable=unused-import
import re  # noqa: F401  # pylint: disable=unused-import
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import travel_tools
from minigraph import END, MiniGraph, NodeError
from travel_agent import (
    CLASSIFY_PROMPT,
    DEMO_STATE,
    EXTRACT_PROMPT,
    ITINERARY_SCHEMA,
    LABELS,
    ROUTES,
    CountingLLM,
    RunResult,
    TravelState,
    build_graph,
    classify,
    initial_state,
    route_naive,
    search_next_leg_shallow,
)
from travel_env import (
    EXPECTED_ITINERARY_R1,
    FAIL_PLAN_DEMO,
    FAIL_PLAN_OUTAGE,
    REQUESTS,
    FareAPI,
    TransientAPIError,
    UnknownRouteError,
)
from travel_tools import (
    demo_routing,
    demo_shallow_copy,
    print_result,
    repeated_steps,
    run_stateless,
    show_data,
    unfinished_todos,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

__all__ = [
    "CLASSIFY_PROMPT",
    "DEMO_STATE",
    "END",
    "EXPECTED_ITINERARY_R1",
    "EXTRACT_PROMPT",
    "FAIL_PLAN_DEMO",
    "FAIL_PLAN_OUTAGE",
    "ITINERARY_SCHEMA",
    "LABELS",
    "REQUESTS",
    "ROUTES",
    "CountingLLM",
    "FareAPI",
    "MiniGraph",
    "NodeError",
    "RunResult",
    "TransientAPIError",
    "TravelState",
    "UnknownRouteError",
    "build_travel_graph",
    "classify",
    "compare",
    "demo_routing",
    "demo_shallow_copy",
    "initial_state",
    "print_result",
    "repeated_steps",
    "route_naive",
    "route_request",
    "run_stateless",
    "run_with_recovery",
    "search_next_leg",
    "search_next_leg_shallow",
    "show_data",
]


# --- TODO 1: a pure node that returns only a partial update ---


def search_next_leg(state: dict, api: FareAPI) -> dict:
    """Search fares for the first leg that has none yet.

    - i = len(state["flight_results"]); if i >= len(state["itinerary"]), raise
      ValueError("no leg left to search").
    - Call api.search(origin, destination, date) for state["itinerary"][i]. Let
      TransientAPIError and UnknownRouteError propagate.
    - Return exactly {"flight_results": [one entry], "current_step":
      "leg_<i+1>_searched"}; the entry has the keys leg (i + 1), origin,
      destination, date, options.
    - Never change `state` or anything inside it.
    """
    index = len(state["flight_results"])
    if index >= len(state["itinerary"]):
        raise ValueError("no leg left to search")
    leg = state["itinerary"][index]
    options = api.search(leg["origin"], leg["destination"], leg["date"])
    entry = {
        "leg": index + 1,
        "origin": leg["origin"],
        "destination": leg["destination"],
        "date": leg["date"],
        "options": options,
    }
    return {"flight_results": [entry], "current_step": f"leg_{index + 1}_searched"}


# --- TODO 2: the routing function behind the decision node ---


def route_request(state: dict) -> str:
    """Name the node that handles state["raw_label"] (conditional edge).

    - Lowercase the label, turn each run of non-letters into one space, split
      into words, and read "escalation" as "escalate".
    - Collect the distinct words that are in LABELS. Exactly one: return
      ROUTES[that word]. None or several: return "human_review".
    - Never change `state`.
    """
    words = re.sub(r"[^a-z]+", " ", state["raw_label"].lower()).split()
    found = {"escalate" if word == "escalation" else word for word in words} & LABELS
    return ROUTES[found.pop()] if len(found) == 1 else "human_review"


# --- TODO 3: resume from the last checkpoint, retry only what can succeed ---


def run_with_recovery(
    graph: MiniGraph,
    initial_state: dict,  # pylint: disable=redefined-outer-name
    max_attempts: int = 3,
) -> RunResult:
    """Run the graph; after a transient failure, carry on from the last checkpoint.

    - Attempt 1 is graph.invoke(initial_state, checkpoints, trace).
    - On NodeError e, record str(e) in errors. If e.cause is not a
      TransientAPIError, return status "failed_permanent" at once. If
      max_attempts attempts are used up, return "failed". Otherwise take
      cp = checkpoints[-1], record cp["step"] in resumed_from, and call
      graph.run_from(cp["next"], a deep copy of cp["state"], checkpoints, trace).
    - Success: status "completed" with the final state. Failure: state is a deep
      copy of the last checkpoint's state, for a person to pick up.
    - Return RunResult(status, state, attempts, resumed_from, errors,
      checkpoints, trace).
    """
    checkpoints: list[dict] = []
    trace: list[dict] = []
    errors: list[str] = []
    resumed_from: list[int] = []
    attempts = 1
    resume: Optional[dict] = None
    while True:
        try:
            if resume is None:
                state = graph.invoke(initial_state, checkpoints, trace)
            else:
                state = graph.run_from(
                    resume["next"],
                    copy.deepcopy(resume["state"]),
                    checkpoints,
                    trace,
                )
            status = "completed"
            break
        except NodeError as error:
            errors.append(str(error))
            resume = checkpoints[-1]
            state = copy.deepcopy(resume["state"])
            if not isinstance(error.cause, TransientAPIError):
                status = "failed_permanent"
                break
            if attempts >= max_attempts:
                status = "failed"
                break
            resumed_from.append(resume["step"])
            attempts += 1
    return RunResult(status, state, attempts, resumed_from, errors, checkpoints, trace)


# --- Provided ---


def build_travel_graph(
    llm: Any,
    api: FareAPI,
    search_node: Optional[Callable[[dict, FareAPI], dict]] = None,
    router: Optional[Callable[[dict], str]] = None,
) -> MiniGraph:
    """Wire TravelDesk, by default with your search_next_leg and route_request."""
    return build_graph(
        llm, api, search_node or search_next_leg, router or route_request
    )


def compare(llm: Any, show_outage: bool = True) -> list[dict]:
    """Print stateless versus stateful on all four requests, then an outage."""
    missing = unfinished_todos(search_next_leg, route_request, run_with_recovery)
    return travel_tools.compare(
        llm, build_travel_graph, run_with_recovery, missing, show_outage
    )


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    import labkit  # pylint: disable=import-outside-toplevel

    print("We Do 1: the data\n")
    show_data()
    print()
    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    print("\nWe Do 2: the stateless prototype hits the rate limit\n")
    if llm is None:
        print("SKIP: this step needs a model backend")
    else:
        counter, api = CountingLLM(llm), FareAPI(FAIL_PLAN_DEMO)
        print_result(run_stateless(counter, REQUESTS[0], api), counter, api)
    print("\nWe Do 3: the graph\n")
    print(build_travel_graph(None, FareAPI()).describe())
    print("\nWe Do 4: a shallow copy corrupts the accumulator\n")
    demo_shallow_copy()
    print("\nWe Do 5: labels and routing\n")
    demo_routing(llm)
    print()
    missing = unfinished_todos(search_next_leg, route_request, run_with_recovery)
    for number in (1, 2, 3):
        print(f"TODO {number}: {'not implemented' if number in missing else 'done'}")
    if not missing:
        print()
        compare(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
