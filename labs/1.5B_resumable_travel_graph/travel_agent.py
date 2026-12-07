"""
The provided parts of TravelDesk for Lab 1.5B. Read it; do not edit it.

State schema, prompts, graph nodes, the chapter-style bug, the naive router, and
the graph wiring. Your three functions live in starter.py.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Any, Callable, Optional, TypedDict

from minigraph import END, MiniGraph
from travel_env import EXPECTED_ITINERARY_R1, FAQ, REQUESTS, FareAPI


class TravelState(TypedDict):
    """Everything TravelDesk remembers about one request."""

    request_id: str
    request: str
    raw_label: str
    itinerary: list[dict]
    flight_results: Annotated[list[dict], add]  # one entry added per leg
    comparison: list[dict]
    response: str
    resolution_status: str
    current_step: str


LABELS = frozenset({"booking", "reimbursement", "policy", "escalate"})
ROUTES = {
    "booking": "extract_itinerary",
    "reimbursement": "answer_reimbursement",
    "policy": "answer_policy",
    "escalate": "human_review",
}

CLASSIFY_PROMPT = (
    "Classify this travel-desk request into exactly ONE category: booking (book or "
    "change flights), reimbursement (expenses, receipts, refunds), policy (travel "
    "rules, per diem), escalate (complaint, grievance, legal matter, or anything "
    "unclear). Request: {text} Respond with ONLY the category name, nothing else."
)
EXTRACT_PROMPT = (
    "Extract every flight leg from this travel request. Use plain city names "
    "without state or airport codes and dates as YYYY-MM-DD. Request: {text}"
)
ITINERARY_SCHEMA = {
    "type": "object",
    "properties": {
        "legs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
            },
        }
    },
    "required": ["legs"],
}


class CountingLLM:
    """Counts the model requests an agent makes.

    With replay=True (the default) an identical prompt is answered from labkit's
    response cache, so restarts and re-runs spend no quota. They are still
    counted here, because a production restart pays for every one of them.
    """

    def __init__(self, llm: Any, replay: bool = True):
        self.llm = llm
        self.replay = replay
        self.calls = 0

    def _count(self, kwargs: dict) -> dict:
        if self.llm is None:
            raise RuntimeError("no model backend: see labs/_kit/README.md")
        self.calls += 1
        return {"cache": self.replay, **kwargs}

    def generate(self, prompt: str, **kwargs: Any) -> str:
        options = self._count(kwargs)
        return self.llm.generate(prompt, **options)

    def generate_json(self, prompt: str, schema: dict, **kwargs: Any) -> Any:
        options = self._count(kwargs)
        return self.llm.generate_json(prompt, schema, **options)


@dataclass
class RunResult:
    """How one request ended."""

    status: str  # completed, failed, failed_permanent
    state: Optional[dict]  # what a person could pick up (None: nothing survived)
    attempts: int
    resumed_from: list[int] = field(default_factory=list)  # checkpoint numbers
    errors: list[str] = field(default_factory=list)
    checkpoints: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    step_log: list[str] = field(default_factory=list)  # stateless agent only


def initial_state(request: dict) -> dict:
    """A fresh TravelState for one entry of REQUESTS."""
    return {
        "request_id": request["id"],
        "request": request["text"],
        "raw_label": "",
        "itinerary": [],
        "flight_results": [],
        "comparison": [],
        "response": "",
        "resolution_status": "pending",
        "current_step": "received",
    }


# R1 as it stands just after extraction: lets the booking branch run with no model.
DEMO_STATE = {
    **initial_state(REQUESTS[0]),
    "raw_label": "booking",
    "itinerary": copy.deepcopy(EXPECTED_ITINERARY_R1),
    "current_step": "itinerary_extracted",
}


# ---------------------------------------------------------------------------
# Nodes: each takes the state and returns only the keys it changes
# ---------------------------------------------------------------------------


def classify(state: dict, llm: Any) -> dict:
    """Root decision node: ask the model for one category (one call)."""
    reply = llm.generate(CLASSIFY_PROMPT.format(text=state["request"]))
    return {"raw_label": reply.strip(), "current_step": "classified"}


def extract_itinerary(state: dict, llm: Any) -> dict:
    """Ask the model for the flight legs as JSON (one call, no repair retry)."""
    data = llm.generate_json(
        EXTRACT_PROMPT.format(text=state["request"]), ITINERARY_SCHEMA, retries=0
    )
    legs = [
        {
            "origin": leg["origin"].split(",")[0].strip().title(),
            "destination": leg["destination"].split(",")[0].strip().title(),
            "date": leg["date"].strip(),
        }
        for leg in data["legs"]
    ]
    if not legs:
        raise ValueError("no flight leg found in the request")
    return {"itinerary": legs, "current_step": "itinerary_extracted"}


def more_legs(state: dict) -> str:
    """Loop edge: keep searching until every leg has fares."""
    if len(state["flight_results"]) < len(state["itinerary"]):
        return "search_next_leg"
    return "compare_fares"


def value_score(option: dict) -> float:
    """Price and time together; lower is better."""
    return option["price"] / 1000 + option["hours"] / 10


def compare_fares(state: dict) -> dict:
    rows = [
        {
            "leg": result["leg"],
            "origin": result["origin"],
            "destination": result["destination"],
            "date": result["date"],
            "cheapest": min(result["options"], key=lambda o: o["price"]),
            "fastest": min(result["options"], key=lambda o: o["hours"]),
            "best_value": min(result["options"], key=value_score),
        }
        for result in state["flight_results"]
    ]
    return {"comparison": rows, "current_step": "fares_compared"}


def recommend(state: dict) -> dict:
    lines = []
    for row in state["comparison"]:
        best, cheap, fast = row["best_value"], row["cheapest"], row["fastest"]
        lines.append(
            f"Leg {row['leg']}: {row['origin']} to {row['destination']} on "
            f"{row['date']}\n  best value {best['airline']} ${best['price']} "
            f"({best['hours']} h) · cheapest {cheap['airline']} ${cheap['price']}"
            f" · fastest {fast['airline']} {fast['hours']} h"
        )
    total = sum(row["best_value"]["price"] for row in state["comparison"])
    lines.append(f"Best-value total: ${total}")
    return {
        "response": "\n".join(lines),
        "resolution_status": "resolved",
        "current_step": "recommendation_sent",
    }


def _answer(topic: str) -> dict:
    return {
        "response": FAQ[topic],
        "resolution_status": "resolved",
        "current_step": "answered",
    }


def answer_reimbursement(state: dict) -> dict:  # pylint: disable=unused-argument
    return _answer("reimbursement")


def answer_policy(state: dict) -> dict:  # pylint: disable=unused-argument
    return _answer("policy")


def human_review(state: dict) -> dict:
    """Escalation branch: hand off with a case number and a response time."""
    return {
        "response": "Escalated to a human travel coordinator. Case "
        f"HR-{state['request_id']}. Expected first response within 1 business day.",
        "resolution_status": "escalated",
        "current_step": "handed_to_human",
    }


# ---------------------------------------------------------------------------
# The two shortcuts the lab shows failing
# ---------------------------------------------------------------------------


def search_next_leg_shallow(state: dict, api: FareAPI) -> dict:
    """THE BUG: shallow copy, append, return the whole list. Do not copy this."""
    new_state = state.copy()  # copies the dict, not the list inside it
    index = len(new_state["flight_results"])
    leg = new_state["itinerary"][index]
    options = api.search(leg["origin"], leg["destination"], leg["date"])
    # This append also changes state["flight_results"] ...
    new_state["flight_results"].append({"leg": index + 1, **leg, "options": options})
    return {  # ... and the add reducer then appends the whole list to itself.
        "flight_results": new_state["flight_results"],
        "current_step": f"leg_{index + 1}_searched",
    }


def route_naive(state: dict) -> str:
    """THE SHORTCUT: exact lookup, and anything unknown gets an automated answer."""
    return ROUTES.get(state["raw_label"], "answer_policy")


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def build_graph(
    llm: Any,
    api: FareAPI,
    search_node: Callable[[dict, FareAPI], dict],
    router: Callable[[dict], str],
) -> MiniGraph:
    """The TravelDesk logic tree: classify, route, then one branch."""
    graph = MiniGraph(TravelState)
    graph.add_node("classify", lambda state: classify(state, llm))
    graph.add_node("extract_itinerary", lambda state: extract_itinerary(state, llm))
    graph.add_node("search_next_leg", lambda state: search_node(state, api))
    graph.add_node("compare_fares", compare_fares)
    graph.add_node("recommend", recommend)
    graph.add_node("answer_reimbursement", answer_reimbursement)
    graph.add_node("answer_policy", answer_policy)
    graph.add_node("human_review", human_review)
    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", router, {n: n for n in ROUTES.values()})
    graph.add_edge("extract_itinerary", "search_next_leg")
    graph.add_conditional_edges(
        "search_next_leg",
        more_legs,
        {n: n for n in ("search_next_leg", "compare_fares")},
    )
    graph.add_edge("compare_fares", "recommend")
    for last in ("recommend", "answer_reimbursement", "answer_policy", "human_review"):
        graph.add_edge(last, END)
    return graph
