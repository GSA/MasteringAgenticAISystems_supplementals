"""
Chapter 1.3 Lab: Handoff Contract Supervisor (starter)

You support the Riverton Permit Help Desk (a fictional city service). Five
agents answer residents' tickets, and nothing checks what they pass to each
other. Read lab.md first.

Your job: implement the three functions marked TODO, in order (TODO 2 and TODO 3
call TODO 1). Do not change their names or signatures, because test_lab.py calls
them directly. Run `python3 starter.py` at any point to walk through the We Do
steps and see which TODOs are finished.
"""

# pylint: disable=dangerous-default-value,unused-import,too-many-locals
from __future__ import annotations

import math  # noqa: F401  (used in TODO 1)
import sys
from collections import Counter  # noqa: F401  (used in TODO 3)
from typing import Any, Optional

from desk_agents import (  # noqa: F401  (several are used only in the TODOs)
    CONTRACTS,
    FALLBACKS,
    ROUTES,
    AgentSpec,
    CountingLLM,
    Halt,
    Message,
    build_agents,
    context_for,
    field_type_ok,
)
from desk_data import LOOP_THRESHOLD, TICKETS  # noqa: F401
from desk_runtime import (  # noqa: F401  (print_* are for the notebook)
    Outcome,
    compare_designs,
    finish_ticket,
    print_diagnosis,
    print_trace,
    start_ticket,
    walkthrough,
)


def check_handoff(
    msg: Message,
    contract: dict,
    expected: Optional[tuple[str, str, str]] = None,
    context: Optional[dict] = None,
) -> list[str]:
    """TODO 1: errors in one handoff message ([] = valid). Wording: lab.md."""
    # Return a list of error strings, in this order. Exact wording: lab.md, TODO 1.
    # 1. Envelope: performative, then (only if `expected` is given) route, then
    #    conversation ID.
    # 2. Content that is not a dict: add one "content:" error and return.
    # 3. Each field in contract["fields"], in order: missing; null; wrong type (use
    #    field_type_ok, then skip the rest for that field); enum; range; min_len;
    #    subset_of (only if `context` has that key).
    # 4. Each key that is not in the contract, sorted.
    raise NotImplementedError("TODO 1")


def run_step(
    spec: AgentSpec,
    receiver: str,
    llm: CountingLLM,
    state: dict,
    corr_id: str,
    trace: list,
    max_llm_calls: int,
) -> dict:
    """TODO 2: run one agent under supervision and return the accepted content."""
    # Attempts: 2 for "repair_then_fallback", otherwise 1. Each attempt appends one
    # span to `trace`. Accept the output only if check_handoff finds no errors. When
    # attempts run out (or the call budget does), "halt" raises Halt; the other
    # policies use FALLBACKS and mark the agent in state["degraded"]. The span keys,
    # statuses, and the feedback sentence are in lab.md under TODO 2.
    raise NotImplementedError("TODO 2")


def diagnose(log: list[dict], contracts: dict = CONTRACTS) -> dict[str, dict]:
    """TODO 3: per conversation, the root cause, who it affected, and any loops."""
    # Group the log by conversation_id. In each conversation, check the "inform"
    # messages whose sender has a contract; the first one with errors is the root
    # cause. Also report who sent messages after it, and any "sender->receiver" pair
    # seen LOOP_THRESHOLD or more times. Do not change `log`. See lab.md, TODO 3.
    raise NotImplementedError("TODO 3")


# --- Provided: the supervisor loop and the comparison ---


def run_supervised(
    llm: Any, ticket: dict, retrieval_version: str = "v1", max_llm_calls: int = 4
) -> Outcome:
    """Run the five handoffs through run_step, within one ticket's call budget."""
    meter, state, corr_id = start_ticket(llm, ticket)
    agents = build_agents(retrieval_version)
    trace: list = []
    halted = False
    try:
        for name, receiver in ROUTES:
            spec = agents[name]
            run_step(spec, receiver, meter, state, corr_id, trace, max_llm_calls)
    except Halt:
        halted = True
    return finish_ticket(state, meter, trace, corr_id, halted)


def compare(llm: Any, tickets: list[dict] = TICKETS) -> dict:
    """Five-agent pipeline versus one agent on the same tickets."""
    return compare_designs(llm, tickets, run_supervised)


def main() -> None:
    """Walk through the We Do steps, then run whatever the TODOs allow."""
    walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
