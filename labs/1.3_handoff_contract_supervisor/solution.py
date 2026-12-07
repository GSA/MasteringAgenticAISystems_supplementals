"""
Chapter 1.3 Lab: Handoff Contract Supervisor (reference solution)

Try starter.py first. This file has the same public API, with the three TODO
functions completed.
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
    errors = []
    if msg.performative != "inform":
        errors.append(f"envelope: performative '{msg.performative}' is not 'inform'")
    if expected is not None:
        sender, receiver, conversation_id = expected
        if (msg.sender, msg.receiver) != (sender, receiver):
            errors.append(
                f"envelope: expected route '{sender}->{receiver}', "
                f"got '{msg.sender}->{msg.receiver}'"
            )
        if msg.conversation_id != conversation_id:
            errors.append(
                f"envelope: conversation_id '{msg.conversation_id}' "
                f"does not match '{conversation_id}'"
            )
    content = msg.content
    if not isinstance(content, dict):
        return errors + [f"content: expected an object, got {type(content).__name__}"]
    for name, rule in contract["fields"].items():
        if name not in content:
            errors.append(f"'{name}': missing required field")
            continue
        value = content[name]
        if value is None:
            if not rule.get("nullable"):
                errors.append(f"'{name}': null not allowed")
            continue
        if not field_type_ok(value, rule["type"]):
            got = type(value).__name__
            errors.append(f"'{name}': expected {rule['type']}, got {got}")
            continue
        if "enum" in rule and value not in rule["enum"]:
            errors.append(f"'{name}': {value!r} not in {rule['enum']}")
        low, high = rule.get("min", -math.inf), rule.get("max", math.inf)
        if ("min" in rule or "max" in rule) and not low <= value <= high:
            unit = rule.get("unit", "none")
            errors.append(f"'{name}': {value} outside [{low}, {high}] (unit: {unit})")
        if "min_len" in rule and len(value) < rule["min_len"]:
            errors.append(f"'{name}': shorter than {rule['min_len']} characters")
        allowed = rule.get("subset_of")
        if context is not None and allowed in context:
            errors += [
                f"'{name}': '{item}' was not sent by retrieval"
                for item in value
                if item not in context[allowed]
            ]
    extra = sorted(set(content) - set(contract["fields"]))
    return errors + [f"'{key}': unexpected field (not in contract)" for key in extra]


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

    def span(attempt: int, status: str, errors: list, calls: int) -> None:
        trace.append(
            {
                "correlation_id": corr_id,
                "agent": spec.name,
                "attempt": attempt,
                "status": status,
                "errors": errors,
                "llm_calls": calls,
            }
        )

    attempts = 2 if spec.policy == "repair_then_fallback" else 1
    errors: list[str] = []
    feedback = None
    for attempt in range(1, attempts + 1):
        if spec.uses_llm and llm.calls >= max_llm_calls:
            errors = ["llm budget exhausted"]
            span(attempt, "budget", errors, 0)
            break
        before = llm.calls
        try:
            content = spec.run(llm, state, feedback)
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            status, errors = "exception", [f"exception: {exc}"]
        else:
            errors = check_handoff(
                Message("inform", spec.name, receiver, corr_id, content),
                CONTRACTS[spec.name],
                expected=(spec.name, receiver, corr_id),
                context=context_for(state),
            )
            status = "violation" if errors else "ok"
        span(attempt, status, errors, llm.calls - before)
        if status == "ok":
            state[spec.name] = content
            return content
        feedback = (
            "Your previous output was rejected: "
            + "; ".join(errors)
            + ". Reply with corrected JSON only."
        )
    if spec.policy == "halt":
        raise Halt(f"{spec.name}: {errors[0]}")
    state[spec.name] = FALLBACKS[spec.name](state)
    state["degraded"].append(spec.name)
    span(trace[-1]["attempt"], "fallback", [], 0)
    return state[spec.name]


def diagnose(log: list[dict], contracts: dict = CONTRACTS) -> dict[str, dict]:
    """TODO 3: per conversation, the root cause, who it affected, and any loops."""
    conversations: dict[str, list[dict]] = {}
    for entry in log:
        conversations.setdefault(entry["conversation_id"], []).append(entry)
    result = {}
    for conversation_id, entries in conversations.items():
        root, affected = None, []
        for hop, entry in enumerate(entries):
            sender = entry["sender"]
            if entry["performative"] != "inform" or sender not in contracts:
                continue
            errors = check_handoff(Message.from_dict(entry), contracts[sender])
            if errors:
                root = {"agent": sender, "hop": hop, "seq": entry["seq"]}
                root["errors"] = errors
                after = hop + 1
                later = dict.fromkeys(e["sender"] for e in entries[after:])
                affected = [name for name in later if name != sender]
                break
        pairs = Counter(f"{e['sender']}->{e['receiver']}" for e in entries)
        result[conversation_id] = {
            "messages": len(entries),
            "root_cause": root,
            "affected": affected,
            "loop_pairs": sorted(p for p, n in pairs.items() if n >= LOOP_THRESHOLD),
        }
    return result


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
