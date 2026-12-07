"""
Chapter 1.3 Lab: plumbing around your supervisor (read-only).

Ticket outcomes, the printed reports, the two-design comparison, and the
command-line walk. starter.py and solution.py import these, so neither file
has to repeat them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from desk_agents import (
    TOPIC_ESCALATION,
    CountingLLM,
    EventBus,
    Message,
    build_agents,
    make_correlation_id,
    print_chain_table,
    print_log,
    run_unguarded,
    show_topology,
    single_agent,
)
from desk_data import TICKETS, load_log

# ---------------------------------------------------------------------------
# One ticket's start and end
# ---------------------------------------------------------------------------


@dataclass
class Outcome:  # pylint: disable=too-many-instance-attributes
    """What happened to one ticket."""

    status: str  # "resolved", "escalated", "error_queue"
    category: Optional[str]
    refund_amount_usd: Optional[float]
    reply: str
    cited_articles: list
    escalated: bool
    reasons: list
    degraded: list
    llm_calls: int
    est_tokens: int
    trace: list
    events: list
    correlation_id: str


def start_ticket(llm: Any, ticket: dict) -> tuple[CountingLLM, dict, str]:
    """A fresh call counter, empty state, and correlation ID for one ticket."""
    if llm is None:
        raise ValueError("run_supervised needs a model backend; llm is None")
    state = {"ticket": ticket, "degraded": []}
    return CountingLLM(llm), state, make_correlation_id(ticket["id"])


def finish_ticket(
    state: dict, meter: CountingLLM, trace: list, corr_id: str, halted: bool
) -> Outcome:
    """Build the Outcome; publish an event if a human has to look."""
    found, drafted = state.get("classifier", {}), state.get("responder", {})
    decision = state.get("escalation", {})
    bus = EventBus()
    if halted:
        status = "error_queue"
    elif decision["escalate"]:
        status = "escalated"
        bus.publish(
            TOPIC_ESCALATION,
            {
                "correlation_id": corr_id,
                "ticket_id": state["ticket"]["id"],
                "reasons": decision["reasons"],
            },
        )
    else:
        status = "resolved"
    return Outcome(
        status=status,
        category=found.get("category"),
        refund_amount_usd=found.get("refund_amount_usd"),
        reply=drafted.get("reply", ""),
        cited_articles=drafted.get("cited_articles", []),
        escalated=status == "escalated",
        reasons=decision.get("reasons", []),
        degraded=state["degraded"],
        llm_calls=meter.calls,
        est_tokens=meter.est_tokens,
        trace=trace,
        events=bus.events,
        correlation_id=corr_id,
    )


# ---------------------------------------------------------------------------
# Printed reports
# ---------------------------------------------------------------------------


def print_trace(outcome: Outcome) -> None:
    """One supervised ticket: every attempt, then the decision."""
    degraded = ", ".join(outcome.degraded) or "none"
    print(
        f"{outcome.correlation_id}: {outcome.status} · model calls "
        f"{outcome.llm_calls} · degraded: {degraded}"
    )
    print(f"  {'agent':<12}{'attempt':<9}{'status':<11}{'calls':<7}errors")
    for span in outcome.trace:
        errors = "; ".join(span["errors"]) or "-"
        print(
            f"  {span['agent']:<12}{span['attempt']:<9}{span['status']:<11}"
            f"{span['llm_calls']:<7}{errors}"
        )
    print(f"  escalation reasons: {', '.join(outcome.reasons) or 'none'}")
    for event in outcome.events:
        print(f"  event on {event['topic']}: {event['correlation_id']}")


def print_diagnosis(diagnosis: dict[str, dict]) -> None:
    """The diagnosis as a table, one row per conversation."""
    print("| Conversation | Root cause | Affected | Loop pairs |")
    print("|---|---|---|---|")
    for conversation_id, found in diagnosis.items():
        root = found["root_cause"]
        cause = f"{root['agent']} at hop {root['hop']}" if root else "none"
        affected = ", ".join(found["affected"]) or "none"
        loops = ", ".join(found["loop_pairs"]) or "none"
        print(f"| {conversation_id} | {cause} | {affected} | {loops} |")


# ---------------------------------------------------------------------------
# Five agents versus one
# ---------------------------------------------------------------------------


def _score(result: dict, ticket: dict) -> dict:
    return {
        **result,
        "category_ok": result["category"] in ticket["gold_category"],
        "escalate_ok": result["escalate"] == ticket["gold_escalate"],
    }


def _pipeline_row(outcome: Outcome) -> dict:
    statuses = [span["status"] for span in outcome.trace]
    return {
        "category": outcome.category,
        "escalate": outcome.escalated,
        "llm_calls": outcome.llm_calls,
        "est_tokens": outcome.est_tokens,
        "degraded": outcome.degraded,
        "violations_caught": sum(s in ("violation", "exception") for s in statuses),
        "fallbacks": statuses.count("fallback"),
    }


def compare_designs(llm: Any, tickets: list[dict], supervise: Callable) -> dict:
    """Run both designs on each ticket and print accuracy and cost."""
    if llm is None:
        print("SKIP: no model backend, so there is nothing to compare")
        return {}
    meter = CountingLLM(llm)  # sees failed model calls from both designs
    rows = []
    for ticket in tickets:
        # Pipeline first: with a TODO unfinished it stops before any model call.
        pipeline = _pipeline_row(supervise(meter, ticket))
        rows.append(
            {
                "ticket_id": ticket["id"],
                "single": _score(single_agent(meter, ticket), ticket),
                "pipeline": _score(pipeline, ticket),
            }
        )
    keys = {
        "category_correct": "category_ok",
        "escalation_correct": "escalate_ok",
        "llm_calls": "llm_calls",
        "est_tokens": "est_tokens",
    }
    totals = {
        design: {name: sum(r[design][key] for r in rows) for name, key in keys.items()}
        for design in ("single", "pipeline")
    }
    for key in ("violations_caught", "fallbacks"):
        totals["pipeline"][key] = sum(r["pipeline"][key] for r in rows)
    result = {"rows": rows, "totals": totals, "model_errors": meter.errors}
    _print_comparison(result)
    return result


def _print_comparison(result: dict) -> None:
    rows, totals = result["rows"], result["totals"]
    print(f"{'':<8}{'single agent':<24}five-agent pipeline")
    print(
        f"{'Ticket':<8}{'categ.':<8}{'escal.':<8}{'calls':<8}"
        f"{'categ.':<8}{'escal.':<8}{'calls':<8}degraded"
    )
    for row in rows:
        line = f"{row['ticket_id']:<8}"
        for design in ("single", "pipeline"):
            cell = row[design]
            for key in ("category_ok", "escalate_ok"):
                line += f"{'ok' if cell[key] else 'MISS':<8}"
            line += f"{cell['llm_calls']:<8}"
        print(line + (", ".join(row["pipeline"]["degraded"]) or "none"))
    print(f"\n{'Totals':<22}{'single':>8}{'pipeline':>10}")
    labels = {
        "category_correct": "Category correct",
        "escalation_correct": "Escalation correct",
        "llm_calls": "LLM calls",
        "est_tokens": "Estimated tokens",
        "violations_caught": "Violations caught",
        "fallbacks": "Fallbacks",
    }
    for key, label in labels.items():
        cells = []
        for design in ("single", "pipeline"):
            value = totals[design].get(key, "n/a")
            if key.endswith("_correct"):
                value = f"{value}/{len(rows)}"
            cells.append(str(value))
        print(f"{label:<22}{cells[0]:>8}{cells[1]:>10}")
    if result["model_errors"]:
        print(
            f"\nWARNING: {len(result['model_errors'])} model call(s) failed, so some "
            "rows do not measure the model. First failure: "
            f"{result['model_errors'][0]}"
        )


# ---------------------------------------------------------------------------
# `python3 starter.py` and `python3 solution.py`
# ---------------------------------------------------------------------------


def _todo_status(api: Any) -> bool:
    """Print which of the module's TODOs are finished; True when all three are."""
    blank = Message("inform", "a", "b", "c", {})
    state = {"ticket": TICKETS[0], "degraded": []}
    intake = build_agents()["intake"]
    probes = {
        "TODO 1": lambda: api.check_handoff(blank, {"fields": {}}),
        "TODO 2": lambda: api.run_step(
            intake, "retrieval", CountingLLM(None), state, "corr-T1", [], 4
        ),
        "TODO 3": lambda: api.diagnose([]),
    }
    finished = True
    for name, probe in probes.items():
        try:
            probe()
            print(f"{name}: done")
        except NotImplementedError as exc:
            finished = False
            print(f"{name}: not finished ({exc} raises NotImplementedError)")
    return finished


def walkthrough(api: Any) -> None:
    """Walk through the We Do steps, then run whatever the TODOs allow."""
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    print("We Do 1: the cost of handoffs\n")
    print_chain_table()
    print("\nWe Do 2: the topology\n")
    show_topology()
    print("\nWe Do 3: an unguarded run of T2 with the renamed field\n")
    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    if llm is None:
        print("SKIP: We Do 3 needs a model backend")
    else:
        print(json.dumps(run_unguarded(llm, TICKETS[1], "v2"), indent=2))
    print("\nWe Do 4: last month's log for corr-T7\n")
    print_log(load_log(), "corr-T7")
    print()
    if _todo_status(api):
        print()
        api.print_diagnosis(api.diagnose(load_log()))
        if llm is not None:
            print()
            api.print_trace(api.run_supervised(llm, TICKETS[1], retrieval_version="v2"))
            print()
            api.compare(llm)
    if llm is not None:
        labkit.report()
