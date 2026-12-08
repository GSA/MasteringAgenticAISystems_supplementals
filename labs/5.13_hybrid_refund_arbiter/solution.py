"""
Chapter 5.13 Lab: Hybrid Refund Arbiter (reference solution)

Three components compete on each fee-refund request at PermitPoint (fictional):
a rulebook, a scorer, and an LLM case reader. This module decides who decides,
keeps each component's uncertainty, and leaves a trace behind.

Run `python3 solution.py` to walk through the lab.
"""

# pylint: disable=fixme,dangerous-default-value
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from desk import (  # noqa: F401  # pylint: disable=unused-import
    BANDS,
    COMPARE_COLUMNS,
    SWEEP_COLUMNS,
    Ask,
    CountingAsk,
    Decision,
    Signal,
    ask_once,
    audit_vetoes,
    live_ask,
    pipeline,
    print_peek,
    print_table,
    rules_only,
    scorer_only,
    show_components,
    todo_status,
)
from refund_data import (  # noqa: F401  # pylint: disable=unused-import
    BY_ID,
    CONFIG,
    COST,
    REQUESTS,
    ZERO,
    fire_rules,
    recorded_ask,
    scorer_p,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position

POLICIES = ("rules_only", "scorer_only", "llm_only", "pipeline", "hybrid")


# --- TODO 1: turn the case reader's text into a typed signal -----------------


def read_llm_verdict(text: str, min_conf: float = 0.70) -> Signal:
    """Turn the case reader's reply into a Signal. Never raises.

    Valid: a JSON object whose "decision" is approve or deny (any case, spaces
    stripped) and whose "confidence" is an int or float, not a bool. 0 to 1 is
    used as is; above 1 up to 100 is a percentage. Anything else is
    Signal("unsure", 0.0, None, "llm_malformed", "").
    At or above min_conf: outcome = lean = decision, basis "llm_confident".
    Below it: outcome "unsure", lean = decision, basis "llm_low_confidence".
    """
    malformed = Signal("unsure", 0.0, None, "llm_malformed", "")
    try:
        data = labkit.extract_json(text)
    except (labkit.JSONError, RecursionError):
        return malformed
    if not isinstance(data, dict):
        return malformed
    decision, conf = data.get("decision"), data.get("confidence")
    if not isinstance(decision, str) or isinstance(conf, bool):
        return malformed
    lean = decision.strip().lower()
    if lean not in ("approve", "deny") or not isinstance(conf, (int, float)):
        return malformed
    if not 0 <= conf <= 100:  # also rejects NaN and Infinity
        return malformed
    score = float(conf / 100 if conf > 1 else conf)
    reason = data["reason"] if isinstance(data.get("reason"), str) else ""
    if score >= min_conf:
        return Signal(lean, score, lean, "llm_confident", reason)
    return Signal("unsure", score, lean, "llm_low_confidence", reason)


# --- TODO 2: rules first, then the scorer's band, then the LLM ---------------


def arbitrate(req: dict, ask_llm: Ask, cfg: dict = CONFIG) -> Decision:
    """Decide one request and say why.

    1. Rules: if fire_rules(req) is not empty, the first rule decides. One trace
       line per fired rule ("wins", then "overridden"). Ask nothing else.
    2. Scorer: p >= hi approves, p <= lo denies.
    3. LLM: ask once. Escalate if unsure, or if it clashes with p by the margin.
    4. Escalating adds the human review cost.
    """
    rid, fired = req["id"], fire_rules(req)
    if fired:
        trace = [
            f"{rule} fired -> {out}"
            + (" (wins)" if i == 0 else " (overridden by precedence)")
            for i, (rule, out) in enumerate(fired)
        ]
        return Decision(rid, fired[0][1], "rule", fired[0][0], trace, ZERO, False)
    p, hi, lo = scorer_p(req), cfg["hi"], cfg["lo"]
    cost = COST["scorer"]
    if p >= hi or p <= lo:
        out = "approve" if p >= hi else "deny"
        edge = f">= hi {hi:.2f}" if p >= hi else f"<= lo {lo:.2f}"
        trace = ["no rule fired", f"p={p:.2f} {edge} -> {out}"]
        return Decision(rid, out, "scorer", "scorer_confident", trace, cost, False)
    trace = ["no rule fired", f"p={p:.2f} in band ({lo:.2f}, {hi:.2f})"]
    sig = read_llm_verdict(ask_llm(req), cfg["min_conf"])
    cost += COST["llm"]
    trace.append(
        f"LLM {sig.outcome}, lean {sig.lean or 'none'}, confidence "
        f"{sig.confidence:.2f} (min_conf {cfg['min_conf']:.2f})"
    )
    margin = cfg["disagree_margin"]
    clash = (sig.outcome == "approve" and p <= 0.5 - margin) or (
        sig.outcome == "deny" and p >= 0.5 + margin
    )
    if sig.outcome == "unsure" or clash:
        basis = "disagreement" if clash else sig.basis
        trace.append(f"escalate: {basis} (p={p:.2f}, margin {margin:.2f})")
        cost += COST["human"]
        return Decision(rid, "escalate", "human", basis, trace, cost, True)
    trace.append(f"LLM decides -> {sig.outcome}")
    return Decision(rid, sig.outcome, "llm", "llm_confident", trace, cost, True)


# --- TODO 3: score a list of decisions ---------------------------------------


def scorecard(decisions: list[Decision], requests: list[dict]) -> dict:
    """Accuracy, escalations, rule violations, LLM calls, cost, auditability.

    Raise ValueError for an empty list or an unknown or repeated request_id.
    """
    by_id = {r["id"]: r for r in requests}
    ids = [d.request_id for d in decisions]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(by_id):
        raise ValueError("need a non-empty list of known, unique request IDs")
    n = len(decisions)
    auto = [d for d in decisions if d.outcome != "escalate"]
    correct = sum(d.outcome == by_id[d.request_id]["truth"] for d in auto)
    ruled = [(d, fire_rules(by_id[d.request_id])) for d in auto]
    auditable = sum(d.decided_by in ("rule", "human") for d in decisions)
    return {
        "n": n,
        "auto": len(auto),
        "auto_correct": correct,
        "auto_accuracy": round(correct / len(auto), 3) if auto else None,
        "escalated": n - len(auto),
        "overall_accuracy": round((correct + n - len(auto)) / n, 3),
        "violations": sum(d.outcome != fired[0][1] for d, fired in ruled if fired),
        "llm_calls": sum(d.llm_called for d in decisions),
        "cost": round(sum((d.cost for d in decisions), ZERO), 2),
        "auditable_share": round(auditable / n, 3),
    }


# --- Provided: the LLM-only baseline, the reports, and the walkthrough -------


def llm_only(req: dict, ask: Ask) -> Decision:
    """Baseline for measurement only: follow the model's lean, rules unchecked."""
    sig = read_llm_verdict(ask(req))
    if sig.lean is None:
        total = COST["llm"] + COST["human"]
        trace = ["unreadable reply -> human review"]
        return Decision(req["id"], "escalate", "human", sig.basis, trace, total, True)
    trace = [f"LLM lean {sig.lean} at {sig.confidence:.2f}; rules never checked"]
    return Decision(req["id"], sig.lean, "llm", sig.basis, trace, COST["llm"], True)


def run_policy(
    name: str, ask: Ask = recorded_ask, cfg: dict = CONFIG, ids: Any = None
) -> list[Decision]:
    """Run one policy over all requests, or over `ids`."""
    policies = {
        "rules_only": rules_only,
        "scorer_only": scorer_only,
        "llm_only": lambda req: llm_only(req, ask),
        "pipeline": pipeline,
        "hybrid": lambda req: arbitrate(req, ask, cfg),
    }
    if name not in policies:
        raise ValueError(f"unknown policy {name!r}; choose from {POLICIES}")
    chosen = REQUESTS if ids is None else [BY_ID[rid] for rid in ids]
    return [policies[name](req) for req in chosen]


def peek(policy: str, ids: str, ask: Ask = recorded_ask) -> None:
    """Show what a policy does with a few requests, e.g. peek("pipeline", "R46")."""
    print_peek(run_policy(policy, ask, ids=ids.split()))


def compare(ask: Ask = recorded_ask) -> dict:
    """Scorecards for all five policies."""
    cards = {name: scorecard(run_policy(name, ask), REQUESTS) for name in POLICIES}
    print_table("Policy", COMPARE_COLUMNS, cards)
    return cards


def veto_audit(ask: Ask = recorded_ask) -> dict:
    """What the scorer and the LLM would have proposed where a rule decides."""
    return audit_vetoes(
        {
            "scorer": lambda req: "approve" if scorer_p(req) >= 0.5 else "deny",
            "llm": lambda req: read_llm_verdict(ask(req)).lean,
        }
    )


def sweep(ask: Ask = recorded_ask) -> dict:
    """The hybrid at four confidence bands."""
    cards = {}
    for hi, lo in BANDS:
        decisions = run_policy("hybrid", ask, {**CONFIG, "hi": hi, "lo": lo})
        cards[f"{hi:.2f} / {lo:.2f}"] = scorecard(decisions, REQUESTS)
    print_table("hi / lo", SWEEP_COLUMNS, cards)
    return cards


def main() -> None:
    """Walk through We Do, then report on whichever TODOs are finished."""
    show_components()
    print("\nWe Do 2: the scorer alone")
    peek("scorer_only", "R11 R13 R14 R16 R23")
    print("\nWe Do 3: ask the case reader")
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    for rid in ("R45", "R13"):
        ask_once(llm, rid)
    print("\nWe Do 4: a pipeline, rules then the scorer's label")
    peek("pipeline", "R46 R47 R52 R55")
    print()
    checks = (
        ("TODO 1", lambda: read_llm_verdict("{}")),
        ("TODO 2", lambda: arbitrate(BY_ID["R13"], recorded_ask)),
        ("TODO 3", lambda: scorecard(run_policy("rules_only"), REQUESTS)),
    )
    if todo_status(checks):
        for report in (compare, veto_audit, sweep):
            print()
            report()
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
