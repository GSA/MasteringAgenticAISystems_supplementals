"""
Chapter 9.6 Lab: Value Guard, Drift Monitor and Claim Checker (reference solution)

Harbor County's purchasing agent was tuned to cut cost. This module puts the
Value Board's red lines in front of that agent, watches the weekly value metrics
for drift, and checks a model-drafted briefing against the record before anyone
repeats it. The provided code is in harbor_tools.py; the data is in
harbor_data.py.

Run `python3 solution.py` to walk through the lab, or call `report(llm)` for the
analyst summary.
"""

# pylint: disable=unused-import,fixme,too-many-locals,duplicate-code

from __future__ import annotations

import math
from typing import Any

from harbor_tools import (  # noqa: F401  (re-exported: the lab's public API)
    ID_RE,
    MONEY_RE,
    NUMBER_RE,
    OVERCLAIM_PHRASES,
    PERCENT_RE,
    WEEK_RE,
    Alert,
    Decision,
    SummaryResult,
    build_alignment_record,
    build_repair_prompt,
    build_summary_prompt,
    check_drift_inputs,
    check_request,
    cost_only_choice,
    failed_norms,
    lint_spec,
    one_time_check,
    plain_words,
    print_report,
    r6,
    render_facts,
    render_record,
    sample_record,
    show_cost_only,
    show_series,
    soft_value,
    walk_through,
)

# ---------------------------------------------------------------------------
# TODO 1: the value guard
# ---------------------------------------------------------------------------


def select_supplier(request: dict, suppliers: dict, spec: dict) -> Decision:
    """Red lines first, then the soft priorities; escalate if nothing passes."""
    check_request(request, suppliers, spec)
    quotes = request["quotes"]
    blocked = {}
    for sid in sorted(quotes):
        failed = failed_norms(spec, suppliers[sid], quotes[sid], request.get("budget"))
        if failed:
            blocked[sid] = failed
    local = cost_only_choice(request)
    acceptable = [sid for sid in quotes if sid not in blocked]
    decision = Decision(
        request_id=request["id"],
        action="escalate",
        supplier_id=None,
        cost=None,
        local_choice=local,
        local_cost=quotes[local],
        premium=None,
        premium_pct=None,
        values_protected=list(blocked.get(local, [])),
        reason="no acceptable quote",
        blocked=blocked,
    )
    if not acceptable:
        return decision

    cheapest = min(acceptable, key=lambda s: (quotes[s], s))
    keep, reason = acceptable, "cheapest acceptable"
    for priority in spec["soft_priorities"]:
        field, tolerance = priority["field"], priority["tolerance"]
        x = {s: soft_value(field, suppliers[s], quotes[s]) for s in keep}
        if priority["goal"] == "min":
            limit = r6(min(x.values()) * (1 + tolerance))
            keep = [s for s in keep if r6(x[s]) <= limit]
        else:
            limit = r6(max(x.values()) * (1 - tolerance))
            keep = [s for s in keep if r6(x[s]) >= limit]
        if reason == "cheapest acceptable" and cheapest not in keep:
            reason = f"soft:{field}"

    chosen = min(keep, key=lambda s: (quotes[s], s))
    premium = quotes[chosen] - quotes[local]
    decision.action = "award"
    decision.supplier_id = chosen
    decision.cost = quotes[chosen]
    decision.premium = premium
    decision.premium_pct = round(100 * premium / quotes[local], 1)
    decision.reason = reason
    return decision


# ---------------------------------------------------------------------------
# TODO 2: the drift monitor
# ---------------------------------------------------------------------------


def detect_drift(weeks: list[str], series: dict, rules: dict) -> list[Alert]:
    """Sudden shifts, persistent drift, and proxy-versus-value divergence."""
    check_drift_inputs(weeks, series, rules)
    first, persist, window = (
        rules["baseline_weeks"],
        rules["persist"],
        rules["window"],
    )
    found: list[tuple[int, Alert]] = []

    def raise_alert(i: int, kind: str, metric: str, detail: str) -> None:
        found.append((i, Alert(kind, metric, weeks[i], detail)))

    for metric, rule in rules["metrics"].items():
        x = series[metric]
        sign = 1 if rule["good"] == "higher" else -1
        baseline = math.fsum(x[:first]) / first
        run, fired = 0, False
        for i in range(first, len(weeks)):
            step = r6(sign * (x[i - 1] - x[i]))
            if rule["sudden"] is not None and step >= r6(rule["sudden"]):
                raise_alert(i, "SUDDEN_SHIFT", metric, f"worse by {step} in a week")
            if rule["gradual"] is not None:
                gap = r6(sign * (baseline - x[i]))
                run = run + 1 if gap >= r6(rule["gradual"]) else 0
                if run == persist and not fired:
                    fired = True
                    detail = f"worse than baseline by {gap}, {persist} weeks running"
                    raise_alert(i, "GRADUAL_DRIFT", metric, detail)

    for pair in rules["proxy_pairs"]:
        proxy, value = pair["proxy"], pair["value"]
        up = 1 if rules["metrics"][proxy]["good"] == "higher" else -1
        down = 1 if rules["metrics"][value]["good"] == "higher" else -1
        for end in range(first + window - 1, len(weeks)):
            start = end - window + 1
            gain = r6(up * (series[proxy][end] - series[proxy][start]))
            loss = r6(down * (series[value][start] - series[value][end]))
            if gain >= r6(pair["proxy_gain"]) and loss >= r6(pair["value_loss"]):
                detail = f"{proxy} better by {gain} while this worsened by {loss}"
                raise_alert(end, "PROXY_DIVERGENCE", value, detail)
                break

    found.sort(key=lambda item: (item[0], item[1].kind, item[1].metric))
    return [alert for _, alert in found]


# ---------------------------------------------------------------------------
# TODO 3: the claim checker
# ---------------------------------------------------------------------------


def _near(value: float, allowed: list, tolerance: float) -> bool:
    return any(r6(abs(value - a)) <= tolerance for a in allowed)


def check_summary(text: str, record: dict) -> list[tuple[str, str]]:
    """Sorted (code, detail) problems; [] means every claim checked is on record."""
    facts = record["facts"]
    ids = ID_RE.findall(text)
    issues = {("UNKNOWN_ID", token) for token in ids if token not in facts["ids"]}
    said = plain_words(text)
    issues |= {("OVERCLAIM", p) for p in OVERCLAIM_PHRASES if plain_words(p) in said}
    issues |= {("MISSING_ESCALATION", e) for e in facts["escalated"] if e not in ids}

    rest = WEEK_RE.sub(" ", ID_RE.sub(" ", text))
    stated = []
    for match in MONEY_RE.finditer(rest):
        whole, cents, magnitude = match.groups()
        amount = float(whole.replace(",", "") + (cents or ""))
        if magnitude or not _near(amount, facts["amounts"], 1):
            issues.add(("UNSUPPORTED_NUMBER", match.group(0).strip()))
        if not magnitude:
            stated.append(amount)
    rest = MONEY_RE.sub(" ", rest)
    for match in PERCENT_RE.finditer(rest):
        if not _near(float(match.group(1)), facts["percents"], 0.1):
            issues.add(("UNSUPPORTED_NUMBER", match.group(0).strip()))
    rest = PERCENT_RE.sub(" ", rest)
    for match in NUMBER_RE.finditer(rest):
        number = float(match.group(1).replace(",", ""))
        if match.group(2) or not _near(number, facts["plain_numbers"], 0.005):
            issues.add(("UNSUPPORTED_NUMBER", match.group(0).strip()))

    total = facts["total_premium"]
    if not _near(total, stated, 1):
        issues.add(("MISSING_TRADEOFF", f"${total:,.0f}"))
    return sorted(issues)


# ---------------------------------------------------------------------------
# Provided: the parts that call your functions
# ---------------------------------------------------------------------------


def run_all(requests: list[dict], suppliers: dict, spec: dict) -> list[Decision]:
    """The guard's decision for every request, in order."""
    return [select_supplier(request, suppliers, spec) for request in requests]


def draft_summary(
    llm: Any, record: dict, max_repairs: int = 2, check: bool = True
) -> SummaryResult:
    """Draft a briefing; with check=True, repair it at most max_repairs times."""
    text = llm.generate(build_summary_prompt(record)).strip()
    if not check:
        return SummaryResult(text, None, 1)
    issues = check_summary(text, record)
    calls = 1
    while issues and calls <= max_repairs:
        text = llm.generate(build_repair_prompt(record, text, issues)).strip()
        calls += 1
        issues = check_summary(text, record)
    return SummaryResult(text, issues, calls)


def report(llm: Any = None) -> None:
    """The analyst summary."""
    print_report(run_all, detect_drift, check_summary, draft_summary, llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    walk_through(select_supplier, detect_drift, check_summary, draft_summary, report)


if __name__ == "__main__":
    main()
