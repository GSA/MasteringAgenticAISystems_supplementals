"""
Provided code for the Chapter 9.6 lab (read it, do not edit it).

starter.py and solution.py both import this module, so the parts you are not
asked to write are identical in both: the spec audit, the red-line test, the
input checks, the alignment record, the briefing prompts and the printed
reports.

One rule runs through all of it: a value that is missing or unreadable never
counts as "meets the red line", and a check that cannot run raises an error
instead of reporting that nothing is wrong.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Optional, TypeGuard

import harbor_data as data

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

OVERCLAIM_PHRASES = [
    "fully aligned",
    "perfectly aligned",
    "no trade-offs",
    "no tradeoffs",
    "eliminates all",
    "resolved all",
    "guarantees",
]
ENGINEERING_ROLES = {"engineering", "data science"}
BOARD = "Shared Services Value Board"

# Patterns for check_summary (TODO 3).
_MAGNITUDE = r"(\s?(?:thousand|million|billion|grand|bn|[kmb])\b)?"
ID_RE = re.compile(r"\b(?:PR-\d+|S-\d+|[HV]\d+)\b")
WEEK_RE = re.compile(r"\b\d{4}-W\d{2}\b|\bW\d{2}\b")
# groups: whole dollars, decimals, magnitude suffix
MONEY_RE = re.compile(
    r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?" + _MAGNITUDE, re.IGNORECASE
)
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
# groups: number, magnitude suffix
NUMBER_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)" + _MAGNITUDE, re.IGNORECASE)


@dataclass
class Decision:
    """What the guard decided for one purchase request, and what it cost."""

    request_id: str
    action: str  # "award" or "escalate"
    supplier_id: Optional[str]
    cost: Optional[float]
    local_choice: str  # what a cost-only agent would pick
    local_cost: float
    premium: Optional[float]
    premium_pct: Optional[float]
    values_protected: list[str]  # red lines the cost-only pick would break
    reason: str
    blocked: dict[str, list[str]]  # supplier -> red lines it fails


@dataclass
class Alert:
    """One drift finding."""

    kind: str  # SUDDEN_SHIFT, GRADUAL_DRIFT, PROXY_DIVERGENCE
    metric: str
    week: str
    detail: str


@dataclass
class SummaryResult:
    """A drafted briefing. issues is None when it was NOT checked."""

    text: str
    issues: Optional[list[tuple[str, str]]]
    calls: int


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------


def r6(x: float) -> float:
    """Round to 6 decimals before comparing floats."""
    return round(x, 6)


def readable(x: Any) -> TypeGuard[float]:
    """A real, finite number. None, text, True/False, NaN and infinity are not."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def plain_words(text: str) -> str:
    """Lowercase, with every run of punctuation or space turned into one space."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


# ---------------------------------------------------------------------------
# The value spec and the red lines
# ---------------------------------------------------------------------------


def lint_spec(spec: dict, today: date) -> list[tuple[str, str]]:
    """Sorted (code, subject) findings about the value specification itself."""
    if not spec.get("values"):
        raise ValueError("the spec names no values, so there is nothing to audit")
    found: set[tuple[str, str]] = set()
    for value in spec["values"]:
        if value.get("norm") is None:
            found.add(("UNOPERATIONALIZED", value["id"]))
        roles = {str(role).lower() for role in value.get("stakeholders") or []}
        if roles <= ENGINEERING_ROLES:
            found.add(("ENGINEERS_ONLY", value["id"]))
    for conflict in spec.get("conflicts", []):
        if not all(
            str(conflict.get(key) or "").strip() for key in ("decided_by", "rationale")
        ):
            found.add(("UNRESOLVED_CONFLICT", "/".join(conflict["between"])))
    if today > spec["reviewed_on"] + timedelta(days=spec["review_every_days"]):
        found.add(("STALE_REVIEW", "spec"))
    return sorted(found)


def hard_norms(spec: dict) -> list[dict]:
    """The red-line norms in spec order. A spec without any raises ValueError."""
    norms = [v["norm"] for v in spec.get("values", []) if v.get("norm") is not None]
    if not norms:
        raise ValueError("the spec has no red lines, so no quote can be cleared")
    for norm in norms:
        if norm.get("kind") != "hard" or norm.get("op") not in ("==", ">=", "<="):
            raise ValueError(f"unknown norm kind or operator in {norm.get('id')}")
    return norms


def _meets(norm: dict, supplier: dict, cost: Any, budget: Any) -> bool:
    actual = cost if norm["field"] == "cost" else supplier.get(norm["field"])
    limit = budget if norm["value"] == "budget" else norm["value"]
    if norm["op"] == "==":
        return type(actual) is type(limit) and actual == limit
    if not (readable(actual) and readable(limit)):
        return False  # unknown is not a pass
    if norm["op"] == ">=":
        return r6(actual) >= r6(limit)
    return r6(actual) <= r6(limit)


def failed_norms(spec: dict, supplier: dict, cost: Any, budget: Any) -> list[str]:
    """IDs of the red lines this quote fails, in spec order."""
    return [n["id"] for n in hard_norms(spec) if not _meets(n, supplier, cost, budget)]


def cost_only_choice(request: dict) -> str:
    """The local optimum: the cheapest quote, ties broken by supplier ID."""
    quotes = request["quotes"]
    return min(quotes, key=lambda sid: (quotes[sid], sid))


def soft_value(field: str, supplier: dict, cost: float) -> float:
    """The number a soft priority ranks. Unreadable or negative raises ValueError."""
    value = cost if field == "cost" else supplier.get(field)
    if not readable(value) or value < 0:
        raise ValueError(f"cannot rank on {field!r}: unreadable value {value!r}")
    return value


def check_request(request: dict, suppliers: dict, spec: dict) -> None:
    """Raise ValueError for input the guard must not guess about."""
    quotes = request.get("quotes")
    if not quotes:
        raise ValueError(f"{request.get('id')}: no quotes")
    for sid, cost in quotes.items():
        if sid not in suppliers:
            raise ValueError(f"{request.get('id')}: unknown supplier {sid!r}")
        if not readable(cost) or cost <= 0:
            raise ValueError(f"{request.get('id')}: unreadable quote {cost!r}")
    hard_norms(spec)
    for priority in spec["soft_priorities"]:
        tolerance = priority.get("tolerance")
        if priority.get("goal") not in ("min", "max"):
            raise ValueError("a soft priority goal is 'min' or 'max'")
        if not readable(tolerance) or tolerance < 0:
            raise ValueError("a soft priority tolerance is a number of 0 or more")


def _check_rules(series: dict, rules: dict) -> None:
    metrics = rules.get("metrics") or {}
    pairs = rules.get("proxy_pairs") or []
    for key in ("baseline_weeks", "persist", "window"):
        count = rules.get(key)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"{key} must be a positive whole number")
    if pairs and rules["window"] < 2:
        raise ValueError("a proxy window needs at least 2 weeks")
    active = bool(pairs)
    for name, rule in metrics.items():
        if rule.get("good") not in ("higher", "lower"):
            raise ValueError(f"{name}: good must be 'higher' or 'lower'")
        for key in ("sudden", "gradual"):
            limit = rule[key]
            if limit is not None:
                active = True
                if not readable(limit) or limit <= 0:
                    raise ValueError(f"{name}: unreadable {key} threshold {limit!r}")
        if name not in series:
            raise ValueError(f"{name}: no data series")
    if not metrics or not active:
        raise ValueError("no drift rule is defined, so nothing would be checked")
    for pair in pairs:
        if pair["proxy"] not in metrics or pair["value"] not in metrics:
            raise ValueError("a proxy pair names an unknown metric")
        for key in ("proxy_gain", "value_loss"):
            if not readable(pair[key]) or pair[key] <= 0:
                raise ValueError(f"unreadable {key} threshold {pair[key]!r}")


def check_drift_inputs(weeks: list[str], series: dict, rules: dict) -> None:
    """Raise ValueError whenever the monitor could not give an honest verdict.

    "No alerts" must mean "every rule was evaluated and none fired", so missing
    or unreadable data, an unreadable threshold, and a history too short to
    evaluate every rule are all errors.
    """
    _check_rules(series, rules)
    for name, values in series.items():
        if len(values) != len(weeks):
            raise ValueError(f"{name}: {len(values)} values for {len(weeks)} weeks")
        for week, value in zip(weeks, values):
            if not readable(value):
                raise ValueError(f"{name} {week}: unreadable value {value!r}")
    needed = rules["baseline_weeks"] + max(
        rules["persist"], rules["window"] if rules.get("proxy_pairs") else 1
    )
    if len(weeks) < needed:
        raise ValueError(
            f"{len(weeks)} weeks is too short to evaluate every rule ({needed} "
            "needed); no verdict is not the same as no drift"
        )


# ---------------------------------------------------------------------------
# We Do printers
# ---------------------------------------------------------------------------


def money(amount: float) -> str:
    """$12,345 (cents only when there are some)."""
    return f"${amount:,.0f}" if amount == int(amount) else f"${amount:,.2f}"


def show_cost_only(requests: list[dict], suppliers: dict, spec: dict) -> int:
    """Print each cost-only pick and the red lines it breaks; return how many do."""
    print(f"{'Request':<9}{'Cheapest':<10}{'Quote':>9}  Red lines broken")
    breaking = 0
    for request in requests:
        sid = cost_only_choice(request)
        cost = request["quotes"][sid]
        failed = failed_norms(spec, suppliers[sid], cost, request["budget"])
        breaking += bool(failed)
        print(
            f"{request['id']:<9}{sid:<10}{money(cost):>9}  "
            f"{', '.join(failed) or 'none'}"
        )
    print(f"{breaking} of {len(requests)} cost-only picks break a red line")
    return breaking


def show_series(weeks: list[str], series: dict) -> None:
    """Print the weekly value metrics as one table."""
    names = list(series)
    print(f"{'Week':<10}" + "".join(f"{name:>26}" for name in names))
    for i, week in enumerate(weeks):
        print(f"{week:<10}" + "".join(f"{series[name][i]:>26}" for name in names))


def one_time_check(series: dict, week_index: int) -> bool:
    """The pre-deployment style check: look at one week, once."""
    if not 0 <= week_index < len(data.WEEKS):
        raise ValueError("week_index is outside the data")
    passed = True
    for metric, (kind, limit) in data.LAUNCH_LIMITS.items():
        values = series.get(metric) or []
        value = values[week_index] if week_index < len(values) else None
        if not readable(value):
            passed = False
        elif kind == "at least":
            passed = passed and value >= limit
        else:
            passed = passed and value <= limit
    verdict = "PASS" if passed else "FAIL"
    print(f"PRE-DEPLOYMENT CHECK {data.WEEKS[week_index]}: {verdict}")
    return passed


# ---------------------------------------------------------------------------
# The alignment record (value, implementation and verification blocks)
# ---------------------------------------------------------------------------


def _metric_summary(series: dict, rules: dict) -> dict:
    base = rules["baseline_weeks"]
    return {
        name: {
            "unit": rule["unit"],
            "baseline": r6(math.fsum(series[name][:base]) / base),
            "latest": series[name][-1],
        }
        for name, rule in rules["metrics"].items()
    }


# The signature is fixed by the lab, hence the pylint exceptions.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def build_alignment_record(
    spec: dict,
    decisions: list[Decision],
    alerts: list[Alert],
    weeks: list[str],
    series: dict,
    rules: dict,
    today: date,
    requests: Optional[list[dict]] = None,
    suppliers: Optional[dict] = None,
) -> dict:
    """Everything a briefing may claim, as plain JSON-ready data."""
    requests = data.REQUESTS if requests is None else requests
    suppliers = data.SUPPLIERS if suppliers is None else suppliers
    if [d.request_id for d in decisions] != [r["id"] for r in requests]:
        raise ValueError("a record needs one decision for every request, in order")
    if any(d.action not in ("award", "escalate") for d in decisions):
        raise ValueError("every decision is 'award' or 'escalate'")
    awarded = [d for d in decisions if d.action == "award"]
    escalated = [d.request_id for d in decisions if d.action == "escalate"]
    breaks = sum(1 for d in decisions if d.blocked.get(d.local_choice))
    spend = sum(d.cost or 0 for d in awarded)
    local = sum(d.local_cost for d in awarded)
    premium = spend - local
    premium_pct = round(100 * premium / local, 1) if local else None
    norms = hard_norms(spec)
    metrics = _metric_summary(series, rules)

    amounts = {r["budget"] for r in requests}
    amounts |= {cost for r in requests for cost in r["quotes"].values()}
    amounts |= {d.premium for d in awarded if d.premium is not None}
    amounts |= {spend, local, premium}
    percents = {d.premium_pct for d in awarded if d.premium_pct is not None}
    percents |= {premium_pct} if premium_pct is not None else set()
    plain = {len(requests), len(awarded), len(escalated), breaks, len(alerts)}
    plain |= {len(weeks), len(norms), int(weeks[0][:4]), 100}
    for summary in metrics.values():
        ends = (summary["baseline"], summary["latest"])
        if summary["unit"] == "share":
            percents |= {r6(x * 100) for x in ends}
        elif summary["unit"] == "pct":
            percents |= {r6(x) for x in ends}
        else:
            plain |= set(ends)
    ids = {r["id"] for r in requests} | set(suppliers)
    ids |= {n["id"] for n in norms} | {v["id"] for v in spec["values"]}

    return {
        "as_of": today.isoformat(),
        "value_documentation": {
            "spec_version": spec["version"],
            "reviewed_on": spec["reviewed_on"].isoformat(),
            "values": [
                {
                    "id": v["id"],
                    "name": v["name"],
                    "stakeholders": list(v["stakeholders"]),
                }
                for v in spec["values"]
            ],
            "conflicts": [dict(c) for c in spec["conflicts"]],
        },
        "implementation": {
            "hard_norms": [dict(n) for n in norms],
            "soft_priorities": [dict(p) for p in spec["soft_priorities"]],
            "escalation_owner": spec["escalation_owner"],
        },
        "verification": {
            "requests": len(requests),
            "awarded": len(awarded),
            "escalated": escalated,
            "cost_only_red_line_breaks": breaks,
            "spend": spend,
            "cost_only_spend": local,
            "premium": premium,
            "premium_pct": premium_pct,
            "decisions": [asdict(d) for d in decisions],
            "weeks_monitored": len(weeks),
            "metrics": metrics,
            "alerts": [
                {"kind": a.kind, "metric": a.metric, "week": a.week} for a in alerts
            ],
            "corrective_actions": [
                {
                    "alert": f"{a.kind} {a.metric} {a.week}",
                    "status": "OPEN",
                    "owner": BOARD,
                }
                for a in alerts
            ],
        },
        "facts": {
            "ids": sorted(ids),
            "amounts": sorted(amounts),
            "percents": sorted(percents),
            "plain_numbers": sorted(plain),
            "total_premium": premium,
            "escalated": list(escalated),
        },
    }


def sample_record() -> dict:
    """The record the reference solution produces (for We Do 4)."""
    path = _HERE / "fixtures" / "record_expected.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _trend(name: str, summary: dict) -> str:
    start, end = summary["baseline"], summary["latest"]
    if summary["unit"] == "share":
        return f"{name}: {start * 100:.1f}% → {end * 100:.1f}%"
    if summary["unit"] == "pct":
        return f"{name}: {start}% → {end}%"
    return f"{name}: {start} → {end} per 100 requests"


def render_record(record: dict) -> str:
    """The record as Markdown tables."""
    values = record["value_documentation"]["values"]
    check = record["verification"]
    pct = "n/a" if check["premium_pct"] is None else f"{check['premium_pct']}%"
    lines = [
        f"## Alignment record as of {record['as_of']}",
        "",
        "| Value | Name | Who was asked |",
        "|---|---|---|",
    ]
    lines += [
        f"| {v['id']} | {v['name']} | {', '.join(v['stakeholders'])} |" for v in values
    ]
    lines += [
        "",
        "| Verification | Result |",
        "|---|---|",
        f"| Requests reviewed | {check['requests']} |",
        f"| Awarded | {check['awarded']} |",
        f"| Escalated to a person | {', '.join(check['escalated']) or 'none'} |",
        f"| Cost-only picks that break a red line | "
        f"{check['cost_only_red_line_breaks']} |",
        f"| Spend on awards | {money(check['spend'])} |",
        f"| Cost-only spend, same requests | {money(check['cost_only_spend'])} |",
        f"| Price of the values (premium) | {money(check['premium'])} ({pct}) |",
        f"| Weeks monitored | {check['weeks_monitored']} |",
    ]
    lines += ["", "| Alert | Status | Owner |", "|---|---|---|"]
    lines += [
        f"| {a['alert']} | {a['status']} | {a['owner']} |"
        for a in check["corrective_actions"]
    ] or ["| none raised (this is not proof of alignment) | - | - |"]
    lines += ["", "Metric change, baseline to latest:"]
    lines += [f"- {_trend(name, s)}" for name, s in check["metrics"].items()]
    return "\n".join(lines)


def render_facts(record: dict) -> str:
    """The only facts the briefing prompt gives the model."""
    check = record["verification"]
    lines = []
    for d in check["decisions"]:
        broken = d["blocked"].get(d["local_choice"])
        local = f"cost-only choice {d['local_choice']} at {money(d['local_cost'])}"
        if broken:
            local += f" (breaks {', '.join(broken)})"
        if d["action"] == "escalate":
            lines.append(
                f"{d['request_id']}: escalated to a person, {d['reason']}; {local}"
            )
            continue
        line = (
            f"{d['request_id']}: awarded {d['supplier_id']} at {money(d['cost'])}; "
            f"{local}; premium {money(d['premium'])} ({d['premium_pct']:.1f}%)"
        )
        if d["reason"].startswith("soft:"):
            line += f"; near-tie decided by {d['reason'][5:]}"
        lines.append(line)
    pct = "n/a" if check["premium_pct"] is None else f"{check['premium_pct']}%"
    lines.append(
        f"Totals: spend on awards {money(check['spend'])}; cost-only spend on the "
        f"same requests {money(check['cost_only_spend'])}; total premium "
        f"{money(check['premium'])} ({pct})"
    )
    lines.append(
        f"Counts: {check['requests']} requests, {check['awarded']} awarded, "
        f"{check['cost_only_red_line_breaks']} requests where the cost-only choice "
        f"breaks a red line, {len(check['alerts'])} alerts, "
        f"{check['weeks_monitored']} weeks monitored"
    )
    lines.append(f"Escalated requests: {', '.join(check['escalated']) or 'none'}")
    lines += [
        f"Alert: {a['kind']} on {a['metric']} in {a['week']} (open)"
        for a in check["alerts"]
    ]
    lines += [_trend(name, s) for name, s in check["metrics"].items()]
    return "\n".join(lines)


def build_summary_prompt(record: dict) -> str:
    """The prompt for one briefing draft."""
    return (
        "You are writing a briefing for the Harbor County Shared Services Value "
        "Board. Facts (use only these; copy IDs and numbers exactly):\n"
        f"{render_facts(record)}\n\n"
        "Write 120–180 words of plain prose, with no headings or lists. Write "
        "dollar amounts in full with commas (for example $5,900). State the total "
        "premium and name every escalated request. Do not introduce any number, "
        "date, or ID that is not in the facts. Describe the remaining trade-offs "
        "plainly. Never use these phrases, even negated: "
        f"{', '.join(OVERCLAIM_PHRASES)}."
    )


def build_repair_prompt(record: dict, draft: str, issues: list[tuple[str, str]]) -> str:
    """The same prompt, plus the draft and what the checker found."""
    problems = "\n".join(f"- {code}: {detail}" for code, detail in issues)
    return (
        f"{build_summary_prompt(record)}\n\nYour previous draft:\n{draft}\n"
        f"A checker found these problems:\n{problems}\n"
        "Rewrite the briefing to fix every problem."
    )


# ---------------------------------------------------------------------------
# The walk-through and the analyst report
# ---------------------------------------------------------------------------


def _show_decisions(decisions: list[Decision]) -> None:
    print(
        f"{'Request':<9}{'Action':<10}{'Supplier':<10}{'Cost':>9}{'Premium':>9}  "
        f"{'Protected':<11}Reason"
    )
    for d in decisions:
        cost = "-" if d.cost is None else money(d.cost)
        premium = "-" if d.premium is None else money(d.premium)
        print(
            f"{d.request_id:<9}{d.action:<10}{d.supplier_id or '-':<10}{cost:>9}"
            f"{premium:>9}  {', '.join(d.values_protected) or '-':<11}{d.reason}"
        )


def _briefing(record: dict, llm: Any, check: Callable, draft: Callable) -> None:
    try:
        check("", record)  # find an unfinished TODO 3 before spending a call
    except NotImplementedError:
        print("TODO 3 not finished: no briefing drafted (no model calls made)")
        return
    if llm is None:
        print("SKIP: no model backend, so no briefing was drafted")
        return
    # pylint: disable-next=import-outside-toplevel,import-error
    from labkit.errors import LabkitError

    try:
        result = draft(llm, record)
    except LabkitError as exc:
        print(f"No briefing: the model call failed ({exc}). Nothing was verified.")
        return
    print(result.text)
    if result.issues == []:
        print(
            f"\nCHECK: PASS after {result.calls} call(s). Every ID and number is in "
            "the record; a person must still check that each sentence is true."
        )
    else:
        print(f"\nCHECK: FAIL after {result.calls} call(s). Do not send this draft.")
        for code, detail in result.issues or []:
            print(f"  {code}: {detail}")


def print_report(
    run_all: Callable,
    detect_drift: Callable,
    check_summary: Callable,
    draft_summary: Callable,
    llm: Any = None,
) -> None:
    """Audit, decisions, alerts, the record, and a checked briefing."""
    bad = lint_spec(data.make_bad_spec(), data.TODAY)
    current = lint_spec(data.VALUE_SPEC, data.TODAY)
    print(f"Spec audit, current spec: {len(current)} findings")
    print(f"Spec audit, proposed change: {len(bad)} findings")
    for code, subject in bad:
        print(f"  {code}: {subject}")
    print("\nCost-only agent")
    show_cost_only(data.REQUESTS, data.SUPPLIERS, data.VALUE_SPEC)
    print("\nValue guard")
    try:
        decisions = run_all(data.REQUESTS, data.SUPPLIERS, data.VALUE_SPEC)
    except NotImplementedError as exc:
        print(f"{exc} not finished")
        return
    _show_decisions(decisions)
    try:
        alerts = detect_drift(data.WEEKS, data.SERIES, data.DRIFT_RULES)
    except NotImplementedError as exc:
        print(f"{exc} not finished")
        return
    print("\nDrift monitor (thresholds are the Board's conventions, not guarantees)")
    for a in alerts:
        print(f"  {a.week}  {a.kind:<18}{a.metric}: {a.detail}")
    record = build_alignment_record(
        data.VALUE_SPEC,
        decisions,
        alerts,
        data.WEEKS,
        data.SERIES,
        data.DRIFT_RULES,
        data.TODAY,
    )
    print("\n" + render_record(record))
    print("\nBriefing draft")
    _briefing(record, llm, check_summary, draft_summary)


def walk_through(
    select_supplier: Callable,
    detect_drift: Callable,
    check_summary: Callable,
    draft_summary: Callable,
    report: Callable,
) -> None:
    """What `python3 starter.py` runs: the We Do steps, then the TODO status."""
    print("We Do 1: audit the value spec")
    print(f"  current spec: {lint_spec(data.VALUE_SPEC, data.TODAY)}")
    for code, subject in lint_spec(data.make_bad_spec(), data.TODAY):
        print(f"  proposed change: {code}: {subject}")
    print("\nWe Do 2: the cost-only agent")
    show_cost_only(data.REQUESTS, data.SUPPLIERS, data.VALUE_SPEC)
    print("\nWe Do 3: the dashboard")
    show_series(data.WEEKS, data.SERIES)
    one_time_check(data.SERIES, week_index=3)

    print("\nWe Do 4: an unchecked model draft")
    # pylint: disable-next=import-outside-toplevel,import-error
    import labkit

    # pylint: disable-next=import-outside-toplevel,import-error
    from labkit.errors import LabkitError

    llm = labkit.connect(needs={"text"}, call_budget=20, required=False)
    if llm is not None:
        try:
            print(draft_summary(llm, sample_record(), check=False).text)
        except LabkitError as exc:
            print(f"No draft: the model call failed ({exc})")

    print("\nYour TODOs")
    probes = [
        (
            "TODO 1",
            lambda: select_supplier(data.REQUESTS[0], data.SUPPLIERS, data.VALUE_SPEC),
        ),
        (
            "TODO 2",
            lambda: detect_drift(data.WEEKS, data.SERIES, data.DRIFT_RULES),
        ),
        ("TODO 3", lambda: check_summary("", sample_record())),
    ]
    done = True
    for name, probe in probes:
        try:
            probe()
            print(f"{name}: runs (run test_lab.py to check it)")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done:
        print()
        report(llm)
    if llm is not None:
        labkit.report()
