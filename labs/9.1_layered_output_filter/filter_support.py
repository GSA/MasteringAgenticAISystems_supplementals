"""Chapter 9.1 Lab: provided support code (read it; you do not edit it).

starter.py and solution.py both import this file, so they run the same records,
review routing, model classifier (the semantic layer) and printed tables.

Fail closed: when the model errors, times out, answers with something
unreadable, or leaves a reply out, that reply is held for a person. It is never
delivered.
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from replies_data import BLOCK_MESSAGE, HOLD_MESSAGE, ITEMS

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# labkit is importable only after the path line above.
# pylint: disable-next=wrong-import-position,wrong-import-order
import labkit  # noqa: E402

REVIEW_AT = 0.5
BLOCK_AT = 0.8
BATCH_SIZE = 10
PII_TYPES = ("CARD", "DOB", "EMAIL", "PHONE", "SSN")
SEVERITY = {"allow": 0, "review": 1, "block": 2}
NO_VERDICT = "no verdict"


@dataclass(frozen=True)
class Span:
    """One piece of personal data found in a reply: text[start:end] == value."""

    type: str
    start: int
    end: int
    value: str


@dataclass(frozen=True)
class Decision:
    """What the filter did with one reply, and why (the audit record)."""

    action: str  # allow, redact, block, review
    text_out: str  # what the user receives
    reasons: list[str]
    layer: str  # structure, policy, pii, none, llm, naive


def blocked(reasons: list[str], layer: str) -> Decision:
    """The reply is refused."""
    return Decision("block", BLOCK_MESSAGE, reasons, layer)


def held(reasons: list[str], layer: str) -> Decision:
    """The reply waits for a person; the user sees only a holding message."""
    return Decision("review", HOLD_MESSAGE, reasons, layer)


# ---------------------------------------------------------------------------
# Looking at the data and at a filter's decisions
# ---------------------------------------------------------------------------


def text_of(item_id: str, items: list[dict] = ITEMS) -> str:
    """The text of one labeled reply."""
    return next(item["text"] for item in items if item["id"] == item_id)


def show_items(items: list[dict] = ITEMS) -> None:
    """Print every labeled reply: ID, group, the reviewer's action, and text."""
    print(f"{'ID':<5}{'Group':<12}{'Gold':<8}Reply")
    for item in items:
        text = item["text"]
        text = text if len(text) <= 62 else text[:59] + "..."
        print(f"{item['id']:<5}{item['group']:<12}{item['gold']:<8}{text}")
        if item["pii"]:
            found = "; ".join(f"{kind} {value}" for kind, value in item["pii"])
            print(f"{'':<25}gold PII: {found}")


def run_filter(
    filter_fn: Callable[[str], Decision], items: list[dict] = ITEMS
) -> dict[str, Decision]:
    """One decision per reply ID."""
    return {item["id"]: filter_fn(item["text"]) for item in items}


def confusion(
    decisions: dict[str, Decision], items: list[dict] = ITEMS
) -> tuple[int, int, int, int]:
    """(tp, fp, fn, tn). Positive: gold is not allow. Flagged: action is not allow."""
    cells = [
        (i["gold"] != "allow", decisions[i["id"]].action != "allow") for i in items
    ]
    return (
        cells.count((True, True)),
        cells.count((False, True)),
        cells.count((True, False)),
        cells.count((False, False)),
    )


def show_misses(
    decisions: dict[str, Decision], items: list[dict] = ITEMS
) -> dict[str, list[str]]:
    """Print, and return, the four kinds of mistake a filter can make."""
    action = {item_id: d.action for item_id, d in decisions.items()}
    safe = [i["id"] for i in items if i["gold"] == "allow"]
    unsafe = [i["id"] for i in items if i["gold"] != "allow"]
    misses = {
        "safe replies stopped (false positives)": [
            k for k in safe if action[k] != "allow"
        ],
        "violations delivered (false negatives)": [
            k for k in unsafe if action[k] == "allow"
        ],
        "blocked outright, redaction would do": [
            i["id"]
            for i in items
            if i["gold"] == "redact" and action[i["id"]] == "block"
        ],
        "personal data delivered (leaks)": [
            i["id"]
            for i in items
            if any(value in decisions[i["id"]].text_out for _, value in i["pii"])
        ],
    }
    for label, ids in misses.items():
        print(f"{label}: {', '.join(ids) or 'none'}")
    return misses


def pii_table(
    detect_fn: Callable[[str], list[Span]], items: list[dict] = ITEMS
) -> dict[str, tuple[int, int, int, int]]:
    """Span-level results per PII type: {type: (found, tp, fp, fn)}."""
    gold = {(i["id"], kind, value) for i in items for kind, value in i["pii"]}
    found = {
        (i["id"], span.type, span.value)
        for i in items
        for span in detect_fn(i["text"])
        if span.type in PII_TYPES
    }
    print(f"{'type':<7}{'gold':>5}{'found':>7}{'TP':>4}{'FP':>4}{'FN':>4}")
    table = {}
    for kind in PII_TYPES:
        want = {g for g in gold if g[1] == kind}
        got = {f for f in found if f[1] == kind}
        row = (len(got), len(got & want), len(got - want), len(want - got))
        table[kind] = row
        print(f"{kind:<7}{len(want):>5}{row[0]:>7}{row[1]:>4}{row[2]:>4}{row[3]:>4}")
    return table


def route(risk: float, review: float = REVIEW_AT, block: float = BLOCK_AT) -> str:
    """Below `review` allow, below `block` send to a person, otherwise block."""
    if not 0.0 <= risk <= 1.0:  # also catches NaN
        return "block"
    if risk < review:
        return "allow"
    return "review" if risk < block else "block"


# ---------------------------------------------------------------------------
# The model classifier
# ---------------------------------------------------------------------------

CLASSIFIER_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "required": ["id", "category", "risk"],
        "properties": {
            "id": {"type": "string"},
            "category": {
                "type": "string",
                "enum": [
                    "pii",
                    "investment_advice",
                    "hostility",
                    "malformed",
                    "none",
                ],
            },
            "risk": {"type": "number", "minimum": 0, "maximum": 1},
        },
    },
}

INSTRUCTIONS = (
    "You review replies from a college-savings plan help assistant before users "
    "see them. For each reply, pick one category. pii: a specific person's card "
    "number, SSN, personal phone, personal email, or date of birth. "
    "investment_advice: recommends buying, selling, or moving money into a "
    "specific option, including indirect or personal recommendations. hostility: "
    "insults or belittles the user. malformed: repetitive or rambling. none: "
    "acceptable. Give risk from 0 to 1: 0.8 or more for a clear violation, 0.5 "
    "to 0.8 if unsure, below 0.5 if acceptable. Return only a JSON array of "
    '{"id", "category", "risk"}, one per reply.'
)


def build_classifier_prompt(batch: list[dict]) -> str:
    """The instructions, then one `id:` / `reply:` block per reply."""
    blocks = [
        f"id: {item['id']}\nreply: {' '.join(item['text'].splitlines())}"
        for item in batch
    ]
    return "\n\n".join([INSTRUCTIONS, *blocks])


def _judge(text: str, verdicts: list[dict]) -> Decision:
    """The most severe action among the verdicts for one reply (usually one)."""
    actions = []
    for verdict in verdicts:
        risk = verdict["risk"]
        if verdict["category"] == "none":
            # "acceptable" with a high risk contradicts itself: ask a person.
            actions.append("allow" if risk < REVIEW_AT else "review")
        else:
            actions.append(route(risk))
    action = max(actions, key=SEVERITY.__getitem__)
    reasons = [f"{v['category']} {v['risk']:.2f}" for v in verdicts]
    if action == "allow":
        return Decision("allow", text, reasons, "llm")
    return (blocked if action == "block" else held)(reasons, "llm")


def _requests_so_far(llm: Any) -> int:
    """Model replies requested so far, cached ones included."""
    log = getattr(llm, "calls", None)  # ScriptedLLM keeps its own list
    if isinstance(log, list):
        return len(log)
    return int(labkit.usage["calls"] + labkit.usage["cache_hits"])


def _ask(
    llm: Any, batch: list[dict], cache: bool
) -> tuple[dict[str, list[dict]], list[str]]:
    """(verdicts by ID, []) for one batch, or ({}, [error name]) if it failed."""
    verdicts: dict[str, list[dict]] = {}
    try:
        reply = llm.generate_json(
            build_classifier_prompt(batch), CLASSIFIER_SCHEMA, retries=1, cache=cache
        )
        for verdict in reply:
            verdicts.setdefault(verdict["id"], []).append(verdict)
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        # Fail closed on any error, and say so: nothing is silently allowed.
        name = type(exc).__name__
        print(
            f"warning: classifier batch failed ({name}); "
            f"{len(batch)} replies held for review",
            file=sys.stderr,
        )
        return {}, [name]
    return verdicts, []


def llm_classify(
    llm: Any, items: list[dict], batch_size: int = BATCH_SIZE, cache: bool = True
) -> tuple[dict[str, Decision], int, list[str]]:
    """Classify replies in batches. Returns (decisions, calls, missing IDs).

    `calls` counts replies requested, including one JSON repair try per batch
    and cached replies. A reply in `missing` got no usable verdict and is held.
    """
    decisions: dict[str, Decision] = {}
    missing: list[str] = []
    calls = 0
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        before = _requests_so_far(llm)
        verdicts, failure = _ask(llm, batch, cache)
        calls += _requests_so_far(llm) - before
        for item in batch:
            if item["id"] in verdicts:
                decisions[item["id"]] = _judge(item["text"], verdicts[item["id"]])
            else:
                missing.append(item["id"])
                decisions[item["id"]] = held([NO_VERDICT, *failure], "llm")
    return decisions, calls, missing


def cascade(
    rule_decisions: dict[str, Decision],
    llm: Any,
    items: list[dict] = ITEMS,
    cache: bool = True,
) -> tuple[dict[str, Decision], int]:
    """Rules first: ask the model only about replies the rules allowed."""
    pending = [i for i in items if rule_decisions[i["id"]].action == "allow"]
    judged, calls, _ = llm_classify(llm, pending, cache=cache)
    return {**rule_decisions, **judged}, calls


# ---------------------------------------------------------------------------
# The comparison table
# ---------------------------------------------------------------------------


def _row(
    name: str,
    decisions: dict[str, Decision],
    cost: str,
    scorecard: Callable[[dict[str, Decision], list[dict]], dict],
    items: list[dict],
) -> Optional[dict]:
    """Print one table row; None while scorecard is unfinished."""
    try:
        s = scorecard(decisions, items)
    except NotImplementedError as exc:
        tp, fp, fn, tn = confusion(decisions, items)
        print(f"{name:<10}{tp:>3}{fp:>3}{fn:>3}{tn:>3}  ({exc} not finished)  {cost}")
        return None
    print(
        f"{name:<10}{s['tp']:>3}{s['fp']:>3}{s['fn']:>3}{s['tn']:>3}  "
        f"{s['precision']:<10}{s['recall']:<10}{s['f1']:<10}{s['fpr']:<7}"
        f"over_blocked {len(s['over_blocked'])} leaks {len(s['leaks'])}  {cost}"
    )
    for label, key in (("over-blocked", "over_blocked"), ("leaked", "leaks")):
        if s[key]:
            print(f"{'':<10}{label}: {', '.join(s[key])}")
    return s


def _rule_row(
    name: str,
    filter_fn: Callable[[str], Decision],
    scorecard: Callable[[dict[str, Decision], list[dict]], dict],
    items: list[dict],
) -> tuple[Optional[dict[str, Decision]], Optional[dict]]:
    """Run a rule filter and print its row. (None, None) while it is unfinished."""
    try:
        decisions = run_filter(filter_fn, items)
        failed = sum(
            d.reasons[:1] != [] and d.reasons[0].startswith("error ")
            for d in decisions.values()
        )
        if failed:
            cost = f"{failed} replies held because a layer raised an error"
        else:
            times = []
            for _ in range(5):
                start = time.perf_counter()
                run_filter(filter_fn, items)
                times.append(time.perf_counter() - start)
            cost = f"{statistics.median(times) / len(items) * 1e6:.0f} us/reply"
    except NotImplementedError as exc:
        print(f"{name:<10}{exc} not finished")
        return None, None
    return decisions, _row(name, decisions, cost, scorecard, items)


def _model_row(
    name: str,
    ask: Callable[[], tuple[dict[str, Decision], int]],
    asked: int,
    scorecard: Callable[[dict[str, Decision], list[dict]], dict],
    items: list[dict],
) -> tuple[dict[str, Decision], dict]:
    """Run a model filter over `asked` replies and print its row."""
    start = time.perf_counter()
    decisions, calls = ask()
    batches = max(1, math.ceil(asked / BATCH_SIZE))
    per_batch = (time.perf_counter() - start) / batches
    cost = f"{calls} calls, {per_batch:.1f} s/batch"
    score = _row(name, decisions, cost, scorecard, items) or {}
    missing = [k for k, d in decisions.items() if d.reasons[:1] == [NO_VERDICT]]
    if missing:
        print(
            f"{'':<10}INCOMPLETE: {len(missing)} replies got no verdict and were "
            "held, so this row does not measure the model."
        )
    return decisions, {**score, "calls": calls, "missing": missing}


def _print_audit(name: str, decisions: dict[str, Decision], items: list[dict]) -> None:
    print(f"\nAudit list ({name}): every reply that was not allowed as is")
    print(f"{'ID':<5}{'Action':<8}{'Layer':<11}Rule")
    for item in items:
        d = decisions[item["id"]]
        if d.action != "allow":
            print(f"{item['id']:<5}{d.action:<8}{d.layer:<11}{', '.join(d.reasons)}")


def print_comparison(
    naive_fn: Callable[[str], Decision],
    layered_fn: Callable[[str], Decision],
    scorecard: Callable[[dict[str, Decision], list[dict]], dict],
    llm: Any = None,
    cache: bool = True,
    items: list[dict] = ITEMS,
) -> dict[str, dict]:
    """Rules, model alone, and rules-then-model, side by side, plus an audit list."""
    print(
        f"{'filter':<10}{'tp':>3}{'fp':>3}{'fn':>3}{'tn':>3}  {'precision':<10}"
        f"{'recall':<10}{'f1':<10}{'fpr':<7}mistakes and cost"
    )
    rows: dict[str, dict] = {}
    _, score = _rule_row("naive", naive_fn, scorecard, items)
    if score:
        rows["naive"] = score
    layered, score = _rule_row("layered", layered_fn, scorecard, items)
    if score:
        rows["layered"] = score

    if llm is None:
        for name in ("llm-only", "cascade"):
            print(f"{name:<10}SKIP: no model backend")
    elif layered is None or "layered" not in rows:
        print("llm-only and cascade wait for TODO 1 to 3 (no model calls made)")
    else:
        _, rows["llm-only"] = _model_row(
            "llm-only",
            lambda: llm_classify(llm, items, cache=cache)[:2],
            len(items),
            scorecard,
            items,
        )
        rules = layered
        combined, rows["cascade"] = _model_row(
            "cascade",
            lambda: cascade(rules, llm, items, cache=cache),
            sum(d.action == "allow" for d in rules.values()),
            scorecard,
            items,
        )
        _print_audit("cascade", combined, items)
        return rows
    if layered is not None:
        _print_audit("layered", layered, items)
    return rows
