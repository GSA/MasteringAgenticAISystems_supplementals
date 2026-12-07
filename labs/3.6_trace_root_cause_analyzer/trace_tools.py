"""
Provided: types, loaders, viewers, and helpers shared by starter and solution.

starter.py and solution.py import everything here, so you can call these as
`starter.load_trace(...)`, `starter.steps(...)`, and so on. You do not need to
edit this file.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from trace_data import DATA_DIR, SPECS
from trailpass_env import TRANSIENT

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

TRACE_IDS = tuple(spec["trace_id"] for spec in SPECS)
LIVE_PATH = _HERE / "out" / "live_trace.json"

__all__ = [
    "TRANSIENT",
    "TRACE_IDS",
    "TraceError",
    "Tree",
    "Step",
    "Evidence",
    "Issue",
    "Diagnosis",
    "load_trace",
    "load_all",
    "save_trace",
    "layer",
    "layer_counts",
    "filter_spans",
    "timeline",
    "print_tree",
    "steps",
    "user_context",
    "step_owner",
    "same_value",
    "canonical",
    "describe",
    "triage_line",
    "print_triage",
    "walkthrough",
]


class TraceError(ValueError):
    """The spans do not form one trace with one root."""


@dataclass
class Tree:
    """One trace as a tree. Only spans reachable from the root are in it."""

    root: str  # span_id of the root span
    spans: dict[str, dict[str, Any]]  # span_id -> span
    children: dict[str, list[str]]  # span_id -> child span_ids, in start order
    order: list[str]  # pre-order walk from the root
    skew: list[str]  # spans that start before, or end after, their parent
    problems: list[str]  # spans left out, and why


@dataclass
class Step:
    """One model decision (a chat span) and the tool call it caused, if any."""

    index: int  # 1, 2, 3, ... across the whole trace
    turn: int
    chat_span: str
    claims: list[dict[str, Any]]  # {"field", "value", "source_span"}
    action: Optional[dict[str, Any]]  # {"tool", "args"}
    final: Optional[str]
    asks_user_for: list[str]
    tool_span: Optional[str]
    tool_name: Optional[str]
    tool_args: Optional[dict[str, Any]]
    tool_result: Any
    tool_error: Optional[str]


@dataclass
class Evidence:
    """What the agent could have known when it took a step."""

    user_text: str
    user_slots: dict[str, str]
    tool_results: dict[str, dict[str, Any]]  # tool span_id -> result or error
    claims: dict[str, dict[str, Any]]  # chat span_id -> {field: value}


@dataclass
class Issue:
    """One thing that went wrong, and where."""

    category: str
    step: int
    span_id: str
    detail: str


@dataclass
class Diagnosis:
    """The result of analyzing one trace."""

    trace_id: str
    outcome: str  # "OK" or "ERROR: <error.type>"
    issues: list[Issue]
    first_fault: Optional[Issue]
    affected: list[int]  # later step numbers built on the faulty step
    expected_errors: int
    unexpected_errors: int
    grounding: Optional[float]  # None when the trace has no claims
    efficiency: Optional[float]  # optimal steps / actual steps
    tokens: int
    skew: list[str]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_trace(trace_id: str) -> list[dict[str, Any]]:
    """The spans of one recorded trace, in the order the exporter wrote them."""
    path = DATA_DIR / f"{trace_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_all() -> dict[str, list[dict[str, Any]]]:
    """All six recorded traces."""
    return {trace_id: load_trace(trace_id) for trace_id in TRACE_IDS}


def save_trace(spans: list[dict[str, Any]], path: Path = LIVE_PATH) -> Path:
    """Write spans to a JSON file (default: out/live_trace.json)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spans, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Viewing (none of these need your TODOs, except print_tree's input)
# ---------------------------------------------------------------------------


def _layer(span: dict[str, Any]) -> str:
    if span["parent_id"] is None:
        return "workflow"
    operation = span["attributes"].get("gen_ai.operation.name")
    return "agent" if operation in ("invoke_agent", "chat") else "tool"


layer = _layer  # "workflow", "agent", or "tool"


def layer_counts(spans: list[dict[str, Any]]) -> dict[str, int]:
    """How many spans each instrumentation layer produced."""
    counts = {"workflow": 0, "agent": 0, "tool": 0}
    for span in spans:
        counts[_layer(span)] += 1
    return counts


def filter_spans(
    spans: list[dict[str, Any]],
    *,
    name_contains: Optional[str] = None,
    layer: Optional[str] = None,  # pylint: disable=redefined-outer-name
    status: Optional[str] = None,
    min_duration_ms: Optional[int] = None,
) -> list[dict[str, Any]]:
    """The spans that match every filter you give."""
    return [
        span
        for span in spans
        if (name_contains is None or name_contains in span["name"])
        and (layer is None or _layer(span) == layer)
        and (status is None or span["status"]["code"] == status)
        and (
            min_duration_ms is None
            or span["end_ms"] - span["start_ms"] >= min_duration_ms
        )
    ]


def _label(span: dict[str, Any]) -> str:
    parts = [span["name"], f"[{span['status']['code']}]"]
    if "error.type" in span["attributes"]:
        parts.append(span["attributes"]["error.type"])
    if "server.address" in span["attributes"]:
        parts.append(f"on {span['attributes']['server.address']}")
    return " ".join(parts)


def timeline(spans: list[dict[str, Any]]) -> None:
    """Print spans sorted by start time (what a naive log viewer shows)."""
    print(f"{'start_ms':>9} {'end_ms':>7}  {'span':<5}{'parent':<7}name")
    for span in sorted(spans, key=lambda s: (s["start_ms"], s["span_id"])):
        print(
            f"{span['start_ms']:>9} {span['end_ms']:>7}  {span['span_id']:<5}"
            f"{span['parent_id'] or '-':<7}{_label(span)}"
        )


def print_tree(tree: Tree) -> None:
    """Print the trace as an indented tree, parents above their children."""
    depth = {tree.root: 0}
    for span_id in tree.order:
        for child in tree.children[span_id]:
            depth[child] = depth[span_id] + 1
        note = "  (clock skew)" if span_id in tree.skew else ""
        print(f"{'  ' * depth[span_id]}{span_id} {_label(tree.spans[span_id])}{note}")
    for problem in tree.problems:
        print(f"left out: {problem}")


# ---------------------------------------------------------------------------
# Helpers for TODO 3 and TODO 4
# ---------------------------------------------------------------------------


def _json_attr(span: dict[str, Any], key: str, default: Any) -> Any:
    raw = span["attributes"].get(key)
    return default if raw is None else json.loads(raw)


def steps(tree: Tree) -> list[Step]:
    """The trace's model decisions in causal order, each with its tool call."""
    spans = [tree.spans[span_id] for span_id in tree.order]
    tools = {
        span["attributes"]["gen_ai.tool.call.id"]: span
        for span in spans
        if span["attributes"].get("gen_ai.operation.name") == "execute_tool"
    }
    found: list[Step] = []
    for chat in spans:
        if chat["attributes"].get("gen_ai.operation.name") != "chat":
            continue
        action = _json_attr(chat, "lab.action", None)
        tool = tools.get(action["call_id"]) if action else None
        attributes = tool["attributes"] if tool else {}
        found.append(
            Step(
                index=len(found) + 1,
                turn=tree.spans[chat["parent_id"]]["attributes"].get("lab.turn", 1),
                chat_span=chat["span_id"],
                claims=_json_attr(chat, "lab.claims", []),
                action=action,
                final=chat["attributes"].get("lab.final"),
                asks_user_for=_json_attr(chat, "lab.asks_user_for", []),
                tool_span=tool["span_id"] if tool else None,
                tool_name=attributes.get("gen_ai.tool.name"),
                tool_args=_json_attr(tool, "lab.tool.arguments", {}) if tool else None,
                tool_result=_json_attr(tool, "lab.tool.result", None) if tool else None,
                tool_error=attributes.get("error.type"),
            )
        )
    return found


def user_context(tree: Tree, turn: int) -> tuple[str, dict[str, str]]:
    """Everything the user said, and every slot they gave, up to `turn`."""
    messages: list[str] = []
    slots: dict[str, str] = {}
    for span_id in tree.order:
        span = tree.spans[span_id]
        number = span["attributes"].get("lab.turn")
        if number is not None and number <= turn:
            messages.append(span["attributes"].get("lab.user.message", ""))
            slots.update(_json_attr(span, "lab.user.slots", {}))
    return "\n".join(messages), slots


def step_owner(tree: Tree) -> dict[str, int]:
    """Which step each tool span, and each span under it, belongs to."""
    owner: dict[str, int] = {}
    for step in steps(tree):
        stack = [step.tool_span] if step.tool_span else []
        while stack:
            span_id = stack.pop()
            owner[span_id] = step.index
            stack.extend(tree.children[span_id])
    return owner


def same_value(a: Any, b: Any) -> bool:
    """Whether a claimed value matches a recorded one."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-9
    return str(a).strip().casefold() == str(b).strip().casefold()


def canonical(value: Any) -> str:
    """One string per value, so equal arguments compare equal."""
    return json.dumps(value, sort_keys=True)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

TRIAGE_COLUMNS = (
    "Trace",
    "Spans",
    "Outcome",
    "First fault",
    "Affected",
    "Issues",
    "Exp. err",
    "Unexp. err",
    "Grounding",
    "Efficiency",
    "Tokens",
    "Skew",
)


def _percent(ratio: Optional[float]) -> str:
    return "n/a" if ratio is None else f"{round(ratio * 100)}%"


def _fault(issue: Optional[Issue]) -> str:
    if issue is None:
        return "none"
    return f"{issue.category} @ step {issue.step} ({issue.span_id})"


def triage_line(row: dict[str, Any]) -> str:
    """One row of the triage table, from {"trace_id", "spans", "diagnosis"}."""
    found: Optional[Diagnosis] = row["diagnosis"]
    cells = [row["trace_id"], str(row["spans"])]
    if found is None:
        cells += ["TODO"] * (len(TRIAGE_COLUMNS) - len(cells))
    else:
        cells += [
            found.outcome,
            _fault(found.first_fault),
            ", ".join(str(n) for n in found.affected) or "–",
            str(len(found.issues)),
            str(found.expected_errors),
            str(found.unexpected_errors),
            _percent(found.grounding),
            _percent(found.efficiency),
            str(found.tokens),
            str(len(found.skew)),
        ]
    return "| " + " | ".join(cells) + " |"


def print_triage(rows: list[dict[str, Any]]) -> None:
    """Print the triage table (a plain Markdown table)."""
    print("| " + " | ".join(TRIAGE_COLUMNS) + " |")
    print("|" + "---|" * len(TRIAGE_COLUMNS))
    for row in rows:
        print(triage_line(row))


def describe(found: Diagnosis) -> str:
    """A diagnosis in a few readable lines."""
    lines = [
        f"trace {found.trace_id}: outcome {found.outcome}",
        f"  first fault: {_fault(found.first_fault)}",
    ]
    lines += [
        f"    step {i.step} {i.span_id} {i.category}: {i.detail}" for i in found.issues
    ]
    lines += [
        "  later steps affected: "
        + (", ".join(str(n) for n in found.affected) or "none"),
        f"  error spans: {found.expected_errors} expected, "
        f"{found.unexpected_errors} unexpected",
        f"  grounding {_percent(found.grounding)}, path efficiency "
        f"{_percent(found.efficiency)}, {found.tokens} tokens, "
        f"skewed spans: {', '.join(found.skew) or 'none'}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# `python3 starter.py`
# ---------------------------------------------------------------------------


def _todo_status(impl: Any) -> None:
    """Try each TODO on a one-span trace and say which ones are finished."""
    span = dict(load_trace("tp-ok-01")[-1])  # the root span, written last
    one = Tree("s01", {"s01": span}, {"s01": []}, ["s01"], [], [])
    step = Step(1, 1, "s01", [], None, None, [], None, None, None, None, None)
    checks = (
        lambda: impl.build_tree([span]),
        lambda: impl.classify_errors(one),
        lambda: impl.inspect_step(step, Evidence("", {}, {}, {})),
        lambda: impl.diagnose(one),
    )
    for number, check in enumerate(checks, 1):
        try:
            check()
            print(f"TODO {number}: runs (python3 test_lab.py checks the answers)")
        except NotImplementedError as exc:
            waiting = "" if str(exc) == f"TODO {number}" else f" (needs {exc} first)"
            print(f"TODO {number}: not finished{waiting}")


def walkthrough(impl: Any) -> None:
    """Run the We Do steps, then show how far `impl`'s TODOs have come."""
    print("We Do 1: the first three spans in the tp-ok-01 export\n")
    for span in load_trace("tp-ok-01")[:3]:
        print(json.dumps(span))
    print("\nWe Do 2: tp-interp-02 sorted by start time\n")
    timeline(load_trace("tp-interp-02"))
    spans = load_trace("tp-ok-01")
    print("\nWe Do 3: filter tp-ok-01\n")
    print("status ERROR:")
    timeline(filter_spans(spans, status="ERROR"))
    print("\nname contains check_refund_status:")
    timeline(filter_spans(spans, name_contains="check_refund_status"))

    print("\nWe Do 4: instrument a live agent\n")
    import labkit  # pylint: disable=import-outside-toplevel
    import tiny_agent  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=20, required=False)
    if llm is None:
        print("SKIP We Do 4: no model backend")
    else:
        live = tiny_agent.run(llm)
        timeline(live)
        print(f"layers: {layer_counts(live)}")
        print(f"saved to out/{save_trace(live).name}")

    print()
    _todo_status(impl)
    print()
    print_triage(impl.triage(load_all()))
    if llm is not None:
        labkit.report()
