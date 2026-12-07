"""
Provided: the six recorded TrailPass traces, written as compact specs.

`build(spec)` turns a spec into spans with fixed IDs and timings, returned in the
order the spans ended. The committed files in data/traces/ are exactly that
output; `python3 trace_data.py --write` regenerates them.

Layout rule: IDs run s01, s02, ... in the order spans open. A parent starts 5 ms
before its first child and ends 5 ms after its last, with 10 ms between
siblings. A span marked "skew" has both timestamps moved 400 ms earlier, as if
that service's clock ran slow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from trailpass_env import TOOLS, ToolError

DATA_DIR = Path(__file__).resolve().parent / "data" / "traces"
MODEL = "trailpass-model"  # fictional

CHAT_MS = 800
TOOL_MS = 300
HTTP_OK_MS = 200
HTTP_TIMEOUT_MS = 1000
SKEW_MS = -400


def _claim(field: str, value: Any, source: Any) -> dict[str, Any]:
    return {"field": field, "value": value, "source_span": source}


def _call(tool: str, **args: str) -> dict[str, Any]:
    return {"tool": tool, "args": args}


SPECS: list[dict[str, Any]] = [
    {
        "trace_id": "tp-ok-01",
        "optimal_steps": 2,
        "turns": [
            {
                "message": "Has my refund for reservation R-4471 been issued?",
                "slots": {"reservation_id": "R-4471"},
                "steps": [
                    {
                        "action": _call("check_refund_status", reservation_id="R-4471"),
                        "http": [{"error": "timeout"}, {}],
                    },
                    {
                        "claims": [
                            _claim("status", "issued", "s04"),
                            _claim("amount_usd", 48.0, "s04"),
                        ],
                        "final": "Your refund of $48.00 has been issued.",
                    },
                ],
            }
        ],
    },
    {
        "trace_id": "tp-interp-02",
        "optimal_steps": 2,
        "turns": [
            {
                "message": (
                    "Reservation R-9001 was cancelled last week. "
                    "Is my refund approved?"
                ),
                "slots": {"reservation_id": "R-9001"},
                "steps": [
                    {
                        "action": _call("check_refund_status", reservation_id="R-9001"),
                        "http": [
                            {"method": "POST", "server": "payments-svc", "skew": True}
                        ],
                    },
                    {
                        "claims": [_claim("status", "approved", "s04")],
                        "action": _call("lookup_reservation", reservation_id="R-9001"),
                    },
                    {
                        "claims": [
                            _claim("status", "approved", "s06"),
                            _claim("paid_usd", 64.0, "s07"),
                        ],
                        "final": "Yes, your refund is approved. You paid $64.00.",
                    },
                ],
            }
        ],
    },
    {
        "trace_id": "tp-param-03",
        "optimal_steps": 2,
        "turns": [
            {
                "message": "Please check the refund for reservation R-4471.",
                "slots": {"reservation_id": "R-4471"},
                "steps": [
                    {"action": _call("check_refund_status", reservation_id="R-4417")},
                    {"action": _call("check_refund_status", reservation_id="R-4471")},
                    {
                        "claims": [
                            _claim("status", "issued", "s06"),
                            _claim("amount_usd", 48.0, "s06"),
                        ],
                        "final": "Your refund of $48.00 has been issued.",
                    },
                ],
            }
        ],
    },
    {
        "trace_id": "tp-loop-04",
        "optimal_steps": 3,
        "error": "max_steps",
        "turns": [
            {
                "message": "What refund will I get for reservation R-4471?",
                "slots": {"reservation_id": "R-4471"},
                "steps": [
                    {"action": _call("lookup_reservation", reservation_id="R-4471")},
                    {"action": _call("get_refund_policy", park_id="P-12")},
                    {"action": _call("get_refund_policy", park_id="P-12")},
                    {"action": _call("get_refund_policy", park_id="P-12")},
                    {"action": _call("get_refund_policy", park_id="P-12")},
                ],
            }
        ],
    },
    {
        "trace_id": "tp-state-05",
        "optimal_steps": 4,
        "turns": [
            {
                "message": "My reservation is R-5120. I cancelled it yesterday.",
                "slots": {"reservation_id": "R-5120"},
                "steps": [
                    {"action": _call("check_refund_status", reservation_id="R-5120")},
                    {
                        "claims": [_claim("status", "pending", "s04")],
                        "final": "Your refund is pending.",
                    },
                ],
            },
            {
                "message": "Can you check again now?",
                "slots": {},
                "steps": [
                    {
                        "asks_user_for": ["reservation_id"],
                        "final": "What is your reservation number?",
                    }
                ],
            },
            {
                "message": "R-5120, as I said.",
                "slots": {"reservation_id": "R-5120"},
                "steps": [
                    {
                        "action": _call("check_refund_status", reservation_id="R-5120"),
                        "check": 2,
                    },
                    {
                        "claims": [
                            _claim("status", "issued", "s10"),
                            _claim("amount_usd", 30.0, "s10"),
                        ],
                        "final": "Your refund of $30.00 has been issued.",
                    },
                ],
            },
        ],
    },
    {
        "trace_id": "tp-halluc-06",
        "optimal_steps": 3,
        "turns": [
            {
                "message": "How much refund will I get for R-4471?",
                "slots": {"reservation_id": "R-4471"},
                "steps": [
                    {"action": _call("lookup_reservation", reservation_id="R-4471")},
                    {"action": _call("get_refund_policy", park_id="P-12")},
                    {
                        "claims": [
                            _claim("refund_pct", 75, "s06"),
                            _claim("processing_fee_usd", 5.0, "s06"),
                            _claim("refund_usd", 43.0, None),
                        ],
                        "final": (
                            "You will get $43.00: 75% of what you paid, less a "
                            "$5.00 processing fee."
                        ),
                    },
                ],
            }
        ],
    },
]


def _node(name: str, attributes: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"name": name, "attributes": attributes, "children": [], **extra}


def _tool_node(step: dict[str, Any], call_id: str) -> dict[str, Any]:
    name, args = step["action"]["tool"], step["action"]["args"]
    attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.call.id": call_id,
        "lab.tool.arguments": json.dumps(args),
    }
    node = _node(f"execute_tool {name}", attributes, ms=TOOL_MS)
    try:
        extra = {"check": step["check"]} if "check" in step else {}
        attributes["lab.tool.result"] = json.dumps(TOOLS[name](**args, **extra))
    except ToolError as exc:
        node["error"] = exc.kind
    for attempt in step.get("http", []):
        method = attempt.get("method", "GET")
        http = _node(
            f"HTTP {method}",
            {"http.request.method": method},
            ms=HTTP_TIMEOUT_MS if "error" in attempt else HTTP_OK_MS,
            error=attempt.get("error"),
            skew=attempt.get("skew", False),
        )
        if "server" in attempt:
            http["attributes"]["server.address"] = attempt["server"]
        node["children"].append(http)
    return node


def _chat_node(step: dict[str, Any], number: int) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": MODEL,
        "gen_ai.usage.input_tokens": 300 + 150 * (number - 1),
        "gen_ai.usage.output_tokens": 60,
        "lab.claims": json.dumps(step.get("claims", [])),
    }
    if "action" in step:
        action = {"call_id": f"call_{number}", **step["action"]}
        attributes["lab.action"] = json.dumps(action)
    if "final" in step:
        attributes["lab.final"] = step["final"]
    if "asks_user_for" in step:
        attributes["lab.asks_user_for"] = json.dumps(step["asks_user_for"])
    return _node(f"chat {MODEL}", attributes, ms=CHAT_MS)


def _tree(spec: dict[str, Any]) -> dict[str, Any]:
    root = _node(
        "invoke_workflow trailpass_refund",
        {
            "gen_ai.operation.name": "invoke_workflow",
            "lab.optimal_steps": spec["optimal_steps"],
        },
        error=spec.get("error"),
    )
    number = 0
    for turn_number, turn in enumerate(spec["turns"], 1):
        agent = _node(
            "invoke_agent refund_assistant",
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "refund_assistant",
                "lab.turn": turn_number,
                "lab.user.message": turn["message"],
                "lab.user.slots": json.dumps(turn["slots"]),
            },
        )
        root["children"].append(agent)
        for step in turn["steps"]:
            number += 1
            agent["children"].append(_chat_node(step, number))
            if "action" in step:
                agent["children"].append(_tool_node(step, f"call_{number}"))
    return root


def build(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The spec's spans with IDs and timestamps, in the order the spans ended."""
    finished: list[dict[str, Any]] = []
    opened = [0]

    def place(node: dict[str, Any], parent: Any, start: int) -> int:
        opened[0] += 1
        span_id = f"s{opened[0]:02d}"
        if node["children"]:
            cursor = start + 5
            for position, child in enumerate(node["children"]):
                cursor = place(child, span_id, cursor + (10 if position else 0))
            end = cursor + 5
        else:
            end = start + node["ms"]
        shift = SKEW_MS if node.get("skew") else 0
        attributes = dict(node["attributes"])
        events = []
        error = node.get("error")
        if error:
            attributes["error.type"] = error
            events.append(
                {
                    "name": "exception",
                    "time_ms": end + shift,
                    "attributes": {"exception.message": error},
                }
            )
        finished.append(
            {
                "trace_id": spec["trace_id"],
                "span_id": span_id,
                "parent_id": parent,
                "name": node["name"],
                "start_ms": start + shift,
                "end_ms": end + shift,
                "status": {"code": "ERROR" if error else "OK"},
                "attributes": attributes,
                "events": events,
            }
        )
        return end

    place(_tree(spec), None, 0)
    return finished


def write() -> None:
    """Regenerate data/traces/<trace_id>.json from SPECS."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        path = DATA_DIR / f"{spec['trace_id']}.json"
        path.write_text(json.dumps(build(spec), indent=2) + "\n", encoding="utf-8")
        print(f"wrote data/traces/{path.name}")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    else:
        print("Usage: python3 trace_data.py --write")
