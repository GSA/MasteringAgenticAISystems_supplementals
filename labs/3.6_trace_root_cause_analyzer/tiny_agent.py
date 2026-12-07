"""
Provided: a tiny refund agent that records every decision and tool call.

We Do 4 and Layer 2 run it against a real model. The model chooses actions by
replying with JSON; this code validates the reply and calls one of two fixed
lookup functions. Nothing the model writes is executed.

The first HTTP attempt of the first tool call is made to time out on purpose, so
that every run has one handled error to look at.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from tracing import Clock, Tracer
from trailpass_env import (
    TRANSIENT,
    ToolError,
    check_refund_status,
    lookup_reservation,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  pylint: disable=wrong-import-position

TASK_LIVE = (
    "Has the refund for reservation R-4471 been issued? "
    "Give the status and the amount."
)
MAX_STEPS = 4  # one model call per step, so also the most calls one run can make
MAX_ATTEMPTS = 3
LIVE_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_reservation": lookup_reservation,
    "check_refund_status": check_refund_status,
}

PROMPT = """\
You are the refund assistant for TrailPass, a fictional state-park reservation service.
Task: {task}
Tools: lookup_reservation(reservation_id), check_refund_status(reservation_id)
Observations so far (each has a span id):
{observations}
Reply with ONE JSON object and nothing else, either
{"thought": "...", "claims": [], "action": {"tool": "<name>", "args": {...}}}
or, when you can answer,
{"thought": "...", "claims": [{"field": "<exact key from an observation>", \
"value": <copied value>, "source_span": "<span id>"}], "final": "<answer>"}
Every fact in "final" must appear in "claims"."""


def build_prompt(task: str, observations: list[str]) -> str:
    """The one user prompt sent at each step."""
    seen = "\n".join(observations) or "(none)"
    return PROMPT.replace("{task}", task).replace("{observations}", seen)


def parse_reply(text: str) -> dict[str, Any]:
    """{"claims", "action", "final"} from a model reply, or raise.

    Raises labkit.JSONError when there is no JSON, and ValueError when the JSON
    does not have the requested shape.
    """
    reply = labkit.extract_json(text)
    if not isinstance(reply, dict):
        raise ValueError("the reply is not a JSON object")
    claims = reply.get("claims") or []
    if not isinstance(claims, list) or not all(
        isinstance(c, dict) and isinstance(c.get("field"), str) and "value" in c
        for c in claims
    ):
        raise ValueError("claims must be a list of objects with field and value")
    claims = [
        {
            "field": c["field"],
            "value": c["value"],
            "source_span": (
                c["source_span"] if isinstance(c.get("source_span"), str) else None
            ),
        }
        for c in claims
    ]
    final = reply.get("final")
    if isinstance(final, str) and final.strip():
        return {"claims": claims, "action": None, "final": final}
    action = reply.get("action")
    if (
        isinstance(action, dict)
        and isinstance(action.get("tool"), str)
        and isinstance(action.get("args"), dict)
    ):
        wanted = {"tool": action["tool"][:60], "args": action["args"]}
        return {"claims": claims, "action": wanted, "final": None}
    raise ValueError("the reply has neither an action nor a final answer")


def _attempts(
    tracer: Tracer, name: str, args: dict[str, Any], inject: list[str]
) -> dict[str, Any]:
    """Call one tool, retrying transient failures; one HTTP span per attempt."""
    function = LIVE_TOOLS.get(name)
    number = args.get("reservation_id")
    if (
        function is None
        or set(args) != {"reservation_id"}
        or not isinstance(number, str)
    ):
        raise ToolError("invalid_argument")
    attempt = 1
    while True:
        try:
            with tracer.span("HTTP GET", {"http.request.method": "GET"}):
                if inject:
                    raise ToolError(inject.pop())
                return function(number)
        except ToolError as exc:
            if exc.kind not in TRANSIENT or attempt == MAX_ATTEMPTS:
                raise
        attempt += 1


def _run_tool(
    tracer: Tracer, call_id: str, action: dict[str, Any], inject: list[str]
) -> tuple[str, dict[str, Any]]:
    """The tool span's ID, and the result (or error) the agent observes."""
    name, args = action["tool"], action["args"]
    attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.call.id": call_id,
        "lab.tool.arguments": args,
    }
    span_id = ""
    try:
        with tracer.span(f"execute_tool {name}", attributes) as tool:
            span_id = tool.span_id
            result = _attempts(tracer, name, args, inject)
            tool.set("lab.tool.result", result)
    except ToolError as exc:  # recorded on the span; the agent sees the kind
        return span_id, {"error": exc.kind}
    return span_id, result


def run(
    llm: Any,
    task: str = TASK_LIVE,
    *,
    max_steps: int = MAX_STEPS,
    clock: Optional[Clock] = None,
    fail_first_attempt: bool = True,
) -> list[dict[str, Any]]:
    """Run the agent once and return its spans, in the order they ended.

    Makes at most `max_steps` model calls. A backend failure is not caught.
    """
    tracer = Tracer("tp-live", clock)
    model = str(llm.info.get("model") or "default")
    slots = {"reservation_id": n for n in re.findall(r"R-\d{4}", task)}
    observations: list[str] = []
    inject = ["timeout"] if fail_first_attempt else []
    workflow = {"gen_ai.operation.name": "invoke_workflow", "lab.optimal_steps": 2}
    agent = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "refund_assistant",
        "lab.turn": 1,
        "lab.user.message": task,
        "lab.user.slots": slots,
    }
    with tracer.span("invoke_workflow trailpass_refund", workflow) as root:
        answered = False
        with tracer.span("invoke_agent refund_assistant", agent):
            for number in range(1, max_steps + 1):
                prompt = build_prompt(task, observations)
                attributes = {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": model,
                }
                with tracer.span(f"chat {model}", attributes) as chat:
                    text = llm.generate(prompt, cache=False)
                    # Estimates: about four characters per token.
                    chat.set("gen_ai.usage.input_tokens", math.ceil(len(prompt) / 4))
                    chat.set("gen_ai.usage.output_tokens", math.ceil(len(text) / 4))
                    chat.set("lab.output", text[:500])
                    try:
                        reply = parse_reply(text)
                    except (labkit.JSONError, ValueError) as exc:
                        chat.status("ERROR", "format_error")
                        chat.event("exception", {"exception.message": str(exc)})
                        continue
                    chat.set("lab.claims", reply["claims"])
                    if reply["final"]:
                        chat.set("lab.final", reply["final"])
                        answered = True
                        break
                    call_id = f"call_{number}"
                    chat.set("lab.action", {"call_id": call_id, **reply["action"]})
                # The tool span is a sibling of the chat span, not its child.
                span_id, seen = _run_tool(tracer, call_id, reply["action"], inject)
                observations.append(
                    f"[span {span_id}] {reply['action']['tool']}"
                    f"({json.dumps(reply['action']['args'])}) -> {json.dumps(seen)}"
                )
        if not answered:
            root.status("ERROR", "max_steps")
            root.event("exception", {"exception.message": "max_steps"})
    return tracer.export()
