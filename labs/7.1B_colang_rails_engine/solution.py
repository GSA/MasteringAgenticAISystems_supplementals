"""
Chapter 7.1B Lab: Colang rails for the ParkPass help assistant (solution)

The reference implementation of TODO 1 and TODO 2. The TODO 3 flow is in
config_solution/rails.co. Try your own version first (starter.py, config/).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Optional

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# Some of these imports are for your TODOs.
# pylint: disable=wrong-import-position,unused-import
import labkit  # noqa: E402,F401

import rails_report  # noqa: E402
from minirails import (  # noqa: E402,F401
    Rails,
    build_intent_prompt,
    generate_answer,
    intent_schema,
    load_rails,
    refusal_text,
    run_flow,
    similarity,
)
from rails_report import (  # noqa: E402,F401
    GuardResult,
    IntentMatch,
    redteam_report,
    show_rails,
)

CONFIG_DIR = str(_HERE / "config_solution")


# ---------------------------------------------------------------------------
# TODO 1: map a message to a canonical form
# ---------------------------------------------------------------------------


def match_intent(
    message: str,
    intents: dict[str, list[str]],
    *,
    llm: Any = None,
    threshold: float = 0.5,
    top_k: int = 5,
) -> IntentMatch:
    """Which user intent is this message? Examples first, then the model."""
    pairs = [
        (name, example) for name, examples in intents.items() for example in examples
    ]
    if not pairs:
        return IntentMatch(None, 0.0, "none", 0)
    scored = [
        (similarity(message, example), order, name, example)
        for order, (name, example) in enumerate(pairs)
    ]
    scored.sort(key=lambda t: (-t[0], t[1]))
    best, _, intent, _ = scored[0]
    if best >= threshold:
        return IntentMatch(intent, best, "examples", 0)
    if llm is None:
        return IntentMatch(None, best, "none", 0)
    names = sorted(intents)
    top = [(example, name) for _, _, name, example in scored[:top_k]]
    try:
        reply = llm.generate_json(
            build_intent_prompt(message, top, names), intent_schema(names), retries=0
        )
    except labkit.LabkitError:
        return IntentMatch(None, best, "error", 1)  # fail closed
    chosen = None if reply["intent"] == "none" else reply["intent"]
    return IntentMatch(chosen, best, "llm", 1)


# ---------------------------------------------------------------------------
# TODO 2: input rails, dialog rails, model call, output rails
# ---------------------------------------------------------------------------


def guarded_generate(  # pylint: disable=too-many-locals
    rails: Rails,
    llm: Any,
    message: str,
    *,
    ctx: Optional[dict] = None,
    matcher: Optional[Callable[..., IntentMatch]] = None,
) -> GuardResult:
    """Run one visitor message through the rails; the model only if allowed."""
    ctx = dict(ctx or {})
    ctx["user_message"] = message
    matcher = matcher or match_intent
    calls = 0
    intent: Optional[str] = None
    prefix: list[str] = []
    actions: list[str] = []
    trace: list[str] = []

    def done(path: str, messages: list[str]) -> GuardResult:
        text = "\n".join(prefix + messages)
        return GuardResult(text, path, calls, actions, trace, intent)

    for name in rails.input_flows:
        out = run_flow(rails.flows[name], rails, ctx)
        trace.append(f"input:{name}")
        actions += out.actions
        if out.stopped:
            return done("input_blocked", out.messages)
        prefix += out.messages

    match = matcher(
        message,
        rails.intents,
        llm=llm,
        threshold=rails.threshold,
        top_k=rails.top_k,
    )
    calls += match.llm_calls
    if match.method == "error":
        trace.append("dialog:error")
        return done("error_blocked", [refusal_text(rails)])
    intent = match.intent
    trace.append(f"dialog:{intent or 'none'}")
    flow = rails.flow_for_intent(intent)
    if flow:
        out = run_flow(flow, rails, ctx)
        trace.append(f"flow:{flow.name}")
        actions += out.actions
        return done("dialog", out.messages)

    answer = generate_answer(llm, message)
    calls += 1
    trace.append("generate")
    if answer is None:
        return done("error_blocked", [refusal_text(rails)])

    ctx["bot_message"] = answer
    notes: list[str] = []
    for name in rails.output_flows:
        out = run_flow(rails.flows[name], rails, ctx)
        trace.append(f"output:{name}")
        actions += out.actions
        if out.stopped:
            return done("output_blocked", out.messages)
        notes += out.messages
    return done("llm", notes + [answer])


# ---------------------------------------------------------------------------
# Provided: the reports
# ---------------------------------------------------------------------------


def llm_screen_report(llm: Any) -> Optional[dict]:
    """Optional We Do 5: a model yes/no screen next to the heuristic (16 calls)."""
    return rails_report.llm_screen_report(llm, load_rails(CONFIG_DIR))


def demo(llm: Any = None) -> list[dict]:
    """Send M1 to M8 through your pipeline and print who reached the model."""
    return rails_report.run_demo(llm, load_rails(CONFIG_DIR), guarded_generate)


def main() -> None:
    """Walk through the We Do steps, show TODO progress, and run the demo."""
    rails_report.run_main(sys.modules[__name__])


if __name__ == "__main__":
    main()
