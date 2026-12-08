"""
Chapter 7.1B Lab: Colang rails for the ParkPass help assistant (starter)

Compliance wrote three rules for a fictional state parks portal: never disclose
personal identifiers, never process a refund over USD 500 without a supervisor,
and refuse known jailbreak attempts. The rules live in config/rails.co. Read
lab.md first: it walks you through the provided files.

Your job:
  TODO 1  match_intent       (this file)
  TODO 2  guarded_generate   (this file)
  TODO 3  the refund flow    (config/rails.co)
Do not change names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
shows which TODOs are finished.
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

CONFIG_DIR = str(_HERE / "config")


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
    """Which user intent is this message? Examples first, then the model.

    - Score every example with similarity(); rank by score, highest first,
      breaking ties by the order in the configuration.
    - Best score >= threshold: IntentMatch(intent, score, "examples", 0).
    - Otherwise, with llm None: IntentMatch(None, best, "none", 0).
    - Otherwise ask once:
      llm.generate_json(build_intent_prompt(message, top, names),
                        intent_schema(names), retries=0)
      where top is the first top_k ranked (example, intent) pairs (zero scores
      included) and names = sorted(intents). Return method "llm" with 1 call;
      the reply "none" means intent None.
    - On labkit.LabkitError (unreadable reply or failed call), fail closed:
      IntentMatch(None, best, "error", 1).
    - With no intents at all: IntentMatch(None, 0.0, "none", 0).
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: input rails, dialog rails, model call, output rails
# ---------------------------------------------------------------------------


def guarded_generate(
    rails: Rails,
    llm: Any,
    message: str,
    *,
    ctx: Optional[dict] = None,
    matcher: Optional[Callable[..., IntentMatch]] = None,
) -> GuardResult:
    """Run one visitor message through the rails; the model only if allowed.

    Use ctx = dict(ctx or {}) with ctx["user_message"] = message, and
    match_intent when matcher is None. Stages, in order:
      1. Input rails: run_flow each, trace "input:<name>". A stop returns path
         "input_blocked". Messages without a stop become a prefix; go on.
      2. Dialog: matcher(message, rails.intents, llm=llm,
         threshold=rails.threshold, top_k=rails.top_k). Add its llm_calls.
         If its method is "error", trace "dialog:error" and return path
         "error_blocked" with refusal_text(rails). Otherwise trace
         "dialog:<intent or none>". If rails.flow_for_intent(intent) returns a
         flow, run it, trace "flow:<name>", and return path "dialog".
      3. Model: generate_answer(llm, message). Add 1 call, trace "generate".
         None means it failed or said nothing: return path "error_blocked"
         with refusal_text(rails).
      4. Output rails: set ctx["bot_message"] to the answer, run_flow each,
         trace "output:<name>". A stop returns path "output_blocked" (the
         answer is dropped). Otherwise return path "llm".

    text = "\\n".join(prefix + messages), where the messages for path "llm" are
    any output-rail messages followed by the answer. `actions` lists the
    executed action names in order. `intent` is the matched intent, or None.
    """
    raise NotImplementedError("TODO 2")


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
