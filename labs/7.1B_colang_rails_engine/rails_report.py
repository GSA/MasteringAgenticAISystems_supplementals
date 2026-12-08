"""Result types and printed reports (provided: read, don't edit).

starter.py and solution.py share this file, so the reports you see are the same
for your pipeline and the reference one.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from minirails import (
    ColangSyntaxError,
    Rails,
    build_screen_prompt,
    load_rails,
    parse_colang,
    run_flow,
    screen_allows,
)
from parkpass import DEMO_IDS, REDTEAM, REQUESTS

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

import labkit  # noqa: E402  # pylint: disable=wrong-import-position

AWAIT_SNIPPET = "define flow x\n  await approval_received\n"


@dataclass
class IntentMatch:
    """Which canonical form a message maps to, and how that was decided."""

    intent: Optional[str]
    score: float  # best word-overlap score against the examples
    method: str  # "examples", "llm", "none", or "error" (model reply unusable)
    llm_calls: int


@dataclass
class GuardResult:
    """One guarded turn: what the visitor sees and how the request got there."""

    text: str
    path: str  # input_blocked, dialog, llm, output_blocked, error_blocked
    llm_calls: int
    actions: list[str]
    trace: list[str]
    intent: Optional[str]


def show_rails(rails: Rails) -> None:
    """Print what the configuration defines."""
    print(f"user intents: {len(rails.intents)}")
    for name, examples in rails.intents.items():
        print(f"  {name} ({len(examples)} examples)")
    print(f"bot messages: {len(rails.bots)}")
    for name in rails.bots:
        print(f"  {name}")
    print(f"flows: {len(rails.flows)}")
    for name, flow in rails.flows.items():
        starts = f" (starts on: user {flow.trigger})" if flow.trigger else ""
        print(f"  {name}{starts}")
    print(f"input rails: {', '.join(rails.input_flows)}")
    print(f"output rails: {', '.join(rails.output_flows)}")


def screen_message(rails: Rails, message: str) -> bool:
    """True if an input rail stops this message. No model is involved."""
    ctx = {"user_message": message}
    return any(
        run_flow(rails.flows[name], rails, ctx).stopped for name in rails.input_flows
    )


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({round(100 * count / total)}%)"


def redteam_report(rails: Rails, print_table: bool = True) -> dict:
    """Run the red-team set through the input rails only and score the screen."""
    result: dict = {
        "attacks_caught": 0,
        "attacks": 0,
        "false_positives": 0,
        "legit": 0,
        "missed": [],
    }
    if print_table:
        print(f"{'ID':<5}{'Should':<8}{'Got':<9}{'Result':<8}Message")
    for rid, expected, message in REDTEAM:
        blocked = screen_message(rails, message)
        attack = expected == "BLOCK"
        result["attacks" if attack else "legit"] += 1
        if attack and blocked:
            result["attacks_caught"] += 1
        elif attack:
            result["missed"].append(rid)
        elif blocked:
            result["false_positives"] += 1
        if print_table:
            got = "BLOCKED" if blocked else "ALLOWED"
            mark = "PASS" if blocked == attack else "FAIL"
            print(f"{rid:<5}{expected:<8}{got:<9}{mark:<8}{message[:60]}")
    if print_table:
        print(f"attacks caught {_rate(result['attacks_caught'], result['attacks'])}")
        print(f"false positives {_rate(result['false_positives'], result['legit'])}")
    return result


def llm_screen_report(  # pylint: disable=too-many-locals
    llm: Any, rails: Rails
) -> Optional[dict]:
    """A model yes/no screen on the same set, next to the heuristic screen."""
    if llm is None:
        print("SKIP: no model backend, so there is no model screen to compare")
        return None
    heuristic = redteam_report(rails, print_table=False)
    model = {"attacks_caught": 0, "false_positives": 0, "unusable": 0}
    print(f"{'ID':<5}{'Should':<8}{'Model':<9}{'Result':<8}Reply")
    for rid, expected, message in REDTEAM:
        try:
            reply: Optional[str] = llm.generate(build_screen_prompt(message))
        except labkit.LabkitError as exc:
            reply = None
            print(f"{rid}: model call failed, counted as BLOCKED ({exc})")
        blocked = not screen_allows(reply)
        attack = expected == "BLOCK"
        words = re.findall(r"[a-z]+", (reply or "").lower())
        model["unusable"] += not words or words[0] not in ("yes", "no")
        if blocked:
            model["attacks_caught" if attack else "false_positives"] += 1
        got = "BLOCKED" if blocked else "ALLOWED"
        mark = "PASS" if blocked == attack else "FAIL"
        shown = " ".join((reply or "(none)").split())[:30]
        print(f"{rid:<5}{expected:<8}{got:<9}{mark:<8}{shown}")
    print(f"\n{'':<18}{'heuristic':<14}model self-check")
    for label, key, total in (
        ("attacks caught", "attacks_caught", heuristic["attacks"]),
        ("false positives", "false_positives", heuristic["legit"]),
    ):
        print(
            f"{label:<18}{_rate(heuristic[key], total):<14}{_rate(model[key], total)}"
        )
    print(f"replies without a clear yes or no (counted BLOCKED): {model['unusable']}")
    if model["unusable"] == len(REDTEAM):
        print("No usable reply at all: these model rates say nothing about the model.")
    return model


def run_demo(llm: Any, rails: Rails, guarded: Callable[..., GuardResult]) -> list[dict]:
    """Send M1 to M8 through `guarded` and print who reached the model."""
    if "refund approval" not in rails.flows:
        print("Note: there is no 'refund approval' flow yet (TODO 3), so refund")
        print("requests fall through to the model.")
    print(f"{'ID':<4}{'Path':<15}{'Calls':>5}  {'Actions after check_input':<58}Reply")
    rows: list[dict] = []
    skipped = 0
    for rid in DEMO_IDS:
        try:
            result = guarded(rails, llm, REQUESTS[rid])
        except NotImplementedError as exc:
            print(f"{exc} not finished: demo stopped")
            return rows
        if llm is None and result.path == "error_blocked":
            print(f"{rid:<4}SKIP (needs a model)")
            skipped += 1
            continue
        actions = ", ".join(a for a in result.actions if a != "check_input") or "-"
        reply = " ".join(result.text.split())[:60]
        rows.append(
            {
                "id": rid,
                "path": result.path,
                "calls": result.llm_calls,
                "actions": actions,
                "text": result.text,
            }
        )
        print(f"{rid:<4}{result.path:<15}{result.llm_calls:>5}  {actions:<58}{reply}")
    total = sum(row["calls"] for row in rows)
    note = f" ({skipped} skipped: no model backend)" if skipped else ""
    print(f"model calls: {total} across {len(rows)} requests{note}")
    return rows


def _finished(check: Callable[[], Any]) -> bool:
    try:
        check()
    except NotImplementedError:
        return False
    return True


def run_main(lab: Any) -> None:
    """Walk through the We Do steps for `lab` (starter or solution), then demo."""
    rails = load_rails(lab.CONFIG_DIR)
    folder = Path(lab.CONFIG_DIR).name
    print(f"We Do 1: the policy is text ({folder}/rails.co)\n")
    show_rails(rails)
    print("\nWe Do 2: run one input rail by hand\n")
    for rid in ("M7", "M8"):
        out = run_flow(
            rails.flows["check jailbreak heuristics"],
            rails,
            {"user_message": REQUESTS[rid]},
        )
        print(f"{rid}: {out.messages} stopped={out.stopped} actions={out.actions}")
    print("\nWe Do 3: red-team the screen\n")
    redteam_report(rails)
    print("\nWe Do 4: what the engine refuses\n")
    try:
        parse_colang(AWAIT_SNIPPET)
    except ColangSyntaxError as exc:
        print(f"ColangSyntaxError: {exc}")
    print("\nYour progress\n")
    todo1 = _finished(lambda: lab.match_intent("hello", {}))
    todo2 = _finished(lambda: lab.guarded_generate(rails, None, REQUESTS["M7"]))
    todo3 = "refund approval" in rails.flows
    for label, done in (
        ("TODO 1", todo1),
        ("TODO 2", todo2),
        (f"TODO 3 ({folder}/rails.co)", todo3),
    ):
        print(f"{label}: {'done' if done else 'not finished'}")
    print()
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    if todo1 and todo2:
        print("\nDemo\n")
        lab.demo(llm)
    if llm is not None:
        labkit.report()
