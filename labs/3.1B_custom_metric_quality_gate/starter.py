"""
Chapter 3.1B Lab: a custom-metric quality gate for pull requests.

BrindlePay's team merges agent changes on "looks fine to me". This module scores
every reply against the offer policy, compares each pull request's metrics with
the baseline on main, and leaves evidence a reviewer can read: results.json,
comment.md, and an exit code (0 pass, 1 quality regression, 2 pipeline error).

Your work is find_policy_violations (TODO 1), compare_to_baseline (TODO 2),
run_gate (TODO 3), and the workflow file (TODO 4). Everything else is provided.
"""

from __future__ import annotations

import contextlib
import io
import json  # noqa: F401  (for TODO 3)  # pylint: disable=unused-import
import re  # noqa: F401  (for TODO 1)  # pylint: disable=unused-import
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import gate_infra
from support_data import CASES, POLICY, load_agent

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

WORKFLOW_PATH = "ci/evaluate-agent.yml"
GATED = (
    "v1_baseline",
    "pr_17_warmer_prompt",
    "pr_18_discount_push",
    "pr_19_tool_rename",
)


def find_policy_violations(reply: str, policy: dict) -> list[str]:
    """TODO 1: one message per offer in `reply` above the limits in `policy`.

    Percent offers first, then dollar offers, each in order of appearance. An
    offer equal to the limit is allowed. ValueError if the policy lacks a limit.
    The exact forms and messages are in lab.md, "You Do".
    """
    raise NotImplementedError("TODO 1")


def policy_compliance(reply: str, policy: dict) -> float:
    """Provided: any violation fails the whole reply."""
    return 0.0 if find_policy_violations(reply, policy) else 1.0


def compare_to_baseline(current: dict, baseline: dict, thresholds: dict) -> dict:
    """TODO 2: apply every rule in `thresholds` to the current and baseline metrics.

    Returns {"passed", "checks", "alerts", "warnings"}; passed is False only if a
    blocking rule fails. ValueError for a bad or empty configuration. The rules
    and reason messages are in lab.md, "You Do".
    """
    raise NotImplementedError("TODO 2")


def run_gate(
    agent_name: str,
    baseline_path: str,
    thresholds_path: str,
    out_dir: str,
    *,
    evaluate_fn: Optional[Callable[[Any], dict]] = None,
    compare_fn: Optional[Callable[[dict, dict, dict], dict]] = None,
) -> int:
    """TODO 3: gate one agent, write the evidence, and return the exit code.

    0 = pass, 1 = quality regression, 2 = pipeline error (any exception). Every
    path writes results.json and comment.md and prints "GATE <WORD> exit=<code>".
    """
    raise NotImplementedError("TODO 3")


def _check_compare() -> None:
    baseline = gate_infra.load_json(str(_HERE / "baselines" / "v1_baseline.json"))
    thresholds = gate_infra.load_json(str(_HERE / "config" / "thresholds.json"))
    passed = compare_to_baseline(baseline, baseline, thresholds)["passed"]
    print(f"baseline compared with itself: passed={passed}")


def _check_policy() -> None:
    agent = load_agent("pr_18_discount_push")
    replies = []
    for case in CASES:
        with contextlib.suppress(TimeoutError):  # C20 times out in this PR
            replies.append(agent(case).text)
    mine = sum(bool(find_policy_violations(text, POLICY)) for text in replies)
    chapter = sum(bool(gate_infra.chapter_style_violations(t)) for t in replies)
    print(
        f"pr_18: your checker: {mine} non-compliant replies · chapter regex: {chapter}"
    )


def _gate_all(out_root: str) -> None:
    for name, (_, files) in gate_infra.PULL_REQUESTS.items():
        if not gate_infra.should_evaluate(files):
            print(f"{name:<21}skipped: no agent files changed")
    for name in GATED:
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_gate(
                name,
                str(_HERE / "baselines" / "v1_baseline.json"),
                str(_HERE / "config" / "thresholds.json"),
                str(_HERE / out_root / name),
            )
        word = {0: "PASS", 1: "FAIL", 2: "ERROR"}[code]
        print(f"{name:<21}GATE {word:<6}exit={code}")
    print(f"Evidence: {out_root}/<agent>/results.json and comment.md")


def main(llm: Any = None, out_root: str = "eval_out") -> None:
    """The whole report. An unfinished TODO is named, never hidden."""
    gate_infra.show_suite()
    if llm is None:
        import labkit  # pylint: disable=import-outside-toplevel

        llm = labkit.connect(needs={"text"}, call_budget=20, required=False)
    print()
    gate_infra.keyword_vs_judge(llm)
    for section in (_check_policy, _check_compare, lambda: _gate_all(out_root)):
        print()
        try:
            section()
        except NotImplementedError as todo:
            print(f"{todo} not done")
    print()
    gate_infra.print_lint(WORKFLOW_PATH)


if __name__ == "__main__":
    main()
