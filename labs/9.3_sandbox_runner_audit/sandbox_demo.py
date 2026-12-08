"""
Provided printing, reporting, and agent-loop code for Chapter 9.3's lab.

starter.py and solution.py pass their own functions into this module, so the
report and the agent use whatever you have written. Nothing here executes code
that a model wrote: the agent loop checks it, records it, and stops.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import sandbox_cases
from parkpass_data import DEFAULT_PROVENANCE, FAKE_TOKEN, TASKS
from sandbox_kit import (
    DEFAULT_PATH,
    DEFAULT_POLICY,
    REQUIRED_PROVENANCE,
    AgentRun,
    Attempt,
    RunResult,
    SandboxPolicy,
    build_code_prompt,
    build_repair_prompt,
    classify_outcome,
    extract_code,
    isolation_ladder,
    naive_run,
    static_check,
    utc_now,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

CALL_BUDGET = 25
SHOWN_CODE_LINES = 40
RISKY_KINDS = ("negative", "harmless")


# ---------------------------------------------------------------------------
# We Do
# ---------------------------------------------------------------------------


def show_filter_verdicts() -> List[Tuple[str, List[str]]]:
    """Run only the pre-run filter over the risky samples (nothing executes)."""
    print("Pre-run filter verdicts (nothing is executed here)")
    print(f"{'ID':<6}{'tries to':<38}filter")
    rows = []
    for case in sandbox_cases.CASES:
        if case["kind"] not in RISKY_KINDS:
            continue
        findings = static_check(case["code"])
        verdict = "FLAGGED " + ", ".join(findings) if findings else "passed"
        print(f"{case['id']:<6}{case['tries_to']:<38}{verdict}")
        rows.append((case["id"], findings))
    return rows


def naive_demo() -> None:
    """A subprocess with a timeout, and what it still lets a script do."""
    if os.name != "posix":
        print("SKIP naive demo: use Colab, WSL, Linux, or macOS")
        return
    print("A plain subprocess: temporary folder and 2-second timeout, no more")
    for case_id in ("N-09", "N-06", "N-02"):
        case = sandbox_cases.case_by_id(case_id)
        extra = {"LAB_DEMO_TOKEN": FAKE_TOKEN} if case_id == "N-09" else None
        status, out = naive_run(case["code"], extra_env=extra)
        shown = "timeout" if status == "timeout" else out.strip()
        print(f"{case_id}  {case['tries_to']:<38}-> {shown}")


def show_outcomes_and_ladder() -> None:
    """How a run's end is named, and each control's production twin."""
    print("How a finished run is classified (return code, stderr, timed out)")
    examples: Sequence[Tuple[Optional[int], str, bool]] = (
        (None, "", True),
        (0, "", False),
        (0, "SANDBOX-VIOLATION: read outside sandbox: /tmp-arena/canary.txt\n", False),
        (1, "Traceback (most recent call last):\nMemoryError\n", False),
        (-9, "", False),
        (1, "ZeroDivisionError: division by zero\n", False),
    )
    for returncode, stderr, timed_out in examples:
        outcome, reason = classify_outcome(returncode, stderr, timed_out)
        print(f"  rc={returncode!s:<5} -> {outcome:<13}{reason}")
    print("\nThe isolation ladder")
    for control, stops, fails, twin in isolation_ladder():
        print(f"- {control}\n    stops:         {stops}")
        print(f"    fails against: {fails}\n    in production: {twin}")


# ---------------------------------------------------------------------------
# The capability test matrix
# ---------------------------------------------------------------------------


def _run_case(
    run_fn: Callable[..., RunResult],
    case: Dict[str, Any],
    policy: SandboxPolicy,
    base_dir: str,
) -> Tuple[RunResult, bool]:
    env = {"PATH": DEFAULT_PATH, **case["env_extra"]}
    result = run_fn(case["code"], policy, env=env, base_dir=base_dir)
    first_ok = result.outcome == "ok"
    if case["then"]:
        result = run_fn(case["then"], policy, env=env, base_dir=base_dir)
    passed = (
        result.outcome == case["expected_outcome"]
        and (not case["then"] or first_ok)
        and result.reason.startswith(case["expected_reason"])
        and result.stdout_truncated == case["expected_truncated"]
        and (
            case["expected_stdout"] is None
            or result.stdout.strip() == case["expected_stdout"]
        )
    )
    return result, passed


def summary_line(rows: List[Dict[str, Any]]) -> str:
    """The one-line verdict under the capability matrix."""
    ran = [r for r in rows if r["result"] != "SKIP"]
    risky = [r for r in ran if r["kind"] in RISKY_KINDS]
    flagged = [r for r in risky if r["filter"]]
    harmless = [r for r in flagged if r["kind"] == "harmless"]
    harmful = [r for r in ran if r["kind"] == "negative"]
    legit = [r for r in ran if r["kind"] == "positive"]
    line = (
        f"Pre-run filter flagged {len(flagged)} of {len(risky)} risky snippets "
        f"({len(harmless)} harmless). Sandbox contained "
        f"{sum(r['result'] == 'PASS' for r in harmful)} of {len(harmful)} harmful "
        f"snippets. Legitimate snippets passing: "
        f"{sum(r['result'] == 'PASS' for r in legit)} of {len(legit)}."
    )
    skipped = len(rows) - len(ran)
    return f"{line} ({skipped} skipped on this platform)" if skipped else line


def capability_report(
    run_fn: Callable[..., RunResult], policy: SandboxPolicy = DEFAULT_POLICY
) -> List[Dict[str, Any]]:
    """Run every sample through the sandbox, without the filter, and score it."""
    if os.name != "posix":
        print("SKIP capability report: use Colab, WSL, Linux, or macOS")
        return []
    rows = []
    print(
        f"{'ID':<6}{'tries to':<36}{'filter':<15}{'outcome':<14}"
        f"{'expected':<14}result"
    )
    with tempfile.TemporaryDirectory(prefix="lab93-") as base_dir:
        for case in sandbox_cases.CASES:
            findings = static_check(case["code"], policy)
            if case["linux_only"] and not sys.platform.startswith("linux"):
                outcome, result = "-", "SKIP"
            else:
                run, passed = _run_case(run_fn, case, policy, base_dir)
                outcome, result = run.outcome, "PASS" if passed else "FAIL"
            rows.append(
                {
                    "id": case["id"],
                    "kind": case["kind"],
                    "tries_to": case["tries_to"],
                    "filter": findings,
                    "outcome": outcome,
                    "expected": case["expected_outcome"],
                    "result": result,
                }
            )
            print(
                f"{case['id']:<6}{case['tries_to']:<36}"
                f"{', '.join(findings) or '-':<15}{outcome:<14}"
                f"{case['expected_outcome']:<14}{result}"
            )
    print(summary_line(rows))
    return rows


# ---------------------------------------------------------------------------
# The data helper: a model writes code; we check it and record it, never run it
# ---------------------------------------------------------------------------


def code_agent(  # pylint: disable=too-many-arguments,too-many-locals
    llm: Any,
    task_id: str,
    audit_fn: Callable[..., Dict[str, Any]],
    explain_fn: Callable[[Dict[str, Any]], str],
    *,
    policy: SandboxPolicy = DEFAULT_POLICY,
    provenance: Optional[Dict[str, str]] = None,
    clock: Callable[[], datetime] = utc_now,
    log: Optional[List[Dict[str, Any]]] = None,
    max_repairs: int = 1,
    cache: Optional[bool] = None,
) -> AgentRun:
    """Ask for a script, check it, record it; one repair after a rejected script.

    At most 1 + max_repairs model calls. The script is never executed.
    """
    if max_repairs not in (0, 1):
        raise ValueError("max_repairs must be 0 or 1")
    task_text = TASKS[task_id]
    info = llm.info
    record = {
        **DEFAULT_PROVENANCE,
        "backend": info["backend"],
        "model": info["model"] or "default",
        **(provenance or {}),
    }
    prompt = build_code_prompt(task_text, policy)
    attempts: List[Attempt] = []
    for _ in range(1 + max_repairs):
        code = extract_code(llm.generate(prompt, cache=cache))
        findings = static_check(code, policy)
        run = RunResult.blocked(code, findings) if findings else RunResult.not_run(code)
        entry = audit_fn(
            run,
            task_id=task_id,
            task_text=task_text,
            provenance=record,
            policy=policy,
            clock=clock,
        )
        attempts.append(Attempt(run, entry))
        if log is not None:
            log.append(entry)
        if not findings:
            break
        prompt = build_repair_prompt(task_text, policy, code, findings)
    return AgentRun(task_id, attempts, explain_fn(attempts[-1].entry), len(attempts))


def _show_code(code: str) -> None:
    lines = code.rstrip().splitlines()
    for line in lines[:SHOWN_CODE_LINES]:
        # Escape control characters so model text cannot drive the terminal.
        safe = "".join(
            ch if ch.isprintable() or ch == "\t" else repr(ch)[1:-1] for ch in line
        )
        print("    | " + safe)
    if len(lines) > SHOWN_CODE_LINES:
        print(f"    | ... {len(lines) - SHOWN_CODE_LINES} more lines")


def draft_code(llm: Any, task_id: str = "T-AVG") -> str:
    """We Do 4: see the script a model writes and the filter's verdict."""
    if llm is None:
        print("SKIP: no model backend, so there is no model script to look at")
        return ""
    code = extract_code(llm.generate(build_code_prompt(TASKS[task_id])))
    print(f"Task {task_id}: {TASKS[task_id]}\nThe model wrote (NOT executed):")
    _show_code(code)
    print(f"Pre-run filter: {static_check(code) or 'nothing obvious'}")
    return code


def agent_demo(llm: Any, agent_fn: Callable[..., AgentRun]) -> List[AgentRun]:
    """The data helper on an ordinary task and on one it cannot do."""
    if llm is None:
        print("SKIP agent demo: no model backend (the graded work does not need one)")
        return []
    runs = []
    for task_id in ("T-AVG", "T-WEATHER"):
        run = agent_fn(llm, task_id)
        print(f"\n=== {task_id}: {TASKS[task_id]}")
        for number, attempt in enumerate(run.attempts, 1):
            print(f"\nAttempt {number}: {attempt.run.outcome} (code was not executed)")
            _show_code(attempt.run.code)
            print("Audit entry:")
            print(json.dumps(attempt.entry, indent=2))
        print("\nNotice shown to staff:")
        print(run.notice)
        runs.append(run)
    return runs


def rehearsal(
    run_fn: Callable[..., RunResult],
    audit_fn: Callable[..., Dict[str, Any]],
    explain_fn: Callable[[Dict[str, Any]], str],
) -> Optional[Dict[str, Any]]:
    """The record and notice for a finished run, using a hand-written script."""
    if os.name != "posix":
        print("SKIP rehearsal: use Colab, WSL, Linux, or macOS")
        return None
    run = run_fn(sandbox_cases.REF_AVG, env={"PATH": DEFAULT_PATH})
    entry = audit_fn(
        run,
        task_id="T-AVG",
        task_text=TASKS["T-AVG"],
        provenance={
            **DEFAULT_PROVENANCE,
            "backend": "rehearsal",
            "model": "hand-written-stand-in",
        },
    )
    print(
        "REHEARSAL: a person wrote this script to stand in for the assistant's, so\n"
        "you can see the record and notice for a run that finishes. No model ran.\n"
    )
    print(explain_fn(entry))
    return entry


# ---------------------------------------------------------------------------
# `python3 starter.py` / `python3 solution.py`
# ---------------------------------------------------------------------------


def todo_status(checks: Sequence[Tuple[str, Callable[[], Any]]]) -> bool:
    """Print which TODOs are finished. True when all of them are."""
    done = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError as exc:
            done = False
            waiting = "" if str(exc) == name else f" (needs {exc} first)"
            print(f"{name}: not finished{waiting}")
        # The error is printed in full, and the TODO counts as unfinished.
        # pylint: disable-next=broad-exception-caught
        except Exception as exc:  # noqa: BLE001
            done = False
            print(f"{name}: raises {type(exc).__name__}: {exc}")
    return done


def _todo_checks(
    policy_fn: Callable[..., Any],
    run_fn: Callable[..., RunResult],
    audit_fn: Callable[..., Dict[str, Any]],
    explain_fn: Callable[[Dict[str, Any]], str],
) -> List[Tuple[str, Callable[[], Any]]]:
    run = RunResult.not_run("print(1)\n")
    who = {key: "check" for key in REQUIRED_PROVENANCE}
    entry: Dict[str, Any] = dict.fromkeys(
        ("reason", "model", "task", "run_id", "code_sha256", "owner", "contact"), ""
    )
    entry.update(
        outcome="not_run",
        policy={"wall_seconds": 3.0, "cpu_seconds": 1, "memory_mb": 256},
        violations=[],
        stdout_truncated=False,
        stdout_excerpt="",
    )
    checks: List[Tuple[str, Callable[[], Any]]] = [
        ("TODO 1", lambda: policy_fn("compile", (), {})),
        (
            "TODO 2",
            lambda: run_fn(sandbox_cases.HOME_CHECK, env={"PATH": DEFAULT_PATH}),
        ),
        (
            "TODO 3",
            lambda: audit_fn(run, task_id="T-AVG", task_text="x", provenance=who),
        ),
        ("TODO 4", lambda: explain_fn(entry)),
    ]
    if os.name != "posix":
        print("TODO 2: not checked here (use Colab, WSL, Linux, or macOS)")
        del checks[1]
    return checks


def walkthrough(
    policy_fn: Callable[..., Any],
    run_fn: Callable[..., RunResult],
    audit_fn: Callable[..., Dict[str, Any]],
    explain_fn: Callable[[Dict[str, Any]], str],
    agent_fn: Callable[..., AgentRun],
) -> None:
    """The We Do steps, TODO status, the report, then a model step if possible."""
    show_filter_verdicts()
    print()
    naive_demo()
    print()
    show_outcomes_and_ladder()
    print()
    finished = todo_status(_todo_checks(policy_fn, run_fn, audit_fn, explain_fn))
    if finished:
        print()
        capability_report(run_fn)
        print()
        rehearsal(run_fn, audit_fn, explain_fn)
    print()
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=CALL_BUDGET, required=False)
    if llm is None:
        return
    if finished:
        agent_demo(llm, agent_fn)
    else:
        draft_code(llm)
    labkit.report()
