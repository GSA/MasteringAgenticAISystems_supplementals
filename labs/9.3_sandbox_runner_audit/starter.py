"""
Chapter 9.3 Lab: Sandboxed Runner with an Audit Trail (starter)

You support the analytics desk at ParkPass, a made-up state parks office whose AI
"data helper" writes short Python scripts. Read lab.md first.

A TEACHING MODEL, NOT A SECURITY BOUNDARY. Never use it to run untrusted code.
The provided gates in sandbox_kit.py execute only the lab's sample programs, and
nothing starts until your TODO 1 blocks the basics.

Your job: implement the four functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
"""

from __future__ import annotations

# Several imports are unused until you finish the TODOs.
# pylint: disable=unused-import
import contextlib  # noqa: F401  (TODO 2)
import hashlib  # noqa: F401  (TODO 3)
import os  # noqa: F401  (TODO 2)
import signal  # noqa: F401  (TODO 2)
import subprocess  # nosec B404  # noqa: F401  (TODO 2: TimeoutExpired only)
import time
from datetime import datetime, timezone  # noqa: F401  (timezone: TODO 3)
from typing import Any, Callable, Dict, List, Optional

import sandbox_demo  # provided printing, reporting, and agent loop
from parkpass_data import reservations_csv  # noqa: F401  (TODO 2)
from sandbox_kit import (  # noqa: F401  (most are for your TODOs)
    DEFAULT_PATH,
    DEFAULT_POLICY,
    MARKER,
    REQUIRED_PROVENANCE,
    SECRET_NAME_RE,
    AgentRun,
    RunResult,
    SandboxPolicy,
    classify_outcome,
    make_guard_source,
    new_workdir,
    remove_workdir,
    spawn_guarded,
    utc_now,
)

# ---------------------------------------------------------------------------
# TODO 1: the runtime policy (it runs inside the child, on every audit event)
# ---------------------------------------------------------------------------


def policy_decision(event: str, args: tuple, view: dict) -> str | None:
    """None to allow the audit event, else the reason it is blocked.

    This function is copied into the child process by its source code, so it
    must stand alone: make `import os` its first statement and use no names
    defined elsewhere in this file. `view` holds "workdir", "out_dir",
    "read_roots", and "allowed_hosts". lab.md lists the events and the exact
    reason strings.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: one ephemeral, limited, scrubbed run
# ---------------------------------------------------------------------------


def run_in_sandbox(
    code: str,
    policy: SandboxPolicy = DEFAULT_POLICY,
    *,
    inputs: Optional[Dict[str, str]] = None,
    env: Optional[Dict[str, str]] = None,
    base_dir: Optional[str] = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Run one sample program in a throwaway folder and report how it ended.

    Use new_workdir, make_guard_source, spawn_guarded, classify_outcome, and
    remove_workdir. Start processes only through spawn_guarded. See lab.md.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3 and TODO 4: the record, and the notice built from it
# ---------------------------------------------------------------------------


def make_audit_entry(
    run: RunResult,
    *,
    task_id: str,
    task_text: str,
    provenance: Dict[str, str],
    policy: SandboxPolicy = DEFAULT_POLICY,
    clock: Callable[[], datetime] = utc_now,
) -> Dict[str, Any]:
    """The audit record for one attempt, whether or not the code ran."""
    raise NotImplementedError("TODO 3")


def explain_run(entry: Dict[str, Any]) -> str:
    """Six plain-language lines for the person who asked the question."""
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided (the same in solution.py)
# ---------------------------------------------------------------------------


def show_filter_verdicts() -> None:
    """We Do 1."""
    sandbox_demo.show_filter_verdicts()


def naive_demo() -> None:
    """We Do 2."""
    sandbox_demo.naive_demo()


def draft_code(llm: Any, task_id: str = "T-AVG") -> str:
    """We Do 4: one model call; the script is printed, not run."""
    return sandbox_demo.draft_code(llm, task_id)


def capability_report(
    policy: SandboxPolicy = DEFAULT_POLICY,
) -> List[Dict[str, Any]]:
    """Every sample through your sandbox, scored."""
    return sandbox_demo.capability_report(run_in_sandbox, policy)


def code_agent(
    llm: Any,
    task_id: str,
    policy: SandboxPolicy = DEFAULT_POLICY,
    *,
    provenance: Optional[Dict[str, str]] = None,
    clock: Callable[[], datetime] = utc_now,
    log: Optional[List[Dict[str, Any]]] = None,
    max_repairs: int = 1,
    cache: Optional[bool] = None,
) -> AgentRun:
    """Model script -> check -> record -> notice. The script is never executed."""
    return sandbox_demo.code_agent(
        llm,
        task_id,
        make_audit_entry,
        explain_run,
        policy=policy,
        provenance=provenance,
        clock=clock,
        log=log,
        max_repairs=max_repairs,
        cache=cache,
    )


def agent_demo(llm: Any) -> List[AgentRun]:
    """The data helper on two tasks (at most 4 model calls)."""
    return sandbox_demo.agent_demo(llm, code_agent)


def rehearsal() -> Optional[Dict[str, Any]]:
    """Record and notice for a hand-written script that really runs."""
    return sandbox_demo.rehearsal(run_in_sandbox, make_audit_entry, explain_run)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    sandbox_demo.walkthrough(
        policy_decision, run_in_sandbox, make_audit_entry, explain_run, code_agent
    )


if __name__ == "__main__":
    main()
