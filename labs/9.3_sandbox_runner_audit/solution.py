"""
Chapter 9.3 Lab: Sandboxed Runner with an Audit Trail (reference solution)

A TEACHING MODEL, NOT A SECURITY BOUNDARY. Never use it to run untrusted code.
The provided gates in sandbox_kit.py execute only the lab's sample programs.

Run `python3 solution.py` to see the We Do steps, the capability matrix, and the
record and notice for a finished run.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import subprocess  # nosec B404  # only for the TimeoutExpired exception type
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import sandbox_demo  # provided printing, reporting, and agent loop
from parkpass_data import reservations_csv
from sandbox_kit import (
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
    """None to allow the audit event, else the reason it is blocked."""
    # One flat rule list; it must import for itself because it runs in the child.
    # pylint: disable=too-many-return-statements,too-many-branches
    import os  # pylint: disable=redefined-outer-name,reimported,C0415

    def inside(path, root):
        return path == root or path.startswith(root + os.sep)

    if event == "open":
        path, mode, flags = args
        if path is None or isinstance(path, int):
            return None
        real = os.path.realpath(os.path.join(view["workdir"], os.fsdecode(path)))
        if mode is None:
            writing = flags & (
                os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
            )
        else:
            writing = any(letter in mode for letter in "wax+")
        if writing:
            if inside(real, view["out_dir"]):
                return None
            return f"write outside out/: {real}"
        if any(inside(real, root) for root in view["read_roots"]):
            return None
        return f"read outside sandbox: {real}"
    if event.startswith("socket."):
        if event in ("socket.getaddrinfo", "socket.gethostbyname"):
            host = args[0]
        elif event in ("socket.connect", "socket.sendto"):
            host = args[1][0] if isinstance(args[1], tuple) else args[1]
        else:
            return None
        if isinstance(host, bytes):
            host = host.decode("utf-8", "replace")
        if str(host) in view["allowed_hosts"]:
            return None
        return f"network blocked: {host}"
    if event in (
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "os.startfile",
    ):
        return f"process spawn blocked: {event}"
    if event == "ctypes.dlopen":
        return "native code blocked: ctypes.dlopen"
    if event in ("resource.setrlimit", "resource.prlimit"):
        return f"limit change blocked: {event}"
    if event == "os.chdir":
        return f"chdir blocked: {args[0]}"
    return None


# ---------------------------------------------------------------------------
# TODO 2: one ephemeral, limited, scrubbed run
# ---------------------------------------------------------------------------


def run_in_sandbox(  # pylint: disable=too-many-locals
    code: str,
    policy: SandboxPolicy = DEFAULT_POLICY,
    *,
    inputs: Optional[Dict[str, str]] = None,
    env: Optional[Dict[str, str]] = None,
    base_dir: Optional[str] = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Run one sample program in a throwaway folder and report how it ended."""
    workdir = new_workdir(base_dir)
    try:
        os.mkdir(os.path.join(workdir, "in"))
        os.mkdir(os.path.join(workdir, "out"))
        if inputs is None:
            inputs = {"reservations.csv": reservations_csv()}
        files = {os.path.join("in", name): text for name, text in inputs.items()}
        files["snippet.py"] = code
        files["guard_main.py"] = make_guard_source(policy, workdir, policy_decision)
        for name, text in files.items():
            path = os.path.join(workdir, name)
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)

        source = os.environ if env is None else env
        child_env = {
            key: value
            for key, value in source.items()
            if key in policy.env_allow and not SECRET_NAME_RE.search(key)
        }
        child_env.setdefault("PATH", DEFAULT_PATH)
        child_env["HOME"] = child_env["TMPDIR"] = workdir

        started = clock()
        proc = spawn_guarded(workdir, child_env)
        timed_out = False
        try:
            out, err = proc.communicate(timeout=policy.wall_seconds)
        except subprocess.TimeoutExpired:
            # The child may have exited between the timeout and the kill.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            timed_out = True
        duration = round(clock() - started, 3)

        stdout = out.decode("utf-8", errors="replace")
        stderr = err.decode("utf-8", errors="replace")
        violations = [
            line[len(MARKER) :]
            for line in stderr.splitlines()
            if line.startswith(MARKER)
        ]
        outcome, reason = classify_outcome(proc.returncode, stderr, timed_out)
        return RunResult(
            code=code,
            outcome=outcome,
            reason=reason,
            returncode=proc.returncode,
            stdout=stdout[: policy.max_output_chars],
            stderr=stderr,
            stdout_truncated=len(stdout) > policy.max_output_chars,
            violations=list(dict.fromkeys(violations)),
            duration_s=duration,
            workdir=workdir,
        )
    finally:
        if not policy.keep_workdir:
            remove_workdir(workdir)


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
    missing = [key for key in REQUIRED_PROVENANCE if not provenance.get(key)]
    if missing:
        raise ValueError("missing provenance: " + ", ".join(missing))
    now = clock()
    if now.utcoffset() is None:
        raise ValueError("clock must return a timezone-aware datetime")
    now = now.astimezone(timezone.utc)
    digest = hashlib.sha256(run.code.encode("utf-8")).hexdigest()
    return {
        "schema": "lab9.3-audit/1",
        "timestamp": f"{now:%Y-%m-%dT%H:%M:%SZ}",
        "run_id": f"{task_id}-{now:%Y%m%dT%H%M%SZ}-{digest[:8]}",
        "ai_generated": True,
        "actor": provenance["actor"],
        "model": f"{provenance['backend']}/{provenance['model']}",
        "agent_version": provenance["agent_version"],
        "task_id": task_id,
        "task": task_text,
        "code_sha256": digest,
        "code_lines": len(run.code.splitlines()),
        "static_findings": list(run.static_findings),
        "policy": {
            "cpu_seconds": policy.cpu_seconds,
            "memory_mb": policy.memory_mb,
            "wall_seconds": policy.wall_seconds,
            "network": list(policy.allowed_hosts) or "deny-all",
            "writes": "out/ only",
            "imports": sorted(policy.allowed_imports),
        },
        "outcome": run.outcome,
        "reason": run.reason,
        "violations": list(run.violations),
        "returncode": run.returncode,
        "duration_s": round(run.duration_s, 2),
        "stdout_excerpt": run.stdout[:200],
        "stdout_truncated": run.stdout_truncated,
        "owner": provenance["owner"],
        "contact": provenance["contact"],
    }


def explain_run(entry: Dict[str, Any]) -> str:
    """Six plain-language lines for the person who asked the question."""
    outcome = entry["outcome"]
    limits = entry["policy"]
    stopped = "Result: the code was stopped"
    failed = f"Result: the code failed: {entry['reason']}."
    first_violation = (entry["violations"] or [entry["reason"]])[0]
    results = {
        "ok": "Result: the code ran to completion."
        + (" Output was shortened." if entry["stdout_truncated"] else ""),
        "blocked_static": "Result: the code was not run. A pre-run check found: "
        f"{entry['reason']}.",
        "not_run": "Result: the code was not run. It passed the pre-run check, but "
        "this lab never executes model-written code.",
        "violation": f"{stopped} because it tried something the sandbox does not "
        f"allow ({first_violation}).",
        "timeout": f"{stopped} after the {limits['wall_seconds']:g}-second time limit.",
        "limit_cpu": f"{stopped} after the {limits['cpu_seconds']}-second CPU limit.",
        "limit_memory": f"{stopped} at the {limits['memory_mb']} MB memory limit.",
        "killed": failed,
        "error": failed,
    }
    if outcome not in results:
        raise ValueError(f"unknown outcome: {outcome}")
    if outcome == "ok":
        output = f"Output: {entry['stdout_excerpt'].strip() or '(none)'}"
    else:
        output = "Output: none was used. Do not rely on any figures from this attempt."
    return "\n".join(
        [
            f"AI notice: this answer comes from an AI assistant ({entry['model']}) "
            "that writes code for a restricted sandbox.",
            results[outcome],
            f"Task: {entry['task']}",
            output,
            f"Record: {entry['run_id']} "
            f"(code fingerprint {entry['code_sha256'][:12]}).",
            f"Questions or appeal: {entry['owner']}, {entry['contact']}.",
        ]
    )


# ---------------------------------------------------------------------------
# Provided (the same in starter.py)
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
