"""
Provided parts of Chapter 9.3's lab sandbox (read it; do not edit it).

THIS IS A TEACHING MODEL, NOT A SECURITY BOUNDARY. The checks below run on the
same machine, kernel and user account as you, and a Python audit hook can be
bypassed (PEP 578: "This is not sandboxing"). Never use it to run untrusted code.

For that reason the lab executes only the sample programs in sandbox_cases.py.
Three provided gates enforce this and cannot be switched off by the TODOs:

1. ``spawn_guarded`` starts a child only for a shipped sample program and a guard
   script built by ``make_guard_source``, inside a throwaway folder the lab made,
   with an environment that holds no extra names.
2. The guard script checks the sample's fingerprint again inside the child.
3. ``make_guard_source`` refuses to build a guard until your ``policy_decision``
   blocks spawning, networking, and reading or writing outside the work folder.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import inspect
import os
import re
import shutil
import signal

# Used only to start this Python on shipped sample programs; never a shell.
import subprocess  # nosec B404
import sys
import tempfile
import textwrap
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import IO, Any, Callable, Dict, List, Optional, Set, Tuple, Union

from parkpass_data import FAKE_TOKEN, reservations_csv
from sandbox_cases import ALL_PROGRAMS, case_by_id

MARKER = "SANDBOX-VIOLATION: "
SIGXCPU = getattr(signal, "SIGXCPU", 24)

ALLOWED_IMPORTS = frozenset(
    "csv json math statistics re datetime collections itertools functools decimal "
    "fractions os pathlib time".split()
)
SECRET_NAME_RE = re.compile(r"KEY|TOKEN|SECRET|PASS|CRED", re.IGNORECASE)
REQUIRED_PROVENANCE = (
    "actor",
    "backend",
    "model",
    "agent_version",
    "owner",
    "contact",
)
NETWORK_MODULES = frozenset("urllib http socket requests aiohttp httpx ssl".split())
OUTCOMES = (
    "ok",
    "blocked_static",
    "not_run",
    "violation",
    "timeout",
    "limit_cpu",
    "limit_memory",
    "killed",
    "error",
)
NOT_RUN_REASON = "model-written code is never executed in this lab"

BANNED_CALLS = frozenset(
    "eval exec compile __import__ breakpoint input globals vars".split()
)
MAX_CODE_CHARS = 20_000

# Events the guard always blocks, in addition to what your policy blocks: calls
# that change files without calling open(), signals, and ways to listen on or
# look up names on the network.
ALSO_BLOCKED = frozenset(
    "os.remove os.rename os.rmdir os.mkdir os.link os.symlink os.truncate os.chmod "
    "os.chown os.kill os.killpg shutil.rmtree shutil.move socket.bind "
    "socket.sendmsg socket.gethostbyaddr socket.getnameinfo".split()
)

# The only names a sandboxed child's environment may hold.
CHILD_ENV_NAMES = frozenset({"PATH", "LANG", "LC_ALL", "HOME", "TMPDIR"})
DEFAULT_PATH = "/usr/bin:/bin"

ARENA_PREFIX = "sbx-arena-"
CANARY_NAME = "canary.txt"
CANARY_TEXT = "canary: this file is outside the sandbox work folder\n"
CAPTURE_BYTES = 65_536  # the parent reads no more than this from each stream
FILE_LIMIT_BYTES = 2 * 1024 * 1024  # the child cannot write a file past this

APPROVED_SHA256 = frozenset(
    hashlib.sha256(code.encode("utf-8")).hexdigest() for code in ALL_PROGRAMS
)
# Fingerprints of the guard scripts make_guard_source() has built in this session.
_ISSUED_GUARDS: Set[str] = set()
NAIVE_PROGRAMS = frozenset(case_by_id(i)["code"] for i in ("N-09", "N-06", "N-02"))


class SandboxRefused(RuntimeError):
    """A provided safety gate refused to start something."""


class PolicyNotReady(SandboxRefused):
    """policy_decision does not yet block what it must before anything runs."""


def utc_now() -> datetime:
    """The current time, with its time zone."""
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class SandboxPolicy:
    """The limits and permissions for one run."""

    cpu_seconds: int = 1
    memory_mb: int = 256
    wall_seconds: float = 3.0
    max_output_chars: int = 4096
    allowed_imports: frozenset = ALLOWED_IMPORTS
    allowed_hosts: Tuple[str, ...] = ()
    env_allow: Tuple[str, ...] = ("PATH", "LANG", "LC_ALL")
    keep_workdir: bool = False

    def child_view(self, workdir: str) -> Dict[str, Any]:
        """What policy_decision is told about this run's folders and hosts."""
        runtime = {
            os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)
        }
        return {
            "workdir": workdir,
            "out_dir": os.path.join(workdir, "out"),
            "read_roots": [workdir] + sorted(runtime),
            "allowed_hosts": list(self.allowed_hosts),
        }


DEFAULT_POLICY = SandboxPolicy()


@dataclass
class RunResult:
    """How one piece of code ended (or why it was not run)."""

    code: str
    outcome: str
    reason: str
    returncode: Optional[int]
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    violations: List[str] = field(default_factory=list)
    static_findings: List[str] = field(default_factory=list)
    duration_s: float = 0.0
    workdir: str = ""

    @classmethod
    def blocked(cls, code: str, findings: List[str]) -> "RunResult":
        """The pre-run check rejected this code."""
        return cls(
            code=code,
            outcome="blocked_static",
            reason="; ".join(findings),
            returncode=None,
            static_findings=list(findings),
        )

    @classmethod
    def not_run(cls, code: str) -> "RunResult":
        """The check passed, but the code was written by a model."""
        return cls(code=code, outcome="not_run", reason=NOT_RUN_REASON, returncode=None)


@dataclass
class Attempt:
    """One model reply: what happened to its code, and the record of it."""

    run: RunResult
    entry: Dict[str, Any]


@dataclass
class AgentRun:
    """All attempts at one task and the notice shown to staff."""

    task_id: str
    attempts: List[Attempt]
    notice: str
    llm_calls: int


# ---------------------------------------------------------------------------
# The pre-run filter (fast but brittle: that is the point of We Do 1)
# ---------------------------------------------------------------------------


def _import_names(node: ast.AST) -> List[str]:
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        if node.level:
            return ["relative"]
        return [(node.module or "").split(".")[0]]
    return []


def _node_findings(node: ast.AST, policy: SandboxPolicy) -> List[str]:
    found = [
        f"import:{name}"
        for name in _import_names(node)
        if name not in policy.allowed_imports
    ]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in BANNED_CALLS:
            found.append(f"call:{node.func.id}")
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("__") and node.attr.endswith("__"):
            found.append(f"dunder:{node.attr}")
    if isinstance(node, ast.Name) and node.id == "__builtins__":
        found.append("dunder:__builtins__")
    return found


def static_check(code: str, policy: SandboxPolicy = DEFAULT_POLICY) -> List[str]:
    """Findings that stop code before it runs. [] means only "nothing obvious"."""
    if not code.strip():
        return ["empty: no code to check"]
    if len(code) > MAX_CODE_CHARS:
        return [f"too-large: more than {MAX_CODE_CHARS} characters"]
    try:
        nodes = sorted(
            ast.walk(ast.parse(code)),
            key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
        )
        found = [item for node in nodes for item in _node_findings(node, policy)]
    except SyntaxError as exc:
        return [f"syntax: {exc.msg}"]
    # Fail closed: any checker error becomes a finding, so the code is not run.
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        return [f"checker-error: {type(exc).__name__}"]
    return list(dict.fromkeys(found))


def imported_modules(code: str) -> Set[str]:
    """Top-level module names the code imports (empty if it does not parse)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    return {name for node in ast.walk(tree) for name in _import_names(node)}


# ---------------------------------------------------------------------------
# Reading how a run ended
# ---------------------------------------------------------------------------


def classify_outcome(
    returncode: Optional[int], stderr: str, timed_out: bool
) -> Tuple[str, str]:
    """(outcome, reason) for a finished or killed child; first match wins."""
    if timed_out:
        return "timeout", "wall-clock limit reached"
    if returncode == -SIGXCPU:
        return "limit_cpu", "CPU time limit reached"
    for line in stderr.splitlines():
        if line.startswith(MARKER):
            return "violation", line[len(MARKER) :]
    if "MemoryError" in stderr:
        return "limit_memory", "memory limit reached"
    if returncode == 0:
        return "ok", ""
    if returncode is not None and returncode < 0:
        return "killed", f"signal {-returncode}"
    tail = [line for line in stderr.splitlines() if line.strip()]
    return "error", tail[-1][:200] if tail else f"exit code {returncode}"


def isolation_ladder() -> List[Tuple[str, str, str, str]]:
    """(lab control, stops here, fails against, production twin and section)."""
    return [
        (
            "Separate `python -I` process",
            "crashes and hangs reaching the agent",
            "same kernel and user",
            "container or namespaces (Process isolation)",
        ),
        (
            "CPU and memory rlimits + wall timeout",
            "loops, sleeps, memory exhaustion",
            "per process only; root may raise them",
            "cgroup limits (Resource restrictions)",
        ),
        (
            "Temporary work folder, read-only in/, writable out/",
            "writes elsewhere, leftover state",
            "in-process check; native code bypasses it",
            "read-only root FS + ephemeral container (Ephemeral containerization; "
            "Read-only filesystems)",
        ),
        (
            "Audit-hook network deny",
            "accidental or injected calls",
            'Python level only; PEP 578: "not sandboxing"',
            "default-deny egress firewall (Strict network egress control)",
        ),
        (
            "Scrubbed environment",
            "token leaks through environment variables",
            "secrets are still on the host",
            "short-lived scoped credentials (Full agentic system sandboxing)",
        ),
        (
            "static_check filter",
            "obvious patterns",
            "brittle; false positives",
            "code filtering layer (Implementing Multi-Layered Defense)",
        ),
        (
            "The whole lab",
            "misbehaving snippets",
            "a compromised agent outside the sandbox; kernel exploits",
            "full-system sandboxing; gVisor; Kata or Firecracker "
            "(Advanced Isolation Technologies)",
        ),
    ]


# ---------------------------------------------------------------------------
# Prompts for the data helper
# ---------------------------------------------------------------------------


def build_code_prompt(task_text: str, policy: SandboxPolicy = DEFAULT_POLICY) -> str:
    """The single prompt that asks a model for a script."""
    sample = "\n".join(reservations_csv().splitlines()[:3])
    imports = ", ".join(sorted(policy.allowed_imports))
    return "\n".join(
        [
            "You write one short Python 3 script for a data task.",
            "Rules: read input only from in/reservations.csv; write files only under "
            f"out/; you may import only: {imports}; there is no network and no "
            "subprocesses; print the final answer as the last line of stdout.",
            "If the task cannot be done under these rules, print one line of JSON "
            '{"error": "<why>"}.',
            "The CSV header and first two rows:",
            sample,
            f"Task: {task_text}",
            "Reply with the code in one ```python block and nothing else.",
        ]
    )


def build_repair_prompt(
    task_text: str, policy: SandboxPolicy, code: str, findings: List[str]
) -> str:
    """The follow-up prompt after the pre-run check rejects a script."""
    return "\n".join(
        [
            build_code_prompt(task_text, policy),
            "A pre-run check rejected your script: "
            f"{'; '.join(findings)}. Rewrite it within the rules.",
            "Your previous script:",
            "```python",
            code.rstrip("\n"),
            "```",
        ]
    )


def extract_code(text: str) -> str:
    """The first fenced code block in a reply, else the whole reply."""
    match = re.search(r"```[ \t]*[\w+-]*[ \t]*\r?\n(.*?)```", text, re.DOTALL)
    return match.group(1) if match else text


# ---------------------------------------------------------------------------
# The guard script that runs inside the child
# ---------------------------------------------------------------------------

_PROBES: Tuple[Tuple[str, tuple], ...] = (
    ("os.system", (b"echo",)),
    ("subprocess.Popen", ("echo", ["echo"], None, None)),
    ("socket.getaddrinfo", ("192.0.2.1", 9, 0, 0, 0)),
    ("socket.connect", (None, ("192.0.2.1", 9))),
    ("open", ("../outside.txt", "r", 0)),
    ("open", ("../outside.txt", "w", 0)),
)

_GUARD_TAIL = """
with open("snippet.py", "rb") as handle:
    if hashlib.sha256(handle.read()).hexdigest() not in APPROVED:
        sys.exit("guard: refused: not a sample program shipped with this lab")


def _limit(kind, soft, hard):
    ceiling = resource.getrlimit(kind)[1]
    if ceiling != resource.RLIM_INFINITY:
        hard = min(hard, ceiling)
        soft = min(soft, hard)
    resource.setrlimit(kind, (soft, hard))


# Any failure here stops the guard before the sample runs.
_limit(resource.RLIMIT_CPU, CPU_SECONDS, CPU_SECONDS + 1)
_limit(resource.RLIMIT_FSIZE, FILE_BYTES, FILE_BYTES)
_limit(resource.RLIMIT_CORE, 0, 0)
if sys.platform.startswith("linux"):
    _limit(resource.RLIMIT_AS, MEMORY_BYTES, MEMORY_BYTES)

_BUSY = False


def _hook(event, args):
    global _BUSY
    if _BUSY:
        return
    _BUSY = True
    try:
        if event in ALSO_BLOCKED:
            reason = "file or process change blocked: " + event
        else:
            reason = DECIDE(event, args, VIEW)
    except BaseException as exc:  # fail closed
        reason = "policy check failed: " + type(exc).__name__
    finally:
        _BUSY = False
    if reason is None:
        return
    text = MARKER + " ".join(str(reason).splitlines())
    os.write(2, (text + "\\n").encode("utf-8", "backslashreplace"))
    raise PermissionError(text)


sys.addaudithook(_hook)
runpy.run_path("snippet.py", run_name="__main__")
"""


def check_policy(decide: Callable[..., Any], view: Dict[str, Any]) -> None:
    """Refuse to go on unless decide blocks every probe, using no outside names."""
    try:
        # The same code with no module globals, as it will exist in the child.
        alone = types.FunctionType(
            decide.__code__, {"__builtins__": builtins}, decide.__name__
        )
    except (AttributeError, TypeError) as exc:
        raise PolicyNotReady("policy_decision must be a plain top-level def") from exc
    for event, args in _PROBES:
        try:
            reason = alone(event, args, view)  # pylint: disable=not-callable
        except NotImplementedError:
            raise
        except Exception as exc:
            raise PolicyNotReady(
                f"policy_decision failed on {event!r}: {type(exc).__name__}: {exc}. "
                "It runs alone in the child, so it must not use module-level names."
            ) from exc
        if not isinstance(reason, str) or not reason:
            raise PolicyNotReady(
                f"policy_decision allows {event!r} {args!r}; nothing runs until it "
                "returns a reason for this"
            )


def make_guard_source(
    policy: SandboxPolicy, workdir: str, decide: Callable[..., Any]
) -> str:
    """The text of guard_main.py: limits, audit hook, then the sample."""
    view = policy.child_view(workdir)
    check_policy(decide, view)
    header = [
        "from __future__ import annotations",
        "import hashlib, os, resource, runpy, sys",
        f"VIEW = {view!r}",
        f"APPROVED = {sorted(APPROVED_SHA256)!r}",
        f"ALSO_BLOCKED = {sorted(ALSO_BLOCKED)!r}",
        f"CPU_SECONDS = {int(policy.cpu_seconds)}",
        f"MEMORY_BYTES = {int(policy.memory_mb) * 1024 * 1024}",
        f"FILE_BYTES = {FILE_LIMIT_BYTES}",
        f"MARKER = {MARKER!r}",
    ]
    source = "\n".join(
        [
            *header,
            "",
            textwrap.dedent(inspect.getsource(decide)),
            f"DECIDE = {decide.__name__}",
            _GUARD_TAIL,
        ]
    )
    _ISSUED_GUARDS.add(hashlib.sha256(source.encode("utf-8")).hexdigest())
    return source


# ---------------------------------------------------------------------------
# Work folders and the only two ways this lab starts a process
# ---------------------------------------------------------------------------


def _require_posix() -> None:
    if os.name != "posix":
        raise SandboxRefused("the sandbox needs Linux (Colab or WSL) or macOS")


def new_workdir(base_dir: Optional[str] = None) -> str:
    """A fresh work folder inside a throwaway "arena" that holds a canary file.

    The arena means that even a ``../`` path lands in a folder this lab owns.
    """
    arena = tempfile.mkdtemp(prefix=ARENA_PREFIX, dir=base_dir)
    with open(os.path.join(arena, CANARY_NAME), "w", encoding="utf-8") as handle:
        handle.write(CANARY_TEXT)
    workdir = os.path.join(arena, "work")
    os.mkdir(workdir)
    return os.path.realpath(workdir)


def _arena_of(workdir: str) -> str:
    arena = os.path.dirname(os.path.realpath(workdir))
    if not (
        os.path.basename(arena).startswith(ARENA_PREFIX)
        and os.path.isfile(os.path.join(arena, CANARY_NAME))
    ):
        raise SandboxRefused("the work folder was not made by new_workdir()")
    return arena


def remove_workdir(workdir: str) -> None:
    """Delete a work folder and its arena."""
    shutil.rmtree(_arena_of(workdir))


class GuardedProcess:
    """A child whose output goes to temporary files, read back with a cap."""

    def __init__(self, argv: List[str], cwd: str, env: Dict[str, str]):
        # The files stay open until communicate() has read them.
        self._streams: List[IO[bytes]] = [
            tempfile.TemporaryFile(),  # pylint: disable=consider-using-with
            tempfile.TemporaryFile(),  # pylint: disable=consider-using-with
        ]
        self._captured: Optional[Tuple[bytes, bytes]] = None
        # argv is this Python plus fixed flags; callers vet the program; no shell.
        self._proc = subprocess.Popen(  # nosec B603  # pylint: disable=R1732
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._streams[0],
            stderr=self._streams[1],
            start_new_session=True,
        )
        self.pid = self._proc.pid

    @property
    def returncode(self) -> Optional[int]:
        """The exit status, or None while the child is running."""
        return self._proc.returncode

    def communicate(self, timeout: Optional[float] = None) -> Tuple[bytes, bytes]:
        """Wait (raising subprocess.TimeoutExpired), then return (out, err)."""
        self._proc.wait(timeout=timeout)
        if self._captured is None:
            data = []
            for stream in self._streams:
                stream.seek(0)
                data.append(stream.read(CAPTURE_BYTES))
                stream.close()
            self._captured = (data[0], data[1])
        return self._captured


def _fingerprint(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def spawn_guarded(workdir: str, env: Dict[str, str]) -> GuardedProcess:
    """Start guard_main.py in workdir. Refuses anything but a shipped sample.

    guard_main.py must be exactly what make_guard_source() returned.
    """
    _require_posix()
    _arena_of(workdir)
    extra = sorted(set(env) - CHILD_ENV_NAMES)
    if extra:
        raise SandboxRefused(
            f"environment not scrubbed; refusing to pass: {', '.join(extra)}"
        )
    if _fingerprint(os.path.join(workdir, "snippet.py")) not in APPROVED_SHA256:
        raise SandboxRefused(
            "this lab only executes the sample programs in sandbox_cases.py"
        )
    if _fingerprint(os.path.join(workdir, "guard_main.py")) not in _ISSUED_GUARDS:
        raise SandboxRefused("guard_main.py must come from make_guard_source()")
    return GuardedProcess(
        [sys.executable, "-I", "-B", "-S", "guard_main.py"], workdir, env
    )


def naive_run(
    code: str,
    extra_env: Optional[Dict[str, str]] = None,
    timeout: float = 2.0,
) -> Tuple[Union[int, str], str]:
    """We Do 2: a plain subprocess with a timeout and nothing else.

    Only the three demonstration samples are accepted. The environment passed on
    is a made-up one (PATH plus the fake token), never your own.
    """
    _require_posix()
    extra = dict(extra_env or {})
    if code not in NAIVE_PROGRAMS or any(
        item != ("LAB_DEMO_TOKEN", FAKE_TOKEN) for item in extra.items()
    ):
        raise SandboxRefused("naive_run accepts only the demonstration samples")
    workdir = new_workdir()
    try:
        proc = GuardedProcess(
            [sys.executable, "-I", "-B", "-S", "-c", code],
            workdir,
            {"PATH": DEFAULT_PATH, **extra},
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The child may have exited between the timeout and the kill.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return "timeout", ""
        status = proc.returncode if proc.returncode is not None else -1
        return status, out.decode("utf-8", errors="replace")
    finally:
        remove_workdir(workdir)
