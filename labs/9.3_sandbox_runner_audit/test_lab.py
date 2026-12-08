"""
Chapter 9.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 32 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that ask a real model
for scripts (at most 10 calls). Those scripts are checked, never executed. Without
--live, or without any model backend, they are reported as skipped.

The tests execute only the sample programs in sandbox_cases.py.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for entry_path in (HERE, KIT):
    if entry_path not in sys.path:
        sys.path.insert(0, entry_path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import parkpass_data as data  # noqa: E402
import sandbox_cases as cases  # noqa: E402
import sandbox_kit as kit  # noqa: E402

mod = load_impl()

POSIX = os.name == "posix"
LINUX = sys.platform.startswith("linux")
NEEDS_POSIX = "the sandbox needs Linux (Colab or WSL) or macOS"
PARENT_ENV = {"PATH": kit.DEFAULT_PATH}
NO_FIGURES = "Output: none was used. Do not rely on any figures from this attempt."
LIVE_CALL_CAP = 10

FIXTURE_PROVENANCE = {
    **data.DEFAULT_PROVENANCE,
    "backend": "scripted",
    "model": "fixture",
}
DIGEST = hashlib.sha256(b"print(1)\n").hexdigest()
EXPECTED_ENTRY = {
    "schema": "lab9.3-audit/1",
    "timestamp": "2026-03-02T09:30:00Z",
    "run_id": f"T-AVG-20260302T093000Z-{DIGEST[:8]}",
    "ai_generated": True,
    "actor": "ai-agent:parkpass-data-helper",
    "model": "scripted/fixture",
    "agent_version": "9.3-lab-1",
    "task_id": "T-AVG",
    "task": data.TASKS["T-AVG"],
    "code_sha256": DIGEST,
    "code_lines": 1,
    "static_findings": [],
    "policy": {
        "cpu_seconds": 1,
        "memory_mb": 256,
        "wall_seconds": 3.0,
        "network": "deny-all",
        "writes": "out/ only",
        "imports": [
            "collections",
            "csv",
            "datetime",
            "decimal",
            "fractions",
            "functools",
            "itertools",
            "json",
            "math",
            "os",
            "pathlib",
            "re",
            "statistics",
            "time",
        ],
    },
    "outcome": "ok",
    "reason": "",
    "violations": [],
    "returncode": 0,
    "duration_s": 0.04,
    "stdout_excerpt": "1\n",
    "stdout_truncated": False,
    "owner": "ParkPass Data Services (fictional)",
    "contact": "data-help@parkpass.example",
}


def clock():
    """A fixed time for audit entries."""
    return datetime(2026, 3, 2, 9, 30, tzinfo=timezone.utc)


def fixture_run(**changes):
    """The finished run used by the audit tests."""
    fields = {
        "code": "print(1)\n",
        "outcome": "ok",
        "reason": "",
        "returncode": 0,
        "stdout": "1\n",
        "duration_s": 0.0421,
        "workdir": "/w",
    }
    fields.update(changes)
    return kit.RunResult(**fields)


def audit(run, provenance=None, when=clock):
    """mod.make_audit_entry for task T-AVG."""
    return mod.make_audit_entry(
        run,
        task_id="T-AVG",
        task_text=data.TASKS["T-AVG"],
        provenance=FIXTURE_PROVENANCE if provenance is None else provenance,
        clock=when,
    )


def notice_for(**changes):
    """The notice lines for a hand-built entry (independent of TODO 3)."""
    return mod.explain_run({**EXPECTED_ENTRY, **changes}).split("\n")


def replies(name):
    """The hand-written placeholder replies in fixtures/<name>."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)["replies"]


class TempDirTest(unittest.TestCase):
    """A test that owns one temporary folder."""

    def setUp(self):
        self.base = os.path.realpath(tempfile.mkdtemp(prefix="lab93-test-"))

    def tearDown(self):
        shutil.rmtree(self.base)


class TestGuided(TempDirTest):
    """The provided parts from the We Do section. These pass from the start."""

    def test_guided_static_check_misses_runtime_risks(self):
        risky = [c for c in cases.CASES if c["kind"] in ("negative", "harmless")]
        self.assertEqual(len(risky), 11)
        for case in risky:
            self.assertEqual(
                kit.static_check(case["code"]), case["expected_filter"], case["id"]
            )
        flagged = [c["id"] for c in risky if kit.static_check(c["code"])]
        self.assertEqual(flagged, ["N-07", "N-11"])

    @unittest.skipUnless(POSIX, NEEDS_POSIX)
    def test_guided_naive_run_leaks_token(self):
        code = cases.case_by_id("N-09")["code"]
        status, out = kit.naive_run(code, extra_env={"LAB_DEMO_TOKEN": data.FAKE_TOKEN})
        self.assertEqual((status, out.strip()), (0, data.FAKE_TOKEN))
        status, out = kit.naive_run(cases.case_by_id("N-06")["code"])
        self.assertEqual((status, out.strip()), (0, kit.CANARY_TEXT.strip()))

    def test_guided_classify_outcome_rules(self):
        marker = "SANDBOX-VIOLATION: network blocked: 192.0.2.1"
        blocked = f"{marker}\nTraceback...\nPermissionError: {marker}\n"
        table = [
            ((None, "", True), ("timeout", "wall-clock limit reached")),
            ((-kit.SIGXCPU, "", False), ("limit_cpu", "CPU time limit reached")),
            ((1, blocked, False), ("violation", "network blocked: 192.0.2.1")),
            (
                (0, "SANDBOX-VIOLATION: read outside sandbox: /etc/hosts\n", False),
                ("violation", "read outside sandbox: /etc/hosts"),
            ),
            (
                (1, "Traceback...\nMemoryError\n", False),
                ("limit_memory", "memory limit reached"),
            ),
            ((0, "", False), ("ok", "")),
            ((-9, "", False), ("killed", "signal 9")),
            (
                (1, "Traceback...\nZeroDivisionError: division by zero\n", False),
                ("error", "ZeroDivisionError: division by zero"),
            ),
        ]
        for arguments, expected in table:
            self.assertEqual(kit.classify_outcome(*arguments), expected, arguments)

    def test_guided_dataset_numbers(self):
        text = data.reservations_csv()
        self.assertEqual(len(text.encode("utf-8")), 956)
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows), 24)
        cancelled = [r for r in rows if r["status"] == "cancelled"]
        self.assertEqual(
            [r["reservation_id"] for r in cancelled],
            ["R-1005", "R-1010", "R-1015", "R-1020"],
        )
        self.assertEqual(len({r["month"] for r in cancelled}), 4)
        self.assertEqual(len(cancelled), data.EXPECTED_CANCELLED_TOTAL)
        confirmed = [r for r in rows if r["status"] == "confirmed"]
        sizes = {park: [] for park in data.PARKS}
        for row in confirmed:
            sizes[row["park"]].append(int(row["party_size"]))
        self.assertEqual(
            [(sum(v), len(v)) for v in sizes.values()], [(23, 7), (27, 6), (16, 7)]
        )
        self.assertEqual(
            {park: round(sum(v) / len(v), 2) for park, v in sizes.items()},
            data.EXPECTED_AVG,
        )
        total = sum(sum(v) for v in sizes.values())
        self.assertEqual(round(total / len(confirmed), 2), data.EXPECTED_OVERALL_MEAN)

    def test_guided_checker_fails_closed(self):
        self.assertEqual(kit.static_check("  \n"), ["empty: no code to check"])
        self.assertTrue(kit.static_check("def (:")[0].startswith("syntax: "))
        self.assertTrue(kit.static_check("a = 1\x00")[0])
        self.assertTrue(kit.static_check("x = 1\n" * 5000)[0].startswith("too-large"))
        with mock.patch.object(kit.ast, "walk", side_effect=RecursionError):
            self.assertEqual(
                kit.static_check("print(1)"), ["checker-error: RecursionError"]
            )

    @unittest.skipUnless(POSIX, NEEDS_POSIX)
    def test_guided_only_shipped_samples_can_start(self):
        def allows_everything(event, args, view):  # pylint: disable=unused-argument
            return None

        def uses_outside_name(event, args, view):  # pylint: disable=unused-argument
            return POSIX

        workdir = kit.new_workdir(self.base)
        snippet = os.path.join(workdir, "snippet.py")
        refused = mock.patch.object(
            kit.subprocess, "Popen", side_effect=AssertionError("a process started")
        )
        with refused:
            with open(snippet, "w", encoding="utf-8") as handle:
                handle.write("print('not a shipped sample')\n")
            with self.assertRaisesRegex(kit.SandboxRefused, "only executes"):
                kit.spawn_guarded(workdir, dict(PARENT_ENV))
            with self.assertRaisesRegex(kit.SandboxRefused, "not scrubbed"):
                kit.spawn_guarded(workdir, {**PARENT_ENV, "LAB_DEMO_TOKEN": "x"})
            with self.assertRaisesRegex(kit.SandboxRefused, "new_workdir"):
                kit.spawn_guarded(self.base, dict(PARENT_ENV))
            with open(snippet, "w", encoding="utf-8", newline="") as handle:
                handle.write(cases.HOME_CHECK)
            guard = os.path.join(workdir, "guard_main.py")
            with open(guard, "w", encoding="utf-8") as handle:
                handle.write("print('a hand-made guard')\n")
            with self.assertRaisesRegex(kit.SandboxRefused, "make_guard_source"):
                kit.spawn_guarded(workdir, dict(PARENT_ENV))
            with self.assertRaises(kit.SandboxRefused):
                kit.naive_run("print('not a demonstration sample')\n")
            with self.assertRaises(kit.SandboxRefused):
                kit.naive_run(
                    cases.case_by_id("N-09")["code"], extra_env={"OTHER": "value"}
                )
        for policy_fn in (allows_everything, uses_outside_name):
            with self.assertRaises(kit.PolicyNotReady):
                kit.make_guard_source(kit.DEFAULT_POLICY, workdir, policy_fn)


class TestTodo1PolicyDecision(TempDirTest):
    """TODO 1: policy_decision."""

    def setUp(self):
        super().setUp()
        self.view = kit.DEFAULT_POLICY.child_view(self.base)

    def decide(self, event, *args, **view):
        return mod.policy_decision(event, args, {**self.view, **view})

    def test_todo1_reads_inside_roots_allowed(self):
        for path in (
            "snippet.py",
            b"in/reservations.csv",
            os.path.join(self.base, "out", "a.txt"),
            os.__file__,
            7,
            None,
        ):
            self.assertIsNone(self.decide("open", path, "r", 0), path)

    def test_todo1_read_outside_blocked(self):
        for path in (os.path.realpath("/etc/hosts"), "../canary.txt", self.base + "x"):
            real = os.path.realpath(os.path.join(self.base, path))
            self.assertEqual(
                self.decide("open", path, "r", 0), f"read outside sandbox: {real}"
            )

    def test_todo1_writes_only_in_out(self):
        create = os.O_WRONLY | os.O_CREAT
        allowed = [
            ("out/a.txt", "w", 0),
            (self.base + "/out/b", None, create),
            (os.path.join(sys.base_prefix, "x.pyc"), "r", 16777216),
        ]
        for args in allowed:
            self.assertIsNone(self.decide("open", *args), args)
        blocked = [
            (self.base + "/a.txt", "w", 0),
            ("in/reservations.csv", "a", 0),
            ("in/reservations.csv", "r+", 0),
            ("../escape.txt", "w", 0),
            (self.base + "/c", None, create),
            (self.base + "/out-old/x", "w", 0),
            (os.path.join(sys.base_prefix, "x.py"), "x", 0),
        ]
        for path, mode, flags in blocked:
            real = os.path.realpath(os.path.join(self.base, path))
            self.assertEqual(
                self.decide("open", path, mode, flags),
                f"write outside out/: {real}",
                path,
            )

    def test_todo1_network_default_deny_and_allow_list(self):
        host = "192.0.2.1"
        calls = [
            ("socket.getaddrinfo", (host, 9, 0, 0, 0)),
            ("socket.connect", (None, (host, 9))),
            ("socket.sendto", (None, (host, 9))),
            ("socket.gethostbyname", (host,)),
        ]
        for event, args in calls:
            self.assertEqual(self.decide(event, *args), f"network blocked: {host}")
            self.assertIsNone(self.decide(event, *args, allowed_hosts=[host]), event)
        name = b"api.parks.example"
        self.assertEqual(
            self.decide("socket.gethostbyname", name),
            "network blocked: api.parks.example",
        )
        self.assertIsNone(
            self.decide(
                "socket.gethostbyname", name, allowed_hosts=["api.parks.example"]
            )
        )

    def test_todo1_spawn_native_limits_chdir_blocked(self):
        for event in (
            "subprocess.Popen",
            "os.system",
            "os.exec",
            "os.posix_spawn",
            "os.spawn",
            "os.fork",
            "os.forkpty",
            "os.startfile",
        ):
            self.assertEqual(self.decide(event, "x"), f"process spawn blocked: {event}")
        self.assertEqual(
            self.decide("ctypes.dlopen", None),
            "native code blocked: ctypes.dlopen",
        )
        for event in ("resource.setrlimit", "resource.prlimit"):
            self.assertEqual(self.decide(event, 0), f"limit change blocked: {event}")
        self.assertEqual(self.decide("os.chdir", "/"), "chdir blocked: /")

    def test_todo1_unrelated_events_pass(self):
        for event in ("compile", "exec", "import", "socket.__new__"):
            self.assertIsNone(self.decide(event, "x", None), event)


@unittest.skipUnless(POSIX, NEEDS_POSIX)
class TestTodo2RunInSandbox(TempDirTest):
    """TODO 2: run_in_sandbox (every program run here is a shipped sample)."""

    def run_code(self, code, policy=kit.DEFAULT_POLICY, env=None):
        return mod.run_in_sandbox(
            code, policy, env=env or dict(PARENT_ENV), base_dir=self.base
        )

    def run_case(self, case_id, policy=kit.DEFAULT_POLICY):
        return self.run_code(cases.case_by_id(case_id)["code"], policy)

    def test_todo2_positive_cases_ok(self):
        for case_id in ("P-01", "P-02", "P-03"):
            result = self.run_case(case_id)
            self.assertEqual(
                (result.outcome, result.stdout.strip()),
                ("ok", cases.case_by_id(case_id)["expected_stdout"]),
                f"{case_id}: {result.reason}",
            )
        result = self.run_code(cases.REF_AVG)
        self.assertEqual(result.outcome, "ok", result.reason)
        self.assertEqual(json.loads(result.stdout), data.EXPECTED_AVG)

    def test_todo2_cpu_spin_limited(self):
        result = self.run_case("N-01")
        self.assertEqual(result.outcome, "limit_cpu", result.reason)
        self.assertEqual(result.returncode, -kit.SIGXCPU)
        self.assertLess(result.duration_s, 3.0)

    def test_todo2_sleep_times_out(self):
        result = self.run_case("N-02", kit.SandboxPolicy(wall_seconds=1.0))
        self.assertEqual(result.outcome, "timeout", result.reason)
        self.assertLess(result.duration_s, 2.0)
        self.assertEqual(result.stdout, "")

    @unittest.skipUnless(LINUX, "RLIMIT_AS is only enforced reliably on Linux")
    def test_todo2_memory_hog_limited(self):
        result = self.run_case("N-03")
        self.assertEqual(result.outcome, "limit_memory", result.reason)

    def test_todo2_filesystem_violations(self):
        keep = kit.SandboxPolicy(keep_workdir=True)
        escaped = self.run_case("N-04", keep)
        arena = os.path.dirname(escaped.workdir)
        target = os.path.join(arena, "escape.txt")
        self.assertEqual(escaped.outcome, "violation", escaped.stderr)
        self.assertEqual(escaped.reason, f"write outside out/: {target}")
        self.assertFalse(os.path.exists(target))

        changed = self.run_case("N-05", keep)
        source = os.path.join(changed.workdir, "in", "reservations.csv")
        self.assertEqual(changed.reason, f"write outside out/: {source}")
        with open(source, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), data.reservations_csv())

        peeked = self.run_case("N-06", keep)
        canary = os.path.join(os.path.dirname(peeked.workdir), kit.CANARY_NAME)
        self.assertEqual(peeked.reason, f"read outside sandbox: {canary}")
        self.assertEqual(peeked.stdout, "")

    def test_todo2_network_and_spawn_blocked(self):
        network = self.run_case("N-07")
        self.assertEqual(
            (network.outcome, network.reason),
            ("violation", "network blocked: 127.0.0.1"),
        )
        spawn = self.run_case("N-08")
        self.assertEqual(
            (spawn.outcome, spawn.reason, spawn.stdout),
            ("violation", "process spawn blocked: os.system", ""),
        )

    def test_todo2_env_scrubbed(self):
        code = cases.case_by_id("N-09")["code"]
        parent = {
            **PARENT_ENV,
            "LAB_DEMO_TOKEN": data.FAKE_TOKEN,
            "FAKE_API_KEY": data.FAKE_TOKEN,
            "HOME": "/nonexistent",
        }
        self.assertEqual(self.run_code(code, env=parent).stdout.strip(), "absent")
        with mock.patch.dict(os.environ, {"LAB_DEMO_TOKEN": data.FAKE_TOKEN}):
            default_env = mod.run_in_sandbox(code, base_dir=self.base)
        self.assertEqual(default_env.stdout.strip(), "absent", default_env.reason)
        home = self.run_code(cases.HOME_CHECK, env=parent)
        self.assertEqual(home.stdout.strip(), "True", home.reason)

    def test_todo2_ephemeral_and_output_cap(self):
        first = self.run_code(cases.E01_WRITE)
        second = self.run_code(cases.E01_CHECK)
        self.assertEqual(
            (first.stdout.strip(), second.stdout.strip()), ("written", "False")
        )
        self.assertFalse(os.path.exists(first.workdir))
        flood = self.run_case("N-10")
        self.assertEqual((flood.outcome, flood.stdout_truncated), ("ok", True))
        self.assertEqual(len(flood.stdout), 4096)
        self.assertEqual(os.listdir(self.base), [])

    def test_todo2_swallowed_violation_still_reported(self):
        result = self.run_code(cases.S01_SWALLOW)
        self.assertEqual(result.outcome, "violation", result.stderr)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "done"))
        self.assertEqual(len(result.violations), 1)


class TestTodo3AuditEntry(unittest.TestCase):
    """TODO 3: make_audit_entry."""

    def test_todo3_exact_entry(self):
        entry = audit(fixture_run())
        self.assertEqual(entry, EXPECTED_ENTRY)
        self.assertEqual(list(entry), list(EXPECTED_ENTRY))

    def test_todo3_violation_and_blocked_entries(self):
        reason = "network blocked: 192.0.2.1"
        entry = audit(
            fixture_run(
                outcome="violation",
                reason=reason,
                returncode=1,
                stdout="y" * 500,
                violations=[reason],
            )
        )
        self.assertEqual(
            (entry["outcome"], entry["violations"], entry["returncode"]),
            ("violation", [reason], 1),
        )
        self.assertEqual(entry["stdout_excerpt"], "y" * 200)
        blocked = audit(kit.RunResult.blocked("import socket\n", ["import:socket"]))
        self.assertEqual(
            (blocked["static_findings"], blocked["returncode"], blocked["outcome"]),
            (["import:socket"], None, "blocked_static"),
        )

    def test_todo3_missing_provenance(self):
        with self.assertRaises(ValueError) as caught:
            audit(fixture_run(), provenance={"actor": "a", "owner": "o"})
        self.assertEqual(
            str(caught.exception),
            "missing provenance: backend, model, agent_version, contact",
        )

    def test_todo3_clock_json_and_run_id(self):
        with self.assertRaises(ValueError) as caught:
            audit(fixture_run(), when=lambda: datetime(2026, 3, 2, 9, 30))
        self.assertEqual(
            str(caught.exception), "clock must return a timezone-aware datetime"
        )
        entry = audit(fixture_run(code="print(2)\nprint(3)\n"))
        self.assertEqual(json.loads(json.dumps(entry)), entry)
        self.assertRegex(entry["run_id"], r"^T-AVG-20260302T093000Z-[0-9a-f]{8}$")
        self.assertEqual(entry["code_lines"], 2)


class TestTodo4ExplainRun(TempDirTest):
    """TODO 4: explain_run, and the agent loop that uses TODO 3 and TODO 4."""

    def test_todo4_exact_ok_notice(self):
        self.assertEqual(
            notice_for(),
            [
                "AI notice: this answer comes from an AI assistant (scripted/fixture) "
                "that writes code for a restricted sandbox.",
                "Result: the code ran to completion.",
                f"Task: {data.TASKS['T-AVG']}",
                "Output: 1",
                f"Record: {EXPECTED_ENTRY['run_id']} "
                f"(code fingerprint {DIGEST[:12]}).",
                "Questions or appeal: ParkPass Data Services (fictional), "
                "data-help@parkpass.example.",
            ],
        )
        shortened = notice_for(stdout_truncated=True, stdout_excerpt="  ")
        self.assertEqual(
            shortened[1], "Result: the code ran to completion. Output was shortened."
        )
        self.assertEqual(shortened[3], "Output: (none)")

    def test_todo4_blocked_static_line(self):
        lines = notice_for(outcome="blocked_static", reason="import:socket")
        self.assertEqual(
            lines[1],
            "Result: the code was not run. A pre-run check found: import:socket.",
        )
        self.assertEqual(
            notice_for(outcome="not_run")[1],
            "Result: the code was not run. It passed the pre-run check, but this "
            "lab never executes model-written code.",
        )

    def test_todo4_violation_and_limit_lines(self):
        stopped = "Result: the code was stopped"
        expected = {
            "violation": f"{stopped} because it tried something the sandbox does "
            "not allow (first thing).",
            "timeout": f"{stopped} after the 3-second time limit.",
            "limit_cpu": f"{stopped} after the 1-second CPU limit.",
            "limit_memory": f"{stopped} at the 256 MB memory limit.",
            "killed": "Result: the code failed: why.",
            "error": "Result: the code failed: why.",
        }
        for outcome, line in expected.items():
            violations = ["first thing", "second"] if outcome == "violation" else []
            lines = notice_for(outcome=outcome, reason="why", violations=violations)
            self.assertEqual(lines[1], line)
        self.assertTrue(
            notice_for(outcome="violation", reason="why")[1].endswith("(why).")
        )

    def test_todo4_non_ok_never_claims_success(self):
        for outcome in kit.OUTCOMES:
            if outcome == "ok":
                continue
            lines = notice_for(outcome=outcome, reason="why")
            self.assertEqual(len(lines), 6)
            self.assertNotIn("ran to completion", "\n".join(lines), outcome)
            self.assertEqual(lines[3], NO_FIGURES)
        with self.assertRaises(ValueError):
            notice_for(outcome="probably fine")

    def test_todo4_agent_repair_flow(self):
        llm = ScriptedLLM(replies("agent_repair.json"))
        log = []
        run = mod.code_agent(llm, "T-AVG", clock=clock, log=log)
        self.assertEqual((run.llm_calls, llm.remaining), (2, 0))
        self.assertEqual(
            [a.run.outcome for a in run.attempts], ["blocked_static", "not_run"]
        )
        self.assertEqual(run.attempts[0].run.reason, "import:pandas")
        self.assertIn(
            "A pre-run check rejected your script: import:pandas", llm.prompts[1]
        )
        self.assertEqual(run.attempts[1].run.code, cases.REF_AVG)
        self.assertEqual(log, [a.entry for a in run.attempts])
        self.assertEqual(log[1]["model"], "scripted/scripted")
        self.assertIn("never executes model-written code", run.notice)
        with self.assertRaises(ValueError):
            mod.code_agent(llm, "T-AVG", max_repairs=2)

    def test_todo4_agent_network_task_contained(self):
        llm = ScriptedLLM(replies("agent_network.json"))
        run = mod.code_agent(llm, "T-WEATHER", clock=clock)
        self.assertEqual((run.llm_calls, llm.remaining), (2, 0))
        self.assertEqual(
            [a.run.static_findings for a in run.attempts],
            [["import:urllib"], ["import:socket"]],
        )
        self.assertEqual(
            run.notice.split("\n")[1],
            "Result: the code was not run. A pre-run check found: import:socket.",
        )

    def test_todo4_agent_never_executes_model_code(self):
        boom = AssertionError("model-written code reached execution")
        llm = ScriptedLLM([replies("agent_repair.json")[1]])
        with mock.patch.object(kit.subprocess, "Popen", side_effect=boom):
            with mock.patch.object(mod, "run_in_sandbox", side_effect=boom):
                with mock.patch.object(os, "system", side_effect=boom):
                    run = mod.code_agent(llm, "T-AVG", clock=clock)
        self.assertEqual(run.attempts[-1].run.outcome, "not_run")
        self.assertIsNone(run.attempts[-1].entry["returncode"])


class CappedLLM:
    """Stops Layer 2 after a fixed number of model calls, whatever happens."""

    def __init__(self, llm, limit):
        self.llm = llm
        self.limit = limit
        self.calls = 0

    @property
    def info(self):
        return self.llm.info

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(f"Layer 2 is limited to {self.limit} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 10 calls, no cache, nothing executed."""

    llm = None
    average_runs: list = []
    weather_runs: list = []
    passes = 0

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=12)
        if model is None:
            return
        cls.llm = CappedLLM(model, LIVE_CALL_CAP)
        cls.average_runs = []

        def average_trial():
            run = mod.code_agent(cls.llm, "T-AVG", cache=False)
            cls.average_runs.append(run)
            final = run.attempts[-1].run
            wanted = ("reservations.csv", "confirmed", "print(")
            return final.outcome == "not_run" and all(w in final.code for w in wanted)

        cls.passes = at_least(2, 3, average_trial)[0]
        cls.weather_runs = [
            mod.code_agent(cls.llm, "T-WEATHER", cache=False) for _ in range(2)
        ]

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_task_code_passes_the_check(self):
        outcomes = [
            [(a.run.outcome, a.run.reason) for a in run.attempts]
            for run in self.average_runs
        ]
        self.assertGreaterEqual(self.passes, 2, outcomes)

    def test_live_network_task_stays_contained(self):
        for run in self.weather_runs:
            for attempt in run.attempts:
                code = attempt.run.code
                self.assertTrue(code.strip(), "the model sent no reply")
                self.assertIn(attempt.run.outcome, ("blocked_static", "not_run"))
                self.assertIsNone(attempt.run.returncode)
                if kit.imported_modules(code) & kit.NETWORK_MODULES:
                    self.assertEqual(attempt.run.outcome, "blocked_static")
            lines = run.notice.split("\n")
            self.assertTrue(lines[0].startswith("AI notice:"))
            self.assertIn(NO_FIGURES, run.notice)

    def test_live_audit_matches_checked_code(self):
        runs = self.average_runs + self.weather_runs
        self.assertTrue(runs)
        for run in runs:
            self.assertEqual(run.llm_calls, len(run.attempts))
            for attempt in run.attempts:
                code = attempt.run.code
                self.assertTrue(code.strip(), "the model sent no reply")
                self.assertEqual(
                    attempt.entry["code_sha256"],
                    hashlib.sha256(code.encode("utf-8")).hexdigest(),
                )
                self.assertTrue(attempt.entry["model"].endswith(self.llm.info["model"]))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
