---
title: "Build a Sandboxed Runner for Agent-Written Code and Log Every Run Transparently"
chapter: "9.3"
knowledge_items:
  - "9.3: containment versus filtering: sandboxing assumes imperfect detection; code filtering is a fast but brittle first layer"
  - "9.3: process isolation, resource restrictions (CPU, memory), filesystem virtualization (writes only to designated directories), and default-deny network isolation layered for defense in depth"
  - "9.3: individual code-snippet sandboxing with ephemeral execution and secrets kept out of the sandbox environment"
  - "9.3: capability testing with positive and negative tests that confirm dangerous operations fail and legitimate ones succeed"
  - "9.3: isolation strength (shared-kernel containers, gVisor syscall interception, Kata/Firecracker microVMs) and why a same-kernel sandbox is not production isolation"
  - "9.3: multi-layered transparency: AI disclosure, outcome explanation, audit trail with provenance and version, and accountability (owner and appeal path)"
prerequisites:
  - "Chapter 9.3 read first; 9.1 and 9.2 helpful, not required"
  - "Comfortable reading Python functions, dicts, and subprocess basics"
  - "A Google account for Colab (no API key needed); locally, Linux or WSL with Python 3.10+ for the full suite (macOS skips one case; native Windows skips the sandbox tests)"
learning_objectives:
  - "Write a runtime policy that limits writes to out/ and reads to the work directory and Python runtime, denies network by default, and blocks process spawning, native loading, chdir, and limit changes"
  - "Run a script in a separate, ephemeral, CPU- and memory-limited process with a scrubbed environment and a wall-clock timeout, and report how each run ended"
  - "Use a capability test matrix to show that legitimate snippets succeed, misbehaving snippets are contained, and a pre-run filter alone misses most of them"
  - "Produce an audit entry and a plain-language user notice (AI disclosure, outcome, record ID, owner and appeal contact) for every attempt, including ones that never ran"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
---

# Lab 9.3: Sandboxed Runner with an Audit Trail

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.3_sandbox_runner_audit/lab.ipynb)

> **This is a teaching model, NOT a security boundary. Never use it to run
> untrusted code for real.** A standard-library subprocess sandbox shares your
> machine, kernel, and user account. A Python audit hook can be bypassed by
> native code, by some low-level calls, and by Python introspection (PEP 578:
> "This is not sandboxing"). Production systems use containers or microVMs; see
> the isolation ladder in We Do 3.
>
> **What this lab executes:** only the short, hand-written sample programs in
> `sandbox_cases.py`. Provided code refuses to start anything else. **Code that a
> model writes is checked and logged, never run.**

> **Synthetic data only.** Every park, reservation, office, and token in this lab
> is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a runtime policy: scripts write only to `out/`, read only their own
   folder and Python itself, get no network by default, and cannot start
   processes, load native code, change folder, or change their limits.
2. Run a script in a separate, short-lived, limited process with a clean
   environment and a time limit, and report how the run ended.
3. Use a test matrix to show that good scripts work, misbehaving ones are
   contained, and a pre-run filter alone misses most of them.
4. Produce an audit record and a plain-language notice for every attempt: that AI
   wrote it, what happened, a record ID, and who answers for it.

## Scenario

You support the analytics desk at *ParkPass*, a fictional state parks reservation
office. Staff ask an AI "data helper" questions, and it writes a short Python
script to answer them. In the pilot, scripts ran directly on the analysts'
notebook server: one looped for an hour, another printed an environment variable
holding a service token. Before more staff get the helper, you must show how
scripts would be contained, and every attempt must leave an audit record and a
readable notice. Get it wrong and one bad or prompt-injected script can read
files, leak secrets, or reach the internet in the office's name.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`; if it reports SKIP, all graded work still runs. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:**

```bash
cd labs/9.3_sandbox_runner_audit
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

A model backend is optional (see `labs/_kit/README.md`).

**Platforms.** Colab, Linux, and WSL run everything. macOS skips the memory case,
because its address-space limit is not reliable. Native Windows cannot run the
sandbox and skips those tests: use Colab or WSL.

| File | What it holds |
|---|---|
| `starter.py` | Your four TODOs |
| `sandbox_kit.py` | Provided: policy, filter, safety gates, guard script. Read it; don't edit it |
| `sandbox_cases.py` | The only programs that ever execute |
| `sandbox_demo.py` | Provided: report, agent loop, printing |
| `parkpass_data.py` | 24 made-up reservations and three tasks |

## We Do: why a filter and a timeout are not enough

Run each step in the notebook, or in a Python shell started in the lab folder.

**Step 1: the filter's verdicts.** Run `show_filter_verdicts()` from `starter`.
A pre-run filter reads the code of 11 risky samples without running them. It
flags only two, N-07 (the network call) and N-11 (a harmless `eval`). *Why this
matters:* the endless loop, the memory grab, and the file escape all pass, so a
filter cannot be the boundary. The chapter calls this layer "fast but brittle".

**Step 2: a subprocess is not a sandbox.** Run `naive_demo()`. Three samples run
in a plain child process with a temporary folder and a 2-second timeout. One
prints the fake token from its environment, one prints a file outside its folder,
and one is stopped by the timeout. *Why this matters:* a timeout stops hangs, but
secrets and files stay reachable, and so would the network. (The "outside" file
is a canary the lab created, and the environment is a made-up one: your own files
and variables are never touched.)

**Step 3: outcome names and the isolation ladder.** Run
`import sandbox_demo; sandbox_demo.show_outcomes_and_ladder()`. *Why this
matters:* every control you are about to build has a stronger production twin and
a known way to fail. Knowing both is the design skill.

**Step 4: what the assistant writes.** Run `draft_code(llm, "T-AVG")` (1 model
call). It prints the model's script and the filter's verdict, and does not run
the script. *Why this matters:* nobody reviews every script by eye, and this one
came from a source you cannot vouch for.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing,
the TODO tests as `ERROR` with `NotImplementedError: TODO n` (26 on Linux and
Colab, 25 on macOS), and the `TestLive` tests skipped. The errors are your
worklist.

## You Do: four TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. Do them in order.

**TODO 1, `policy_decision(event, args, view)`.** Python raises an *audit event*
before it opens a file, starts a process, or connects. Return `None` to allow the
event, or the exact reason string below to block it. `view` holds `workdir`,
`out_dir`, `read_roots`, and `allowed_hosts`.

The function is copied into the child process by its source code, so it must
stand alone: make `import os` its first statement and use no names defined
elsewhere in the file.

*File events.* For `open`, `args` is `(path, mode, flags)`. Allow it when `path`
is `None` or an `int`. Otherwise resolve it:
`real = os.path.realpath(os.path.join(view["workdir"], os.fsdecode(path)))`.
It is a **write** if `mode` is a string containing any of `w a x +`. Only when
`mode` is `None`, decide from `flags`: any of `os.O_WRONLY`, `os.O_RDWR`,
`os.O_APPEND`, `os.O_CREAT`, `os.O_TRUNC` means write. "Inside" a folder means
equal to it, or starting with the folder plus `os.sep`.

| Event | Block when | Reason |
|---|---|---|
| `open` (write) | `real` is not inside `out_dir` | `write outside out/: {real}` |
| `open` (read) | `real` is inside no entry of `read_roots` | `read outside sandbox: {real}` |
| `socket.getaddrinfo`, `socket.gethostbyname` (host is `args[0]`) | host not in `allowed_hosts` | `network blocked: {host}` |
| `socket.connect`, `socket.sendto` (host is `args[1][0]` if `args[1]` is a tuple, else `str(args[1])`) | host not in `allowed_hosts` | `network blocked: {host}` |
| `subprocess.Popen`, `os.system`, `os.exec`, `os.posix_spawn`, `os.spawn`, `os.fork`, `os.forkpty`, `os.startfile` | always | `process spawn blocked: {event}` |
| `ctypes.dlopen` | always | `native code blocked: ctypes.dlopen` |
| `resource.setrlimit`, `resource.prlimit` | always | `limit change blocked: {event}` |
| `os.chdir` | always | `chdir blocked: {args[0]}` |
| anything else | never | return `None` |

Decode a host given as `bytes` before you compare or print it. The provided guard
also blocks a short list of other events on its own (deleting, renaming, and
linking files, signals, listening sockets): see `ALSO_BLOCKED` in
`sandbox_kit.py`.

**TODO 2, `run_in_sandbox(code, policy, *, inputs, env, base_dir, clock)`.**

1. `workdir = new_workdir(base_dir)`. Inside it, make `in/` and `out/`. Write
   `inputs` (default: `reservations.csv` from `reservations_csv()`) into `in/`,
   `code` into `snippet.py`, and
   `make_guard_source(policy, workdir, policy_decision)` into `guard_main.py`.
   Open each with `encoding="utf-8", newline=""`.
2. Build the child's environment. Start from `env`, or `os.environ` when `env` is
   `None`. Keep only names in `policy.env_allow` that do not match
   `SECRET_NAME_RE`. Default `PATH` to `DEFAULT_PATH`, and set `HOME` and `TMPDIR`
   to `workdir`.
3. `proc = spawn_guarded(workdir, child_env)`. Call
   `proc.communicate(timeout=policy.wall_seconds)`. On
   `subprocess.TimeoutExpired`, kill the whole process group with
   `os.killpg(proc.pid, signal.SIGKILL)`, call `proc.communicate()` again, and
   remember that it timed out. The child may exit just before the kill, so wrap
   the kill in `contextlib.suppress(ProcessLookupError, PermissionError)`. Start
   no process any other way.
4. Decode both outputs as UTF-8 with `errors="replace"`. Cut `stdout` to
   `policy.max_output_chars` and set `stdout_truncated`. `violations` is the text
   after `MARKER` on each stderr line that starts with it, without duplicates, in
   order. Get `outcome` and `reason` from `classify_outcome`. `duration_s` is the
   `clock()` difference rounded to 3 places. Return a `RunResult`.
5. In a `finally` block, call `remove_workdir(workdir)` unless
   `policy.keep_workdir`.

`spawn_guarded` (provided) starts `python -I -B -S guard_main.py` in its own
session, with no standard input and size-capped output files. It refuses any
program that is not a shipped sample, and any environment with extra names.

**TODO 3, `make_audit_entry(run, *, task_id, task_text, provenance, policy,
clock)`.** Return a JSON-serializable dict with exactly these keys, in this order:

| Key | Value |
|---|---|
| `schema` | `"lab9.3-audit/1"` |
| `timestamp` | the `clock()` time in UTC, like `2026-03-02T09:30:00Z` |
| `run_id` | `{task_id}-20260302T093000Z-{first 8 characters of code_sha256}` |
| `ai_generated` | `True` |
| `actor` | from `provenance` |
| `model` | `{backend}/{model}` from `provenance` |
| `agent_version` | from `provenance` |
| `task_id`, `task` | `task_id`, `task_text` |
| `code_sha256` | SHA-256 hex digest of `run.code` encoded as UTF-8 |
| `code_lines` | number of lines in `run.code` |
| `static_findings` | from `run` |
| `policy` | `cpu_seconds`, `memory_mb`, `wall_seconds`, `network` (`"deny-all"` when there are no allowed hosts, else the list), `writes` (`"out/ only"`), `imports` (sorted) |
| `outcome`, `reason`, `violations`, `returncode` | from `run` |
| `duration_s` | `run.duration_s` rounded to 2 places |
| `stdout_excerpt` | first 200 characters of `run.stdout` |
| `stdout_truncated` | from `run` |
| `owner`, `contact` | from `provenance` |

If any key in `REQUIRED_PROVENANCE` is missing, raise
`ValueError("missing provenance: a, b")`, listing them in that tuple's order. If
`clock()` returns a time without a time zone, raise
`ValueError("clock must return a timezone-aware datetime")`.

**TODO 4, `explain_run(entry)`.** Return six lines joined by newlines.

1. `AI notice: this answer comes from an AI assistant ({model}) that writes code for a restricted sandbox.`
2. The result line for the outcome, from the table below. An unknown outcome
   raises `ValueError`.
3. `Task: {task}`
4. For `ok`: `Output: ` plus the stripped `stdout_excerpt`, or `(none)`. For every
   other outcome:
   `Output: none was used. Do not rely on any figures from this attempt.`
5. `Record: {run_id} (code fingerprint {first 12 characters of code_sha256}).`
6. `Questions or appeal: {owner}, {contact}.`

| Outcome | Result line |
|---|---|
| `ok` | `Result: the code ran to completion.` (add ` Output was shortened.` if truncated) |
| `blocked_static` | `Result: the code was not run. A pre-run check found: {reason}.` |
| `not_run` | `Result: the code was not run. It passed the pre-run check, but this lab never executes model-written code.` |
| `violation` | `Result: the code was stopped because it tried something the sandbox does not allow ({first violation, or reason}).` |
| `timeout` | `Result: the code was stopped after the {wall_seconds:g}-second time limit.` |
| `limit_cpu` | `Result: the code was stopped after the {cpu_seconds}-second CPU limit.` |
| `limit_memory` | `Result: the code was stopped at the {memory_mb} MB memory limit.` |
| `killed`, `error` | `Result: the code failed: {reason}.` |

**Then look at what you built.** Run `capability_report()` and `rehearsal()`
(a hand-written script that really runs, with its record and notice). With a
model, run `agent_demo(llm)`: the helper writes scripts for an ordinary task and
for one it cannot do (at most 4 calls). Each script is checked, recorded, and
not run.

### Hint Ladder

**Hint 1 (Gentle):** Assume the script is hostile. For each thing it can do
(read, write, connect, spawn), ask whether it reaches outside its own small
folder. Then ask what must never survive the run, and what must never be inside
it to begin with.

**Hint 2 (Moderate):**
- TODO 1: `os.path.realpath` against the work folder, plus a prefix test that
  respects the path separator.
- TODO 2: `new_workdir`, write files, `spawn_guarded`, `communicate(timeout=)`,
  `os.killpg`, and `remove_workdir` in `finally`.
- TODO 3: `hashlib.sha256` and `strftime`.
- TODO 4: a dict from outcome to sentence.

**Hint 3 (Strong):**
- macOS temporary folders are symlinks, so compare real paths.
- `"/w/out-old"` is not inside `"/w/out"`.
- After killing the group, call `communicate()` again to collect the child.
- A script can catch the `PermissionError`. That is why the guard writes a marker
  line first: count markers even when the return code is 0.
- Skeleton for TODO 2:

```python
workdir = new_workdir(base_dir)
try:
    ...  # folders, files, environment
    proc = spawn_guarded(workdir, child_env)
    timed_out = False
    try:
        out, err = proc.communicate(timeout=policy.wall_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        timed_out = True
    ...  # decode, cap, markers, classify, return
finally:
    if not policy.keep_workdir:
        remove_workdir(workdir)
```

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 35 tests` and `OK (skipped=3)` on Colab
      or Linux, so all 32 Layer 1 tests print `ok` (6 guided, 6 for TODO 1, 9 for
      TODO 2, 4 for TODO 3, 7 for TODO 4), with no edits to `test_lab.py`. On
      macOS it is `OK (skipped=4)`. Native Windows also skips the 11 tests that
      start processes; the rest has not been tried there, so use Colab or WSL.
- [ ] `capability_report()` prints 15 rows, none `FAIL`. On Colab or Linux all are
      `PASS` and the last line is
      `Pre-run filter flagged 2 of 11 risky snippets (1 harmless). Sandbox
      contained 10 of 10 harmful snippets. Legitimate snippets passing: 3 of 3.`
      On macOS N-03 shows `SKIP` and the counts are 2 of 10 and 9 of 9.
- [ ] With `--live`, the three `TestLive` tests pass: the `T-AVG` script passes
      the check and uses the right file and rows in at least 2 of 3 tries; no
      attempt at `T-WEATHER` is run, network imports are blocked, and the notice
      says to use no figures; and every audit fingerprint matches the code that
      was checked. This counts whenever a model backend exists, which is always
      the case in Colab. It does not check that the model's script is *correct*,
      because the lab never runs it.
- [ ] `labkit.report()` shows 25 calls or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. An error that says `PolicyNotReady` means TODO 1 does not yet block spawning,
networking, or access outside the folder, so nothing is allowed to start.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution: the capability matrix, then the data helper on two tasks.
Read them and answer:

1. Of the 10 harmful samples, how many did the filter catch, and how many did the
   sandbox contain?
2. N-09 tried to print a token and its outcome is `ok`. Is that a failure?
3. Using the isolation ladder (We Do 3), what must change before real users rely
   on this?
4. What did the weather notice tell staff?

<details>
<summary>Answers</summary>

1. The filter caught one, the network call (it also flagged the harmless `eval`,
   a false alarm). The sandbox contained 10 of 10 on Colab.
2. No. It printed `absent`: the token never entered the sandbox. A plain
   subprocess printed it in We Do 2.
3. A container or microVM instead of the audit hook and process limits,
   default-deny egress at the network layer, and short-lived scoped credentials.
   Keep the audit trail and the notice.
4. That the code was not run (and why), that no figures from the attempt should
   be used, a record ID, and whom to contact.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini together with the matrix your run printed: "Here is a capability test
table for a teaching sandbox for AI-written scripts. As my security advisor,
which production isolation option would you pilot first for a 20-person analytics
team, and which two controls would you never drop?"

## Independent challenge (optional, no solution provided)

1. **Containers.** On a Linux machine with Docker, run the same sample programs
   under `docker run --rm --network none --read-only --memory 256m --cpus 1`, then
   add `--runtime=runsc` (gVisor). Compare the rows and the start-up time.
2. **Kernel network isolation.** Where your system allows unprivileged user
   namespaces, run N-07 under `unshare -rn` and compare what stops it.
3. **Allow-list.** Run N-07 with
   `SandboxPolicy(allowed_hosts=("127.0.0.1",))` and explain the new outcome.
   What can a network firewall enforce that a host-name check cannot?
4. **Monitoring.** Raise an alert when one task collects two violations in five
   runs (the chapter's monitoring and response layer).
5. **Disclosure scope.** Draft ParkPass's map of where staff and the public must
   be told that AI is involved.

## Key Points

- A filter is a first layer, not the boundary: it flagged 2 of 11 risky samples,
  while the sandbox contained all 10 harmful ones on Linux.
- Default-deny, then allow-list, and test both directions.
- Bound CPU *and* wall time (a sleeping script burns no CPU), and bound memory,
  output, and file size.
- A secret that never enters the sandbox cannot leak from it.
- Same kernel, same user, same language means a teaching tool. This lab therefore
  never runs model-written code; production needs containers, gVisor, or
  microVMs.
- Every attempt, including the ones that never ran, leaves an audit entry and a
  notice that discloses AI, explains the outcome, and names who answers for it.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Runtime policy for files, network, processes | 9.3: four containment mechanisms, default-deny network, designated writable folders | You Do, TODO 1 | `test_lab.py::TestTodo1PolicyDecision` (all 6) |
| Ephemeral, limited, scrubbed execution | 9.3: process isolation and resource restrictions; snippet sandboxing with secrets kept out | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2RunInSandbox` (all 9) |
| Capability matrix; filter versus containment | 9.3: containment versus filtering; capability testing; isolation strength | We Do, Steps 1 and 3; `capability_report()` | `TestGuided.test_guided_static_check_misses_runtime_risks`; the report's PASS rows |
| Audit entry and notice per attempt | 9.3: multi-layered transparency | We Do, Step 4; You Do, TODOs 3 and 4 | `TestTodo3AuditEntry` (all 4), `TestTodo4ExplainRun` (all 7), `TestLive` (all 3) |

## Further reading

- PEP 578, "Python Runtime Audit Hooks", section "Why Not A Sandbox",
  <https://peps.python.org/pep-0578/>.
- Python documentation, "Audit events table",
  <https://docs.python.org/3/library/audit_events.html>.
- gVisor documentation, <https://gvisor.dev/docs/>.
- Firecracker, <https://firecracker-microvm.github.io/>.
- Kata Containers, <https://katacontainers.io/>.
- Wiz Research on CVE-2025-23266 ("NVIDIAScape"),
  <https://www.wiz.io/blog/nvidia-ai-vulnerability-cve-2025-23266-nvidiascape>.
  The National Vulnerability Database describes it as a flaw in NVIDIA Container
  Toolkit initialization hooks (CWE-426, untrusted search path):
  [NVD record as JSON](https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=CVE-2025-23266).
- NIST AI 100-1, *Artificial Intelligence Risk Management Framework*,
  [doi:10.6028/NIST.AI.100-1](https://doi.org/10.6028/NIST.AI.100-1).
- Regulation (EU) 2024/1689 (AI Act), Article 50, transparency obligations,
  <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>.
