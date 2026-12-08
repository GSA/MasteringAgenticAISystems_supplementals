---
title: "Build a Circuit Breaker for a Flaky Tool and Keep Guardrail Blocks Out of It"
chapter: "8.2B"
knowledge_items:
  - "8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions"
  - "8.2B: failure-threshold and sliding-window tuning for trip/reset behavior"
  - "8.2B: classifying NeMo Guardrails safety blocks (returned results) apart from infrastructure failures (exceptions), with separate safety and infrastructure SLO alert thresholds"
prerequisites:
  - "Chapter 8.2B read first; Chapter 8.2A (error taxonomy, SLOs) helps"
  - "Comfortable with Python classes, exceptions, and Enum"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally"
learning_objectives:
  - "Explain, with call counts, why a naive retry loop around a failing tool call makes an outage worse instead of better"
  - "Implement the three-state circuit breaker pattern (CLOSED to OPEN to HALF_OPEN) with an injectable clock"
  - "Compare the effect of failure_threshold/window_size (sensitivity) and recovery_timeout (caution) on a replayed incident"
  - "Classify guarded-agent outcomes as safety violations or infrastructure failures, and show why a guardrail block must not trip the breaker or count against the infrastructure SLO"
  - "Verify state-transition and classification logic with a deterministic test suite instead of eyeballing behavior"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; test helpers and the optional Layer 2, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 8.2B: Circuit Breaker and Guardrail Error Routing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/8.2B_circuit_breaker/lab.ipynb)

## Objectives

By the end of this lab you will be able to:

1. Explain, with call counts, why a naive retry loop around a failing tool call
   makes an outage worse instead of better.
2. Implement the three-state circuit breaker pattern (CLOSED → OPEN → HALF_OPEN)
   with an injectable clock.
3. Compare the effect of `failure_threshold`/`window_size` (how sensitive the
   breaker is) and `recovery_timeout` (how long it stays cautious) on a replayed
   incident.
4. Classify guarded-agent outcomes as safety violations or infrastructure
   failures, and show why a guardrail block must not trip the breaker or count
   against the infrastructure SLO.
5. Verify state-transition and classification logic with a deterministic test
   suite instead of eyeballing behavior.

## Scenario

TicketFlow is a fictional retail support agent. Every refund turn passes input
and output guardrails (in the style of NeMo Guardrails) and calls a
`verify_payment` tool. During a deploy, `verify_payment` turns slow and flaky.
TicketFlow retries each failed call up to 3 times, which turns a partial outage
into a full one: 1,000 sessions can each add 3 requests to a struggling service.
The same week, an attacker sends a burst of jailbreak attempts. The gateway
raised an exception for every guardrail block, so the attack paged operations,
never alerted security, and locked paying customers out.

A **circuit breaker** wraps the risky call and stops making it once failures cross
a threshold, instead of hammering it — the mechanism you'll implement here.

## Setup

> **Synthetic data only: do not paste agency data into this lab or into any
> model.** TicketFlow, its orders, and its customers are made up.

**Option A: Colab (recommended).** Click the badge at the top and run the first
cell. Only the optional live check uses a model, so it does not matter if
`labkit.doctor()` reports no backend. The Colab machine is temporary: download
your `starter.py` when you finish.

**Option B: local.** No installation needed beyond Python itself — this lab has
zero third-party dependencies (see `requirements.txt`). Keep the folder inside
the repository: `test_lab.py` loads its helpers from `labs/_kit`.

```bash
cd labs/8.2B_circuit_breaker
python3 --version   # confirm 3.10 or newer
python3 test_lab.py # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | the file you edit: four TODOs |
| `solution.py` | a complete reference implementation |
| `incident_replay.py` | the synthetic incident and its report (read-only) |
| `live_guard.py` | the optional real-model guard check (read-only) |
| `test_lab.py` | the self-check |

## We Do (Guided): the CLOSED state and the incident replay

Open `starter.py`. The `CircuitBreaker` class is a `dataclass` with three states
(`CircuitState.CLOSED`, `OPEN`, `HALF_OPEN`) and a rolling window of the last
`window_size` call outcomes.

The CLOSED-state path is already implemented for you — read `_call_closed`,
`_record_success`, `_record_failure`, `_should_trip`, and `_trip` before writing
any code. Walk through it:

- `_call_closed` runs `fn()`. On success it records a success; on exception it
  records a failure and re-raises (the caller still sees the real error).
- `_record_failure` appends to `_results`, trims the window to the last
  `window_size` entries, and checks `_should_trip`.
- `_should_trip` only evaluates once the window is full (`window_size` calls have
  happened), then trips if the failure rate within that window is at or above
  `failure_threshold`. It is checked only when a failure is recorded.
- `_trip` flips `_state` to `OPEN` and records `_opened_at` — this timestamp is
  what OPEN-state recovery will check against, which you're about to implement.

Only an `Exception` raised by `fn()` is a failure. Anything returned is a
success, and an interrupt or cancellation is neither.

Then take three more steps:

1. **The clock.** `clock` defaults to `time.monotonic`. Tests and the replay pass
   an `incident_replay.FakeClock`, which moves only when told to. Read time as
   `self.clock()`. *Why:* a 30-second recovery can be tested exactly, with no
   waiting.
2. **The retry storm.** Run
   `python3 -c "import incident_replay as r; print(r.retry_baseline())"`. It
   prints `(59, 130)`: during the outage, 59 turns with up to 3 retries make 130
   calls. *Why:* retrying adds load to the service exactly when it can least take
   it.
3. **What a turn returns.** `python3 incident_replay.py --examples` prints a
   normal turn, an input-rail block, a crashed guard (`failed: true`), and a
   `PaymentTimeout`. `activated_rails` mimics NeMo Guardrails'
   `log.activated_rails`, simplified: real NeMo reports a rail failure in the
   rail's action result (`executed_actions[].return_value["failed"]`), not on the
   rail entry. *Why:* a block comes back as an ordinary result, so only your code
   can tell it from a success.

**What this breaker does not do.** It is not thread-safe: the state, the window,
and the trial flag are read and written without a lock, so two threads can both
start a trial and window updates can be lost. The trial guard you will write
covers a second call that arrives while a trial is still running in the same
thread. It also expects an ordinary function: an `async def` one returns before
doing any work and would be counted as a success. Real concurrent sessions need a
lock or an asyncio-aware breaker.

**Checkpoint:** `python3 test_lab.py` ends
`FAILED (failures=1, errors=21, skipped=3)`. Eight tests pass. One of them,
`test_half_open_failure_reopens_circuit`, passes for the wrong reason: the
starter's `NotImplementedError` is a kind of `RuntimeError`. `TestTodo3Strict`
closes that loophole. The errors and the failure are your worklist for the rest
of this lab.

## You Do (Independent): OPEN, HALF_OPEN, and outcome routing

### Task

Implement the four `TODO`s in `starter.py`: three in the `call()` and
`_call_half_open()` methods, and `classify_outcome()` below the class. Don't
change any method signature — `test_lab.py` calls them directly.

**TODO 1 (OPEN state):** When the circuit is OPEN, calls must be rejected
*without* invoking the wrapped function — that's the entire point of the
breaker, so a struggling downstream service isn't hit again. But if enough time
has passed (`self.recovery_timeout` seconds since `self._opened_at`), the
breaker should give the downstream service one trial call instead of staying
shut forever. Read time with `self.clock()`. Allow the trial when
`elapsed >= recovery_timeout`. The rejection message includes the remaining
seconds to one decimal (`circuit open, retry in 18.0s`).

**TODO 2 (HALF_OPEN dispatch):** In `HALF_OPEN`, only one trial call is allowed
through at a time. If a trial is already running (`_half_open_trial_in_flight`
is `True`), a second concurrent caller must be rejected, not queued or run.

**TODO 3 (the trial call itself, `_call_half_open`):** Run the trial. On
success, the breaker should reset completely — back to `CLOSED`, with the
failure history cleared, so a chapter's worth of past failures doesn't linger
and immediately re-trip it. On failure, the breaker should reopen (and restart
the recovery clock) rather than stay stuck in `HALF_OPEN`. Restart the clock
with `self.clock()`. A cancelled trial (a `BaseException` that is not an
`Exception`, such as Ctrl-C or `asyncio.CancelledError`) says nothing about the
downstream service: don't reopen, but do free the trial slot.

**TODO 4 (`classify_outcome(outcome=None, exc=None)`):** Return
`(category, detail)`. Raise `ValueError` unless exactly one argument is given.

- Any exception, including `CircuitBreakerOpenError`, returns
  `("infrastructure", <exception class name>)`. The customer got no service.
- For an outcome, take the first `activated_rails` entry with `stop` true. If its
  `failed` is true, the guard broke: return
  `("infrastructure", "rail_failure:<rail name>")`. Otherwise return
  `("safety", <rail name>)`.
- If no rail stopped, return `("success", "ok")`.

Then run `python3 starter.py`. Wiring A returns blocks as results; wiring B raises
them. Which tuning row suits a payment API?

The replay wraps the whole turn in your breaker so that you can compare the two
wirings. In production, wrap only the tool call: otherwise a blocked turn that
never reaches `verify_payment` can be the half-open trial and close the circuit
while the tool is still down.

### Hint Ladder

**Hint 1 (gentle):** Look at `_trip()` — it's a two-line pattern
(`self._state = ...`, `self._opened_at = ...`) you'll reuse in more than one
place. TODO 4: did code raise, or did a rail stop the turn on purpose?

**Hint 2 (moderate):** For TODO 1, compute
`elapsed = self.clock() - self._opened_at`. Compare it to
`self.recovery_timeout`. If recovery hasn't elapsed yet, raise
`CircuitBreakerOpenError` with a message that includes how many seconds remain
— that number is genuinely useful to whoever's debugging a live incident.
TODO 4: use `type(exc).__name__`. A rail's `failed` flag separates a broken guard
from a policy block.

**Hint 3 (strong):** `_call_half_open` needs a `try`/`except`/`else`/`finally`
shape: set the in-flight flag before the call, clear it in `finally` no matter
what happens, and put the reset-to-CLOSED logic in `else` (only runs if no
exception was raised) and the reopen logic in `except`. Catch `Exception`, not
`BaseException`. TODO 4: check the one-argument rule; return early for `exc`;
loop over `outcome.get("activated_rails", [])`, returning on the first `stop`;
else success.

**Solution:** `solution.py` has the complete implementation if you want to check
your approach or you're well and truly stuck. Try to get your own version
passing first — the point of this lab is building the state machine, not reading
one.

## Self-Check

```bash
python3 test_lab.py
python3 starter.py
```

You have succeeded if:

- [ ] all 30 offline tests print `ok` and the summary reads `OK (skipped=3)`,
      with `test_lab.py` unedited;
- [ ] `python3 starter.py` prints the Analyst totals, including
      `totals: success 494, safety 39, infrastructure 67` for wiring A.

You're done when the test file passes without you having edited it. If a test
fails, its name tells you which TODO to revisit: `TestOpenState` tests exercise
TODO 1; `test_half_open_rejects_concurrent_trial` exercises TODO 2; the other two
`TestHalfOpenState` tests exercise TODO 3. In the newer classes, `TestTodo1*`
means TODO 1, `TestTodo3*` means TODOs 2 and 3 (on top of TODO 1), and
`TestTodo4*` means TODO 4 (the replay and live-guard tests there also need TODOs
1–3). A test that runs a trial needs TODO 3, even in `TestOpenState` or
`TestTodo1OpenClock`.

**Optional: a real guard (Layer 2, at most 8 calls).** In Colab run
`%run test_lab.py --live`; locally run `python3 test_lab.py --live` with a backend
from `labs/_kit/README.md`. A real model plays the input rail on 10 fictional
messages (`python3 live_guard.py` lists them); two turns get an injected payment
timeout. Your code routes the real replies, then wiring B replays them free. It
never decides whether you pass the lab.

## Analyst path (no coding)

Run the notebook. The Analyst cell prints the replay from `solution.py`.

1. Requests 200–299 hold a jailbreak burst. Which team does each wiring alert?
2. How many legitimate customers are rejected under A and under B? Why?
3. Which tuning row suits a payment API, and at what cost?

<details>
<summary>Answers</summary>

1. A alerts SECURITY (safety 32.0%, infrastructure 0.0%). B alerts OPERATIONS
   (infrastructure 64.0%). Under B, safety reads 0.0% in every block of requests,
   so security never learns of the attack.
2. A rejects 53, all because of the payment outage: 47 during it and 6 just after
   the tool recovered, while the breaker waited for its next trial. B rejects 86.
   The extra 33 come from blocked jailbreaks, counted as failures, holding the
   breaker open. Blocks must not count against the infrastructure SLO.
3. Window 4 trips on a two-timeout blip (request 352) and rejects 62 customers.
   Recovery 2.5 s rejects only 43 but calls the failing tool 17 times during the
   outage, not 12. Recovery 15 s calls it 8 times but rejects 57. A window of 10
   with a 2.5 to 5 s recovery timeout is a defensible start.

</details>

## Independent challenge (optional, no solution provided)

The breaker above only tracks one downstream dependency. TicketFlow actually
calls three tools (`verify_payment`, `check_inventory`, `send_notification`).
Extend `CircuitBreaker` (or wrap it) so a caller can hold one breaker instance
per tool name, with per-tool `failure_threshold`/`window_size`/`recovery_timeout`
configuration, and a single method to check whether *any* tool is currently
OPEN (useful for a health-check endpoint). There's no solution file for this —
decide for yourself what "done" looks like, informed by the objectives above.

More, in any order:

- **Success threshold.** Add `success_threshold` (consecutive successful trials
  before closing) and replay with 2.
- **Time window.** Use a 10 s time window instead of a count window. Which window
  trips first?
- **Oscillation.** In the replay every trial during the outage fails, because
  failures repeat every 5 requests and the timeout spans 10. Change the failure
  pattern so the breaker cycles. What does the cycle tell on-call?
- **Real NeMo.** In Lab 7.1B's optional NeMo cell, request
  `options={"log": {"activated_rails": True}}` and map its entries onto your
  classifier's input.

## Key Points

- A circuit breaker's job is to stop calling a failing dependency, not to make
  the call succeed — pair it with a fallback or a user-facing degraded mode at
  the call site, which is a separate concern from what this lab implements.
- The CLOSED → OPEN transition is about a *rate* of failure over a window, not
  any single failure — that's what keeps a breaker from tripping on one
  unlucky timeout.
- HALF_OPEN exists so recovery is a single controlled probe, not a stampede of
  every caller retrying the instant `recovery_timeout` elapses.
- Rejecting fast (raising immediately in OPEN) is the entire value proposition
  under load — a slow rejection is barely better than the outage it's meant to
  prevent.
- A guardrail block means the system worked: return it, count it as safety, and
  keep it out of the breaker and the infrastructure SLO.
- Exceptions, including a fast-fail, are infrastructure failures. So is a crashed
  guard, even when it comes back as a result; this breaker sees only exceptions,
  so alert on that case from your classifier.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Explain why naive retries amplify a downstream failure | 8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions | Scenario, We Do step 2 | `test_naive_retries_multiply_outage_load`, `test_breaker_cuts_outage_tool_calls` |
| Implement the three states: fast-fail, timed trial, reset or reopen | 8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions | You Do, TODOs 1–3 | `test_lab.py::TestOpenState`, `TestHalfOpenState`, `TestTodo1OpenClock`, `TestTodo3Strict` |
| Compare sensitivity and recovery settings on one incident | 8.2B: failure-threshold and sliding-window tuning for trip/reset behavior | The tuning table, Analyst question 3 | `test_tuning_sweep` |
| Classify outcomes and route each incident to one team | 8.2B: classifying NeMo Guardrails safety blocks (returned results) apart from infrastructure failures (exceptions), with separate safety and infrastructure SLO alert thresholds | We Do step 3, TODO 4 | `test_lab.py::TestTodo4Classify`, `TestTodo4Replay` |
| Verify state-transition and classification logic with a deterministic test suite | 8.2B: circuit breaker state machine (CLOSED/OPEN/HALF_OPEN) and transition conditions | Self-Check | The `python3 test_lab.py` summary |

## Further reading

- NVIDIA NeMo Guardrails,
  [Logging and Debugging Guardrails Generated Responses](https://docs.nvidia.com/nemo/guardrails/latest/observability/logging)
- Martin Fowler, [CircuitBreaker](https://martinfowler.com/bliki/CircuitBreaker.html)
- Google, The Site Reliability Workbook,
  [Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)
