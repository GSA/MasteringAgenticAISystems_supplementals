---
title: "Build a Retry-and-Fallback Ladder That Fails Well for a Permit Status Assistant"
chapter: "2.8"
knowledge_items:
  - "2.8: error classification for retry decisions (transient rate limits, 503s, timeouts, and malformed output are retried; authentication, not-found, quota-exhaustion, and invalid-request errors are not)"
  - "2.8: exponential backoff with a maximum-delay cap, bounded attempts, and jitter against thundering-herd retry storms"
  - "2.8: retry budgets and the limit of retries against persistent outages, monitored through retry yield"
  - "2.8: retry-then-fallback chains across models, cache, and a core-only path, and the shared-failure-domain pitfall"
  - "2.8: graceful degradation that preserves core capability and labels degraded results explicitly instead of returning empty results"
prerequisites:
  - "Chapter 2.8 read first; Lab 8.2B (circuit breaker) helpful, not required"
  - "Comfortable reading Python functions, try/except, loops, and dataclasses"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Classify a provider error as retry, fallback, or stop by its meaning, including two errors that share HTTP status 429"
  - "Compute capped exponential backoff delays with jitter and show with a seeded simulation that jitter lowers a thundering-herd peak"
  - "Implement a retry-then-fallback ladder with per-rung attempt limits and a shared retry budget that degrades to a cached or core-only answer with an honest notice, never an empty one"
  - "Compare a naive and a resilient policy on a fault schedule and a shared-region outage using answered requests, retry yield, and simulated wait, and decide where fallback rungs must live"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.8: Retry-and-Fallback Ladder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.8_retry_fallback_ladder/lab.ipynb)

> **Synthetic data only.** PermitPath, its permits, and its faults are made up.
> Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Decide from what an error *means* whether to retry it, fall back to something
   else, or stop, including two errors that share HTTP status 429.
2. Compute capped exponential backoff delays with jitter, and show that jitter
   keeps many clients from retrying at the same instant.
3. Build a ladder that retries, then falls back to another model, a dated cached
   update, or the bare record, and always says when the answer is degraded.
4. Compare two policies by answered requests, retry yield, and waiting time, and
   decide where fallback options must run.

## Scenario

You are on the digital services team for *PermitPath*, a fictional city permit
portal whose assistant turns a permit record into a two-sentence status update
for applicants. On the Friday before a fee change, traffic spikes and the model
provider starts returning rate limits, timeouts, credential errors, and one
garbled reply. Today's code tries every request up to five times, two seconds
apart, whatever the error, and then shows a blank answer: in the replay, 7 of 12
applicants wait up to 33 seconds for nothing, and one gets garbage. Rebuild the
call path so every applicant gets an honest answer quickly.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. The model cells also need one backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). The coding tasks and
Layer 1 of the self-check work without one.

```bash
cd labs/2.8_retry_fallback_ladder
pip install -r requirements.txt
python3 starter.py     # shows the We Do material, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

How the simulation works (`permit_env.py`, which you don't edit):

- A **rung** is one step of the ladder. The first two are model rungs, `model-a`
  and `model-b`. Each fails on schedule *before* any model call, so an injected
  fault costs no quota. When no fault is scheduled, the real model answers.
- Both names are labels for **the same model backend**. A real error from that
  backend would hit both. That is the shared-failure-domain pitfall, and it is
  why the last two rungs (cache and template) need no model at all.
- Waiting is **simulated**. `rt.clock.sleep` moves a virtual clock forward, so a
  33-second wait takes no real time. Never call `time.sleep`.
- A line starting with `NOTE` or `WARNING` means the real model changed your
  numbers: a reply failed the check, or a call failed that was not injected.
  Your ladder treats such a failed call as unrecognized and falls back. It could
  not usefully retry it, because a simulated wait does not wait for a real limit.
- To protect your quota, the lab sends at most 30 uncached calls through one
  connection. Re-run the setup cell if you reach that.

## We Do: replay today's policy

Open `starter.py`. Run each step in the notebook, or in a Python shell started in
the lab folder:

```python
from starter import *
import labkit
llm = labkit.connect(needs={"text"}, required=False)
```

**Step 1: read the error catalog.** Run `show_errors()`. Before going on, write
`retry`, `fallback`, or `stop` next to each code. *Why this matters:* errors must
be classified by meaning. `RateLimited` and `QuotaExhausted` are both HTTP 429,
but only one clears in seconds.

**Step 2: read the fault schedule.** Run `show_schedule("deadline_day")`. It lists
what each model rung will hit for each of the 12 requests. *Why this matters:* a
fixed schedule makes every number reproducible, and the faults wrap real model
calls instead of replacing them.

**Step 3: replay today's policy.** Run `run_naive(llm)`: up to 5 attempts on one
model, fixed 2-second waits, no check on the reply, and an empty string on
failure. If the model's replies pass the check, you will see:

- 4 answered, 1 garbage, 7 empty;
- 31 retries, only 3 of them productive (a **retry yield** of 10%);
- 98.6 seconds of simulated waiting, and 4 real calls.

*Why this matters:* three anti-patterns in one run. It retries the hopeless,
trusts whatever comes back, and returns nothing when it gives up.

**Step 4: watch a thundering herd.** Run `herd_demo()`. One hundred clients fail
at the same moment and retry three times. With fixed waits, or exponential waits
without randomness, all **100** retries of each round land in the same 0.1-second
slot. The jitter row says `TODO 2 not done yet`. *Why this matters:* backing off
spaces out one client's retries, but it does not de-synchronize many clients.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
19 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement these in `starter.py`, in order, without changing their signatures.

- **TODO 1, `classify_error(exc)`.** Return one of three strings.
  - `"retry"` for `RateLimited`, `ServiceUnavailable`, `CallTimeout`,
    `InvalidOutput`, and the built-in `TimeoutError` and `ConnectionError`.
  - `"stop"` for `BadRequest`: the request itself is wrong, so no model can
    answer it.
  - `"fallback"` for everything else, including `QuotaExhausted`, `AuthFailed`,
    `ModelNotFound`, and exceptions you don't recognize. Don't retry what you
    can't classify.

  Decide by class, never by `status` alone.
- **TODO 2, `backoff_delay(retry_index, rng, base_s=1.0, cap_s=60.0)`.**
  - Return `min(cap_s, base_s * 2**retry_index) * (0.5 + 0.5 * rng.random())`:
    cap first, then jitter.
  - Draw exactly one random number, from `rng`.
  - Raise `ValueError` if `retry_index` is negative.
- **TODO 3, `resilient_call(req, rt)`.** Walk the rungs in `rt.chain` (the level
  is the index), making up to `rt.policy.max_attempts` attempts on each.
  - **Attempt:** `text = prov.complete(req)`. If `check_reply(req, text)` is
    false, raise `InvalidOutput(prov.name, "reply failed check_reply")`. A valid
    reply returns an `Outcome` straight away.
  - **On any `Exception`:** retry only if `classify_error` says `"retry"`, **and**
    this is not the rung's last attempt, **and** `rt.budget.try_spend()` succeeds,
    checked in that order. Before retrying, call
    `rt.clock.sleep(backoff_delay(attempt, rt.rng, rt.policy.base_s, rt.policy.cap_s))`,
    where `attempt` is 0 for the first attempt on this rung. Otherwise leave the
    rung. After `"stop"`, skip all remaining model rungs.
  - **If no model rung answered:** serve `rt.cache.get(req.permit_id)` if there is
    one, otherwise `template_reply(req)`. Both are degraded and carry their
    notice. Only the template sends the request to staff.

  The retry budget (10 by default) is shared by the whole batch, so a bad hour
  cannot turn into unlimited retries. Google's *Site Reliability Engineering*
  book describes a ratio form: a client retries only while retries stay below 10%
  of its requests.

**Outcome contract.**

| `rung` | `level` | `degraded` | `escalate` | `notice` | `text` |
|---|---|---|---|---|---|
| the model rung's name | its index in `rt.chain` | False | False | `""` | the reply |
| `"cache"` | `len(rt.chain)` | True | False | `NOTICES["cache"].format(cached_on=entry.cached_on)` | `entry.text` |
| `"template"` | `len(rt.chain)+1` | True | True | `NOTICES["template"]` | `template_reply(req)` |

The other fields:

- `request_id` is `req.id`.
- `attempts` counts every `complete` call, and `retries` counts the retries
  granted.
- `elapsed_s` is `rt.clock.now()` minus the time you started.
- `events` holds one dict per failure, in order: `{"rung": ..., "attempt": ...,
  "error": ..., "kind": ..., "action": ...}`. `attempt` counts from 1 on that
  rung, `error` is the exception's type name, `kind` is the `classify_error`
  result, and `action` is `"retry"`, `"next"`, or `"stop"`.

A reply from `model-b` carries no notice: it passed the same check. Operations
can still see it in `level` and `events`.

Then run `try_one(llm, "R04")` to follow one request down the ladder, and
`compare(llm)` to put the two policies side by side. In the `compare` table,
`real_calls` counts attempts that went to the model; `labkit` answers repeats
from its cache, so you spend fewer.

### Hint Ladder

**Hint 1 (Gentle):** For each error, ask one question: would the same request,
sent again in a few seconds to the same provider, probably succeed? If yes, wait
and retry. If only a different provider could help, move on. If no model could
help, stop asking models and serve what you already know, saying so.

**Hint 2 (Moderate):**
- TODO 1: use `isinstance` with tuples of classes. Two errors share status 429.
- TODO 2: apply the chapter's capped doubling, then scale it by a random factor
  between 0.5 and 1.0.
- TODO 3: two nested loops (rungs, then attempts) and one decision per failure:
  retry, next, or stop.

**Hint 3 (Strong):**

```text
for level, prov in enumerate(rt.chain):
  for attempt in range(max_attempts):
    attempts += 1
    try: text = prov.complete(req); validate or raise InvalidOutput; return Outcome(...)
    except Exception as exc:
      kind = classify_error(exc)
      if kind == "retry" and attempt < max_attempts - 1 and rt.budget.try_spend():
        log "retry"; retries += 1; rt.clock.sleep(backoff_delay(...)); continue
      log "stop" or "next"; stopped = kind == "stop"; break
  if stopped: break
```

Then try the cache, then the template. Never call `time.sleep`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=2)`: all 22
      Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 5 for TODO 2, 9 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass: on deadline day every applicant
      gets a labeled answer and at least 8 come from a model, and in a region
      outage the diverse chain serves all three requests from `model-b`. They
      use at most 19 model calls. This counts whenever a model backend exists,
      which is always the case in Colab.
- [ ] `compare(llm)` shows `resilient · deadline_day` with 12 answered and 0
      empty. If no `NOTE` or `WARNING` line appears, it also shows 10 retries, 2
      denied, and 34.52 `wait_s`.
- [ ] The call counts that `labkit.report()` prints add up to 50 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell near the end
runs the reference solution's `compare(llm)`. Read its four rows and answer:

1. How many of the 12 applicants got a usable answer under each policy?
2. Which number shows that retries are wasting time and money?
3. Why didn't the second model help during the region outage?

<details>
<summary>Answers</summary>

These are the values when no `NOTE` or `WARNING` line appears.

1. The naive policy answered 4. One more got garbage, and 7 got blanks after
   waiting up to 33 seconds. The resilient policy answered all 12: 9 full
   answers, 1 dated cached answer, and 2 basic records flagged for staff.
2. Retry yield, the share of retries that led to an answer from the same model:
   10% for naive, 50% for resilient, and 0% during the outage. At 0%, stop
   retrying, add a circuit breaker (Lab 8.2B), and raise an alert.
3. Both models ran in `region-1`, a shared failure domain, so 5 of 6 applicants
   got only the basic record (the sixth got a cached update). With `model-b`
   moved to `region-2`, all 6 got full answers. Fallback options must not depend
   on what just failed.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the table your run printed: "Here is a table comparing two
error-handling policies for an AI assistant under simulated provider failures:
(paste the table). Which two metrics belong on our operations dashboard, and what
threshold should trigger an alert?"

## Independent challenge (optional, no solution provided)

1. **Full jitter.** Compare `rng.random() * delay` with this lab's half jitter
   using `herd_peak`. (Marc Brooker's post below calls this lab's formula "Equal
   Jitter" and prefers "Full Jitter".)
2. **Stale or bare?** Should a fresh core record outrank a stale cached summary?
   Reorder the rungs and argue for your order.
3. **Add a breaker.** Put a Lab 8.2B circuit breaker in front of each model rung,
   driven by `rt.clock.now()`, re-run `region_outage`, and count the attempts
   saved.
4. **As a graph.** Rebuild the ladder as LangGraph conditional edges (Lab 2.2).

## Key Points

- Classify errors by meaning, not status code. Retry what seconds can fix; move
  on when only another provider can help; stop when no model can.
- Backoff spaces retries out, but only jitter de-synchronizes clients: here the
  peak drops from 100 retries per 0.1 seconds to 23.
- A retry budget turns doomed retries into fast fallbacks. A retry yield near 0%
  means an outage, which calls for a circuit breaker (Lab 8.2B) and an alert.
- A fallback rung in the same failure domain is not a fallback.
- Degrade to the core capability and say so. Never return an empty answer, or a
  cached one without its date.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Classify errors as retry, fallback, or stop | 2.8: error classification for retry decisions | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1Classify` (all 5) |
| Capped, jittered backoff and the herd peak | 2.8: exponential backoff with a cap and jitter | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2Backoff` (all 5) |
| Retry-then-fallback ladder with a budget and honest degradation | 2.8: retry budgets; retry-then-fallback chains; graceful degradation | You Do, TODO 3; `try_one` | `test_lab.py::TestTodo3Resilient` (all 9); `TestLive.test_live_deadline_day_fails_well` |
| Compare policies and place fallback rungs | 2.8: shared-failure-domain pitfall; retry yield | We Do, Step 3; `compare` | `test_lab.py::TestTodo3Resilient.test_todo3_deadline_day_batch`; `TestLive.test_live_diverse_chain_survives_outage` |

## Further reading

- Marc Brooker, "Exponential Backoff and Jitter," AWS Architecture Blog, 2015,
  <https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/>.
- Amazon Builders' Library, "Timeouts, retries, and backoff with jitter,"
  <https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter>.
- Google, *Site Reliability Engineering*, chapters
  ["Handling Overload"](https://sre.google/sre-book/handling-overload/) and
  ["Addressing Cascading Failures"](https://sre.google/sre-book/addressing-cascading-failures/).
