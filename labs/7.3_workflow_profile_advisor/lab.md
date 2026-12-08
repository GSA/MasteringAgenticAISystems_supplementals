---
title: "Profile a Config-Defined Agent Workflow and Decide What to Cache and What to Parallelize"
chapter: "7.3"
knowledge_items:
  - "7.3: agent-specific profiling metrics per function call (latency, tokens, cost in USD) captured by framework-agnostic instrumentation that wraps any callable without changing agent logic"
  - "7.3: reading a workflow profile: the bottleneck's share of total latency and cost per transaction"
  - "7.3: profile-driven optimization recommendations with quantified savings: parallelize sequential tool calls that share no data dependency, cache repeated identical calls"
  - "7.3: when to apply each optimization: parallelization only above a 30% latency-saving threshold, caching only when call frequency exceeds result volatility"
  - "7.3: validating optimizations by re-profiling against the baseline, comparing measured with predicted improvement, and re-ranking after each fix"
prerequisites:
  - "Chapter 7.3 read first (lab 4.4 helpful, not required)"
  - "Comfortable reading Python functions, dicts, and lists"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend only for the optional live cell"
learning_objectives:
  - "Instrument a plain function, an invoke-style object, and a run-style object with one wrapper that records latency, tokens, and cost per call without changing results or hiding errors"
  - "Rank parallelization and caching recommendations from a workflow profile by projected latency and cost savings, applying the 30% parallelization threshold and skipping volatile calls"
  - "Validate an optimization by re-profiling: classify measured versus predicted savings and explain why a recommendation drops below threshold after another fix"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit, optional cell only; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 7.3: Workflow Profile Advisor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.3_workflow_profile_advisor/lab.ipynb)

> **Synthetic data only.** Every applicant, policy, price and timing in this lab
> is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Wrap a plain function, an `invoke`-style object and a `run`-style object with
   one recorder that captures time, tokens and cost for every call, without
   changing results or hiding errors.
2. Turn a workflow profile into a ranked list of fixes (cache or parallelize),
   parallelizing only above a 30% saving and never caching data that changes.
3. Profile again after a fix, judge whether it delivered what you predicted, and
   explain why a second fix can stop being worth doing.

## Scenario

You run *GrantDesk*, a fictional state grants office's assistant for
small-business applicants. Each question passes through four configured
functions: classify it, look up the grant policy, check the applicant's status,
and draft a reply. Answers take 3.0 seconds, and the team lead wants to
"parallelize everything" before the application window opens. Profile the
workflow, rank fixes by measured impact, and prove each fix delivers what the
profile predicted. Pick wrong and you ship complexity that saves nothing, or
cached answers showing applicants an outdated status.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to a model if one is
available. Nothing graded needs a model. The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** you need Python 3.10+.

```bash
cd labs/7.3_workflow_profile_advisor
pip install -r requirements.txt
python3 starter.py     # We Do steps, TODO status, your report
python3 test_lab.py    # run the self-check now, before changing anything
```

If a model backend is available (see `labs/_kit/README.md`), `python3
starter.py` also runs the optional live replay once TODO 1 is done: 3 model
calls. Without one it prints `SKIP`.

> **About the product this chapter names.** This lab rebuilds the ideas of
> NVIDIA NeMo Agent Toolkit in plain Python. NVIDIA deprecated the toolkit in
> October 2026 (end of life: end of 2026); see Further reading for its
> successors. The lab installs nothing from NVIDIA.

All times are **simulated milliseconds** from a fake clock, so every learner
gets the same numbers. Prices are illustrative.

## We Do: read the config and the profile

`desk_env.py` holds the provided code and `workflow_config.json` the workflow.
Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: read the config.** Run `show_config()`. It prints each function's
`_type`, its call style (`function`, `invoke` or `run`), what each step `uses`,
and `parallel_groups(steps) == [['policy', 'status']]`.

Compare the layout with the toolkit's quick-start file, quoted from its version
1.9 documentation for comparison only (this lab does not run it):

```yaml
functions:
  # Add a tool to search wikipedia
  wikipedia_search:
    _type: wiki_search
    max_results: 2

llms:
  # Tell NeMo Agent Toolkit which LLM to use for the agent
  nim_llm:
    _type: nim
    model_name: nvidia/nemotron-3-super-120b-a12b
    temperature: 0.0
    chat_template_kwargs:
      enable_thinking: false

workflow:
  # Use an agent that 'reasons' and 'acts'
  _type: react_agent
  # Give it access to our wikipedia search tool
  tool_names: [wikipedia_search]
  # Tell it which LLM to use
  llm_name: nim_llm
  # Make it verbose
  verbose: true
  # Retry up to 3 times
  parse_agent_response_max_retries: 3
```

The lab keeps the `llms`, `functions`, `workflow` and `_type` ideas and stores
them as JSON. These keys are the lab's own, not the toolkit's: `steps`, `uses`,
`volatile`, `usd_per_call`, `usd_per_1k_tokens`, and the workflow type
`sequential_pipeline`. *Why this matters:* a config composes registered
functions, and the declared dependencies decide what may overlap. `status` uses
nothing from `policy`, so the two can run side by side; `reply` needs both.

**Step 2: read a recorded profile.** Run `summarize(PROFILES["baseline"])`. It
prints calls, total time, share, tokens and cost per function, then:

```text
bottleneck: lookup_policy (40.0% of total latency)
cost per request $0.002600 -> $26.00/day at 10,000 requests
```

*Why this matters:* latency and cost point at different places. `lookup_policy`
is the slowest function, but `draft_reply` is the most expensive (0.018 of the
0.026 dollars for ten requests).

**Step 3: two fixes, four runs.** Run `compare_runs()`:

| Recorded run | Workflow ms (10 requests) |
|---|---|
| baseline | 30000.0 |
| cached (`lookup_policy` hits 7, misses 3, hit rate 70%) | 21600.0 |
| parallel (`policy` and `status` overlap) | 20000.0 |
| parallel with a shared connection pool (+400 ms per concurrent call) | 24000.0 |

*Why this matters:* a fix's effect is measured, not assumed. The last two rows
are the same change on two back ends. TODO 3 judges these numbers.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError: TODO n`, and the one
`TestLive` test skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures.

A **record** is a dict with the keys `request`, `step`, `function`, `start_ms`,
`end_ms`, `latency_ms`, `tokens`, `cost_usd`, `args_key` and `status`.

- **TODO 1, `track(name, fn, recorder)`.** Return `wrapped(**kwargs)`:
  - read `t0 = recorder.clock()`, call `fn(**kwargs)`, then read `t1`;
  - `tokens` is `usage["prompt_tokens"] + usage["completion_tokens"]` (a missing
    key counts 0) when the result is a dict holding a dict `usage`, else 0;
  - `cost_usd = round(tokens / 1000 * p.get("usd_per_1k_tokens", 0) +
    p.get("usd_per_call", 0), 6)`, with `p = recorder.prices.get(name, {})`;
  - append the record to `recorder.records` with `request =
    recorder.request_id`, `step = recorder.step_id`, `function = name`,
    `start_ms = t0`, `end_ms = t1`, `latency_ms = round(t1 - t0, 3)`,
    `args_key = json.dumps(kwargs, sort_keys=True, default=str)` and status
    `"ok"`;
  - return the result unchanged;
  - on an exception, append the record with `tokens` 0, `cost_usd` 0.0 and
    status `"error:<ExceptionClassName>"`, then re-raise.
- **TODO 2, `recommend(records, config, min_parallel_gain=0.30)`.** Return a
  list of `Rec(kind, functions, occurrences, latency_saving_ms, latency_pct,
  cost_saving_usd, decision)`; `functions` is a tuple.
  - Use only records with status `"ok"`, and take
    `total = workflow_latency_ms(those records)`.
  - **Cache** (`kind "cache"`): in record order, a record whose
    `(function, args_key)` was already seen is redundant. Make one `Rec` per
    function with at least one redundant call: `occurrences` is the number of
    redundant calls; the saving and cost are the sums of their `latency_ms` and
    `cost_usd`. The decision is `"SKIP_VOLATILE"` if the function's entry in
    `config["functions"]` has `"volatile": true`, else `"RECOMMEND"`.
  - **Parallel** (`kind "parallel"`): for each group in
    `parallel_groups(config["workflow"]["steps"])`, count a request if it has a
    record for every step of the group and those records, sorted by `start_ms`,
    ran back to back (each start at or after the previous end). That request
    saves the sum of the latencies minus their maximum. Make one `Rec` per group
    with at least one counted request: `functions` in step order, cost 0.0, and
    decision `"RECOMMEND"` only if `latency_pct > min_parallel_gain`, else
    `"BELOW_THRESHOLD"`.
  - Round milliseconds to 3 places, `latency_pct` (saving divided by total, 0.0
    if total is 0) and cost to 6. Sort by saving, largest first, then `kind`,
    then `functions`. No records gives `[]`.
- **TODO 3, `validate(rec, before, after, tolerance=0.20)`.** Return
  `Check(kind, predicted_ms, measured_ms, ratio, verdict)`.
  - Raise `ValueError` if `rec.latency_saving_ms` is not a finite number above
    0, or if `before` and `after` cover different sets of requests. A fair
    re-profile replays the same requests.
  - `predicted_ms` is `rec.latency_saving_ms`; `measured_ms` is
    `workflow_latency_ms(before) - workflow_latency_ms(after)`, rounded to 3;
    `ratio = round(measured_ms / predicted_ms, 4)`.
  - The verdict is `"CONFIRMED"` if `abs(ratio - 1) <= tolerance`,
    `"UNDERDELIVERED"` if `ratio < 1 - tolerance`, else `"OVERDELIVERED"`.

Then run `report()` (provided). It profiles with your `track`, ranks the
baseline, ranks again after caching, and validates three re-profiles.

**What these estimates do not cover.** The cache saving adds up the latencies of
the removed calls, which is right when calls run one after another and too high
when another call overlaps them (Independent challenge 1). `validate` compares
elapsed time only; it does not check that the calls in the second run
succeeded. A function with no `volatile` flag is treated as safe to cache here;
a production rule should require the flag instead.

### Hint Ladder

**Hint 1 (Gentle):** A profiler must be invisible: same return value, same
error. And a saving counts only if the removed call was actually on the clock.

**Hint 2 (Moderate):**
- TODO 1: `try` / `except` / `raise` around the call, writing the record in both
  paths.
- TODO 2: a set `seen` of `(function, args_key)` pairs for caching, and
  `parallel_groups` for the step groups; filter records by `request` and `step`.
- TODO 3: call `workflow_latency_ms` twice, and compare two sets of
  `r["request"]`.

**Hint 3 (Strong):**
- TODO 2's parallel test, per request:
  `rs = sorted(group_records, key=lambda r: r["start_ms"])`, then
  `if all(b["start_ms"] >= a["end_ms"] for a, b in zip(rs, rs[1:])):` add
  `sum(lat) - max(lat)` to the saving and 1 to the count. Check that the request
  has every step of the group too.
- Compare `latency_pct > min_parallel_gain` strictly: the chapter says "more
  than 30%".
- Sort key: `(-r.latency_saving_ms, r.kind, r.functions)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] It ends with `Ran 20 tests` and `OK (skipped=1)`: all 19 Layer 1 tests
      print `ok` (4 guided, 5 for TODO 1, 6 for TODO 2, 4 for TODO 3), with no
      edits to `test_lab.py`.
- [ ] `report()` prints no `TODO` line and shows these results:
  - baseline: `parallel lookup_policy+check_status 10000.0 ms 33.3% RECOMMEND`,
    `cache lookup_policy 8400.0 ms 28.0% $0.003500 RECOMMEND`,
    `cache check_status 2000.0 ms 6.7% SKIP_VOLATILE`;
  - after caching:
    `parallel lookup_policy+check_status 3000.0 ms 13.9% BELOW_THRESHOLD`;
  - re-profiles: cache `CONFIRMED (8400.0/8400.0, ratio 1.0)`, parallel
    `CONFIRMED (10000.0/10000.0, ratio 1.0)`, parallel with a shared pool
    `UNDERDELIVERED (6000.0/10000.0, ratio 0.6)`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

**Optional, not required: a real model.** With a backend (always the case in
Colab), run `python3 test_lab.py --live` (in Colab, `%run test_lab.py --live`).
It replays three requests on the real clock, with a model writing each reply and
the other functions sleeping a tenth of their simulated time. It makes exactly 3
calls and passes if all 12 records are `ok`, every reply takes more than 120 ms,
`draft_reply` is now the bottleneck, and `lookup_policy` is still recommended
for caching (1 repeat). Token counts on `google.colab.ai` are estimates.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's `report()` with no model calls. Read it and answer:

1. Which fix would you ship first?
2. `check_status` repeats too. Why not cache it?
3. A vendor promises the 33% gain from parallelizing. What did re-profiling
   show?

<details>
<summary>Answers</summary>

1. Cache `lookup_policy`. Parallelizing predicts a little more (10,000 ms
   against 8,400 ms), but caching is the only fix here that also cuts cost
   ($0.0035 per 10 requests, about $3.50 a day at 10,000 requests), and it puts
   no extra load on a shared back end. With a shared pool, parallelizing took
   the workflow only to 24,000 ms, against 21,600 ms for the cache. After
   caching, the parallel gain falls to 13.9%, below the 30% bar, so skip it. A
   team that cares only about latency, and has measured that its back end does
   not slow down under concurrent calls, could reasonably choose parallel
   instead.
2. Status is volatile: a cached answer could tell an applicant something that is
   no longer true, and the saving is only 6.7%.
3. It depends on the back end. With independent back ends the re-profile
   confirmed 10,000 of 10,000 predicted ms. With a shared connection pool it
   delivered 6,000 ms, a ratio of 0.6 (`UNDERDELIVERED`). Find the contention
   before rolling out.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the report your run printed: "Here is a ranked list of
optimization recommendations for an AI agent workflow, with measured validation
results. As my advisor, which should we fund, and what should we re-measure
after each change?"

## Independent challenge (optional, no solution provided)

1. **Interacting fixes.** Cache `lookup_policy` on the *parallel* workflow
   (`run_workflow(config, tracker=track, parallel=True,
   cache=["lookup_policy"])`, from `desk_env`) and validate it against the
   parallel profile. Explain the gap, and propose an estimate based on the
   critical path (the longest chain of dependent calls).
2. **Full dependency analysis.** `check_status` could also overlap
   `classify_question`. Compute the new time per request from the `uses` lists,
   with and without a policy cache hit.
3. **Latency creep.** Flag a mean latency that drifts from 1876 ms to 2156 ms
   over 30 days: more than 10% slower with no single threshold breached.
4. **Cache lifetime.** Choose a time-to-live for policy text that changes
   weekly, and say what should clear the cache early.

## Key Points

- Instrument at the function boundary: one wrapper profiles any framework's
  tools if it returns results unchanged and re-raises errors.
- Rank fixes by projected saving, then apply the rules: parallelize only above
  30%, and never cache volatile data such as application status.
- Fixes interact: caching cut the parallel gain from 33.3% to 13.9%. Profile
  again after every change.
- A prediction is a hypothesis: a shared back end ate 4,000 of 10,000 predicted
  milliseconds.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Instrument three call styles with one wrapper | 7.3: agent-specific profiling metrics via framework-agnostic instrumentation | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1Track` (all 5); `TestLive.test_live_profile_and_recommend` (optional) |
| Rank recommendations with a threshold and a volatility rule | 7.3: reading a workflow profile; 7.3: quantified recommendations; 7.3: when to apply each | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2Recommend` (all 6); the `report()` ranking lines |
| Validate by re-profiling and explain re-ranking | 7.3: validating optimizations by re-profiling | We Do, Step 3; You Do, TODO 3; `report()` | `test_lab.py::TestTodo3Validate` (all 4); `TestTodo2Recommend.test_todo2_after_cache_below_threshold` |

## Further reading

- NVIDIA NeMo Agent Toolkit 1.9 documentation (deprecated):
  [overview](https://docs.nvidia.com/nemo/agent-toolkit/1.9/index.html),
  [profiler](https://docs.nvidia.com/nemo/agent-toolkit/1.9/improve-workflows/profiler.html),
  and [migration guide](https://docs.nvidia.com/nemo/agent-toolkit/1.9/resources/migration-guide.html).
- The successors the migration guide names:
  [NeMo Relay](https://github.com/NVIDIA/NeMo-Relay) (observability),
  [NeMo Fabric](https://github.com/NVIDIA/NeMo-Fabric) (agent execution) and
  [NeMo Helix](https://github.com/NVIDIA-NeMo/nemo-helix) (evaluation and
  optimization).
- NeMo Relay's README also lists response caching and tool-parallelism analysis
  among its tuning features. This lab did not install or test them.
- Python's built-in
  [`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache),
  which counts cache hits and misses (it has no time-to-live).
