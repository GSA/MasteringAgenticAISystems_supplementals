---
title: "Profile a Permit-Desk Agent and Find the Real Bottleneck Before Buying a GPU"
chapter: "4.4"
knowledge_items:
  - "4.4: decomposing end-to-end agent latency into LLM, tool, retrieval, preprocessing, and orchestration time from NVTX-style annotated ranges, and identifying the dominant stage before optimizing"
  - "4.4: timeline analysis of GPU utilization against annotated phases: intermittent GPU idle during tool calls, averages that hide idle periods, and bottleneck types (GPU-bound, waiting on tools, preprocessing-bound, orchestration gaps, starved for work)"
  - "4.4: baseline measurement discipline: p50/p95/p99, warmup exclusion, multiple runs to separate real improvement from noise, and single-variable analysis"
  - "4.4: CPU hotspot sampling (the nsys --sample=cpu idea, shown with cProfile) and measurement before optimization: a hotspot that is a small share of end-to-end time is not the first fix"
prerequisites:
  - "Chapter 4.4 read first (Lab 1.2's ReAct loop helpful, not required)"
  - "Comfortable reading Python functions, dicts, lists, and dataclasses"
  - "A Google account for Colab (no API key, no GPU), or Python 3.10+ locally with labs/_kit installed (a model backend is needed only for We Do 5 and the live checks)"
learning_objectives:
  - "Attribute a request's wall time to LLM, tool, retrieval, preprocessing, and overhead from nested profiler ranges, counting concurrent calls once, and name the bottleneck"
  - "Align a recorded GPU utilization trace with profiler ranges to compute idle fraction, attribute idle time to phases, and name the bottleneck type"
  - "Judge a before/after optimization with warmup excluded, pooled p50/p95/p99, and a run-to-run noise floor, and reject comparisons that change more than one setting"
  - "Profile a real agent: find a CPU hotspot with cProfile, measure live LLM latency percentiles, and confirm that one config change cut tool time"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 4.4: Agent Latency Profiler

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.4_agent_latency_profiler/lab.ipynb)

> **Synthetic data only.** PermitPal, the City of Riverton, its permits, timings,
> and GPU samples are made up. Do not paste agency data into the lab, a prompt,
> or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Say where one request's time went (model, tools, retrieval, preprocessing,
   or the gaps between them), counting calls that ran at the same time once, and
   name the bottleneck.
2. Line up a GPU utilization trace with what the agent was doing, and say why
   the GPU sat idle.
3. Decide whether a change really made the agent faster: leave out the warmup
   request, look at p50, p95 and p99, allow for run-to-run noise, and refuse a
   comparison that changed two things at once.
4. Profile a real agent: find a hot function, measure live model latency, and
   confirm that one setting cut the time spent in tools.

## Scenario

You support *PermitPal*, the permit-status assistant for the fictional City of
Riverton's building desk. Each request renders the chat history, searches a
permit FAQ, asks the model which permit to check, calls two permit back ends,
and writes the answer. Its p95 latency is 2.98 s against a 2.0 s objective, and
the infrastructure lead wants to buy a second GPU. Before anyone signs a
purchase order, you will profile where the time actually goes and prove which
fix works.

(p95 is the latency that 95 of every 100 requests stay at or below.)

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. No GPU runtime is needed. The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. Only We Do 5 and the live checks need a
model backend (see `labs/_kit/README.md`); everything else runs offline.

```bash
cd labs/4.4_agent_latency_profiler
pip install -r requirements.txt
python3 starter.py     # prints one timeline and the report, with your TODOs marked
python3 test_lab.py    # run the self-check now, before changing anything
```

**The files.** You edit `starter.py`. The rest is provided: `profkit.py` (the
profiler, the PermitPal agent, viewers, and helpers) and `data/` (recorded runs
written by `make_data.py`).

**Reading a range.** A profiler *range* is a named stretch of time, the idea
behind NVIDIA's NVTX annotations. Here it is a dict:

```python
{"name": "llm_plan", "cat": "llm", "start": 0.25, "end": 0.76, "parent": "step-1"}
```

`cat` is `"request"` (the whole request, the root), `"step"` (a container for
other ranges), or a *leaf* category: `"llm"`, `"tool"`, `"retrieval"`, or
`"preprocess"`. The list of ranges for one request is its *trace*.

**About the recorded data.** The timings were generated, not measured. The GPU
file imitates an `nvidia-smi` or DCGM export, sampled at an idealized 0.1 s.
Real utilization counters average over a window of 1/6 s to 1 s, which blurs
short gaps; that is one reason the chapter reads Nsight Systems timelines
instead.

## We Do: look before you optimize

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
from profkit import (HISTORY, cpu_hotspots, naive_sum, print_timeline,
                     profile_live, render_history_incremental,
                     render_history_naive, show_gpu_window)
from starter import TRACES

import labkit  # the notebook's setup cell already did these two lines
llm = labkit.connect(needs={"text"}, call_budget=24, required=False)
```

**Step 1: read one timeline.** Run `print_timeline(TRACES["baseline"][1])`. It
prints a text Gantt chart with the start, end, and duration of every range.
*Why this matters:* ranges give each stretch of time a meaning, like the
chapter's annotated ReAct agent. Without them you only know the request took
2.26 s.

**Step 2: add up the durations, then think again.** Run
`print_timeline(TRACES["parallel_tools"][1])` and
`naive_sum(TRACES["parallel_tools"][1])`. The two tool calls add up to 0.923 s,
but they started together, so only 0.496 s passed on the clock. *Why this
matters:* adding durations double-counts concurrent work. TODO 1 must count
wall time once.

**Step 3: find a CPU hotspot.** Run

```python
for renderer in (render_history_naive, render_history_incremental):
    print(renderer.__name__, cpu_hotspots(renderer, HISTORY)[:4])
```

Both renderers return the same text, but the first calls `_count_tokens` 820
times and the second 40 times. *Why this matters:* this is the idea behind
`nsys profile --sample=cpu`: find the functions where the CPU spends its time.
(`cProfile` traces every call instead of sampling, which is fine at this size.)
Now look back at Step 1: what share of the request was `render_history`? About
2%. Remember that when you reach TODO 3.

**Step 4: the GPU number the infrastructure lead quoted.** Run
`show_gpu_window()`. It prints `mean util 36.6%` and a strip with one mark per
sample. *Why this matters:* an average invites "use bigger batches" or "buy more
GPUs". It cannot say *when* the GPU was idle, or what the agent was doing then.
TODO 2 answers that.

**Step 5: profile one live request.** Run `_ = profile_live(llm, n=1)` (1 model
call; it prints SKIP if you have no backend). *Why this matters:* it is the same
profiler on your own backend. With a hosted model, `llm` time is the network
plus the provider's inference, and you see no GPU at all. The two back ends are
simulated with sleeps of 0.35 s and 0.40 s.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
17 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions in `starter.py`. Keep their names and signatures:
`test_lab.py` calls them directly. `CATEGORIES` is
`("llm", "tool", "retrieval", "preprocess")`, and that order is also the
priority order.

**TODO 1, `attribute(trace) -> Breakdown`.** Charge every moment of one request
to exactly one category.

- Raise `ValueError` unless there is exactly one `"request"` range, or if any
  range ends before it starts or has an unknown category.
- Clip leaf ranges to the request: time before it starts or after it ends does
  not count.
- Cut the request into the intervals between all the start and end times. Give
  each interval to the highest-priority leaf active at its midpoint, or to
  `"overhead"` if no leaf is active. Two tool calls at the same time therefore
  count once.
- Return `Breakdown(total_s, seconds, shares, bottleneck)`. `seconds` and
  `shares` have a key for each of `CATEGORIES` and `"overhead"`. Round to 6
  places. A share is `seconds / total_s` (0.0 if the total is 0).
- `bottleneck` is the key with the most seconds. On a tie, take the earlier of
  `CATEGORIES` followed by `"overhead"`.

**TODO 2, `gpu_idle(samples, ranges, period=0.1, idle_below=5.0,
busy_below=0.20) -> IdleReport`.** `samples` is a list of `(t, util_pct)`, each
covering the time from `t` to `t + period`. `ranges` may hold several requests.

- Raise `ValueError` for no samples or `period <= 0`.
- A sample is idle when `util_pct < idle_below`.
- `mean_util` is the average of all samples. `idle_fraction` is the share of
  samples that are idle.
- `idle_s`: each idle sample adds `period` to the label that
  `active_category(ranges, t + period / 2)` returns (provided). Include all six
  labels, with 0.0 where there was no idle time: `CATEGORIES`, `"overhead"`, and
  `"between_requests"`.
- `verdict` is `"GPU_BUSY"` if `idle_fraction < busy_below`. Otherwise it is the
  group below with the most idle seconds; on a tie, the one listed first (this
  is the order of `IDLE_VERDICTS`). Round all numbers to 6 places.

| Verdict | Idle seconds it collects | What it points to |
|---|---|---|
| `WAITING_ON_IO` | tool and retrieval | the agent is waiting on other systems |
| `CPU_PREPROCESSING` | preprocess | the CPU is preparing the next request |
| `ORCHESTRATION_GAPS` | overhead | glue code between steps |
| `STARVED_FOR_WORK` | between_requests | no request to work on |
| `IDLE_INSIDE_LLM` | llm | stalls inside model calls: look at kernels and copies |

**TODO 3, `compare(before, after, warmup=1, slo_p95_s=2.0) -> Verdict`.** Each
side is `{"config": dict, "runs": [[latency_s, ...], ...]}`.

- `changed` is the sorted list of config keys that differ. A key present on only
  one side differs.
- Raise `ValueError` if the configs are identical, if either side has fewer than
  2 runs (one run cannot show noise), or if `warmup` is negative or at least the
  length of the shortest run.
- Drop the first `warmup` requests of **every** run and pool the rest.
  `before` and `after` in the result each hold `p50`, `p95`, `p99` (use the
  provided `percentile`) and `n`.
- `noise_s` is the larger of the two sides' spreads, where a spread is the
  highest minus the lowest per-run p95. `delta_p95` is before p95 minus after
  p95. Round both to 6 places before comparing them.
- `verdict` is `"CONFOUNDED"` if more than one key changed. Otherwise it is
  `"IMPROVED"` if `delta_p95 > noise_s`, `"REGRESSED"` if
  `-delta_p95 > noise_s`, and `"WITHIN_NOISE"` in every other case.
- `meets_slo` is true when the after p95 is at most `slo_p95_s`.

Then run `report()` (provided). It prints a bottleneck table, the GPU verdict,
and each recorded change compared with the baseline.

### Hint Ladder

**Hint 1 (Gentle):** Wall time happens once. If two things run at the same
moment, the clock still moved only once. Which one would you blame?

**Hint 2 (Moderate):**
- TODO 1: collect every start and end, sort the unique values, and look at the
  midpoint of each gap.
- TODO 2: the provided `active_category` already answers "what was running at
  time t".
- TODO 3: compute the per-run p95 values first, because the noise floor comes
  from them.

**Hint 3 (Strong):**
- TODO 1: with `leaves` as clipped `(start, end, cat)` tuples and `pts` as the
  sorted boundaries (including the request's own start and end):
  `for a, b in zip(pts, pts[1:]):`
  `active = {c for (s, e, c) in leaves if s <= (a + b) / 2 < e}` and
  `cat = next((c for c in CATEGORIES if c in active), "overhead")`.
- TODO 2: map tool and retrieval to `WAITING_ON_IO`, preprocess to
  `CPU_PREPROCESSING`, overhead to `ORCHESTRATION_GAPS`, between_requests to
  `STARVED_FOR_WORK`, and llm to `IDLE_INSIDE_LLM`; start from
  `dict.fromkeys(IDLE_VERDICTS, 0.0)`, add up, and take `max` (it keeps the
  first of equal values).
- TODO 3: `kept = [x for run in side["runs"] for x in run[warmup:]]`; the noise
  uses `[percentile(run[warmup:], 95) for run in side["runs"]]`; compare
  strictly with `>`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 26 tests` and `OK (skipped=4)`: all
      22 Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the four `TestLive` tests pass too (16 real calls). This
      counts whenever a model backend exists, which is always the case in Colab.
      The live before/after verdict is printed but not graded, because your
      provider's latency varies from minute to minute.
- [ ] `report()` shows no `not done` line and includes:
  - `baseline request 1: bottleneck tool (45.1%)`
  - `GPU mean 36.6%  idle 60.2%  WAITING_ON_IO`
  - `parallel_tools: IMPROVED (p95 2.981 -> 1.995 s, noise 0.722 s, meets SLO)`
  - a line starting `incremental_history: WITHIN_NOISE`
  - a line starting `parallel_plus_int8: CONFOUNDED`

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Self-Check cells will
report errors because the TODOs are not written; that is expected. Go to the
**Analyst path** cell near the end, which runs the reference solution's report
on the recorded data (no model calls), and answer:

1. Should Riverton buy a second GPU?
2. Which change should ship, and does it meet p95 ≤ 2.0 s?
3. The history rewrite cut `_count_tokens` calls about 20-fold, and p95 fell by
   0.58 s. Why not claim that gain?
4. A vendor shows a test with parallel tools plus an INT8-quantized model at p95
   1.65 s. Why is that not evidence for INT8?

<details>
<summary>Answers</summary>

1. Not yet. The GPU averages 36.6% and is idle in 60.2% of the samples, and 3.7
   of the 5.9 idle seconds fall inside tool calls (`WAITING_ON_IO`). A second
   GPU would wait on the same tools.
2. Parallel tools: p95 goes from 2.981 s to 1.995 s, a 0.986 s gain against
   0.722 s of run-to-run noise. It passes by only 0.005 s, two of its three runs
   are above 2.0 s on their own, and p99 is still 2.60 s. Ship it, keep
   measuring, and plan the next fix (the model call now leads).
3. Preprocessing is about 2% of a request (0.046 s), so even deleting all of it
   could not save 0.58 s; the rewrite's real saving is about 0.035 s. The drop
   is inside the 0.72 s noise: the two sets of runs simply drew different slow
   back-end calls.
4. Two settings changed at once, so the verdict is `CONFOUNDED`: the result
   cannot say how much, if anything, INT8 contributed.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the report your run printed in place of the last sentence:
"Here is a profiling summary of an AI agent. As my advisor, should we buy more
GPU capacity, and what one measurement would you require before approving the
next optimization? The summary follows."

## Independent challenge (optional, no solution provided)

1. **Down at kernel level.** Read `data/nsys_stats_A.txt` and
   `data/nsys_stats_B.txt` (synthetic excerpts in the style of the
   `cuda_gpu_kern_sum` and `cuda_gpu_mem_time_sum` reports of `nsys stats`).
   Which run is bound by launches and synchronization, which by transfers, and
   what fix does the chapter give for each? Start by comparing kernel time and
   copy time with the 2.0 s window.
2. **The next iteration.** With your `compare` and `DATA` from `starter`,
   `compare(DATA["parallel_tools"], DATA["parallel_plus_int8"])` changes only
   the model. Explain why it says
   `WITHIN_NOISE` at p95 although p50 fell by 0.29 s, then find what makes the
   tail slow by printing the timelines of the slowest requests in
   `TRACES["parallel_tools"]`.
3. **Memory pressure.** In `data/gpu_window.csv`, `fb_used_mib` grows by 256 MiB
   with each turn of the conversation. How many turns until a 24 GiB card is
   full, and what would you change first?

## Key Points

- Attribute wall time, not summed durations: parallel calls overlap, and the
  gaps between calls are real time too.
- An average utilization hides *when* the GPU is idle. Lining it up with what
  the agent was doing says whether to add GPUs or to stop waiting on tools.
  `nvidia-smi` utilization is the share of time in which any kernel was running,
  not how full the GPU was.
- A profiler finds hot functions; their share of end-to-end time decides whether
  they matter. A 2% stage cannot explain a large change in p95.
- Leave out warmup, repeat runs, change one setting at a time, and claim a gain
  only when it is larger than the run-to-run spread. The spread rule here is a
  rough screen; Lab 3.2 treats repeated trials properly.
- Fixing one bottleneck exposes the next: after parallel tools, the model call
  leads.
- The chapter puts Nsight Systems overhead at about 1-3%, low enough for
  production, while Nsight Compute slows a workload 10-100 times.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Attribute wall time and name the bottleneck | 4.4: decomposing latency from annotated ranges | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1Attribute` (all 6); `TestLive.test_live_attribution_closes` |
| Line up GPU utilization with phases; name the bottleneck type | 4.4: timeline analysis of GPU utilization | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2GpuIdle` (all 5) |
| Judge before/after with warmup, percentiles, noise, one variable | 4.4: baseline measurement discipline | You Do, TODO 3; `report()` | `test_lab.py::TestTodo3Compare` (all 6); `TestLive.test_live_compare_single_variable` |
| Profile a real agent: hotspot, live percentiles, tool-time cut | 4.4: CPU hotspot sampling and measurement before optimization | We Do, Steps 3 and 5 | `TestGuided.test_cpu_hotspots_call_counts`; `TestLive.test_live_llm_percentiles`; `TestLive.test_live_parallel_tools_cut_tool_time` |

## Further reading

- NVIDIA, "Post-Collection Analysis Guide," Nsight Systems documentation (the
  `nsys stats` reports and their columns),
  <https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html>.
- NVIDIA, "nvidia-smi" documentation (the definition of GPU utilization and its
  sample period), <https://docs.nvidia.com/deploy/nvidia-smi/index.html>.
- NVIDIA, "Field Identifiers," DCGM documentation,
  <https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html>.
- Python documentation, "The Python Profilers" (`cProfile` and `pstats`),
  <https://docs.python.org/3.12/library/profile.html>.
