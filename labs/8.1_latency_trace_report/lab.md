---
title: "Trace a Benefits Help-Desk Agent with OpenTelemetry-Style Spans and Find What Really Drives Its P95"
chapter: "8.1"
knowledge_items:
  - "8.1: distributed tracing with OpenTelemetry: a parent request span, one child span per agent step, semantic attributes, and span events"
  - "8.1: three latency metrics: end-to-end response time, time to first token measured from request arrival, and per-step latency, plus token generation rate (TTFT myopia)"
  - "8.1: percentiles over averages: P50/P95/P99, tail latency, and P95-based SLOs; the bottleneck by mean share can differ from the bottleneck in the tail"
  - "8.1: caching impact predicted as a hit/miss weighted mean and verified by before/after percentiles; load-dependent degradation reported as P95 at a stated RPS"
  - "8.1: GPU-level diagnosis from DCGM and Triton signals: compute-, memory-, throughput-bound, or external bottleneck"
prerequisites:
  - "Chapter 8.1 read first; Lab 2.9 (streaming) helpful, not required"
  - "Comfortable reading Python functions, dicts, and with-blocks"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend only for the optional live cell"
learning_objectives:
  - "Instrument a five-step agent with nested spans, attributes, and a first-token event that still close correctly when a step raises"
  - "Compute end-to-end latency, request TTFT, model TTFT, token rate, and per-step latency from one trace"
  - "Compare each step's share of mean latency with its share of tail latency and name the step that drives the P95 tail"
  - "Judge a cache optimization and a load test by percentiles reported with their load, and find the capacity knee"
  - "Classify a GPU telemetry snapshot as compute-, memory-, throughput-bound, or external"
estimated_lab_time: "40-45 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit; optional live cells only)"
  - "openai==2.30.0 (used inside labkit, optional live cells only; pinned in labs/_kit/requirements.txt)"
  - "opentelemetry-sdk==1.45.2 (optional cell only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 8.1: Latency Trace Report

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/8.1_latency_trace_report/lab.ipynb)

> **Synthetic data only.** Every query, latency, GPU reading, cache result, and
> case number in this lab is made up. Nothing was recorded from a real system. Do
> not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Instrument a five-step agent with nested spans, attributes, and a first-token
   event, so that the trace still closes correctly when a step raises.
2. Work out end-to-end latency, time to first token (from the request and from
   the model), token rate, and per-step latency from one trace.
3. Compare each step's share of *average* time with its share of *slow-request*
   time, and name the step that drives the P95 tail.
4. Judge a cache and a load test by percentiles reported with their load, and
   find the capacity knee.
5. Classify a GPU telemetry snapshot as compute-bound, memory-bound,
   throughput-bound, or external.

## Scenario

You support *CaseLine*, a fictional state benefits help-desk agent that answers
"What documents do I still need for my application?" Each answer runs five steps:
policy search, reasoning, a case-record lookup, a call to a legacy program-rules
API, and a streamed reply. The dashboard shows a 1.3-second average and everyone
calls it fine, yet applicants complain that some answers take five seconds or
more. Leadership is about to buy faster GPUs and promise a "P95 under 2 seconds"
service level for open enrollment, at 100 requests per second. Your traces decide
whether either plan is sound.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, no key) for the optional live cell. If
`labkit.doctor()` reports `SKIP`, carry on: the graded parts need no model. The
Colab machine is temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+.

```bash
cd labs/8.1_latency_trace_report
pip install -r requirements.txt   # only the optional live cell needs a package
python3 starter.py     # the We Do steps, which TODOs run, and the load test
python3 test_lab.py    # run the self-check now, before changing anything
```

**What is real here.** The graded work runs on a *simulated clock*: each step of
the agent moves the clock forward by a seeded latency, so your numbers match the
ones on this page exactly. `labtrace.py` is a small stand-in for the four calls of
the OpenTelemetry tracing API that you need (`start_as_current_span`,
`set_attribute`, `add_event`, `set_status`). Your code only talks to that API, so
the same function also runs under the real OpenTelemetry SDK in an optional
notebook cell.

| File | What it holds | Edit it? |
|---|---|---|
| `starter.py` | your three TODOs, the We Do example, the report functions | yes |
| `labtrace.py` | the tracer, the clocks, the waterfall printer | no |
| `helpdesk_env.py` | the simulated agent, percentiles, the load test, GPU rules | no |
| `report_views.py` | the printed tables | no |

**The optional live cell** sleeps through four simulated steps and streams a real
model reply for the fifth, four times (four model calls). It takes about 10 to 30
seconds, because a simulated slow rules call can last 5 seconds. With a real
model, read the numbers with care:

- Token counts are estimates (one token per four characters), so `est. tokens/s`
  is rough. Chunks that arrive in bursts make it read high.
- A reasoning model's "model TTFT" includes the time it spends thinking.
- Some backends send a whole short reply in one piece. Then `est. tokens/s` shows
  `n/a`, and the Layer 2 test `test_live_stream_is_incremental` fails. That is a
  finding about the backend, not about your code.

## We Do: read a trace, then read a distribution

Run each step in the notebook, or in a Python shell started in the lab folder
(`import helpdesk_env as desk, labtrace, starter`).

**Step 1: trace the FAQ path.** `starter.handle_faq` is provided: it opens a
`customer_query` span with two child spans, `vector_search` and
`response_generation`, and marks the first token with an event.

```python
spans = desk.run_requests(starter.handle_faq, 1)
for span in spans:
    print(span)
labtrace.print_waterfall(spans)
```

You see three span dictionaries, in the order they *ended*, and a waterfall: the
request takes 468.3 ms, search 150.6 ms, generation 317.7 ms, with
`first_token at +246.6 ms`. *Why this matters:* nobody passed a parent span
around. A span's parent is whichever span is open when it starts, and its
timestamps come from the clock, so the whole structure follows from where the
`with` blocks are.

**Step 2: same average, different users.**

```python
print(desk.summarize(desk.AGENT_A))
print(desk.summarize(desk.AGENT_B))
```

Both agents average 600 ms. A has P95 750 ms and P99 900 ms; B has P95 2,000 ms
and P99 8,000 ms. *Why this matters:* a user lives one request, not the average,
so service levels are written on P95 or P99. This lab uses the *nearest-rank*
percentile: P95 of 100 values is the 95th smallest.

**Step 3: where tracing stops.** A trace can show that inference is slow, but not
why. That takes GPU and model-server telemetry (NVIDIA DCGM and Triton).

```python
for name, snapshot in desk.GPU_SNAPSHOTS.items():
    print(name, snapshot, "->", desk.diagnose_gpu(snapshot))
```

The rules, in order: memory over 90% while compute is not, `memory`; compute over
90%, `compute`; queue wait over 100 ms, `throughput`; otherwise `external` (these
readings do not explain it). *Why this matters:* in the chapter's incident
(memory 95%, compute 45%) the fix was a smaller maximum batch size, not a bigger
GPU.

Treat the four rules as a first guess. `mem_util` here means **the share of GPU
memory in use**. DCGM and `nvidia-smi` also report a "memory utilization" that
measures how often memory is being read or written, which is a different number.
Some LLM servers (vLLM, for example) reserve most of the GPU memory when they
start, so high memory use alone proves nothing there. And "GPU utilization" is the
share of time any kernel was running, not how much of the chip was busy.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Names, signatures,
span names, attribute names, and dictionary keys are exact: `test_lab.py` calls
them directly.

- **TODO 1, `handle_query(query, env, tracer) -> str`.** Run the full five-step
  agent, traced.
  - Root span `customer_query` with the attributes `query.type`
    (`query["type"]`) and `query.length` (`len(query["text"])`). **Never record
    the text itself:** traces are copied to monitoring systems and kept.
  - Five child spans, in this order, each its own `with` block:

    | Span | Call inside it |
    |---|---|
    | `vector_search` | `docs = env.vector_search(text)` |
    | `reasoning` | `intent = env.reasoning(text, docs)` |
    | `database_query` | `record = env.database_query(intent)` |
    | `tool_execution` | `rules = env.tool_execution(record)`; set `tool.cache_hit` from `rules["cache_hit"]` |
    | `response_generation` | loop over `env.response_generation(rules)` |

  - In `response_generation`, call `add_event("first_token")` at the **first
    non-empty chunk**, and set `gen.chunks` (how many non-empty chunks) and
    `gen.tokens` (`desk.estimate_tokens(reply)`). Return the reply.
  - Use only `with` blocks. If a step raises, the exception must reach the
    caller, and every span that was open must still end, with status `ERROR`.
- **TODO 2, `request_metrics(spans) -> dict`** for the spans of one trace. Times
  are in nanoseconds; return milliseconds.
  - Start with `labtrace.check_trace(spans)`. It returns the root span and raises
    `ValueError` for a trace you should not trust: empty, no root or two roots, a
    span whose parent is missing, a cycle, duplicate ids, or impossible times.
  - Return `trace_id`; `e2e_ms` (root end minus root start); `ttft_ms` (the
    earliest `first_token` event minus the root start); `model_ttft_ms` (that
    event minus the start of the span that holds it); `tokens_per_s`
    (`gen.tokens - 1`, divided by the seconds from the event to that span's end);
    and `steps`, a dictionary of direct child name to milliseconds, with repeated
    names added together.
  - With no `first_token` event, the three token values are `None`.
    `tokens_per_s` is also `None` if `gen.tokens` is below 2 or the interval is
    zero. The order of the spans must not matter.
- **TODO 3, `tail_attribution(rows, pct=95) -> dict`**, where `rows` are
  `request_metrics` results.
  - Start with `desk.check_rows(rows)`; it raises `ValueError` for empty or
    unusable rows.
  - `threshold_ms` is `desk.percentile` of `e2e_ms` at `pct`. The *tail* is every
    row with `e2e_ms >= threshold_ms`, and `n_tail` counts it.
  - `mean_share[step]` is the total of that step's milliseconds over all rows,
    divided by the total `e2e_ms` over all rows. `tail_share` is the same over the
    tail rows only. Both have every step seen in any row (a row without it
    counts 0).
  - `mean_driver` and `tail_driver` name the step with the biggest share; break a
    tie alphabetically.

Check one request first, then run the whole report:

```python
spans = desk.run_requests(starter.handle_query, 1)
labtrace.print_waterfall(spans)
print(starter.request_metrics(spans))
starter.compare_scenarios(starter)     # locally: python3 starter.py
```

`compare_scenarios` (provided) runs 2,000 requests without the cache and 2,000
with a 75% cache on the rules API, then load-tests the cached agent. It prints
percentiles and a PASS or FAIL for "P95 at most 2,000 ms", the predicted and
measured mean of the tool step, mean shares next to tail shares, and the load
table with its knee.

In the load test, requests arrive at random times at a fixed average rate. Only
the tool step has limited capacity: 19 workers, and every request holds one while
its tool step runs, cache hit or not. A request that finds all 19 busy waits.

### Hint Ladder

**Hint 1 (Gentle):** A span is a stopwatch you never start or stop by hand. Which
Python construct guarantees "stop" runs even when the step inside raises? For the
metrics: which span has no parent, and whose clock reading marks "the user saw
something"?

**Hint 2 (Moderate):**
- TODO 1: nest `with tracer.start_as_current_span(name) as span:` blocks inside
  the root's block, and remember in the chunk loop whether you have already seen
  a chunk.
- TODO 2: after `check_trace`, the children of the root are the spans whose
  `parent_id` is the root's `span_id`. Look for the event in every span.
- TODO 3: use `desk.percentile`, and write one small function that computes the
  shares of any list of rows. Call it twice.

**Hint 3 (Strong):**
- TODO 1:
  `with tracer.start_as_current_span("customer_query") as root:` then, indented,
  `with tracer.start_as_current_span("vector_search"): docs = env.vector_search(text)`
  and so on. In generation: `chunks = []`; for each chunk, skip it if empty;
  `if not chunks: span.add_event("first_token")`; then append.
- TODO 2: collect `(event["ts_ns"], span)` for every `first_token` event; if the
  list is not empty, take the smallest `ts_ns`. The rate is
  `(tokens - 1) / ((span["end_ns"] - ts) / 1e9)`.
- TODO 3: `tail = [r for r in rows if r["e2e_ms"] >= threshold]`; with
  `names` sorted, `max(names, key=lambda n: share[n])` returns the alphabetically
  first of any tied steps.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline, the graded check
python3 test_lab.py --live   # Layer 2: optional (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=3)`: all 21
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `compare_scenarios(starter)` prints no `TODO` message and includes these
      lines:

```text
baseline: P95 3079.6 ms, P99 5704.4 ms, SLO P95<=2000ms: FAIL
cache: P95 1244.3 ms, P99 4054.0 ms, SLO P95<=2000ms: PASS
baseline: tool_execution is 30.4% of mean vs 80.5% of tail
KNEE between 100 and 120 RPS: 1.2x the load, 2.7x the P95
```

- [ ] Optional: with `--live`, the three `TestLive` tests pass (they make three
      model calls in total) or report `skipped` when there is no model. Layer 2
      does not count toward success.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. Two of the TODO 3 tests run 2,000 requests, so they need TODO 1 and 2 as well.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell runs the
reference solution's `compare_scenarios` (no model calls). Read the tables and
answer:

1. The average is 1.32 s. Does CaseLine meet "P95 at most 2 s" today?
2. With the cache on, the *mean* breakdown points at reasoning. Will faster GPUs
   fix the slow answers?
3. A vendor reports "P95 1.23 s". Enrollment peaks at 100 requests per second,
   perhaps 120. Is the service level safe?

<details>
<summary>Answers</summary>

1. No. P95 is 3.08 s, and 123 of the 2,000 requests take longer than 2 s. The
   average says nothing about them.
2. No. Reasoning is 27% of average time, but the rules API is still 59% of the
   time in the slow requests. Even if faster GPUs made reasoning and generation
   take no time at all, those requests would lose only about a quarter of their
   time. P99 is still 4.05 s, because 25% of requests miss the cache and 6% of
   rules calls are slow: 1.5% of all requests, which is more than the top 1%. Put
   a timeout and a fallback on uncached rules calls first, and read GPU telemetry
   before buying hardware.
3. No. 1.23 s was measured at 10 requests per second. At 100 it is 1.47 s in a
   60-second test but 2.40 s over 10 minutes, a FAIL: with the workers 88% busy,
   queues build slowly and a short test misses them. At 120 the workers cannot
   keep up at all (106%), so the queue grows for as long as the test runs, and P95
   is already 3.95 s after 60 seconds: 20% more load, 2.7 times the P95. Add
   tool-step capacity or shed load first, and write the service level with its
   load *and* test length.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the printed tables: "Here are latency results for a help-desk
agent. As my advisor, which one investment would most improve the slowest 5% of
answers, and what should our latency SLO say exactly?"

## Independent challenge (optional, no solution provided)

1. **Run two steps at once.** The chapter lists asynchronous execution. From your
   rows, estimate end-to-end time if `database_query` and `tool_execution`
   overlapped (replace their sum with the larger of the two), and compare P95 and
   P99 with what the cache achieved. In a real agent, check first that the tool
   call does not need the record.
2. **Give up politely.** Cap `tool_execution` at 800 ms and answer with a
   fallback. Report the new P99 and the share of requests that got the degraded
   answer.
3. **Beyond the chapter: fan-out.** Suppose each request calls N rules APIs and
   waits for the slowest. Simulate P99 for N = 1, 3, and 5.
4. **How sure is that PASS?** Call
   `desk.load_test(100, seed=s)` for 50 different seeds. How often does P95 at
   100 requests per second stay under 2 s?
5. **Send real traces.** On your own machine, export the optional cell's spans
   over OTLP to a Jaeger or OpenTelemetry Collector that you run on
   `localhost:4317`, as in the chapter.

## Key Points

- Spans opened with `with` close even when a step raises, so a failing request
  still leaves an honest trace. Exception messages are recorded too: keep user
  content out of them.
- Time to first token counts from the request, not from the model call: about
  960 ms at P50 here, against about 100 ms of model time. Streaming only helps
  with the last step.
- Mean and tail breakdowns answer different questions. After caching, the mean
  points at reasoning (27%), while the tail is still 59% rules API.
- A latency without a load label is not a benchmark: P95 is 1.23 s at 10 requests
  per second and 3.95 s at 120. Near capacity, say how long you tested.
- Traces locate the slow step; GPU telemetry helps explain slow inference. A
  memory-bound model server is a configuration question before it is a purchase.
- The real SDK's `BatchSpanProcessor` exports in the background: flush or shut it
  down before you read the results or exit.
- `query.type` and `gen.tokens` are names made up for this lab. OpenTelemetry's
  GenAI semantic conventions use `gen_ai.*` names (for example
  `gen_ai.usage.output_tokens` and `gen_ai.response.time_to_first_chunk`). They
  were still marked "Development" on 2026-12-07, so check them before you build on
  them.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Instrument with spans, attributes, first-token event | 8.1: distributed tracing with OpenTelemetry | We Do, Step 1; TODO 1 | `test_lab.py::TestTodo1HandleQuery` (all 5) |
| End-to-end, request and model TTFT, token rate, per-step | 8.1: three latency metrics, plus token generation rate | TODO 2; live cell | `test_lab.py::TestTodo2RequestMetrics` (all 5); `TestLive` (all 3) |
| Mean share vs tail share; name the tail driver | 8.1: percentiles over averages, and the bottleneck in the tail | We Do, Step 2; TODO 3 | `TestGuided.test_same_mean_different_tails`; `test_lab.py::TestTodo3TailAttribution` (all 6) |
| Judge a cache and a load test by load-labeled percentiles | 8.1: caching impact, and P95 at a stated RPS | `compare_scenarios`; Analyst question 3 | `TestTodo3TailAttribution.test_todo3_cache_shifts_mean_driver`; `TestGuided.test_load_knee` |
| Classify a GPU snapshot | 8.1: GPU-level diagnosis from DCGM and Triton signals | We Do, Step 3 | `TestGuided.test_diagnose_gpu_four_snapshots` |

## Further reading

- OpenTelemetry, "Traces,"
  <https://opentelemetry.io/docs/concepts/signals/traces/>.
- OpenTelemetry Python, "opentelemetry.sdk.trace.export,"
  <https://opentelemetry-python.readthedocs.io/en/latest/sdk/trace.export.html>.
- OpenTelemetry GenAI semantic conventions,
  <https://github.com/open-telemetry/semantic-conventions-genai>.
- NVIDIA DCGM, "Field Identifiers,"
  <https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html>.
- NVIDIA Triton Inference Server, "Metrics,"
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html>.
- Jeffrey Dean and Luiz André Barroso, "The Tail at Scale," *Communications of the
  ACM* 56(2), 2013,
  [doi:10.1145/2408776.2408794](https://doi.org/10.1145/2408776.2408794).
