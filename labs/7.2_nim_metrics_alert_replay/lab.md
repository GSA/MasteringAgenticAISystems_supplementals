---
title: "Replay a NIM Fleet's Metric Scrapes and Build the Alerts That Should Have Paged"
chapter: "7.2"
knowledge_items:
  - "7.2: Prometheus counter rates with rate(): per-second request, error, and token rates from cumulative counters scraped every 15-30 s, including counter resets after a pod restart"
  - "7.2: P95 latency from histogram buckets with histogram_quantile, aggregated across pods by bucket (le) rather than by averaging per-pod P95s; P50-P95 gap and per-pod breakdown as dashboard signals"
  - "7.2: actionable Prometheus alert rules: SLA-aligned thresholds, for-durations that keep transient spikes pending, severity, and annotations naming value, threshold, and affected component"
  - "7.2: NVIDIA inference metric sources and units: NIM for LLMs /v1/metrics (vLLM metric names in NIM 2.x), DCGM exporter GPU utilization (0-1 ratio from exporter 4.9, 0-100 before), Triton metrics (GPU utilization 0-1), and the KV-cache gauge (0-1)"
prerequisites:
  - "Chapter 7.2 read first; Lab 4.1 (histogram percentiles) helpful, not required"
  - "Comfortable reading Python functions, dicts, and lists of tuples"
  - "A Google account for Colab, or Python 3.10+ locally; no API key, no GPU"
learning_objectives:
  - "Compute reset-safe per-second rates from cumulative counters in recorded NIM scrapes"
  - "Compute fleet and per-pod P95 latency by summing histogram buckets by le, and show that averaging per-pod P95s hides a degraded pod"
  - "Implement an alert evaluator with for and keep_firing_for semantics that reports pending, firing, and resolved episodes per instance with an annotation"
  - "Use the replay dashboard and alert timeline to explain which alerts paged, which stayed pending, and why"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit; bootstrap and report only)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 7.2: NIM Metrics Alert Replay

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.2_nim_metrics_alert_replay/lab.ipynb)

> **Synthetic data only.** Every scrape, value, pod, and GPU in this lab is made
> up by `fleet_data.py`. Nothing was recorded from a real system. Do not paste
> agency data into the lab or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn a cumulative counter into a per-second rate that stays right when a pod
   restarts.
2. Get a fleet's and each pod's P95 latency from histogram buckets, and show why
   averaging the pods' P95s hides a sick pod.
3. Run alert rules with `for` and `keep_firing_for`, and report which alerts
   stayed pending, fired, and resolved, with a note saying what happened.
4. Read the resulting dashboard and timeline and explain which pages were right.

## Scenario

You are on call for *CaseAssist*, a fictional benefits-case summarizer whose
agent calls two NVIDIA NIM pods (`nim-0`, `nim-1`). Yesterday's 60-minute busy
window is the only evidence you have: Prometheus recorded a scrape of each pod's
`/v1/metrics` and of the DCGM GPU exporter every 30 seconds. Users complained
about slow summaries, but through the busy period the averaged latency panel
stayed under the 2-second line, and the on-call engineer was paged twice for
"the same" problem. Rebuild the queries and alert rules from the raw scrapes and
decide which pages were right.

On this team every alert that fires, warning or critical, reaches the on-call
pager.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects `labkit`. No cell in this lab calls a model, so a
"no backend" message is fine. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** Python 3.10+ is enough. There is nothing to download or install
beyond this repository.

```bash
cd labs/7.2_nim_metrics_alert_replay
pip install -r requirements.txt   # installs nothing: standard library only
python3 starter.py                # walks through We Do, then lists unfinished TODOs
python3 test_lab.py               # run the self-check before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | the file you edit: three TODOs |
| `fleet_data.py` | writes the synthetic scrape text (read-only) |
| `promlite.py` | a tiny stand-in for Prometheus: parser, queries, the four rules |
| `replay_views.py` | the printed dashboard and alert report |
| `data/` | two sample scrapes you can read without running anything |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`).

**Step 1: read a raw scrape.** Run `starter.show_scrape("nim-1", 1500)`,
`starter.show_scrape("dcgm-nim-1", 1500)`, and `starter.show_metric_map()`. The
chapter's `nim_inference_*` names are illustrative. NIM 2.x passes its engine's
own metrics through, so a vLLM-based NIM exports `vllm:` names (an SGLang-based
one exports `sglang:` names), at `/v1/metrics` on port 8000, not the `/metrics`
path in the chapter's ServiceMonitor. Watch for these unit traps:

- `vllm:kv_cache_usage_perc` runs from 0 to 1 despite its name.
- `DCGM_FI_DEV_GPU_UTIL_RATIO` runs from 0 to 1. By default, DCGM exporter
  releases before 4.9 (November 2026) reported `DCGM_FI_DEV_GPU_UTIL` instead,
  from 0 to 100.
- Triton's `nv_gpu_utilization` runs from 0 to 1.
- The engine metrics NIM passes through include no GPU-utilization series. GPU
  utilization comes from DCGM.

*Why this matters:* a threshold of 95 on a 0 to 1 gauge never fires, and an
alert that never fires looks exactly like a healthy system.

**Step 2: watch a naive rate break.** `starter.naive_rate_demo()` prints
`naive: -367.26 req/s` for nim-0 at 50:30. *Why this matters:* nim-0 restarted,
and its counters began again at zero. PromQL's `rate()` treats any decrease as a
reset, and so will your TODO 1.

**Step 3: percentiles from buckets (given, as built in Lab 4.1).**
`starter.show_profiles()` runs `bucket_quantile` on the three latency shapes in
the data: healthy 0.490 s, spike 2.429 s, degraded 2.818 s. *Why this matters:*
alerts act on these estimates, not on individual request times.

**Step 4: the chapter's four rules, with current names.** Run
`starter.show_rules()` and then `starter.show_stale_rule()`. The thresholds,
`for` durations, and severities are the chapter's. Besides the new names, the
queries differ from the chapter's in four ways: latency sums buckets by `le` and
`pod`; the error rate divides `finished_reason="error"` by all finished requests
(despite its name, `vllm:request_success_total` counts every finish reason); the
GPU threshold is 0.95; and the crash-loop rule, which in the chapter needs
kube-state-metrics, is replaced by `resets()` on a request counter. *Why this
matters:* the second command shows a rule written for the old GPU metric. It
returns no series, raises no error, and never fires.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing
and the other 22 reported as `ERROR` with `NotImplementedError: TODO n`.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly.

- **TODO 1, `counter_rate(points)`.** `points` is a list of
  `(seconds, cumulative_value)` samples of one counter inside a window. Return
  the reset-aware increase divided by `t_last - t_first`: for each neighbouring
  pair add `v1 - v0`, or just `v1` when `v1 < v0` (the counter reset). Fewer than
  2 points returns `None`. Times that do not increase raise `ValueError`.
  (Prometheus also extrapolates to the edges of the window; this lab does not.
  With evenly spaced scrapes the two give nearly the same rate.)
- **TODO 2, `quantile_by(replay, metric, q, t, window_s, by=())`.** This is
  `histogram_quantile(q, sum by (<by>, le) (rate(metric_bucket[window])))`.
  `replay.window(metric + "_bucket", t, window_s)` returns
  `{label_key: points}`, where `label_key` is a sorted tuple of `(name, value)`
  pairs that includes `le` and `pod`. Take `counter_rate` of every bucket series
  and add the rates up per group and `le`. A group is the tuple of a series'
  values for the labels in `by`; `()` is the whole fleet. For each group, give
  `bucket_quantile(q, ...)` the `(float(le), rate)` pairs sorted by `le`, and
  return `{group: value}`. A series with no rate makes its group `None` (real
  PromQL would leave that series out of the sum without saying so). `q` outside
  0 to 1 raises `ValueError`.
- **TODO 3, `evaluate_rule(rule, eval_times, values)`.** `values(t)` returns
  `{instance: value}`. An instance is *active* when its value is not `None` and
  is greater than `rule.threshold`. Times that do not strictly increase raise
  `ValueError`.
  - Newly active: open an episode with `pending_at = t`.
  - Active: update `peak`; if not yet fired and `t - pending_at >= rule.for_s`,
    set `fired_at = t` (so `for_s = 0` fires at once).
  - Fired but no longer active: note the **first** such time, and keep firing
    while `t` minus that time is less than `rule.keep_firing_for_s`. Otherwise
    close the episode with `resolved_at = t`. Becoming active again clears the
    note.
  - Pending but no longer active: close it with `resolved_at = t` and
    `fired_at = None`.
  - Still open after the last time: `resolved_at = None`.

  Return `Episode` objects sorted by `(pending_at, instance)`, each with
  `summary` set to
  `f"{rule.name} on {instance}: peak {peak:.3f} > {rule.threshold:g} for {rule.for_s}s ({rule.severity})"`.

Then read your own results:

```python
import starter
r = starter.load_replay()
starter.dashboard(r)
starter.alert_report(starter.run_alerts(r), r)
starter.alert_report(starter.run_alerts(r, keep_override={"NIMHighLatency": 600}), r)

blind = r.without("nim-1", 2400, 2700)   # lose nim-1's scrapes from 40:00 to 45:00
starter.alert_report(starter.run_alerts(blind), blind)
```

In the last report, look for the alert that is no longer there.

### Hint Ladder

**Hint 1 (Gentle):** A counter only ever goes up, unless the process behind it
restarted. A percentile cannot be added or averaged, but bucket counts can be. An
alert has a memory: when did the condition first become true, and when did it
first stop being true?

**Hint 2 (Moderate):** TODO 1 is a single `zip(points, points[1:])` loop.
TODO 2 needs a `defaultdict(float)` keyed by `(group, le)`, and `dict(label_key)`
gives you the label values. TODO 3 needs a `state` dict keyed by instance,
holding `pending_at`, `fired_at`, `quiet_since`, and `peak`.

**Hint 3 (Strong):** TODO 2: `float()` reads `"+Inf"` as infinity, so converting
`le` before sorting is enough; remember which groups had a series with no rate.
TODO 3 makes two passes at each time. First, open or update each active instance,
set `quiet_since = None`, and fire it when `t - pending_at >= for_s`. Second, for
each instance in `list(state)` that is not active: if it has fired, set
`quiet_since = t` when it is `None`, and `continue` while
`t - quiet_since < rule.keep_firing_for_s`; otherwise append
`Episode(..., resolved_at=t, ...)` and delete its state. Finally append whatever
is left with `resolved_at=None`.

**Solution:** see `solution.py`.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 27 tests` and `OK` (5 guided, 6 for TODO 1, 6 for
      TODO 2, 10 for TODO 3).
- [ ] `starter.dashboard(r)` prints 12 rows and no `TODO`. At 25:00 the fleet
      P95 is `2.364` while the average of the pods' P95s is `1.654`.
- [ ] `starter.alert_report(starter.run_alerts(r), r)` prints 7 episodes, 5 of
      them fired: nim-1 latency twice (26:30 and 42:00), nim-1 GPU saturation,
      the fleet error rate, and the nim-0 restart (`STILL FIRING`). The two
      latency episodes pending from 13:00 show `PENDING ONLY`.
- [ ] With `keep_override` there are 6 episodes, and nim-1 latency is one
      episode from 26:30 to 58:30.
- [ ] With nim-1's scrapes removed, the error-rate alert is gone, one latency
      episode ends `44:00 NO DATA`, and `Data coverage` names the missed scrapes.

## Analyst path (no coding)

Run all the notebook cells. The Analyst cell prints the reference dashboard, the
alert report with and without `keep_firing_for`, and a last report in which
nim-1's scrapes were lost for five minutes. In that last report the error-rate
alert is missing, and only the `Data coverage` section tells you why. Then answer
these from the printed numbers.

1. Which alerts fired, and which only stayed pending? Under the chapter's rule
   ("warning: investigate during working hours; critical: page now"), which of
   them should have reached the pager?
2. The averaged P95 panel read 1.654 s at the busiest point. Was the 2-second
   target met?
3. The latency alert paged twice, 15.5 minutes apart. Was the second page noise?

<details>
<summary>Answers</summary>

1. Fired: nim-1 latency at 26:30 and 42:00, nim-1 GPU saturation at 30:30, fleet
   error rate at 45:00, and the nim-0 restart at 55:00, which is still firing.
   Pending only: both pods' latency from 13:00. A 1-minute window saw that spike
   at 2.429 s, but the 5-minute window diluted it to 2.071 s, which never held
   for 5 minutes. By the chapter's severity rule only the two critical alerts
   (errors and restart) should page; the latency and GPU warnings are
   working-hours capacity work.
2. No. The fleet P95 was 2.364 s and nim-1's was 2.818 s, and 7.0% of requests
   took longer than 2 s. Averaging percentiles mixes a healthy pod's good tail
   into the sick pod's bad one, and the result describes no group of requests.
3. No. The problem was sustained, with a calm stretch in the middle. With
   `keep_firing_for: 10m` it is one episode, 26:30 to 58:30 (the price: it keeps
   firing for 10 minutes after the slowness ends). What would remove the cause is
   capacity for nim-1 (KV cache 0.98, 12 requests waiting, GPU 0.97), not a
   longer `for`.

</details>

**Chat companion (optional):** paste the printed tables, and only those, into
your own ChatGPT, Claude, or Gemini with: "Here is a dashboard and alert timeline
from a two-pod LLM inference service. As my operations advisor, which alerts
should page, which should open a ticket, and what one capacity change would you
try first?"

## Independent challenge (optional, no solution provided)

1. **Burn rate.** Add the SRE Workbook's page rule for a 99.9% target (burn rate
   14.4 over both a 1-hour and a 5-minute window) and compare how it detects the
   error burst of 40:00 to 44:00 with `> 5% for 2m`. Lab 8.2A covers SLO and
   error-budget design.
2. **A/B comparison.** In a copy of `fleet_data.py`, tag 20% of nim-1's traffic
   `model_version="v2"`, then compare P95 and errors with
   `by=("model_version",)`.
3. **Anomaly detection.** Flag the minutes where the token rate
   (`vllm:generation_tokens_total`) is more than 3 rolling standard deviations
   from a 10-minute baseline, and compare the flags with the alerts.
4. **A dead scrape should alert.** Prometheus records `up = 0` when a scrape
   fails. Add a rule for it (and think about `absent()` for a metric that is
   renamed), then run it on `blind`.
5. **Real hardware.** On a test system you are allowed to use, save three
   scrapes from DCGM exporter (`:9400/metrics`) or a NIM (`:8000/v1/metrics`),
   and run your functions on them. Keep real metrics off public tools.

## Key Points

- Rate counters; never subtract them raw. Restarts reset counters.
- Sum histogram buckets by `le` (and `pod`), then take the quantile. Averaging
  per-pod P95s hid nim-1.
- A `for` duration filters short spikes, not sustained problems that come and go.
  `keep_firing_for` merges the flaps; only a capacity fix removes the cause.
- Check names, units, and sources against the versions you run. NIM reports
  requests, latency, tokens, queue, and KV cache; GPU utilization comes from
  DCGM; both renamed metrics in recent releases.
- No data is not good news. A gap or a renamed metric silences an alert, so
  report coverage and alert on missing data.
- Metrics show what happened and where; logs show why.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Reset-safe counter rates | 7.2: Prometheus counter rates, including counter resets | We Do 2; TODO 1 | `TestTodo1CounterRate` (6) |
| Fleet and per-pod P95 from buckets | 7.2: P95 latency from histogram buckets, aggregated by le | We Do 3; TODO 2; dashboard | `TestTodo2QuantileBy` (6) |
| Alert evaluator with `for` and `keep_firing_for` | 7.2: actionable Prometheus alert rules | We Do 4; TODO 3 | `TestTodo3EvaluateRule` (10) |
| Explain pages and pendings | 7.2: alert rules; 7.2: NVIDIA inference metric sources and units | We Do 1 and 4; alert report; Analyst path | `test_todo3_replay_alert_table`, `test_todo3_gaps_are_reported_not_read_as_health`, `TestGuided.test_parse_sample_scrape` |

## Further reading

Read on 2026-12-07. Metric names change between releases, so check the page for
the version you run.

- [NIM for LLM and VLM: Logging and Observability](https://docs.nvidia.com/nim/large-language-models/latest/reference/logging-and-observability.html)
  (2.1.7: engine metrics pass through unchanged at `/v1/metrics`)
- [vLLM: Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
- [NIM for LLMs 1.14 Observability (archived)](https://archive.docs.nvidia.com/nim/large-language-models/1.14.0/observability.html)
  (the unprefixed names of the 1.x line)
- [DCGM exporter 4.9.0 release notes](https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0)
  (field renames and unit changes)
- [DCGM Exporter metrics reference](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html)
  (labels; on the date read, its table still listed the older field names)
- [Triton Inference Server: Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)
- [Prometheus: Alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/)
- [Prometheus: Query functions](https://prometheus.io/docs/prometheus/latest/querying/functions/)
- [Prometheus: Jobs and instances](https://prometheus.io/docs/concepts/jobs_instances/)
  (the `up` series)
- [Google SRE Workbook: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)

**About the replay.** The histogram bucket bounds, label values, model name, and
every number are the lab's own, not NIM defaults. A real engine exports one
`vllm:request_success_total` series per finish reason; the replay writes only
`stop` and `error`. The replay attaches `pod` to DCGM series as a scrape-target
label; in Kubernetes mode the exporter can add pod labels itself. `resets()`
only notices a restart if the counter is lower at the next scrape, so a real
cluster should also watch the container restart counter, as the chapter does.
