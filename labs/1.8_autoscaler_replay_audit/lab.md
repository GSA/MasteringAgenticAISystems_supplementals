---
title: "Replay an Agent Autoscaler Against a Deadline-Day Spike and Audit Its Manifest Before Launch"
chapter: "1.8"
knowledge_items:
  - "1.8: queue-to-compute ratio as the primary user-facing autoscaling metric, and why CPU and GPU utilization mislead for LLM agents"
  - "1.8: multi-metric HPA decision (ceil(current x current/target) per metric, tolerance, highest count wins, minReplicas/maxReplicas bounds)"
  - "1.8: asymmetric behavior policies (fast scale-up, cautious scale-down with stabilization windows and rate limits) that prevent thrashing"
  - "1.8: production deployment guardrails: requests equal limits, liveness vs readiness probes sized to model load time, minReplicas for fault tolerance, maxReplicas from budget, stateless routing"
prerequisites:
  - "Chapter 1.8 read first (Chapter 1.6 on state helps but is not required)"
  - "Comfortable reading Python functions, dicts, lists, and JSON"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Compute an autoscaler's replica recommendation from several agent metrics, applying tolerance, highest-wins, and min/max bounds"
  - "Apply stabilization windows and rate-limit policies so the autoscaler scales up fast and down cautiously"
  - "Audit a Deployment, Service, and HPA manifest against pre-launch rules for probes, resources, replica bounds, budget, scaling metric, behavior, and routing"
  - "Replay six autoscaling configurations against a four-hour traffic trace and choose one using breach minutes, cost, and scaling reversals"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.8: Autoscaler Replay and Manifest Audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.8_autoscaler_replay_audit/lab.ipynb)

> **Synthetic data only.** The agency, the agent, the traffic, and the manifests
> in this lab are made up. Do not paste agency data into the lab, a prompt, or
> the notebook.

## Objectives

By the end of this lab you will be able to:

1. Work out how many pods an autoscaler should ask for when several metrics
   disagree, using a tolerance band, the highest count, and the minimum and
   maximum bounds.
2. Limit how fast that number may change, so capacity is added quickly and
   removed cautiously.
3. Check a Kubernetes Deployment, Service, and HorizontalPodAutoscaler (HPA)
   against pre-launch rules before anything is deployed.
4. Replay six configurations against a four-hour traffic trace and choose one by
   breach minutes, cost, and scaling reversals.

## Scenario

You run the platform for *FileRight Assistant*, a fictional state tax-filing help
agent. On deadline day, a quiet morning gives way to business hours, then traffic
jumps to more than three times business-hours load within ten minutes, and each
new agent pod needs three minutes to load its model before it can serve. A
colleague has drafted the launch manifest. Your job is to build the autoscaler's decision logic, replay it against
last year's deadline-day trace, and audit the draft before it ships. Get it wrong
and filers wait in a queue during the busiest hour of the year, or the agency
pays for twenty idle pods all morning.

A **pod** is one running copy of the agent. A **breach minute** is a minute in
which the queue-to-compute ratio is above 1,000 milliunits: requests wait longer
than they take to process.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model if there is one
(`google.colab.ai`, free, no key). No graded part uses a model. The Colab machine
is temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install. Keep the lab inside the
repository's `labs/` folder, because the self-check uses `labs/_kit`.

```bash
cd labs/1.8_autoscaler_replay_audit
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: three functions to write |
| `autoscale_env.py` | Provided: the trace, the metrics, three audit rules, the replay loop, the reports |
| `manifests/draft.json` | The colleague's launch manifest |
| `manifests/reference.json` | The chapter's worked example, adapted to this agent |
| `test_lab.py` | The self-check |
| `solution.py` | Reference implementation |

The metric formulas in `autoscale_env.py` are a teaching model, not NVIDIA NIM
telemetry, and the autoscaler here is a simplified copy of the Kubernetes one.
[^simplified] The manifests follow the chapter's text where its code snippets
differ from it.[^snippets]

## We Do (Guided, about 15 minutes)

Open `starter.py`. Run each step in the notebook, or in a Python shell started in
the lab folder (`from starter import *`).

**Step 1: read the trace.** Run `show_trace()`. It prints 24 rows, one per 10
minutes, with the pods needed to keep each one at 80% load (requests per second
divided by 40, rounded up). The quiet morning is 60 requests per second (2 pods,
but the configuration's floor is 3). Business hours swing between 240 and 160
every 3 minutes (6 and 4 pods). The deadline plateau is 760 (19 pods). *Why this
matters:* capacity planning starts from demand.

**Step 2: take metric snapshots.** Run `observe(240, 6)`, `observe(160, 6)`, and
`observe(760, 14)`. The arguments are requests per second and ready pods.

| Snapshot | Queue ratio (target 800) | GPU % (target 75) | Requests/s per pod (target 50) | CPU % (target 75) |
|---|---|---|---|---|
| `observe(240, 6)` | 800 | 75 | 40.0 | 40 |
| `observe(160, 6)` | 229 | 50 | 26.7 | 33 |
| `observe(760, 14)` | 1800 | 97 | 54.3 | 45 |

*Why this matters:* look at the overloaded row. CPU stalls at 45%, below its
target, so a CPU rule would never add a pod. GPU utilization saturates at 97%, so
it can never ask for more than about 1.3 times the ready pods. The queue ratio is
2.25 times its target (1,800 is the most this model reports). This is the
chapter's argument for choosing metrics, in numbers.

**Step 3: price the safe answer.** Run
`print_summary(simulate(variant("static_peak")))`: 20 pods all the time gives 0
breach minutes, 80.00 pod-hours, and $480.00. It needs none of your code, because
the minimum equals the maximum. *Why this matters:* this is the chapter's cost
baseline. Autoscaling has to beat it without making filers wait much longer.

**Step 4: run the rules that exist.** Run
`provided_checks(variant("draft"))`. It reports R3 (the memory request, 8Gi, does
not equal the limit, 16Gi) and R8 (the Service pins each client to one pod with
`sessionAffinity: ClientIP`). *Why this matters:* these rules are cheap, give the
same answer every time, and run before anything is deployed. You write the other
five.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The last line is `FAILED (errors=18, skipped=1)`. The
errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The metric names `Q`, `G`, `R`,
and `C` are constants from `autoscale_env.py`.

**TODO 1: how many pods would put every metric back on target?**

`desired_replicas(ready: int, total: int, observed: dict[str, float], targets: list[tuple[str, float]], min_r: int, max_r: int, tolerance: float = 0.1) -> tuple[int, str]`

- `ready` pods are serving; `total` includes pods still loading their model.
- For each `(name, target)` in order, skip it if `name` is missing from
  `observed`. Otherwise set `ratio = observed[name] / target`.
- If `abs(ratio - 1) <= tolerance`, recommend `total`. Otherwise recommend
  `math.ceil(round(ready * ratio, 6))`. It uses `ready` because only ready pods
  produced the reading; rounding first stops floating-point dust from adding a
  pod.
- Return the highest recommendation, clamped to `[min_r, max_r]`, and the name of
  the first metric that gave it (the "driver").
- No ready pods: return `(clamped total, "no_ready_pods")`. Every metric skipped:
  `(clamped total, "no_metrics")`. Empty `targets`: raise `ValueError`.

**TODO 2: how far may the autoscaler move right now?**

`next_replicas(total: int, history: list[int], behavior: dict, min_r: int, max_r: int) -> int`

- `history` lists the desired counts, oldest first, ending with the current
  minute's. One tick is 60 seconds.
- `wu = behavior["scaleUp"]["stabilizationWindowSeconds"] // 60`, and `wd`
  likewise for `scaleDown`. `up_rec = min(history[-(wu+1):])` and
  `down_rec = max(history[-(wd+1):])`. A short history uses what exists.
- Start with `rec = total`. If `rec < up_rec`, set `rec = up_rec`. If
  `rec > down_rec`, set `rec = down_rec`.
- Going up, each policy allows at most `total + ceil(total * value / 100)`
  (`Percent`) or `total + value` (`Pods`). `selectPolicy` `"Max"` (the default)
  takes the largest allowance, `"Min"` the smallest, and `"Disabled"` keeps
  `total`. Cap `rec` at the allowance.
- Going down, each policy allows going no lower than
  `total - ceil(total * value / 100)` or `total - value`. `"Max"` takes the
  lowest floor (the biggest step), `"Min"` the highest, and `"Disabled"` keeps
  `total`.
- Clamp the result to `[min_r, max_r]`.

**TODO 3: what would fail on launch day?**

`audit(objects: list[dict], ctx: AuditContext = DEFAULT_CONTEXT) -> list[Finding]`

Return `provided_checks(objects)` plus the five rules below, sorted by rule
number. Build each finding as `Finding(rule, RULES[rule][0], target, message)`,
where `target` names the object at fault. Absent fields take the Kubernetes
default shown in parentheses. A missing Deployment or HPA raises `ValueError`.

| Rule | Report a finding when |
|---|---|
| R1 LIVENESS_STARTUP | a container has a `livenessProbe` and `initialDelaySeconds` (0) + `periodSeconds` (10) × `failureThreshold` (3) is less than `ctx.model_load_s`. Equal passes.[^probe] |
| R4 MIN_REPLICAS_HA | the HPA's `minReplicas` (1) is below 2 |
| R5 MAX_REPLICAS_BUDGET | `maxReplicas × ctx.pod_hourly_usd × ctx.hours_per_month` is more than `ctx.monthly_budget_usd`. The message shows that worst case formatted like `$432,000`. |
| R6 QUEUE_METRIC | no metric of type `Pods` has a name containing `queue_to_compute` |
| R7 ASYMMETRIC_BEHAVIOR | the `scaleDown` window (300) is not strictly greater than the `scaleUp` window (0) |

Then run `compare()` (provided). It audits and replays all six configurations and
prints one row for each.

### Hint Ladder

**Hint 1 (Gentle):** An autoscaler asks two questions every minute: "how many
pods would put each metric back on target?" and "how far am I allowed to move
right now?" Keep them in separate functions.

**Hint 2 (Moderate):** TODO 1 is the HPA formula
`desired = ceil(current × value / target)`; for example, 2 pods at queue 50
against a target of 20 gives `ceil(2 × 50/20) = 5`. Take the maximum across
metrics. TODO 2: the up window uses `min`, the down window `max`, then the
policies cap the step. TODO 3: `find(objects, kind)`, then `.get(key, default)`.

**Hint 3 (Strong):**
- `desired_replicas`: set `best = None`; for each `name, tgt` in `targets` that
  is in `observed`, compute
  `rec = total if abs(ratio - 1) <= tolerance else math.ceil(round(ready * ratio, 6))`,
  and `if best is None or rec > best: best, driver = rec, name`. Handle the empty
  list and `ready == 0` before the loop.
- `next_replicas`: compute `up_rec` and `down_rec`, then `rec = total`,
  `rec = max(rec, up_rec)`, `rec = min(rec, down_rec)`, then the policy list for
  the direction you are moving, then clamp. Percent steps round **up** (10% of 15
  pods removes 2).
- `audit`: for R5 use `f"${worst:,.0f}"`. For R7, read each window with
  `behavior.get("scaleUp", {}).get("stabilizationWindowSeconds", 0)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=1)`: all 23
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `compare()` (or `python3 starter.py`) prints exactly this table:

| policy | audit findings | breach min | pod-minutes | pod-hours | cost $ | scale events | reversals | peak pods |
|---|---|---|---|---|---|---|---|---|
| static_peak | 0 | 0 | 4800 | 80.00 | 480.00 | 0 | 0 | 20 |
| cpu_only | 1 (R6) | 165 | 720 | 12.00 | 72.00 | 0 | 0 | 3 |
| gpu_only | 1 (R6) | 25 | 2233 | 37.22 | 223.30 | 21 | 1 | 19 |
| symmetric | 1 (R7) | 41 | 2354 | 39.23 | 235.40 | 64 | 25 | 20 |
| reference | 0 | 13 | 2385 | 39.75 | 238.50 | 22 | 3 | 20 |
| draft | 6 | 163 | 2536 | 42.27 | 253.60 | 126 | 85 | 36 |

Cost is pod-minutes × $0.10 ($6 per pod-hour). A reversal is a scale event in the
opposite direction to the one before it. To see single decisions, run
`print_ticks(simulate(variant("reference")), 118, 132)`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. `test_todo2_replay_matches_reference_numbers` replays all six rows, so it
needs TODO 1 as well.

**Optional, not graded: a model as second reviewer.** If you have a model backend
(Colab has one; locally see `labs/_kit/README.md` and run
`pip install -r ../_kit/requirements.txt`), the notebook's optional cell asks it
to review the draft against the same rules and prints where it agrees with your
audit. `python3 test_lab.py --live` (in Colab: `%run test_lab.py --live`) passes
if, in 2 of 3 tries, the model returns valid JSON naming at least 3 of the draft's
6 broken rules. It makes at most 9 calls and skips without a backend. A model
that misses a rule, or invents one, is the lesson: it can help a reviewer, but it
is not a launch gate.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution's `compare()`. Read its table and answer:

1. Which configuration would you approve, and what does it save over running 20
   pods all the time?
2. `cpu_only` is the cheapest. Why reject it?
3. What does the draft manifest risk?

<details>
<summary>Answers</summary>

1. `reference`: $238.50 against $480.00 over four hours, about 50% less. The
   price is 13 breach minutes, all while demand was climbing: 4 when offices
   opened and 9 in the deadline spike. If those 13 minutes are not acceptable,
   the argument is for more headroom before a known deadline, not for CPU or
   GPU scaling.
2. CPU never passed 45%, so it never scaled. Filers waited through 165 of the 240
   minutes.
3. Six audit findings, 163 breach minutes, 85 reversals, a peak of 36 pods, and a
   ceiling that allows $432,000 a month against a $90,000 budget.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the printed table: "Here is a table comparing six autoscaling
configurations for a public-service agent on a deadline day. Which should we
approve, and what one metric should we alert on?"

## Independent challenge (optional, no solution provided)

1. **Caching.** An 80% cache hit rate leaves 20% of requests for the model
   (chapter §Redis: Distributed Caching). Pass the scaled-down trace to
   `simulate(variant(name), trace)` for each configuration and add the cache's
   cost.
2. **Bot surge.** Add 30 minutes of 3× low-value traffic to the trace. Compare
   raising `maxReplicas` with rate limiting the surge (chapter §Autoscaling
   Economics and Cost Guardrails).
3. **Spot mix.** The chapter keeps user-facing traffic on on-demand instances.
   Test why: price pods above 10 at 70% off, add a reclaim that removes 4 pods in
   the middle of the plateau (copy the `replay` loop), and compare the savings
   with the extra breach minutes.

## Key Points

- Scale on what users feel. CPU-only scaling never added a pod (165 breach
  minutes), because CPU stalled at 45%. GPU-only scaling reacted, but too slowly:
  25 breach minutes against 13.
- Highest-wins means any one metric can trigger a scale-up, but a scale-down
  needs every metric to agree.
- Asymmetry pays. Symmetric scaling cost about the same ($235.40 against $238.50)
  but breached for 41 minutes with 25 reversals, because pods it removed had to
  be added again and reload the model.
- `maxReplicas` is a budget control, not only a capacity number: the draft's 100
  pods allow $432,000 a month.
- A liveness probe restarts a pod, and a readiness probe only stops its traffic.
  Give liveness more time than the model takes to load.
- Static rules flagged, before launch, the configurations that later misbehaved
  (R6, R7). They do not judge cost: `static_peak` passes every rule and is the
  most expensive row.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Compute a multi-metric replica recommendation | 1.8: multi-metric HPA decision; 1.8: queue-to-compute ratio | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1DesiredReplicas` (all 5) |
| Scale up fast, down cautiously | 1.8: asymmetric behavior policies | You Do, TODO 2 | `test_lab.py::TestTodo2NextReplicas` (the 6 behavior tests) |
| Audit a manifest before launch | 1.8: production deployment guardrails | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3Audit` (all 6) |
| Replay and choose a configuration | 1.8: queue-to-compute ratio; asymmetric behavior; guardrails | We Do, Steps 1 and 3; `compare()` | `test_todo2_replay_matches_reference_numbers`; `test_todo3_variants_flagged`; the Self-Check table |

## Further reading

- Kubernetes, "Horizontal Pod Autoscaling,"
  <https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/>.
  The algorithm TODO 1 and TODO 2 simplify.
- Kubernetes, "Configure Liveness, Readiness and Startup Probes,"
  <https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/>.
  Startup probes are the production answer to slow model loads.
- Kubernetes, "kubectl apply,"
  <https://kubernetes.io/docs/reference/kubectl/generated/kubectl_apply/>.
- Maggie Zhang et al., "Scaling LLMs with NVIDIA Triton and NVIDIA TensorRT-LLM
  Using Kubernetes," NVIDIA Technical Blog, October 22, 2024,
  <https://developer.nvidia.com/blog/scaling-llms-with-nvidia-triton-and-nvidia-tensorrt-llm-using-kubernetes/>.
  Defines a queue-to-compute ratio (queue time divided by compute time) and
  autoscales on it, for Triton Inference Server.

[^simplified]: The real HPA decides every 15 seconds by default, not every 60,
    and it is more careful than this copy about pods that are not ready and
    metrics that are missing (for example, it will not scale down on a partial
    set of metrics). The metric names in the manifests are the chapter's custom
    metrics: a real cluster needs a metrics adapter to supply them.

[^snippets]: Three places where the chapter's snippets differ from its text; the
    lab follows the text. The behavior snippet (`code_06`) scales up by 50% or 2
    pods, the text by 100% or 4 pods. The probe snippet (`code_03`) uses a
    readiness delay of 30 s with a 5 s period and a liveness period of 10 s,
    while the section on health checking says 60 s, 10 s, and 30 s. The text
    mentions `targetCPUUtilizationPercentage`, an `autoscaling/v1` field, while
    the snippets (and this lab) use `autoscaling/v2`. Each manifest here is one
    JSON file of `kind: List`, a form `kubectl apply` reads.

[^probe]: R1 is a rule of thumb that is up to one period generous. The kubelet
    probes at `initialDelaySeconds` and then every `periodSeconds`, so the last
    allowed failure arrives about one period sooner than the sum suggests. Leave
    a margin, as `reference.json` does.
