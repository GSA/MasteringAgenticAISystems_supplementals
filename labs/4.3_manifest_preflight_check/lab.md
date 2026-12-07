---
title: "Preflight-Check an Agent's Kubernetes Bundle Before It Restart-Loops"
chapter: "4.3"
knowledge_items:
  - "4.3: resource requests (scheduling) and limits (isolation) for CPU, memory, and GPU, including nvidia.com/gpu allocation"
  - "4.3: readiness versus liveness probes for agents that load large models, and the startup-time allowance a slow model load needs"
  - "4.3: manifest validation before deployment: required selector, labels that connect Services and HPAs to pods, and referenced PVCs"
  - "4.3: namespace ResourceQuotas, rolling-update strategy (gradual versus simultaneous), pod security contexts, and StatefulSets for per-pod storage"
prerequisites:
  - "Chapter 4.3 read first (the Kubernetes half; the edge half is not needed)"
  - "Comfortable reading Python functions, dicts, and JSON or YAML"
  - "A Google account for Colab, or Python 3.10+ locally; no API key and no Kubernetes cluster are needed for any graded part"
learning_objectives:
  - "Check a container's CPU, memory, and GPU requests and limits using Kubernetes quantity units and the GPU allocation rules"
  - "Simulate startup, liveness, and readiness probes for a slow-loading model and report restarts, time to serving, and traffic sent before the model is ready"
  - "Fix a draft agent bundle until all ten preflight rules pass, including a GPU quota that constrains the rolling-update strategy"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 4.3: Manifest Preflight Check

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.3_manifest_preflight_check/lab.ipynb)

> **Synthetic data only.** The help desk, the agents, the images, and the
> manifests in this lab are made up. Do not paste agency data or real manifests
> into the lab, a prompt, or the notebook. Do not apply these manifests to any
> cluster.

## Objectives

By the end of this lab you will be able to:

1. Check a container's CPU, memory, and GPU requests and limits, reading
   Kubernetes units such as `500m` and `16Gi` and applying the rules for GPUs.
2. Work out what three health probes do to an agent that loads a large model
   slowly: how often it is restarted, when it starts serving, and how long it is
   offered traffic it cannot answer.
3. Fix a draft bundle until all ten preflight rules pass, including a GPU quota
   that limits how a new version can be rolled out.

## Scenario

You run the platform for *GrantDesk*, a fictional state grants help desk. A
coordinator agent routes applicant questions to a GPU-backed policy-expert
agent. That agent loads an 8-billion-parameter model in about 150 seconds on a
warm node and up to 240 seconds on a cold one. A colleague adapted the manifests
from a tutorial. In the last pilot, the policy-expert pods restart-looped while
the Service sent applicants to pods that could not answer. The grant deadline is
next week: preflight-check the bundle, explain every finding, and ship a version
that passes.

The files you have were edited again after that pilot, so check what they say now
rather than what the pilot did.

A **manifest** describes one object you want Kubernetes to run, and a **bundle**
is the set of them that ships together. A **pod** is one running copy of an
agent. A **probe** is a health check the **kubelet** (the Kubernetes agent on each
machine) runs against a container. A **quota** caps what one namespace may ask
for. During a rolling update, **surge** pods are the extra ones started before old
ones stop.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model if there is one
(`google.colab.ai`, free, no key). No graded part uses a model. The Colab machine
is temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install. Keep the lab inside the
repository's `labs/` folder, because the self-check uses `labs/_kit`.

```bash
cd labs/4.3_manifest_preflight_check
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: three functions to write |
| `k8s_env.py` | Provided: reading and printing the bundle, eight of the ten rules, the reports |
| `manifests/draft.json` | The colleague's bundle: nine objects in one JSON file |
| `test_lab.py` | The self-check |
| `solution.py` | Reference implementation |

The bundle is stored as JSON (a `kind: List` file, which `kubectl apply -f` also
reads) so that no YAML library is needed. `to_yaml()` shows it in the familiar
form. The simulator is a teaching model of the kubelet, and the rules are a
teaching subset of what Kubernetes checks.[^model]

## We Do (Guided, about 10 minutes)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: read the bundle.**

```python
draft = load_bundle("manifests/draft.json")
show(draft)
print(to_yaml(find(draft, "Deployment", "policy-expert")[0]))
```

`show` prints a nine-row inventory: kind, name, replicas, and ports. `find`
always returns a list. *Why this matters:* a release is a set of objects linked
by labels and names, and breakage hides in those links.

**Step 2: run the rules that exist.** `print_findings(provided_findings(draft))`
prints 4 findings:

| Rule | What it found |
|---|---|
| K2 | The policy-expert Service selects 0 pods. Its selector says `component: policy`; the pods say `component: policy-expert`. |
| K6 | The policy-expert container has no `readinessProbe`. |
| K8 | `Recreate` stops all 3 pods before starting new ones. |
| K9 | The container is not least-privilege. |

*Why this matters:* each rule is a few lines of code over dictionaries. This is
the chapter's "validate before you deploy" habit, and none of these four stops a
manifest from being accepted by a default cluster.

**Step 3: do the quota math.** `quota_report(draft)` adds up what the namespace
would ask for at its peak and compares it with `grantdesk-quota`:

| Quota key | Peak requests | Quota | Check |
|---|---|---|---|
| requests.cpu | 18.5 | 24 | PASS |
| requests.memory | 135Gi | 160Gi | PASS |
| requests.nvidia.com/gpu | 8 | 8 | PASS |

Peak pods for an autoscaled Deployment is the HorizontalPodAutoscaler (HPA)
maximum, here 8, plus the rolling-update surge (0 for now, because `Recreate`
never runs extra pods).[^quota] *Why this matters:* the
GPU quota is the tightest constraint, with nothing to spare, and TODO 3 runs
into it.

**Step 4: read the catalog.** `print_rules()` lists K1 to K10 and what must be
true for each. K4 is checked by your TODO 1 and K7 by your TODO 2.[^rules]

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The summary reads `FAILED (errors=16, skipped=1)`. The
errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1: can this container be scheduled and contained?**

`check_resources(container: dict) -> list[str]`

Requests drive scheduling and quota; limits cap the container. Return the
problems as messages, in this order. A missing `resources` gives 4 messages.

For `cpu`, then for `memory`:

- `'cpu' request missing`
- `'cpu' limit missing`
- if both are present and the request is larger than the limit (compare them with
  `parse_quantity`), `'memory' request 16Gi exceeds limit 12Gi`, with the two
  values as written in the manifest

Then, only if `nvidia.com/gpu` (the constant `GPU_KEY`) appears in requests or
limits, add the **first** of these that applies:

- any value is not a whole number: `'nvidia.com/gpu' must be a whole number`
- there is a request without a limit: `'nvidia.com/gpu' request without limit`
- the request and limit differ: `'nvidia.com/gpu' request must equal limit`

A GPU limit with no request is valid. The single quotes are part of each message.

**TODO 2: when is the pod killed, and when does it get traffic?**

`simulate_pod(probes: dict, load_s: int, horizon_s: int = 900, hang_at_s: int | None = None) -> PodTimeline`

Play one pod forward, one second at a time.

- **Inputs.** Whole seconds. `probes` has the keys `startup`, `liveness`, and
  `readiness`; a value of `None`, or a missing key, means no such probe. Field
  defaults are `initialDelaySeconds` 0, `periodSeconds` 10, and
  `failureThreshold` 3. Ignore other fields.
- **Errors.** Raise `ValueError` if `load_s < 0`, `horizon_s <= 0`, or any period
  or threshold is below 1.
- **Healthy.** Each run of the container starts at age 0. A probe succeeds at age
  `c` when `c >= load_s` and (`hang_at_s` is `None` or `c < hang_at_s`).
- **Probe times.** A probe fires at ages `initialDelaySeconds + k × periodSeconds`
  (k = 0, 1, 2, ...). Liveness and readiness use only the times at or after
  `startup_ok`: the age of the startup probe's first success, or 0 if there is no
  startup probe.
- **Startup.** `failureThreshold` failures before any success kill the container
  at that probe time (event `kill:startup`). The first success sets `startup_ok`
  (event `startup-ok`).
- **Liveness.** A success resets the failure count. The `failureThreshold`-th
  failure in a row kills the container (event `kill:liveness`).
- **Readiness.** The pod starts NotReady. A success makes it Ready (event
  `ready`). While Ready, `failureThreshold` failures in a row make it NotReady
  (event `unready`). With no readiness probe, the pod is Ready from
  `startup_ok`. A change at age `c` applies from second `c`. Nothing happens at
  or after the age of a kill.
- **Restarts.** Kill number `n` starts the next run at the kill time plus
  `min(10 × 2^(n−1), 300)` seconds. The new run is at age 0, NotReady, with the
  model not loaded. Record a `start` event for every run, including the first at
  second 0. Stop when the next start time is `horizon_s` or later.
- **Result.** `PodTimeline(restarts, first_serving_at, broken_traffic_s, state, events)`:
  - `restarts`: the number of kills.
  - `first_serving_at`: the first second (counted from the pod's start) that is
    both Ready and healthy, else `None`.
  - `broken_traffic_s`: how many seconds the pod was Ready but not healthy.
  - `state`: `"Ready"` if the pod is running and Ready at `horizon_s − 1`;
    otherwise `"CrashLoopBackOff"` if `restarts > 0`; otherwise `"NotReady"`.
  - `events`: `(second, label)` pairs in time order. At the same second the order
    is `start`, `startup-ok`, `ready` or `unready`, then the kill.

**TODO 3: ship a bundle that passes.**

`fix_bundle(objects: list[dict]) -> list[dict]`

- Return a patched **deep copy** of the draft for which `lint(fixed) == []`. Do
  not change the input.
- Keep every object, name (containers too), and image. Do not change the quota,
  the HPA bounds, `replicas`, or the GPU count of 1.
- The policy-expert container must use a `startupProbe`, and its liveness
  `periodSeconds × failureThreshold` must stay at 60 or less, so that a hang is
  still caught fast.

`lint` (provided) runs all ten rules, so it needs TODO 1 and TODO 2 first. Then
run `compare_probe_designs()` and
`print_findings(lint(fix_bundle(load_bundle("manifests/draft.json"))))`.

### Hint Ladder

**Hint 1 (Gentle):** Kubernetes judges a slow model by two clocks: when it gives
up and kills the container, and when it starts sending traffic. Which probe owns
each clock, and which may be very patient?

**Hint 2 (Moderate):**

- TODO 1: `parse_quantity(req[k]) > parse_quantity(lim[k])`. For the GPU, check
  `parse_quantity(v).is_integer()` first.
- TODO 2: per run, find the kill age first (the earliest startup or liveness
  kill), then walk readiness up to it. A dictionary `{age: ready}` makes the
  per-second count easy. A single loop over every second also works.
- TODO 3: fix one finding at a time and run `lint` again. The obvious rollout fix
  trips K5. Why?

**Hint 3 (Strong):** write `iD` for `initialDelaySeconds`, `p` for
`periodSeconds`, and `fT` for `failureThreshold`.

- TODO 2: startup kills at `iD + (fT-1)*p` if no success has come by then.
  Liveness kills at the `fT`-th consecutive failure at or after `startup_ok`. The
  next run starts at `t0 + kill_c + min(10 * 2**(kills-1), 300)`, where `t0` is
  this run's start and `kill_c` the age at the kill.
- TODO 3, the patches:
  - Service selector `component: policy-expert`.
  - Limits `memory: 16Gi` and `nvidia.com/gpu: 1`.
  - A `startupProbe` on `/health` with `periodSeconds: 10, failureThreshold: 30`.
  - Liveness `periodSeconds: 10, failureThreshold: 3`.
  - A `readinessProbe` on `/ready`.
  - Container `securityContext: {runAsNonRoot: true, allowPrivilegeEscalation: false}`.
  - `RollingUpdate` with `maxSurge: 0, maxUnavailable: 1`. The default surge adds
    2 GPU pods above the HPA maximum of 8.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=1)`: all 21
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2, 4 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `compare_probe_designs()` prints exactly the table below, and
      `print_findings(lint(fix_bundle(...)))` prints `0 findings`.

| design | load s | state | restarts | first serving s | broken traffic s | hang detected after s |
|---|---|---|---|---|---|---|
| chapter | 150 | CrashLoopBackOff | 6 | none | 540 | 30 |
| chapter | 240 | CrashLoopBackOff | 6 | none | 540 | 30 |
| long_delay | 150 | Ready | 0 | 150 | 0 | 110 |
| long_delay | 240 | CrashLoopBackOff | 4 | none | 0 | 110 |
| startup | 150 | Ready | 0 | 150 | 0 | 20 |
| startup | 240 | Ready | 0 | 240 | 0 | 20 |

The three designs are in `DESIGNS`. `chapter` is the tutorial's: liveness after
60 s, every 15 s, and no readiness probe. `long_delay` waits 180 s before checking
liveness and adds a readiness probe. `startup` uses all three probes. Each run
watches the pod for 900 s. The last column comes from a separate run in which the
model loads in 60 s and the process stops answering at 90 s; it counts the
seconds from then to the first kill.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The `test_todo3_*` tests also need TODO 1 and TODO 2.

**Optional, not graded: a model as second reviewer.** If you have a model backend
(Colab has one; locally see `labs/_kit/README.md` and run
`pip install -r ../_kit/requirements.txt`), the notebook's optional cell asks it
to review the draft against the same ten rules and prints which findings it
matched, missed, and added. It uses 1 call (3 at most). `python3 test_lab.py
--live` (in Colab: `%run test_lab.py --live`) passes if, in 2 of 3 tries, the
model returns valid JSON that names at least 3 of the draft's 6 distinct
(rule, object) pairs. It makes at most 9 calls and skips without a backend. A
model reviewer can find plausible issues, but it is not a launch gate.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution: the probe comparison, then the findings for the draft and
for the fixed bundle. Read them and answer:

1. Which probe design would you approve, and why is "raise
   `initialDelaySeconds`" not enough?
2. The tutorial design (`chapter`) has a liveness probe and is Ready immediately.
   What does that cost?
3. Why does the obvious rollout fix fail the preflight?

<details>
<summary>Answers</summary>

1. `startup`. It is Ready at 150 s or 240 s with 0 restarts, and it caught the
   hang in 20 s. `long_delay` works on a warm node but restart-loops on a cold one
   (4 restarts at 240 s), and because it checks nothing for 180 s, a hang that
   starts at 90 s goes unnoticed for 110 s. A longer delay would stop the loop and
   make that blind spot longer.
2. 6 restarts in 15 minutes, it never serves, and for 540 s it is marked Ready, so
   a Service would send it requests it cannot answer.
3. The default surge (25%, rounded up) adds 2 pods above the HPA maximum of 8.
   That plans for 10 GPUs and 167Gi against a quota of 8 GPUs and 160Gi. Rolling
   with no surge and one pod unavailable keeps at least 2 of 3 pods serving. The
   price is a slower rollout with one pod fewer while it runs.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the printed probe table: "Here is a table comparing three
health-probe designs for an AI agent that takes 150 to 240 seconds to load its
model. As my advisor, which design should we standardize on, and what alert
should we add?"

## Independent challenge (optional, no solution provided)

1. **Run it for real** with kind, minikube, or Docker Desktop, on a throwaway
   cluster on your own machine. Do not apply `draft.json`: its images do not
   exist. Write one stand-in Deployment that runs `python:3.12-slim` with the
   command `sh -c "sleep 150; python -m http.server 8000"`, probes on `/` port
   8000, and no GPU. Watch `kubectl get pods -w` restart-loop under the tutorial
   probes, then add the `startupProbe` and watch again. `save_bundle()` writes a
   `kind: List` file that `kubectl` reads. Expect your timings to differ from the
   simulator's.[^model]
2. **Rule K11.** Flag a StatefulSet vector store that no NetworkPolicy selects,
   then write a policy that admits only the coordinator and the policy-expert
   (chapter §Production Implementation Details). A policy has an effect only if
   the cluster's network plugin enforces it.
3. **Right-size.** Set memory requests at your 75th-percentile use and limits at
   the 95th (chapter §Common Misconceptions), then check K5 again.
4. **Edge sizing.** Compute the FP32, INT8, and INT4 sizes of a 7-billion-parameter
   model (28, 7, and 3.5 GB). Does any fit a 4 GB device while leaving 1 GB free?
   If not, what would you change (chapter §Model Optimization Techniques)?

## Key Points

- Requests drive scheduling and quota; limits cap the container. A GPU goes in
  limits, and a GPU request, if written, must equal the limit.
- Liveness decides when to kill; readiness decides when to send traffic. The
  tutorial probes (liveness at 60 s, every 15 s, no readiness) killed the pod 6
  times in 15 minutes and left it Ready for 540 s while it could not answer.
- A `startupProbe` gives a slow model a patient start budget (up to 290 s here)
  and keeps liveness quick. In the lab's hang run it caught the hang in 20 s,
  against 110 s for a long `initialDelaySeconds`.
- Bundles break at their links: a one-word selector typo left the Service with no
  pods.
- Surge pods need GPUs too. On a tight GPU quota, roll with `maxSurge: 0,
  maxUnavailable: 1` and keep 2 pods serving.
- The API server would refuse the draft's two resource mistakes (a request above
  its limit, a GPU request with no limit). A default cluster would accept the
  other five findings without complaint.[^api]

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Check requests and limits, including GPU | 4.3: resource requests and limits for CPU, memory, and GPU | You Do, TODO 1 | `test_lab.py::TestTodo1CheckResources` (all 5) |
| Simulate probes for a slow model | 4.3: readiness versus liveness probes and the startup-time allowance | You Do, TODO 2; `compare_probe_designs()` | `test_lab.py::TestTodo2SimulatePod` (all 7); the Self-Check table |
| Fix the bundle until all ten rules pass | 4.3: manifest validation; quotas, rolling-update strategy, security contexts, StatefulSets | We Do, Steps 1 to 4; You Do, TODO 3 | `test_lab.py::TestGuided` (the two `test_provided_findings_*`); `TestTodo3FixBundle` (all 4) |

## Further reading

Kubernetes documentation, checked 2026-12-07:

- "Liveness, Readiness, and Startup Probes,"
  <https://kubernetes.io/docs/concepts/workloads/pods/probes/>. Field defaults and
  when to use a startup probe.
- "Configure Liveness, Readiness and Startup Probes,"
  <https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/>.
- "Pod Lifecycle,"
  <https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/>. Restart
  back-off.
- "Schedule GPUs,"
  <https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/>.
- "Deployments,"
  <https://kubernetes.io/docs/concepts/workloads/controllers/deployment/>.
  Rolling-update arithmetic.
- "Resource Quotas,"
  <https://kubernetes.io/docs/concepts/policy/resource-quotas/>.
- "Pod Security Standards,"
  <https://kubernetes.io/docs/concepts/security/pod-security-standards/>.

[^model]: The simulator assumes that no probe succeeds until the model has loaded
    (a server that does not answer before then). It is simpler than a real kubelet
    in these ways. It kills at the `failureThreshold`-th failed probe, at
    `initialDelaySeconds + (failureThreshold − 1) × periodSeconds`; the documented
    rule of thumb, `initialDelaySeconds + failureThreshold × periodSeconds`, is one
    period more generous. It leaves out timing jitter, the extra readiness probes
    the kubelet may run while a container is not Ready, `timeoutSeconds`,
    `successThreshold` above 1, the termination grace period, and the reset of the
    back-off after 10 minutes of healthy running. It delays every restart by 10 s,
    20 s, 40 s, and so on up to 300 s, while the Pod Lifecycle page describes an
    immediate first restart before the delays begin; two feature gates,
    `ReduceDefaultCrashLoopBackOffDecay` (alpha) and `KubeletCrashLoopBackOffMax`
    (beta), can change the delays. It counts a liveness or readiness
    `initialDelaySeconds` from container start, as the kubelet source does,
    although the probes page words it as starting after the startup probe
    succeeds; the two agree when those probes set no delay, as in the `startup`
    design.

[^quota]: K5 is a planning bound, not the cluster's own accounting. A real quota
    is checked when each pod is created, and a pod over the limit is refused: a
    rollout with `maxUnavailable: 0` then stalls, while one that may take pods
    down first can still creep forward. Pods that are still shutting down can also
    use resources beyond the replica count plus surge.

[^rules]: Some rules are stricter or narrower than Kubernetes. K2 asks a numeric
    `targetPort` to be a declared container port, although Kubernetes does not
    require ports to be declared. K8 flags `maxSurge` and `maxUnavailable` that
    both work out to 0; the API refuses a literal 0 and 0, and when a percentage
    merely rounds down to 0 the controller uses 1 unavailable pod instead. K9
    checks two settings, while the Restricted profile of the Pod Security
    Standards also asks to drop all capabilities and set a seccomp profile (and
    with `runAsNonRoot: true`, an image that runs as root will not start). K10
    looks only at `ReadWriteOnce` and `ReadWriteOncePod` claims, and is cautious:
    `ReadWriteOnce` limits a volume to one node, so pods that land on the same
    node can still share it. The rules assume
    the whole bundle is in one namespace. Kubernetes also advises leaving
    `replicas` out of a Deployment that an HPA manages; the lab keeps it.

[^api]: Read from the API server's validation code on 2026-12-07, not tried on a
    cluster. A namespace that enforces a Pod Security Standard could also refuse
    the pods that K9 flags.
