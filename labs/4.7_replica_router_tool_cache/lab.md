---
title: "Route an Agent Fleet by Live Load and Cache Its Tool Calls Without Serving Stale Answers"
chapter: "4.7"
knowledge_items:
  - "4.7: round robin versus least connections versus weighted least connections for agent workloads with variable processing time on heterogeneous replicas"
  - "4.7: health checking coupled with connection tracking, so a crashed replica that looks idle does not attract traffic"
  - "4.7: tool call caching with READ/WRITE classification and normalized cache keys"
  - "4.7: dependency-aware cache invalidation combined with TTL, and why TTL alone serves stale data"
  - "4.7: dynamic batching (max batch size plus timeout) as a latency-throughput tradeoff bounded by per-replica capacity"
prerequisites:
  - "Chapter 4.7 read first (Chapter 1.8 on stateless replicas and autoscaling helps but is not required)"
  - "Comfortable reading Python functions, dataclasses, dicts, and JSON"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Implement least-connections and weighted least-connections replica selection that skips replicas marked unhealthy"
  - "Show with a seeded fleet simulation why round robin misses a p95 latency SLO that least connections meets, and why a dead replica attracts traffic when routing ignores health"
  - "Implement a tool-call cache with normalized keys, a TTL, and write pass-through"
  - "Add dependency-aware invalidation and measure hit rate against stale answers served for TTL-only and TTL-plus-invalidation policies"
  - "Read a dynamic-batching table and decide how many replicas a peak load needs"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 4.7: Route a Fleet by Live Load and Cache Its Tool Calls Safely

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.7_replica_router_tool_cache/lab.ipynb)

> **Synthetic data only.** The county, the help desk, its records and its traffic
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write two routing rules, "fewest active requests" and "fewest active requests
   per unit of capacity", that never pick a replica marked unhealthy.
2. Show with a simulation why handing out requests in turn misses a response-time
   target that routing by live load meets, and why a dead server attracts traffic
   when the router ignores health checks.
3. Build a cache for an agent's tool calls that treats different spellings of the
   same question as one, expires old answers, and never caches a write.
4. Throw out cached answers when their data changes, and weigh the share of calls
   answered from the cache against the number of wrong (stale) answers.
5. Read a table of batching results and decide how many replicas a busy hour
   needs.

## Scenario

You run the platform for *BenefitsHelp*, a fictional county benefits help-desk
agent served by five replicas: two GPU-backed ones that work three times faster
and three standard ones. Most questions take a second or two, one in ten needs
10 to 15 seconds of multi-step reasoning, and the service promises a p95 under 10
seconds. The agent's tools read program rules and case statuses that caseworkers
update during the day. Leadership wants a load-balancing policy and a cache
policy before enrollment season; a wrong choice means slow answers, or confident
answers built on stale data.

Words used below:

- A **replica** is one copy of the service. A replica's **active** requests are
  the ones it is working on plus the ones waiting in its queue.
- **p95 latency** is the time that 95% of completed requests finish within. The
  **SLO** (service level objective) is the promise: p95 under 10 seconds.
- A **health check** is the balancer's periodic test that a replica still
  answers. There is always a delay between a crash and the check noticing it.
- A **tool** is a function the agent calls. A **READ** only looks data up; a
  **WRITE** changes it. A cache entry's **TTL** (time to live) is how long it may
  be reused.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. No
graded part needs a model. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** you need Python 3.10+ and this repository's `labs/` folder. There is
nothing to install for the graded parts.

```bash
cd labs/4.7_replica_router_tool_cache
python3 starter.py     # walks through the We Do steps, then shows unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The last step of `python3 starter.py` is optional and uses a model if `labkit`
finds one (a model key in your environment, or a local Ollama server): at most 3
calls. To use one locally, also run `pip install -r ../_kit/requirements.txt`
(see `labs/_kit/README.md`).

| File | What it is |
|---|---|
| `starter.py` | The file you edit |
| `fleet_env.py` | The simulated fleet and GPU batcher (provided) |
| `tool_env.py` | The records store, the tool trace and a naive cache (provided) |
| `tier_router.py`, `data/routing_requests.json` | The optional model step (provided) |
| `test_lab.py` | The self-check |
| `solution.py` | A reference solution |

Everything runs on a simulated clock with fixed random seeds, so you get the same
numbers every time. The replicas are deliberately simple (two work slots each,
first come, first served): learn from how the policies compare, not from the
exact seconds.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). The functions return their numbers as well as printing
them.

**Step 1: meet the fleet.** Run `show_fleet()`. The two GPU-backed replicas work
at speed 3 and carry weight 3; the three standard ones have speed 1 and weight 1.
The traffic is 2,381 requests in 10 minutes, 240 of them complex. *Why this
matters:* load depends on capacity and on how much work each request needs, not
on how many requests there are. The weights give the GPU replicas 6/9, or 66.7%,
of the total. (The chapter's worked example describes weights of 3, 3, 1, 1, 1
as a 60/40 split; the arithmetic gives 66.7/33.3.)

**Step 2: hand out requests in turn.** Run
`run_policy("round_robin", crash=False)`. Every replica gets 476 or 477 requests,
yet p95 is 40.20 s: FAIL. *Why this matters:* each standard replica gets as many
requests as a GPU replica and works at a third of the speed. An even count is not
an even load.

**Step 3: batching versus replicas.** Run `batching_table()`. It simulates one
GPU that processes up to 32 requests together in 150 ms (smaller batches are
faster). *Static* batching waits until 32 requests have arrived. *Dynamic*
batching also gives up waiting after 100 ms.

```text
one GPU, batches of up to 32           p50 ms   p95 ms   max ms  mean batch  p95 < 1000 ms
static 32, 50 req/s                       441      797    1,081        31.8  PASS
dynamic 32/100 ms, 50 req/s               133      175      194         6.0  PASS
dynamic, 500 req/s, 60 s run           40,830   77,744   81,857        32.0  FAIL
dynamic, 500 req/s, 120 s run          81,417  153,892  162,066        32.0  FAIL
dynamic, 1 of 3 GPUs (166.7 req/s)        170      231      297        19.1  PASS
One GPU can serve at most 32 requests per 150 ms, about 213 requests per second.
```

*Why this matters:* the 100 ms timeout limits how long a batch waits to *fill*.
It does not add capacity. At a 500 requests-per-second peak, one GPU falls
further behind the longer you run (p95 doubles when the run doubles), so the peak
needs more replicas. The timeout also does not limit the wait behind a batch that
is already running: in the last row the slowest request took 297 ms, more than
100 ms of timeout plus 150 ms of work. Three GPUs carry the peak with no spare.
If one fails, the other two get 250 requests per second each, above 213.

**Step 4: cache everything.** Run `run_cache_policy("memo")`. It replays 600 tool
calls through `NaiveMemo`, which remembers every call, writes included, forever.
It answers 90.4% of reads from memory and reaches a stale count of 315; 18 of
those are updates that never ran because the cache "already had the answer".
*Why this matters:* a cache that cannot tell a READ from a WRITE serves old data
and silently drops changes. A hit rate alone says nothing about correctness.

**Checkpoint:** `python3 test_lab.py` ends with `Ran 25 tests` and
`FAILED (errors=19, skipped=1)`: the five `TestGuided` tests print `ok`, the 19
TODO tests print `ERROR` with `NotImplementedError: TODO n`, and the one
`TestLive` test is skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the five functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. These are provided for you:
`ReplicaView` (a frozen record with `name`, `weight: int`, `active: int` and
`healthy: bool`, the health checker's belief), the `NoHealthyReplica` exception,
`CacheEntry(value, stored_at, tables)`, `CallResult(value, hit)`,
`pick_round_robin`, and `ToolCache.__init__`.

- **TODO 1a, `pick_least_connections(views)`.** Return the *name* of the healthy
  replica with the smallest `active`. A tie goes to the replica earliest in the
  list. If no replica is healthy, raise `NoHealthyReplica`.
- **TODO 1b, `pick_weighted_least_connections(views)`.** The same, but minimize
  `active / weight`. Raise `ValueError` if a healthy replica has `weight < 1`.
  (The chapter calls this combining least connections with weighting.)
- **TODO 2a, `cache_key(tool, args)`.** Return
  `tool + ":" + json.dumps(normalized, sort_keys=True)`. Normalize each string
  value with `" ".join(v.split()).lower()`; keep numbers, booleans and `None` as
  they are. A `dict` or `list` value raises `TypeError`. Lowercasing is right
  only when the tool itself treats `Harbor` and `harbor` as the same thing, as
  these tools do.
- **TODO 2b, `ToolCache.call(tool, args, now)`.** Return a `CallResult`.
  - A tool that is not in `self.env.registry` raises `ValueError`.
  - **WRITE** (`self.env.registry[tool]["mode"] == "write"`): always call
    `self.env.execute(tool, args)`, never store the result, and add 1 to
    `self.stats["writes"]`. If `self.invalidate_on_write` is true, add the number
    that `self.invalidate(tables)` returns to `self.stats["invalidated"]`, where
    `tables` comes from the registry. Return `hit=False`.
  - **READ:** build the key with `self.key_fn(tool, args)`. It is a hit if an
    entry exists and `now - entry.stored_at < self.ttl_s`: add 1 to
    `stats["hits"]` and return the cached value with `hit=True`. Otherwise
    execute, store `CacheEntry(value, now, tables)` under the key, add 1 to
    `stats["misses"]`, and return `hit=False`.
- **TODO 3, `ToolCache.invalidate(tables)`.** Delete every entry whose tables
  share at least one name with `tables`, and return how many you deleted.

Then compare the policies:

- `compare_routing()` runs four rows on the same traffic, in which replica
  `std-3` dies at 300 s and the health check notices at 310 s. The last row is
  least connections with health checks ignored (every replica looks healthy).
- `compare_caching()` runs no cache, the naive memo, TTL 300 s only, TTL plus
  invalidation, and TTL plus invalidation with raw (unnormalized) keys.

The TODO 2 tests switch invalidation off, so they pass before you write TODO 3.

### Hint Ladder

**Hint 1 (Gentle):** A router knows only what it can count right now; a cache
knows only what it was told. What must each be told when the world changes?

**Hint 2 (Moderate):**
- TODO 1: filter, then `min` with a key.
- TODO 2a: a dict comprehension, then `json.dumps(..., sort_keys=True)`.
- TODO 2b: read `meta = self.env.registry[tool]` first (after checking the tool
  exists), then branch on `meta["mode"]`.
- TODO 3: collect the keys to remove before deleting, because a dict cannot
  change size while you iterate over it.

**Hint 3 (Strong):**
- TODO 1a: `h = [v for v in views if v.healthy]`; Python's `min` keeps the first
  of equal items, so `min(h, key=lambda v: v.active).name` already breaks ties
  correctly.
- TODO 1b: the same with `v.active / v.weight` as the key, after checking the
  weights; equal small-integer ratios give equal floats.
- TODO 2a: reject `dict` and `list` first, then
  `{k: " ".join(v.split()).lower() if isinstance(v, str) else v for k, v in args.items()}`.
- TODO 2b: `entry = self.entries.get(key)`, then
  `if entry is not None and now - entry.stored_at < self.ttl_s:`.
- TODO 3: `[k for k, e in self.entries.items() if set(e.tables) & set(tables)]`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 25 tests` and `OK (skipped=1)`: all 24 Layer 1 tests
      print `ok` (5 guided, 8 for TODO 1, 7 for TODO 2, 4 for TODO 3), with no
      edits to `test_lab.py`.
- [ ] `compare_routing()` prints these numbers:

      ```text
      policy                             done errors  p50 s  p95 s  max s  p95 SLO
      round robin                        2367     14   3.60  62.97   96.9  FAIL
      least connections                  2375      6   0.56   4.53   15.1  PASS
      weighted least connections         2375      6   0.60   4.51   15.0  PASS
      least connections, health ignored  1950    431   0.56   4.48   15.0  PASS
      ```

- [ ] `compare_caching()` shows TTL only at 72.3% hits with 77 stale answers, TTL
      plus invalidation at 61.6% hits with 0 stale, and raw keys at 50.9% hits.
- [ ] `batching_table()` shows one GPU at 500 requests per second going from a
      p95 of 77,744 ms to 153,892 ms when the run doubles, and 231 ms when three
      GPUs share the load.

**Read the last routing row carefully.** It says PASS while 431 requests failed,
because a percentile counts only the requests that completed. Always read the
error count next to p95. Where did the 431 come from? A request sent to a dead
replica fails at once, so the replica's active count stays 0 and it keeps looking
like the best choice. `std-3` is listed last, so it loses every tie with another
idle replica, and it still took 430 of the 1,186 requests that arrived after the
crash. Had the first replica in the list died, it would have won every one of
them, which is the case the chapter describes. With health checks on, the 6
errors are one request that was in flight at the crash and five sent in the 10
seconds before the check noticed.

**Optional (not required for success): which model should answer?** Sending easy
questions to a small model and hard ones to a large model saves money (the
chapter's "right-sizing"). `show_tiers(llm)` routes 12 requests with a keyword
rule and then asks a model to label all 12 in one call. Costs are in units: small
model 1, large model 10. The keyword rule costs 48, exactly the same as perfect
routing, yet it sends 2 complex requests to the small model: equal cost hid the
wrong choices. `python3 test_lab.py --live` (in Colab, `%run test_lab.py --live`)
passes if, in 2 of 3 runs, the model labels at least 10 of 12 correctly and sends
at most 1 complex request to the small model (at most 9 calls). It skips with a
message if there is no backend. A failure here says something about the model or
the prompt, not about your code.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution and prints the routing, caching and batching tables.
Read them and answer:

1. Which routing policies meet the 10-second p95 target with health checks on,
   and what did round robin deliver? Why is a PASS alone not enough to approve a
   policy?
2. TTL only answers more reads from the cache than TTL plus invalidation. Why
   approve the other one?
3. A vendor says one GPU with a batch size of 32 handles 500 requests per second.
   Is that true?

<details>
<summary>Answers</summary>

1. Least connections and weighted least connections, both about 4.5 s. Round
   robin delivered about 63 s, although every healthy replica got the same number
   of requests. PASS is not enough because the health-ignored row also says PASS
   while 431 requests failed: ask for the error count too.
2. TTL only served 77 stale program-rule and case-status answers. TTL plus
   invalidation served none and still answered 334 of 542 reads from the cache.
   The zero holds because every write in this replay goes through the cache; a
   change made some other way is only caught when the TTL expires.
3. No. One GPU caps near 213 requests per second, and at 500 the p95 doubles when
   the run doubles, so the queue never drains. Three replicas give a p95 of about
   0.23 s, with no spare for a failure.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the routing and caching tables your run printed: "Here are
two tables from a simulated agent service. Which load-balancing and caching
policies should we adopt, and which two metrics should we alert on?"

## Independent challenge (optional, no solution provided)

1. **Semantic cache.** Sweep `labkit.text.TfidfIndex` similarity thresholds from
   0.5 to 0.95 over paraphrases and near-misses ("Harbor office hours" versus
   "Northgate office hours"), and measure hits against false hits.
2. **Row-level invalidation.** Invalidate by `(table, entity)`, so updating one
   case keeps the other cases cached. How much hit rate comes back?
3. **Metric-based balancing.** Route on load reports that are 5 seconds old and
   compare with least connections (the chapter's dynamic load balancing).
4. **Pricing mix.** Price reserved, spot and on-demand capacity for this fleet,
   including a spot replica that is taken away mid-run.

## Key Points

- Request counts are not load. With health checks on, least connections cuts p95
  from about 63 s (round robin) to about 4.5 s.
- Least connections already favors the fast replicas (72% of requests went to
  them, against their 67% share of the weight). Weights push that to 78% but
  barely change latency here.
- A dead replica that fails fast looks idle. Couple routing to health checks, and
  watch errors alongside p95.
- Cache only READ tools, with normalized keys (raw keys hit 50.9% instead of
  61.6%).
- A TTL limits how old an answer can be; it does not stop it being wrong.
  Invalidate on write, and keep the TTL for changes the cache never sees.
- A batching timeout limits how long a batch waits to fill. Capacity per replica
  limits throughput, so peaks need more replicas.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Health-aware least-connections and weighted selection | 4.7: round robin versus least connections versus weighted least connections; 4.7: health checking coupled with connection tracking | You Do, TODO 1a and 1b | `test_lab.py::TestTodo1Routing` (the six picker tests) |
| Round robin misses the SLO; a dead replica attracts traffic | 4.7: round robin versus least connections versus weighted least connections; 4.7: health checking coupled with connection tracking | We Do, Step 2; `compare_routing()` | `TestGuided.test_round_robin_misses_slo`; `test_todo1_fleet_meets_slo`; `test_todo1_dead_replica_black_hole` |
| Tool cache with normalized keys, TTL and write pass-through | 4.7: tool call caching with READ/WRITE classification and normalized cache keys | We Do, Step 4; You Do, TODO 2a and 2b | `test_lab.py::TestTodo2Cache` |
| Invalidation, and hit rate against stale answers | 4.7: dependency-aware cache invalidation combined with TTL | You Do, TODO 3; `compare_caching()` | `test_lab.py::TestTodo3Invalidation` |
| Size replicas from the batching table | 4.7: dynamic batching as a latency-throughput tradeoff bounded by per-replica capacity | We Do, Step 3 | `TestGuided.test_batcher_capacity`; Analyst path question 3 |

## Further reading

- Kubernetes, "Topology Aware Routing":
  <https://kubernetes.io/docs/concepts/services-networking/topology-aware-routing/>.
  It keeps traffic inside a zone; it does not set per-replica weights.
- Gateway API, "HTTP traffic splitting":
  <https://gateway-api.sigs.k8s.io/guides/user-guides/traffic-splitting/>. Weights
  on a route's backends.
- NVIDIA Triton Inference Server, "Batchers":
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html>.
  The real settings behind dynamic batching.
- Gyeong-In Yu et al., "Orca: A Distributed Serving System for Transformer-Based
  Generative Models," OSDI 2022,
  <https://www.usenix.org/conference/osdi22/presentation/yu>. The source of
  continuous (iteration-level) batching.
- Woosuk Kwon et al., "Efficient Memory Management for Large Language Model
  Serving with PagedAttention," <https://arxiv.org/abs/2309.06180>.
