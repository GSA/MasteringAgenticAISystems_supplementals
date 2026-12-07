# Lab 4.7: Replica Router and Tool Cache

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1W1nN7u9uqNcuIomkqMPYKefBLrYaRKv8)

**Open the lab in Colab: https://colab.research.google.com/drive/1W1nN7u9uqNcuIomkqMPYKefBLrYaRKv8**

The live lab runs there: a hosted notebook with the BenefitsHelp scenario, the four guided We Do steps (meet the fleet, hand out requests in turn, batching versus replicas, a cache that remembers everything), the five TODO functions with the full task, a hint ladder, a TODO-status check, and try cells that compare the routing and cache policies, the self-check, an optional right-sizing step with a model, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The county, the help desk, its records and its traffic are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the platform for *BenefitsHelp*, a fictional county benefits help-desk agent served by five replicas: two GPU-backed ones that work three times faster and three standard ones. Most questions take a second or two, one in ten needs 10 to 15 seconds of multi-step reasoning, and the service promises a p95 under 10 seconds. The agent's tools read program rules and case statuses that caseworkers update during the day. You will:

1. Write two routing rules, "fewest active requests" and "fewest active requests per unit of capacity", that never pick a replica marked unhealthy.
2. Show with a simulation why handing out requests in turn misses a response-time target that routing by live load meets, and why a dead server attracts traffic when the router ignores health checks.
3. Build a cache for an agent's tool calls that treats different spellings of the same question as one, expires old answers, and never caches a write.
4. Throw out cached answers when their data changes, and weigh the share of calls answered from the cache against the number of wrong (stale) answers.
5. Read a table of batching results and decide how many replicas a busy hour needs.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`. No GPU, API key, or install is needed for any graded part.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe. No GPU runtime is needed: the fleet, the GPU batcher and the tool calls are all simulated.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 12). Optionally add `GEMINI_API_KEY` to Colab Secrets. Only the optional right-sizing step (one call) and Layer 2 (at most 9 calls) use a model.
3. Open the Files pane, go to `repo/labs/4.7_replica_router_tool_cache/`, edit `starter.py` (TODO 1: `pick_least_connections` and `pick_weighted_least_connections`; TODO 2: `cache_key` and `ToolCache.call`; TODO 3: `ToolCache.invalidate`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=19, skipped=1)` (the 5 guided tests pass; the 19 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=1)`. Then check the routing and caching tables against the Self-Check in `lab.md`: with health checks on, least connections and weighted least connections meet the 10-second p95 target (about 4.5 s) while round robin does not (about 63 s); TTL plus invalidation serves 0 stale answers, against 77 for TTL only.
5. Layer 2 (optional, live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It checks whether a model labels the 12 requests well enough for right-sizing. Without a model backend it is skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.7_replica_router_tool_cache
python3 starter.py                        # walks through the We Do steps, then shows unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

The lab is standard-library Python 3.10+; `requirements.txt` installs nothing. The optional model step uses labkit from `labs/_kit`. Locally, also run `pip install -r ../_kit/requirements.txt` if you want that optional step (`openai==2.30.0`). Only the optional right-sizing step and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); see `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1W1nN7u9uqNcuIomkqMPYKefBLrYaRKv8) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 (two pickers), TODO 2 (`cache_key`, `ToolCache.call`), TODO 3 (`ToolCache.invalidate`) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 8 for TODO 1, 7 for TODO 2 and 4 for TODO 3 (all offline); the one Layer 2 live test is skipped offline |
| [`fleet_env.py`](fleet_env.py) | The simulated fleet and GPU batcher (read, do not edit) |
| [`tool_env.py`](tool_env.py) | The records store, the tool trace and a naive cache (read, do not edit) |
| [`tier_router.py`](tier_router.py) | The optional model step: keyword rule and model tier labels (read, do not edit) |
| [`data/routing_requests.json`](data/routing_requests.json) | The 12 requests for the optional right-sizing step (synthetic) |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
