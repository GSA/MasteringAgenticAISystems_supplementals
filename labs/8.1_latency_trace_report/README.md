# Lab 8.1: Latency Trace Report

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1-pe2O6osoAeityr2n2yMuYFqIOKkiaev)

**Open the lab in Colab: https://colab.research.google.com/drive/1-pe2O6osoAeityr2n2yMuYFqIOKkiaev**

The live lab runs there: a hosted notebook with the CaseLine benefits help-desk scenario, the three guided We Do steps (trace the FAQ path, same average but different users, and where tracing stops), a checkpoint, the three TODOs with the full task and a hint ladder, the optional live first-token cell, the optional real OpenTelemetry SDK cell, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every query, latency, GPU reading, cache result, and case number in this lab is made up. Nothing was recorded from a real system. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *CaseLine*, a fictional state benefits help-desk agent. The dashboard shows a 1.3-second average, yet some answers take five seconds or more. Leadership is about to buy faster GPUs and promise a "P95 under 2 seconds" service level at 100 requests per second. Your traces decide whether either plan is sound.

1. Instrument a five-step agent with nested spans, attributes, and a first-token event that still close correctly when a step raises.
2. Work out end-to-end latency, request and model time to first token, token rate, and per-step latency from one trace.
3. Compare each step's share of average time with its share of slow-request time, and name the step that drives the P95 tail.
4. Judge a cache and a load test by percentiles reported with their load, and find the capacity knee.
5. Classify a GPU telemetry snapshot as compute-bound, memory-bound, throughput-bound, or external.

Estimated time: 40-45 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed: the GPU snapshots are recorded readings that you classify, and the graded work runs on a simulated clock. The three TODOs and Layer 1 run offline. The optional live cell streams a real model reply (4 model calls). Layer 2 is optional (3 model calls).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a model with `needs={"text", "stream"}` and a budget of 10 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). If it reports `SKIP`, carry on: the graded parts need no model. `requirements.txt` pulls in labkit's pinned `openai==2.30.0` from `labs/_kit`, used only by the optional live cell.
3. Open the Files pane, go to `repo/labs/8.1_latency_trace_report/`, edit `starter.py` (TODO 1 `handle_query`, TODO 2 `request_metrics`, TODO 3 `tail_attribution`), and re-run the cells below after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 24 tests` and `FAILED (errors=16, skipped=3)` (the 5 guided tests pass; the 16 errors are your worklist); when finished, `Ran 24 tests` and `OK (skipped=3)`. Then `compare_scenarios(starter)` should print no `TODO` message and include `baseline: P95 3079.6 ms ... FAIL`, `cache: P95 1244.3 ms ... PASS`, and `KNEE between 100 and 120 RPS`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass, or are skipped when there is no model. A skipped test is not a pass. Layer 2 does not count toward success.
6. The optional OpenTelemetry cell installs `opentelemetry-sdk==1.45.2` and compares span names and parents with `labtrace`. It is ungraded.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/8.1_latency_trace_report
pip install -r requirements.txt   # only the optional live cell needs a package
python3 starter.py                # the We Do steps, which TODOs run, and the load test
python3 test_lab.py               # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the optional live cell and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1-pe2O6osoAeityr2n2yMuYFqIOKkiaev) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `handle_query`, TODO 2 `request_metrics`, TODO 3 `tail_attribution` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 21 offline Layer 1 tests (5 guided, 5 for TODO 1, 5 for TODO 2, 6 for TODO 3) and 3 Layer 2 live tests |
| [`labtrace.py`](labtrace.py) | The tracer, the clocks, and the waterfall printer |
| [`helpdesk_env.py`](helpdesk_env.py) | The simulated agent, percentiles, the load test, and the GPU rules |
| [`report_views.py`](report_views.py) | The printed tables |
| [`fixtures/mini_traces.json`](fixtures/mini_traces.json) | Small traces used by the TODO 2 and TODO 3 tests |
| [`requirements.txt`](requirements.txt) | Pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, optional live cell only) |
