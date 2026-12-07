# Lab 4.1: Message Backbone and Latency Histogram

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NA7yMz5L_NSg6kgj--1XiEpBjPA3ttBb)

**Open the lab in Colab: https://colab.research.google.com/drive/1NA7yMz5L_NSg6kgj--1XiEpBjPA3ttBb**

The live lab runs there: a hosted notebook with the IntakeHub scenario, the three guided We Do steps (topic routing, metric types, when to page), the three TODOs with a hint ladder, the intake-day dashboard, the replay through prompt v3, an optional live model sample, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Every document, office, vendor, price, and latency in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the platform for *IntakeHub*, the document intake of a fictional state records office. An ingestion agent publishes every scanned invoice, contract, and receipt. Specialist extraction agents work their own queues, and analytics keeps an event log of everything that arrived. Last month a contract agent crashed mid-batch and two filings were never processed. This month the team ships a new extraction prompt and wants yesterday's documents re-run through it. You will:

1. Make an agent work queue lose nothing: acknowledge finished work, retry failed work, redeliver what a crashed agent was holding, and dead-letter a message that keeps failing.
2. Track consumer-group offsets on an event log (poll, commit, seek), and replay a day of documents through a new prompt release without disturbing the live consumer.
3. Estimate p50, p95, and p99 latency from cumulative histogram buckets the way Prometheus does, and say where the estimate departs from the raw values.
4. Choose a work queue or an event log for a workload, and decide when an alert should page a person, from the printed backbone dashboard.

Estimated time: 45-60 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed, and no graded part needs a model. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit). Optionally add `GEMINI_API_KEY` to Colab Secrets. Only the optional live sample (typically 6 model calls, at most 18) and Layer 2 (at most 12 model calls) use a model; the budget is 30 calls.
3. Open the Files pane, go to `repo/labs/4.1_message_backbone_metrics/`, edit `starter.py` (TODO 1 `WorkQueue`, TODO 2 `EventLog`, TODO 3 `histogram_quantile`), and re-run the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 23 tests` and `FAILED (errors=18, skipped=2)` (the 3 guided tests pass; the 18 errors are your worklist); when finished, `Ran 23 tests` and `OK (skipped=2)`. Then compare the dashboard and `replay_demo()` output with the Self-Check list in `lab.md`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Without a model backend the two live tests are skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.1_message_backbone_metrics
pip install -r requirements.txt           # installs nothing: standard library only
python3 starter.py                        # the We Do output, then the unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded works offline: nothing starts a broker or a Prometheus server, and the latencies are injected by rule, so every run prints the same numbers. Only the optional live sample and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); for those, also run `pip install -r ../_kit/requirements.txt` and see `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1NA7yMz5L_NSg6kgj--1XiEpBjPA3ttBb) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `WorkQueue.get/ack/reject/crash`, TODO 2 `EventLog.poll/commit/seek`, TODO 3 `histogram_quantile` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 21 Layer 1 offline tests (3 guided, 7 for TODO 1, 6 for TODO 2, 5 for TODO 3) plus 2 Layer 2 live tests (skipped offline) |
| [`backbone.py`](backbone.py) | Provided: messages and deliveries, the topic exchange, Prometheus-style metrics, and the alert rule |
| [`intake_data.py`](intake_data.py) | Provided: one synthetic day of 24 documents, the queue bindings, and its rules |
| [`intake_runner.py`](intake_runner.py) | Provided: the simulated agents, the dashboard, the replay demo, and the live sample |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+) |
