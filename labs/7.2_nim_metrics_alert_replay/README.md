# Lab 7.2: NIM Metrics Alert Replay

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tAiYK2N9c5WFpBqGYnbEDKkgVCarnLJ3)

**Open the lab in Colab: https://colab.research.google.com/drive/1tAiYK2N9c5WFpBqGYnbEDKkgVCarnLJ3**

The live lab runs there: a hosted notebook with the CaseAssist scenario, the guided We Do steps (read a raw scrape, watch a naive rate break, see percentiles from buckets, and read the chapter's four alert rules), a checkpoint, the three TODOs with the full task and a hint ladder, the dashboard and alert reports, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** Every scrape, value, pod, and GPU in this lab is made up by `fleet_data.py`. Nothing was recorded from a real system. Do not paste agency data into the lab or the notebook.

## What you will learn

You are on call for *CaseAssist*, a fictional benefits-case summarizer whose agent calls two NVIDIA NIM pods (`nim-0`, `nim-1`). Yesterday's 60-minute busy window is the only evidence: Prometheus recorded a scrape of each pod's `/v1/metrics` and of the DCGM GPU exporter every 30 seconds. Users complained about slow summaries, but the averaged latency panel stayed under the 2-second line, and the on-call engineer was paged twice for "the same" problem. You rebuild the queries and alert rules from the raw scrapes and decide which pages were right:

1. Turn a cumulative counter into a per-second rate that stays right when a pod restarts.
2. Get a fleet's and each pod's P95 latency from histogram buckets, and show why averaging the pods' P95s hides a sick pod.
3. Run alert rules with `for` and `keep_firing_for`, and report which alerts stayed pending, fired, and resolved, with a note saying what happened.
4. Read the resulting dashboard and timeline and explain which pages were right.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No GPU, API key, or model call is needed. Everything runs offline with the Python standard library.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. This lab never calls a model, so a "no backend" message from `labkit.doctor()` is fine. `requirements.txt` installs nothing beyond the standard library.
3. Open the Files pane, go to `repo/labs/7.2_nim_metrics_alert_replay/`, edit `starter.py` (TODO 1 `counter_rate`, TODO 2 `quantile_by`, TODO 3 `evaluate_rule`), and re-run the two report cells after each change.
4. Self-check (offline): `!python3 test_lab.py`. Before editing, expect `Ran 27 tests` and `FAILED (errors=22)` (the 5 guided tests pass; the 22 errors are your worklist); when finished, `Ran 27 tests` and `OK`.
5. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.2_nim_metrics_alert_replay
pip install -r requirements.txt   # installs nothing: standard library only
python3 starter.py                # walks through We Do, then lists unfinished TODOs
python3 test_lab.py               # self-check, offline
LAB_MODULE=solution python3 test_lab.py
```

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1tAiYK2N9c5WFpBqGYnbEDKkgVCarnLJ3) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | The file you edit: TODO 1 `counter_rate`, TODO 2 `quantile_by`, TODO 3 `evaluate_rule` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 27 offline tests (5 guided, 6 for TODO 1, 6 for TODO 2, 10 for TODO 3) |
| [`fleet_data.py`](fleet_data.py) | Writes the synthetic scrape text (read-only) |
| [`promlite.py`](promlite.py) | A tiny stand-in for Prometheus: parser, queries, the four rules |
| [`replay_views.py`](replay_views.py) | The printed dashboard and alert report |
| [`data/sample_nim-1_t1500.prom`](data/sample_nim-1_t1500.prom) | A sample NIM scrape |
| [`data/sample_dcgm-nim-1_t1500.prom`](data/sample_dcgm-nim-1_t1500.prom) | A sample DCGM GPU-exporter scrape |
| [`requirements.txt`](requirements.txt) | Standard library only; labkit is repo-local (`labs/_kit`) |
