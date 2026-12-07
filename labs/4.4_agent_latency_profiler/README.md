# Lab 4.4: Agent Latency Profiler

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pnrSkuKDP5SUKokf31eqMmT5RL4gPIvE)

**Open the lab in Colab: https://colab.research.google.com/drive/1pnrSkuKDP5SUKokf31eqMmT5RL4gPIvE**

The live lab runs there: a hosted notebook with the PermitPal scenario, how to read a profiler range, the five guided We Do steps (read one timeline, add up the durations, find a CPU hotspot, read the GPU window, profile one live request), the three TODOs with the full task, a hint ladder and a try cell on recorded cases, your report, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** PermitPal, the City of Riverton, its permits, timings, and GPU samples are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *PermitPal*, the permit-status assistant for the fictional City of Riverton's building desk. Its p95 latency is 2.98 s against a 2.0 s objective, and the infrastructure lead wants to buy a second GPU. Before anyone signs a purchase order, you profile where the time actually goes and prove which fix works. You will:

1. Say where one request's time went (model, tools, retrieval, preprocessing, or the gaps between them), counting calls that ran at the same time once, and name the bottleneck.
2. Line up a GPU utilization trace with what the agent was doing, and say why the GPU sat idle.
3. Decide whether a change really made the agent faster: leave out the warmup request, look at p50, p95 and p99, allow for run-to-run noise, and refuse a comparison that changed two things at once.
4. Profile a real agent: find a hot function, measure live model latency, and confirm that one setting cut the time spent in tools.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe. No GPU runtime is needed: the GPU numbers come from recorded samples.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit). Optionally add `GEMINI_API_KEY` to Colab Secrets. Only We Do 5 (1 model call) and Layer 2 (16 calls) use a model; the budget is 24 calls.
3. Open the Files pane, go to `repo/labs/4.4_agent_latency_profiler/`, edit `starter.py` (TODO 1 `attribute`, TODO 2 `gpu_idle`, TODO 3 `compare`), and re-run the try cell and the report cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 26 tests` and `FAILED (errors=17, skipped=4)` (the 5 guided tests pass; the 17 errors are your worklist); when finished, `Ran 26 tests` and `OK (skipped=4)`. Then check that `report()` shows no `not done` line and includes `baseline request 1: bottleneck tool (45.1%)`, `GPU mean 36.6%  idle 60.2%  WAITING_ON_IO`, `parallel_tools: IMPROVED (p95 2.981 -> 1.995 s, noise 0.722 s, meets SLO)`, and lines starting `incremental_history: WITHIN_NOISE` and `parallel_plus_int8: CONFOUNDED`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Without a model backend the four `TestLive` tests are skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.4_agent_latency_profiler
pip install -r requirements.txt           # installs openai==2.30.0 (via labs/_kit), Python 3.10+
python3 starter.py                        # one timeline and the report, with your TODOs marked
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded in Layer 1 works offline: the profiler, the recorded runs, and the GPU samples are plain Python and data files, and no GPU is used. Only We Do 5 and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); see `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1pnrSkuKDP5SUKokf31eqMmT5RL4gPIvE) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `attribute`, TODO 2 `gpu_idle`, TODO 3 `compare` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 6 for TODO 1, 5 for TODO 2, and 6 for TODO 3 (all offline); the four Layer 2 live tests are skipped offline |
| [`profkit.py`](profkit.py) | Provided: the profiler, the PermitPal agent, the timeline and GPU viewers, and helpers (read, do not edit) |
| [`make_data.py`](make_data.py) | Provided: writes the recorded data in `data/` |
| [`data/recorded_runs.json`](data/recorded_runs.json) | Recorded request latencies and profiler traces for the baseline and the changed configurations |
| [`data/gpu_window.csv`](data/gpu_window.csv) | Synthetic GPU utilization samples in the style of an `nvidia-smi` or DCGM export, one every 0.1 s |
| [`data/gpu_window_ranges.json`](data/gpu_window_ranges.json) | The profiler ranges covering the GPU window |
| [`data/nsys_stats_A.txt`](data/nsys_stats_A.txt), [`data/nsys_stats_B.txt`](data/nsys_stats_B.txt) | Synthetic `nsys stats` excerpts for the independent challenge |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`, used inside labkit) |
