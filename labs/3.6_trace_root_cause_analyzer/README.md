# Lab 3.6: Trace Root-Cause Analyzer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/14EQNJk6thGcpNBV9shJEad2iDVyWFt4r)

**Open the lab in Colab: https://colab.research.google.com/drive/14EQNJk6thGcpNBV9shJEad2iDVyWFt4r**

The live lab runs there: a hosted notebook with the scenario, the guided We Do steps (including a live traced agent), the four TODOs with a hint ladder, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** TrailPass, its reservations, parks, and refunds are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *TrailPass*, a fictional state-park reservation service whose refund assistant sometimes says a refund was approved when none exists, while on-call staff are paged for every red span. Using six recorded traces in OpenTelemetry shape, you build the analyzer that:

1. Rebuilds an agent run's execution tree from exported spans, in causal order, and flags clock-skewed spans.
2. Tells expected errors (retried and recovered) from unexpected ones.
3. Checks one agent step against the evidence its trace recorded and names the failure category.
4. Finds the first faulty step of a whole run, what it contaminated, loops, grounding, and path efficiency.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. The model is used only in We Do 4 and Layer 2.
3. Open the Files pane, go to `repo/labs/3.6_trace_root_cause_analyzer/`, edit `starter.py` (TODO 1 to 4), and re-run the report cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 27 tests` and `FAILED (errors=21, skipped=3)`; when finished, `OK (skipped=3)`.
5. Layer 2 (live, at most 12 model calls): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/3.6_trace_root_cause_analyzer
pip install -r requirements.txt
python3 starter.py                        # optional: shows the data, lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

We Do 4 and Layer 2 need one model backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`). Without one they print a `SKIP` line and everything else still works. Layer 2: `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/14EQNJk6thGcpNBV9shJEad2iDVyWFt4r) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `build_tree`, TODO 2 `classify_errors`, TODO 3 `inspect_step`, TODO 4 `diagnose` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (3 skipped offline) |
| [`trace_tools.py`](trace_tools.py) | Provided: types, loaders, viewers, and helpers shared by starter and solution |
| [`trace_data.py`](trace_data.py) | Provided: the six recorded TrailPass traces as compact specs |
| [`data/traces/`](data/traces) | Provided: the six recorded traces as JSON |
| [`tracing.py`](tracing.py) | Provided: a tiny tracer that records spans in an OpenTelemetry-like shape |
| [`trailpass_env.py`](trailpass_env.py) | Provided: the fictional TrailPass records and the tools that read them |
| [`tiny_agent.py`](tiny_agent.py) | Provided: a small traced refund agent that runs on a real model |
| [`fixtures/tiny_agent_replies.json`](fixtures/tiny_agent_replies.json) | Provided: saved model replies used by the offline tests |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
| `.gitignore` | Ignores the folder the lab writes (`out/`) |
