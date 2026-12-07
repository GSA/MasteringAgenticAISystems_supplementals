# Lab 3.4: Pareto Configuration Tuner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mHH-2v-ufk8-i6OckMPMxUrbGq3NAdQO)

**Open the lab in Colab: https://colab.research.google.com/drive/1mHH-2v-ufk8-i6OckMPMxUrbGq3NAdQO**

The live lab runs there: a hosted notebook with the scenario, the guided We Do steps, the four TODOs with a hint ladder, the self-check, an analyst path, a marked reference solution, and an optional live sweep on a real model.

> **Synthetic data only.** The Lakeshore State Workforce Agency, the ClaimHelp assistant, the questions, and every number are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the help desk of a fictional agency whose assistant answers unemployment-insurance questions. Leadership set a service level (95% of answers within 4.5 s, at most $0.0015 per question, at least 80% correct). You have a recorded sweep of 72 configurations over 120 questions and must pick one to ship. You will:

1. Find the elbow of an iteration-budget or retrieval-depth curve.
2. Compute the Pareto front across accuracy, P95 latency, and cost per question.
3. Choose a configuration that meets hard limits using a written preference order, and say so when none qualifies.
4. Check the choice on holdout questions that played no part in choosing it, and flag an overfitting gap or a missed limit.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. Nothing graded uses a model. The optional live sweep at the end uses Colab's built-in model (`colab_ai`, via labkit) or a `GEMINI_API_KEY` in Colab Secrets. If the model cannot set `temperature`, only retrieval depth varies.
3. Open the Files pane, go to `repo/labs/3.4_pareto_config_tuner/`, edit `starter.py` (TODO 1 to 4), and re-run the report cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect 6 ok, 20 errors, 4 skipped; when finished, `Ran 30 tests` and `OK (skipped=4)`.
5. Layer 2 (optional, at most 18 model calls, never decides pass): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

Python 3.10+ and nothing to install for the graded part. Work from this repository checkout so `labs/_kit` exists (`test_lab.py` imports a helper from it):

```bash
cd labs/3.4_pareto_config_tuner
pip install -r requirements.txt   # standard library only; the file has no packages
python3 starter.py                # describes the sweep; unfinished parts say "not done"
python3 test_lab.py               # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

For the optional live sweep, run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md` (Ollama needs no key).

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (27 cells, GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1mHH-2v-ufk8-i6OckMPMxUrbGq3NAdQO) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `elbow`, TODO 2 `pareto_front`, TODO 3 `choose`, TODO 4 `tune_then_validate` |
| [`sweep_data.py`](sweep_data.py) | Provided: the simulated sweep of 72 configurations and the tuning/holdout split |
| [`report_view.py`](report_view.py) | Provided: report and table printing |
| [`live_sweep.py`](live_sweep.py) | Provided: the optional live sweep on a real model |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (4 skipped offline) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | No third-party packages; labkit comes from `../_kit` |
