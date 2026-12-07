# Lab 3.10: Cost-per-Success Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ZDTZV_6A8IsLVp2J9cY70Y8xYQhe6v1p)

**Open the lab in Colab: https://colab.research.google.com/drive/1ZDTZV_6A8IsLVp2J9cY70Y8xYQhe6v1p**

The live lab runs there: a hosted notebook with the scenario, the four guided We Do steps, the four TODOs with a hint ladder, the live comparison of two answer styles, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Riverbend County, its help desk, every task, run, and price in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You evaluate agents for the fictional Riverbend County Benefits Help Desk. Four configurations (`baseline`, `lean`, `pruned`, `small`) were recorded on one 36-task benchmark, and a `router` is composed from those recordings. One vendor says its pruned setup "cuts tokens 83%", and another says the small model "is 20 times cheaper". Before the county budgets for 1.2 million tasks a year, you say which configuration buys the most *successful* work per dollar. You will:

1. Price one recorded agent run from the input and output tokens of each step and its tool calls, and say how much is tokens and how much is per-call fees.
2. Measure a run's execution efficiency, and count the tokens spent on repeated or dead-end steps.
3. Build a scorecard of cost and tokens per *successful* task, one row per task category and agent configuration.
4. Judge a candidate configuration against a baseline, per category and at the real task mix, and reject cuts in steps or tokens that lose accuracy.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab), so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. Only the live comparison (8 model calls) and Layer 2 (8 model calls) use a model; the budget is 20 calls. On Colab, live tokens are estimates (characters / 4, marked `est.`), and the dollars come from the fictional rate card: compare styles, do not forecast a bill.
3. Open the Files pane, go to `repo/labs/3.10_cost_per_success_scorecard/`, edit `starter.py` (TODO 1 to 4), and re-run the reload cell and the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 29 tests` and `FAILED (errors=21, skipped=3)` (the 5 guided tests pass; the 21 errors are your worklist); when finished, `Ran 29 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Without a model backend the three live tests are skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/3.10_cost_per_success_scorecard
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then names the next TODO
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded works offline on the recorded runs. Only the live comparison (locally, `python3 starter.py --live`) and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`).

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1ZDTZV_6A8IsLVp2J9cY70Y8xYQhe6v1p) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `run_cost`, TODO 2 `waste_profile`, TODO 3 `scorecard`, TODO 4 `judge` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (3 skipped offline) |
| [`runlog_data.py`](runlog_data.py) | Provided: the synthetic recorded runs (generated from fixed rules), the fictional rate card, and the live-comparison questions |
| [`runlog_helpers.py`](runlog_helpers.py) | Provided: trajectory display, naive table, router composer, Pareto helper, live comparison, and report |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
