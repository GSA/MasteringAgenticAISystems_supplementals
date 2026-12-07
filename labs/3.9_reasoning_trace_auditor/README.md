# Lab 3.9: Reasoning Trace Auditor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1BKevgGBHNXqyPhpREmyxKqo75j9H3FWs)

**Open the lab in Colab: https://colab.research.google.com/drive/1BKevgGBHNXqyPhpREmyxKqo75j9H3FWs**

The live lab runs there: a hosted notebook with the scenario, four guided We Do steps, the four TODOs with a hint ladder, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Lakeshore County, RentRelief, every application, and every policy number in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You evaluate RentRelief, a fictional eligibility assistant for Lakeshore County's emergency rental assistance program. Two prompt versions were tested on the same 10 applications: version A is right 9 times and version B 8 times. You audit every step of all 20 reasoning traces, because a decision letter backed by a misquoted income or an invented policy memo fails audit even when the decision happens to be right. You will:

1. Check each step of a reasoning trace against the case facts and the policy, and name what is wrong with it: a misquoted fact, an invented source, an arithmetic slip, or a rule applied wrongly.
2. Audit a whole trace while remembering what came before, flag steps that contradict or merely repeat earlier ones, and show why checking steps one at a time raises false alarms.
3. Score a trace as a profile with a process verdict, and tell apart answers that are right for good reasons from answers that are right for bad ones.
4. Send the steps that rules cannot check to a model that judges them with their context, and measure how often it agrees with human labels.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. Only one live trace, the step judge, and Layer 2 use the model. A full run of the notebook makes at most 26 model calls.
3. Open the Files pane, go to `repo/labs/3.9_reasoning_trace_auditor/`, edit `starter.py` (TODO 1 to 4), and re-run the check cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 30 tests` and `FAILED (errors=23, skipped=3)`; when finished, `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/3.9_reasoning_trace_auditor
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

The 20 traces are fixed synthetic data, so We Do, the four TODOs, and the audit run offline. Only the live trace, the step judge, and Layer 2 need a model backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`). Layer 2: `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1BKevgGBHNXqyPhpREmyxKqo75j9H3FWs) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `check_step`, TODO 2 `check_trace`, TODO 3 `score_trace`, TODO 4 `judge_step` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (3 skipped offline) |
| [`audit_helpers.py`](audit_helpers.py) | Provided: context, value comparison, grounding check, prompts, and the audit report |
| [`rent_data.py`](rent_data.py) | Provided: policy, applications, the 20 traces, and judge gold labels |
| [`fixtures/`](fixtures) | Provided: `c11_drifted_trace.json`, a drifted live-style trace used by the offline tests |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
