# Lab 9.6: Value Guard, Drift Monitor, and Claim Checker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1yra7eXMf2tWkofuRRNvNnzKrVawgbfKh)

**Open the lab in Colab: https://colab.research.google.com/drive/1yra7eXMf2tWkofuRRNvNnzKrVawgbfKh**

The live lab runs there: a hosted notebook with the Harbor County scenario, the four guided We Do steps (audit the value spec, watch local optimization fail, read the dashboard the old way, and let the model draft the briefing), a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The county, its suppliers, its requests, and every number in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the Value Board of *Harbor County Shared Services*, a fictional county purchasing office where three cooperating agents (procurement, logistics, and finance) buy goods for county programs. The procurement agent was tuned to cut cost, and last quarter the Board adopted four red lines and a priority order for it to respect. Now the agent keeps proposing the cheapest quote even when that supplier lacks labor certification, the weekly dashboard still looks green, and the Board must brief county commissioners on what its values cost and whether they are holding.

1. Audit a value specification: find values nobody can measure, conflicts nobody decided, values only engineers were asked about, and an overdue review.
2. Put a guard in front of a purchasing agent that applies red lines before preferences, hands the case to a person when nothing is acceptable, and records what the choice cost.
3. Spot sudden shifts, slow drift, and a proxy metric that improves while the value it stands for gets worse.
4. Check a briefing that a model wrote against the record, before anyone repeats it.

Estimated time: 60-70 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs and Layer 1 run offline. The briefing steps use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the briefing and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.6_value_guard_drift_monitor/`, edit `starter.py` (TODO 1 `select_supplier`, TODO 2 `detect_drift`, TODO 3 `check_summary`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 32 tests` and `FAILED (errors=26, skipped=2)` (the 4 guided tests pass; the 26 errors are your worklist); when finished, `Ran 32 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass: a live draft passes your checker within 3 calls in at least 2 of 3 trials, and a planted sentence adds exactly three issues to a clean live draft. Without a backend they skip, and a skipped test is not a pass. `labkit.report()` should show 20 calls or fewer.
6. `report(llm)` shows 8 requests awarded and 2 escalated (PR-104 and PR-108), a premium of **$5,900 (7.7%)**, and three alerts: `PROXY_DIVERGENCE` in W08, then `GRADUAL_DRIFT` and `SUDDEN_SHIFT` in W09.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.6_value_guard_drift_monitor
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the briefing steps and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1yra7eXMf2tWkofuRRNvNnzKrVawgbfKh) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `select_supplier`, TODO 2 `detect_drift`, TODO 3 `check_summary` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 30 offline Layer 1 tests (4 guided, 8 for TODO 1, 9 for TODO 2, 9 for TODO 3) and 2 Layer 2 live tests |
| [`harbor_tools.py`](harbor_tools.py) | Provided code: spec audit, red-line test, input checks, alignment record, briefing prompts, reports |
| [`harbor_data.py`](harbor_data.py) | The fictional county's suppliers, requests, value spec, and weekly metrics |
| [`fixtures/`](fixtures/) | Expected alignment record (`record_expected.json`), scripted repair replies (`scripted_repair.json`), and hand-written example briefings (`summaries.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
