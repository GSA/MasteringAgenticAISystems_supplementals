# Lab 8.2A: Agent Error-Budget Monitor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1txaBSJMthh17sl1kskaObIVPbpDYHpvw)

**Open the lab in Colab: https://colab.research.google.com/drive/1txaBSJMthh17sl1kskaObIVPbpDYHpvw**

The live lab runs there: a hosted notebook with the PermitPal scenario, the four guided We Do steps (budget arithmetic, meet the month, the dashboard that lies, and one window with one diagnosis), a checkpoint, the four TODOs with the full task and a hint ladder, the Day 4 blip comparison, the three decision tables, the blind-month run with lost telemetry, the self-check, the optional model-triage cells, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** PermitPal, its residents, its traffic, its failures, and its releases are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are the reliability lead for *PermitPal*, a fictional city assistant that answers permit-status questions and processes fee refunds, about 69,000 requests a day. Leadership set two promises for November: 99.9% of requests complete without an error, and 99.5% complete correctly. You build the monitor that classifies failures, measures how fast each promise burns, decides when to page, and tells the release manager whether today's release ships:

1. Sort agent failures into planning, execution, and verification from what the logs recorded, and say which kind of fix each needs.
2. Turn a reliability promise into an error budget, and measure how fast it is being spent (the burn rate) over any window.
3. Build the alert rules, and compare the chapter's thresholds with the Google SRE Workbook's by how often each pages and how soon it notices.
4. Decide from the budget and the alerts whether a release ships, waits, or is frozen, including when the monitor cannot see.

Estimated time: 60-70 minutes. Status in `lab.md`: `maturity: draft`. No API key is needed for any graded part; the four TODOs and the Layer 1 self-check run offline with the Python standard library. Two optional cells (model triage and Layer 2) use a model through `labkit`; in Colab that is Colab's built-in `google.colab.ai`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. `requirements.txt` has no third-party dependencies. `labkit.doctor()` may report that there is no model backend; that is fine, because nothing graded calls a model. For the optional model cells, Colab's built-in `google.colab.ai` is the key-free default, and a free `GEMINI_API_KEY` in Colab Secrets is an optional alternative.
3. Open the Files pane, go to `repo/labs/8.2A_agent_error_budget_monitor/`, edit `starter.py` (TODO 1 `classify_tier`, TODO 2 `window_burn_rate`, TODO 3 `alert_level`, TODO 4 `release_gate`), and re-run the You Do cells after each change.
4. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 32 tests` and `FAILED (errors=25, skipped=1)` (the 6 guided tests pass; the 25 errors are your worklist); when finished, `Ran 32 tests` and `OK (skipped=1)`.
5. Layer 2 (optional, at most 6 model calls): `%run test_lab.py --live`. It passes when the model labels all 24 records and agrees with the intended tier on at least 18, and is skipped when there is no backend.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/8.2A_agent_error_budget_monitor
pip install -r requirements.txt              # nothing to install; standard library only
python3 starter.py                          # prints We Do 1 and 2, then lists unfinished TODOs
python3 test_lab.py                         # self-check, Layer 1, offline
LAB_MODULE=solution python3 test_lab.py     # check the reference solution
```

For the optional model step only, also run `pip install -r ../_kit/requirements.txt` (or `bash ../_kit/setup.sh`) and set up one backend from `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1txaBSJMthh17sl1kskaObIVPbpDYHpvw) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the four TODO functions (TODO 1 `classify_tier`, TODO 2 `window_burn_rate`, TODO 3 `alert_level`, TODO 4 `release_gate`). It re-exports the provided helpers |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 32 tests (31 offline: 6 guided, 6 for TODO 1, 5 for TODO 2, 6 for TODO 3, 8 for TODO 4; 1 optional live-model test) |
| [`slo_data.py`](slo_data.py) | Provided: PermitPal's synthetic month, the release requests, the log records, the incident windows, and the two alert-rule sets (`CHAPTER_RULES`, `WORKBOOK_RULES`). Read it, don't change it |
| [`slo_tools.py`](slo_tools.py) | Provided: budget arithmetic, the `Series` class, and the reports (`month_summary`, `daily_table`, `diagnose`, `compare_policies`, `triage_report`) |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+) |
