# Lab 8.4: Balanced Release Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1v5Jc7yB8_5sHsqTMiVzwW8yn4xr-S35Y)

**Open the lab in Colab: https://colab.research.google.com/drive/1v5Jc7yB8_5sHsqTMiVzwW8yn4xr-S35Y**

The live lab runs there: a hosted notebook with the AnswerDesk scenario, the four guided We Do steps (the vendor's dashboard, the operations table, the scorecard rules, and the traffic mix), a checkpoint, the three TODOs with the full task and a hint ladder, your release report, the self-check, an optional model-written summary that is checked against the report, the analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** Every conversation, release, and system in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the program office for *AnswerDesk*, the fictional virtual assistant on a state benefits help line. The vendor's v2 release lifted the dashboard's task completion from 92% to 98% in two weeks, and the vendor wants it rolled out statewide. Meanwhile, the in-house v3 build, piloted during November's renewal season, shows completion falling to 78.2%, and someone has proposed cancelling it. Leadership wants a one-page answer on which release ships. Read only the headline number and you will ship the release that hurts residents and cancel the one that helps them.

1. Turn raw survey answers into CSAT, NPS, and CES, leaving out people who did not answer and refusing answers that are not on the scale.
2. Judge a release against ranges that were fixed in advance, and spot the patterns that show one number was improved at the user's expense.
3. Compare two releases within each kind of task, and tell a release that got worse from one that simply received harder questions.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed. The three TODOs and Layer 1 run offline. The optional summary cell and Layer 2 use Colab's built-in `google.colab.ai` (free, no key), with a call budget of 8 in the setup cell.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed for the graded parts. A "no backend" message from `labkit.doctor()` is fine. `requirements.txt` is standard library only.
3. Open the Files pane, go to `repo/labs/8.4_balanced_release_scorecard/`, edit `starter.py` (TODO 1 `satisfaction`, TODO 2 `scorecard`, TODO 3 `segment_readout`), and re-run the report cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 32 tests` and `FAILED (errors=22, skipped=1)` (the 9 guided tests pass; the 22 errors are your worklist); when finished, `Ran 32 tests` and `OK (skipped=1)`.
5. Layer 2 (optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). At most 3 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/8.4_balanced_release_scorecard
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py
```

There is nothing to install for the graded work: `requirements.txt` holds only comments. To try the optional model step locally, also run `pip install -r ../_kit/requirements.txt` and set up one backend from `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1v5Jc7yB8_5sHsqTMiVzwW8yn4xr-S35Y) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | The file you edit: TODO 1 `satisfaction`, TODO 2 `scorecard`, TODO 3 `segment_readout` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 31 offline Layer 1 tests (9 guided, 6 for TODO 1, 8 for TODO 2, 8 for TODO 3) and 1 optional Layer 2 live test |
| [`scorecard_tools.py`](scorecard_tools.py) | Provided: the scorecard rules, the printed report, the ship verdict, and the optional summary checker |
| [`helpline_logs.py`](helpline_logs.py) | Provided: 3,000 synthetic conversations, 1,000 per release |
| [`fixtures/summaries.json`](fixtures/summaries.json) | Hand-written summary drafts for the offline summary checks |
| [`requirements.txt`](requirements.txt) | Standard library only, Python 3.10+ |
