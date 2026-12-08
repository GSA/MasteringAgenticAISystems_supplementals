# Lab 10.4: Oversight Mode Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JpdfClrwKtv_h95ty1skbBwhGfrd4J0g)

**Open the lab in Colab: https://colab.research.google.com/drive/1JpdfClrwKtv_h95ty1skbBwhGfrd4J0g**

The live lab runs there: a hosted notebook with the HomeStable review-desk scenario, the four guided We Do steps (size the desk, meet the stream, approve everything first, and monitor and reverse), a note on the graduated router, a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only; do not paste agency data.** Every program, application, and reviewer in this lab is made up, and the reviewers' accuracy, speed, bias, and fatigue numbers are illustrative, not measured.

> **A note on monitoring people.** Reviewer signals are for fixing the review system (staffing, rotation, case presentation, training). Tell reviewers that QA plants known-wrong cases and what is measured, and treat a flag as a reason to look closer, not as a verdict on a person.

## What you will learn

You run the review desk for *HomeStable*, a fictional county rental-assistance program. An agent recommends approve or deny, and four caseworkers review its recommendations in a three-day pilot. Quality assurance plants a known-wrong case about one time in ten. Leadership must choose between full approval, monitoring, and graduated review. Choose wrong, and families wait days for rent money, or wrong denials go out under a human signature nobody really gave.

1. Report how a review queue behaved (throughput, time in system, backlog, missed deadlines, how busy the reviewers were) and size the desk with spare capacity.
2. Tell from the decision log which reviewer is rubber-stamping and which one is wearing out.
3. Compare five ways of overseeing the same agent, from no review to review of everything, and choose one with reasons.
4. Check whether the agent's "I'm 94% sure" means 94% right, case type by case type.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The live-model calibration cell and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the live-model calibration cell and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/10.4_oversight_mode_scorecard/`, edit `starter.py` (TODO 1 `queue_report`, TODO 2 `reviewer_signals`, TODO 3 `scorecard`, TODO 4 `calibration_table`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 38 tests` and `FAILED (errors=25, skipped=3)` (the ten guided tests pass; the 25 errors are your worklist); when finished, `Ran 38 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass: at least 10 of 12 replies parse, the table adds up, and at least 6 of the 8 clear cases are decided correctly. Without a backend they skip, and a skipped test is not a pass. `labkit.report()` should show 40 calls or fewer.
6. With the reference solution, `compare_modes(cases)` shows `hitl_all` accuracy 0.9556 with 177 SLA misses for four reviewers and 0.9597 with 0 for six, flags `rev-B` as `automation_bias` for both teams, and flags `rev-C` as `fatigue` for the four-reviewer team.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/10.4_oversight_mode_scorecard
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the live-model calibration cell and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge, further reading |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1JpdfClrwKtv_h95ty1skbBwhGfrd4J0g) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `queue_report`, TODO 2 `reviewer_signals`, TODO 3 `scorecard`, TODO 4 `calibration_table`, plus the provided reports `compare_modes`, `agent_calibration`, `live_calibration` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 35 offline Layer 1 tests (10 guided, plus TODO tests) and 3 Layer 2 live tests |
| [`oversight_sim.py`](oversight_sim.py) | The review-desk simulator: cases, reviewers, queue, the graduated `route()`, and printing helpers. Read, don't edit |
| [`fixtures/`](fixtures/) | Hand-written placeholder replies for the offline calibration tests (`cal_replies.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
