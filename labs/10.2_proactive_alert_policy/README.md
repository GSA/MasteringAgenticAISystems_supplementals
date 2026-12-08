# Lab 10.2: Proactive Alert Policy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1BL442siIubAbUTaFu7IXbyJZM4uOK9wE)

**Open the lab in Colab: https://colab.research.google.com/drive/1BL442siIubAbUTaFu7IXbyJZM4uOK9wE**

The live lab runs there: a hosted notebook with the CaseBridge scenario, the four guided We Do steps (meet the feed, calibrate a threshold, two naive policies, and consent and audit), a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only; do not paste agency data.** Every office, case, person, and system in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the operations desk at the Eastside office of *CaseBridge*, a fictional benefits case-management system. Its new proactive assistant watches the office feed (intake queue, payment gateway, applicant contacts, uploads, decision deadlines) and pings three caseworkers and a duty lead. In the pilot it sent the lead 31 pings in one day, interrupted a caseworker during a hearing, and still let an applicant's third call go unanswered past the callback window. You will build the policy that decides who gets interrupted, what waits for a digest, and what stays quiet, and prove on one replayed week that it is better.

1. Fold repeated and overlapping alerts into one, while letting a problem that gets worse through.
2. Decide for each alert whether to interrupt now, wait for a break, put it in a digest, or stay quiet, and say why.
3. Measure a policy: how often it interrupts, how often that was worth it, what it missed, what people ignored, and whether it respected their choices. Then compare it with "send everything" and "batch everything".
4. Check a model-written alert before it reaches anyone: the facts, the reason, the way to opt out, the length, and the tone.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The message-drafting cell and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the message-drafting cell and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/10.2_proactive_alert_policy/`, edit `starter.py` (TODO 1 `Deduper.admit`, TODO 2 `decide`, TODO 3 `score`, TODO 4 `check_message`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 48 tests` and `FAILED (errors=37, skipped=1)` (the ten guided tests pass; the 37 errors are your worklist); when finished, `Ran 48 tests` and `OK (skipped=1)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The `TestLive` test passes: at least 4 of 5 drafted messages pass your check after at most one repair, in at most 10 model calls. Without a backend it skips, and a skipped test is not a pass.
6. `compare(starter)` should match the four-policy table in `lab.md`: your policy 11 interrupts, 0.55 per user-day, precision 0.818, recall 0.957, acceptance 0.733, 0 consent violations.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/10.2_proactive_alert_policy
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the message-drafting cell and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1BL442siIubAbUTaFu7IXbyJZM4uOK9wE) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `Deduper.admit`, TODO 2 `decide`, TODO 3 `score`, TODO 4 `check_message` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 47 offline Layer 1 tests (10 guided, plus TODO tests) and 1 Layer 2 live test |
| [`casefeed.py`](casefeed.py) | Provided: rules, context, replay harness, reports, messages |
| [`week_data.py`](week_data.py) | Provided: the synthetic week |
| [`fixtures/`](fixtures/) | Hand-written draft messages (`drafts.json`) and recorded week logs (`week_policy_log.json`, `week_push_all_log.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
