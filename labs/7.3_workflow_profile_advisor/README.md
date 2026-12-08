# Lab 7.3: Workflow Profile Advisor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10OHW_flSv-pJGaD-hrblvJZa8hEn2ENw)

**Open the lab in Colab: https://colab.research.google.com/drive/10OHW_flSv-pJGaD-hrblvJZa8hEn2ENw**

The live lab runs there: a hosted notebook with the GrantDesk scenario, the three guided We Do steps (read the config, read a recorded profile, and two fixes over four runs), a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, the optional live replay with a real model, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every applicant, policy, price and timing in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run *GrantDesk*, a fictional state grants office's assistant for small-business applicants. Each question passes through four configured functions: classify it, look up the grant policy, check the applicant's status, and draft a reply. The team lead wants to "parallelize everything". You profile the workflow, rank fixes by measured impact, and prove each fix delivers what the profile predicted:

1. Wrap a plain function, an `invoke`-style object and a `run`-style object with one recorder that captures time, tokens and cost for every call, without changing results or hiding errors.
2. Turn a workflow profile into a ranked list of fixes (cache or parallelize), parallelizing only above a 30% saving and never caching data that changes.
3. Profile again after a fix, judge whether it delivered what you predicted, and explain why a second fix can stop being worth doing.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed. The three TODOs and Layer 1 run offline. The optional live replay and Layer 2 use a model (3 calls each).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 8 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). `requirements.txt` points at `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit). Nothing graded needs a model.
3. Open the Files pane, go to `repo/labs/7.3_workflow_profile_advisor/`, edit `starter.py` (TODO 1 `track`, TODO 2 `recommend`, TODO 3 `validate`), and re-run the two try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 20 tests` and `FAILED (errors=15, skipped=1)` (the 4 guided tests pass; the 15 errors are your worklist); when finished, `Ran 20 tests` and `OK (skipped=1)`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It replays three requests with a model writing each reply. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.3_workflow_profile_advisor
pip install -r requirements.txt
python3 starter.py                        # We Do steps, TODO status, your report
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/10OHW_flSv-pJGaD-hrblvJZa8hEn2ENw) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `track`, TODO 2 `recommend`, TODO 3 `validate` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests (4 guided, 5 for TODO 1, 6 for TODO 2, 4 for TODO 3) and 1 Layer 2 live test |
| [`desk_env.py`](desk_env.py) | Provided: the config loader, fake clock, recorder, summaries, `report()` and live replay |
| [`workflow_config.json`](workflow_config.json) | The GrantDesk workflow: four steps, what each uses, prices, volatile flags |
| [`data/profiles.json`](data/profiles.json) | Recorded profiles (baseline, cached, parallel, parallel with a shared pool) |
| [`make_profiles.py`](make_profiles.py) | Builds `data/profiles.json` |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin) |
