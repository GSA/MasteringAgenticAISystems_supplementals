# Lab 10.5: Autonomy-Level Controller and Accountability Ledger

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1scJ7aRb2--KYKZ-V2vbIelOg9-fzU8lA)

**Open the lab in Colab: https://colab.research.google.com/drive/1scJ7aRb2--KYKZ-V2vbIelOg9-fzU8lA**

The live lab runs there: a hosted notebook with the Harbor County Benefits Services scenario, the four guided We Do steps (meet the fleet, compare three ways to oversee it, progressive enforcement, and one audit week), a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every agent, person, policy, and incident in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

> **Everything numeric here is illustrative.** The four levels, the dollar limits, and every threshold are this lab's own teaching choices. They are not a standard, a published autonomy taxonomy, or values from the chapter.

## What you will learn

You chair the AI governance board for *Harbor County Benefits Services*, a fictional county office running six AI agents, from an intake summarizer to a procurement orderer. Nobody can approve 1,340 agent actions a week, so the board governs from above the loop: every Friday it reviews audit samples and incidents and decides which agents earn more autonomy, which lose it, and which get stopped. The rule the board lives by: **software may tighten, only people may loosen.**

1. Decide what should happen to a policy that has only been watching: tune it, check what it misses, start blocking with it, or wait.
2. Work out how many audited actions, all correct, it takes to say an agent's error rate is below a limit.
3. Build a controller that raises an agent's autonomy slowly, on evidence, and lowers or stops it quickly.
4. Enforce who may change an agent's autonomy, and keep a record of every attempt, including the refused ones.
5. Check a weekly brief that a model wrote against that record before anyone relies on it.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The week-8 brief cell and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 15 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the week-8 brief cell and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/10.5_autonomy_level_controller/`, edit `starter.py` (TODO 1 `audit_sample_size`, TODO 2 `next_level`, TODO 3 `apply_change`, TODO 4 `check_brief`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 49 tests` and `FAILED (errors=41, skipped=2)` (the six guided tests pass; the 41 errors are your worklist); when finished, `Ran 49 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass: the draft-and-repair loop reaches a clean brief that cites L-0008 in at least 2 of 3 trials, and a false promotion planted in a clean brief is flagged. Without a backend they skip, and a skipped test is not a pass. `labkit.report()` should show 15 calls or fewer.
6. With the reference solution, `print_season(run_season())` shows ledger entries L-0001 to L-0009, and the Controller row reads 9,754 approvals, 1,280 audits, and 155 escaped errors. With the eligibility precheck audited 15 times a week instead of 10, it is promoted at the week-4 and week-8 reviews.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/10.5_autonomy_level_controller
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the week-8 brief cell and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge, further reading |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1scJ7aRb2--KYKZ-V2vbIelOg9-fzU8lA) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `audit_sample_size`, TODO 2 `next_level`, TODO 3 `apply_change`, TODO 4 `check_brief`, plus the provided season and brief helpers |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 47 offline Layer 1 tests (6 guided, plus TODO tests) and 2 Layer 2 live tests |
| [`fleet_sim.py`](fleet_sim.py) | The fleet and its 12 weeks. Read, don't edit |
| [`board_support.py`](board_support.py) | Types, ledger, record checks, season runner, brief helpers. Read, don't edit |
| [`fixtures/`](fixtures/) | Hand-written example briefs (`brief_week8_clean.txt`, `brief_week8_live_placeholder.txt`) and the week-8 facts (`facts_week8.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
