# Lab 5.7: Episode Recall Ranker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1fBbPFuaL2weEAa8peTW_zkGoHGnCttl6)

**Open the lab in Colab: https://colab.research.google.com/drive/1fBbPFuaL2weEAa8peTW_zkGoHGnCttl6**

The live lab runs there: a hosted notebook with the GrantsHub triage-copilot scenario, notes on how the lab measures similarity, relevance and recency, the four guided We Do steps (read the store, rank by similarity alone, let a model rate importance, turn episodes into a lesson), a checkpoint, the four TODOs with the full task, a hint ladder, a try cell that shows which TODOs are written and what they produce, the first-checks comparison, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** GrantsHub, its services, and every episode in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook. Free model services may let the provider read and keep what you send.

## What you will learn

You are on the platform team for *GrantsHub*, a fictional state grants portal. A triage copilot suggests which checks to run when integration tests fail after a deployment. Today `grants-api` tests fail with a connection timeout in the test environment, and the copilot has fourteen past debugging episodes to draw on. Two of them, from before last spring's platform migration, blame a database maintenance window, and two recent ones blame the new test-runner IPs missing from the firewall allowlist. If the copilot recalls the wrong episodes, engineers spend half an hour on the database again. You will:

1. Decide which finished debugging sessions are worth remembering, and say why.
2. Rank past episodes by relevance, age, and importance with a clock you pass in, and show how changing the weights changes the top three.
3. Retrieve only episodes that fit today's conditions, with a relevance floor, a maximum count, and a token budget.
4. Merge repeated routine episodes into one record, and say what the merge threw away.
5. Measure whether recalled episodes move the right check to the front of an agent's plan, compared with no memory and with similarity alone.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`. All four TODOs, We Do steps 1 and 2, the try cell, and Layer 1 of the self-check run offline. We Do step 3 (one model call), We Do step 4 (one model call), the first-checks comparison (3 model calls), the analyst report (3 model calls) and Layer 2 (at most 12 model calls) use a model; without one, those steps say `SKIP`, the analyst report shows hand-written placeholder rows for its first table, and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 30 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/5.7_episode_recall_ranker/`, edit `starter.py` (TODO 1 `significance`; TODO 2 `score_episodes`; TODO 3 `retrieve`; TODO 4 `consolidate`), and re-run the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 29 tests` and `FAILED (errors=22, skipped=3)` (the 4 guided tests pass; the 22 errors are your worklist); when finished, `Ran 29 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 12 model calls and passes when the three `TestLive` tests pass, each in at least 2 of 3 trials. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.7_episode_recall_ranker
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # runs the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1fBbPFuaL2weEAa8peTW_zkGoHGnCttl6) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `significance`, TODO 2 `score_episodes`, TODO 3 `retrieve`, TODO 4 `consolidate`; plus the provided `ingest()`, `compare_first_checks()` and `report()` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 5 for TODO 1, 6 for TODO 2, 7 for TODO 3 and 4 for TODO 4 (all offline); 3 Layer 2 live tests are skipped offline |
| [`incident_data.py`](incident_data.py) | The 14 episodes, today's incident and context, the fixed clock (2026-12-01 09:00), the three new sessions, and the hand-set importance values |
| [`recall_tools.py`](recall_tools.py) | Result type `Scored`, TF-IDF word-overlap similarity, the model prompts and checks, and the printed tables (provided) |
| [`fixtures/importance_ok.json`](fixtures/importance_ok.json) | Hand-written placeholder importance ratings for the offline tests. No model produced it |
| [`fixtures/reflection_bad.json`](fixtures/reflection_bad.json) | Hand-written placeholder with a deliberately bad lesson (it cites E99, which does not exist). No model produced it |
| [`fixtures/triage_recorded.json`](fixtures/triage_recorded.json) | Hand-written placeholder triage replies used for the no-model display. No model produced it |
| [`fixtures/triage_replies.json`](fixtures/triage_replies.json) | Hand-written placeholder triage replies for the offline tests. No model produced it |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
