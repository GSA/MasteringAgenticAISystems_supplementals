# Lab 5.6: A* Routing and Replanning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1HLspGFR77w5HtfmJJXNrCa0oXbi7amv2)

**Open the lab in Colab: https://colab.research.google.com/drive/1HLspGFR77w5HtfmJJXNrCa0oXbi7amv2**

The live lab runs there: a hosted notebook with the Riverbend Water Utility dispatch scenario, a table of the terms you need (g, h, f, open and closed lists, admissibility, consistency, weighted A*), the guided We Do steps (meet the town, the Dijkstra baseline, two heuristics next to the truth, and asking the model for travel-time guesses), a checkpoint, the four TODOs (five functions) with the full task, a hint ladder, a TODO-status check, your heuristics, audit, replanning-policy and tolerance reports, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The town, the utility, and every road report in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the dispatch copilot for the *Riverbend Water Utility*, a fictional county utility. A technician must drive from the depot at A1 to the pump station at H6. Radio news arrives mid-drive (a water-main break closes Harbor Ave, a school bus, a road crew), and a service gate nobody knew was locked blocks the way. The copilot must find the fastest route, judge whether a model's travel-time guesses can be trusted, and decide which news warrants replanning. You will:

1. Write A* with an adjustable heuristic weight, and show how much less it searches than Dijkstra for the same fastest route.
2. Check a travel-time guess, including one a language model made, before you let a search rely on it, and switch to a safe guess when it fails.
3. Decide whether a piece of road news is worth replanning for.
4. Run a plan, execute, monitor and replan loop, and compare replanning never, when triggered, or at every step, and replanning in full or patching the old plan.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. All four TODOs, We Do steps 1 to 3, the reports, and Layer 1 of the self-check run offline. We Do step 4 (one model call) and Layer 2 (3 model calls) use a model; without one, We Do step 4 parses a hand-written placeholder reply and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model step and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/5.6_astar_replan_router/`, edit `starter.py` (TODO 1 `astar`; TODO 2a `audit_heuristic`; TODO 2b `choose_heuristic`; TODO 3 `check_trigger`; TODO 4 `drive`), and re-run the try cell and the report cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 27 tests` and `FAILED (errors=23, skipped=1)` (the 3 guided tests pass; the 23 errors are your worklist); when finished, `Ran 27 tests` and `OK (skipped=1)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 3 model calls and passes when your audit and guard handle every live reply and the guarded route takes 16 minutes. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.6_astar_replan_router
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # shows the town and the baseline, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1HLspGFR77w5HtfmJJXNrCa0oXbi7amv2) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `astar`, TODO 2a `audit_heuristic`, TODO 2b `choose_heuristic`, TODO 3 `check_trigger`, TODO 4 `drive`; plus the provided Dijkstra baseline and `repair_plan` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 3 guided tests, 6 for TODO 1, 5 for TODO 2, 5 for TODO 3 and 7 for TODO 4 (all offline); 1 Layer 2 live test is skipped offline |
| [`town.py`](town.py) | The Riverbend map (the dispatcher's belief and the real world), the radio news, and `manhattan_minutes` and `dijkstra` (provided) |
| [`dispatch_tools.py`](dispatch_tools.py) | Result types, the model prompt and parser, and the printed reports (provided) |
| [`fixtures/llm_heuristic_reply.txt`](fixtures/llm_heuristic_reply.txt) | A hand-written placeholder that imitates a model reply. No model produced it |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
