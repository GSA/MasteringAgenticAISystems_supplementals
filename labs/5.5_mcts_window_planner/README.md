# Lab 5.5: MCTS Maintenance-Window Planner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1PQvFJQ7EYL_tJyLV3kNPPqNF0v6jhVh1)

**Open the lab in Colab: https://colab.research.google.com/drive/1PQvFJQ7EYL_tJyLV3kNPPqNF0v6jhVh1**

The live lab runs there: a hosted notebook with the PermitHub maintenance-window scenario, the guided We Do steps (meet the window, sampling without a tree, the re-seeding bug, and reading the tree node), the five TODO functions with the full task, a hint ladder, a TODO-status check, the 40/400/2,000-iteration budget comparison, the sweep of the exploration constant C, the optional live model value estimator, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The portal, the maintenance window, and every success rate in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *PermitHub*, a fictional county permit portal. Tonight's maintenance window has three slots to apply an urgent security patch, and each slot runs one action: SNAPSHOT, PATCH, RESTART, or VERIFY. An ops agent must pick tonight's first action by planning through simulated windows. You will:

1. Compute UCT scores and pick the child to explore next, matching the chapter's worked-example numbers.
2. Write backpropagation and a seeded four-phase Monte Carlo Tree Search (MCTS) loop that adds one node per iteration and gives the same visit counts on every run.
3. Choose the final action by visit count and check it against the true best plan, which you can work out by listing all 24 plans.
4. Try several values of the exploration constant C and tell from the visit shares whether the search locked in early or spread itself too thin.
5. Let a language model value unfinished plans in place of random rollouts, and show that the number of model calls is capped by the size of the tree.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The five functions you write, We Do steps 1 to 4, the budget comparison, the C sweep, and Layer 1 of the self-check run offline. The optional model value estimator (at most 16 calls) and Layer 2 (at most 16 calls) use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 40). If `labkit.doctor()` shows no backend, carry on: only the live parts need one. Optionally add a free `GEMINI_API_KEY` to Colab Secrets. `requirements.txt` installs `-r ../_kit/requirements.txt` (pins `openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/5.5_mcts_window_planner/`, edit `starter.py` (TODO 1 `uct_score`; TODO 2 `select_child`; TODO 3 `backpropagate`; TODO 4 `run_mcts`; TODO 5 `recommend`), and re-run the status cell, the budget cell, and the sweep cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=18, skipped=3)` (the 4 guided tests pass; the 18 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 16 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.5_mcts_window_planner
pip install -r requirements.txt
python3 starter.py                        # walks through We Do 1 to 3, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Without a model backend you can still write and test all five functions; the model steps print `SKIP`. Locally, a model backend is a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1PQvFJQ7EYL_tJyLV3kNPPqNF0v6jhVh1) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `uct_score`, TODO 2 `select_child`, TODO 3 `backpropagate`, TODO 4 `run_mcts`, TODO 5 `recommend` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 4 for TODO 1, 3 for TODO 2, 2 for TODO 3, 6 for TODO 4 and 3 for TODO 5 (all offline); 3 Layer 2 live tests are skipped offline |
| [`window_env.py`](window_env.py) | The actions, the success rates, rollouts, and the exact answer (provided) |
| [`planner_parts.py`](planner_parts.py) | The tree node, `expand`, printing, the model value estimator, and the reports (provided) |
| [`fixtures/value_replies.json`](fixtures/value_replies.json) | Hand-written example model replies used by the tests |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (pins `openai==2.30.0`) |
