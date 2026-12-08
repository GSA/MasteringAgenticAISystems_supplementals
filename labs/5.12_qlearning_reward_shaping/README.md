# Lab 5.12: Q-Learning Case Router and the Reward Hack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1jw13TPok9gjTokFmlqWbvaIDC6zj4Hhz)

**Open the lab in Colab: https://colab.research.google.com/drive/1jw13TPok9gjTokFmlqWbvaIDC6zj4Hhz**

The live lab runs there: a hosted notebook with the PermitFlow case-routing scenario, notes on gamma 0.99 and the two reward-shaping rules, the four guided We Do steps (meet the workflow, compute the answer key with value iteration, watch a random agent, test the teammate's progress bonus on the answer key), a checkpoint, the four TODOs with the full task, a hint ladder, cells that show value spreading backward and compare the three reward designs, the self-check, an optional model-as-domain-expert cell, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The permit office, its workflow, and every number in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *PermitFlow*, a fictional state permit office piloting an agent that routes cases through its review workflow. Before anything touches real cases, the team lets the agent learn its tool sequence in a simulator from outcomes alone: +100 for an audit-safe decision, -100 for a decision that fails audit, and -1 for every tool call. A teammate proposes "+5 for every stage the case advances" to speed learning. You will build the learner, then find out whether that bonus teaches the agent to close cases or to bounce them between reviewers to collect it:

1. Choose actions with epsilon-greedy exploration that is repeatable from a seed and breaks ties the same way every time.
2. Write the Q-learning update and a training loop that lowers exploration over time and records what really happened to each case.
3. Watch value spread backward from the decision stage, and compare the route the agent learned with the exact best route.
4. Add potential-based reward shaping, and show that it keeps the best route while a simple progress bonus teaches the agent to game the reward.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. Every graded part, including all four TODOs and Layer 1 of the self-check, runs offline with no model. One optional cell and the optional live test use a model; without one, those steps say `SKIP`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. This lab has no third-party dependencies (standard-library Python 3.10+). The setup cell connects to a text model with a budget of 12 calls for the optional model steps; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the optional model cell and Layer 2 are skipped.
3. Open the Files pane, go to `repo/labs/5.12_qlearning_reward_shaping/`, edit `starter.py` (TODO 1 `epsilon_greedy`; TODO 2 `td_update`; TODO 3 `train_q`; TODO 4 `potential_shaping`), and re-run the value-propagation and reward-comparison cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 23 tests` and `FAILED (errors=18, skipped=1)` (the 5 guided tests pass; the 18 errors are your worklist); when finished, `Ran 23 tests` and `OK (skipped=1)`.
5. Optional Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 9 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.12_qlearning_reward_shaping
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

There is nothing to install for the graded parts. For the optional live parts on your own machine, run `pip install -r ../_kit/requirements.txt` and set up one backend from `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1jw13TPok9gjTokFmlqWbvaIDC6zj4Hhz) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `epsilon_greedy`, TODO 2 `td_update`, TODO 3 `train_q`, TODO 4 `potential_shaping` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 5 for TODO 1, 3 for TODO 2, 6 for TODO 3 and 4 for TODO 4 (all offline); 1 optional Layer 2 live test is skipped offline |
| [`case_env.py`](case_env.py) | Provided: the simulator and the exact solver (value iteration). Read it if you like, but do not change it |
| [`case_report.py`](case_report.py) | Provided: the printed tables, including the optional model-as-expert demo. Do not change it |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
