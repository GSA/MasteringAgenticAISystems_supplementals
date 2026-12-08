# Lab 6.4: Knowledge-Base Quality Gate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UlKSlYg-SfVw7hT2kDkUyRLRvWfVbR76)

**Open the lab in Colab: https://colab.research.google.com/drive/1UlKSlYg-SfVw7hT2kDkUyRLRvWfVbR76**

The live lab runs there: a hosted notebook with the Lakeshore County Benefits help-desk scenario, the five guided We Do steps (why 5% is not small, profile first, smoke-test the raw index, ask the model, rules are data), a checkpoint, the three TODOs with the full task and a hint ladder, a cell that runs your gate and compares the scorecards, the same question over your gated index, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** Every office, document, address, and phone number in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You maintain the knowledge base behind the help-desk assistant of *Lakeshore County Benefits*, a fictional county office. Tonight's snapshot merges the policy site, a staff FAQ wiki, and an export from a retired system. In testing, the assistant quoted a $45 late filing fee (policy says $60), a 60-day appeal window, and holiday hours that ended last week. Before indexing, you build the gate that decides which documents go in, which wait for review, and which go back to their owners, and show with numbers that the answers improve:

1. Write a rule evaluator that checks a document against a list of rules and reports everything wrong with it: which quality dimension, how severe, and whether a program may fix it.
2. Find exact and near copies, keep the most trustworthy one, and flag documents that disagree on a fact, without flagging two spellings of the same value.
3. Turn those findings into accept, fix, quarantine, or reject decisions with a written policy, and read the scorecard that results.
4. Show with a retrieval smoke test and a real model that the gate changes what the agent answers, and say what it costs in coverage.

Estimated time: 70-80 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs and Layer 1 run offline. The two model steps (We Do 4 and the gated-answer cell) and Layer 2 use a model; without one, those steps print `SKIP`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 15 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (labkit's `openai==2.30.0` pin); the lab code itself is standard library, Python 3.10+.
3. Open the Files pane, go to `repo/labs/6.4_kb_quality_gate/`, edit `starter.py` (TODO 1 `check_doc`; TODO 2 `cross_doc_findings`; TODO 3 `decide_actions`), and re-run the gate cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=18, skipped=2)` (the 5 guided tests pass; the 18 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The two live tests share 6 model calls. They pass when, over G1 to G3, raw context makes the model state a stale value at least 2 times, and gated context gives the current value with no stale one at least 2 times. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/6.4_kb_quality_gate
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1UlKSlYg-SfVw7hT2kDkUyRLRvWfVbR76) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the three TODO functions and the provided `run_gate`, `scorecard`, `compare_scorecards` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 6 for TODO 1, 6 for TODO 2 and 6 for TODO 3 (all offline); 2 Layer 2 live tests are skipped offline |
| [`kb_snapshot.py`](kb_snapshot.py) | Provided: the 20 documents, the rule suite, the policy, and the service-level targets. Fixed clock `NOW = 2026-12-01` |
| [`gate_helpers.py`](gate_helpers.py) | Provided: normalizing values, hashing, retrieval, the smoke test, the scorecard, and the gate pipeline that calls your three functions |
| [`fixtures/answers.json`](fixtures/answers.json) | Hand-written placeholder replies used by offline tests. None was recorded from a model |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin). The lab code itself uses the standard library |
