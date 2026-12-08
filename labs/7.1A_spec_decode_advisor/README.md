# Lab 7.1A: Speculative Decoding Advisor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NmMSEDPpiAgexlwS8OS65DbWhUoJBfqm)

**Open the lab in Colab: https://colab.research.google.com/drive/1NmMSEDPpiAgexlwS8OS65DbWhUoJBfqm**

The live lab runs there: a hosted notebook with the CivicAssist scenario, the three guided We Do steps (alignment beats benchmark accuracy, longer drafts stop paying, and collect your own traffic), a checkpoint, the three TODOs with the full task and a hint ladder, the decision table, the self-check, an analyst path with answers, a marked reference solution, the optional hosted-model comparison, and the independent challenge.

> **Synthetic data only.** The county, the notice, the drafts, and every number about them are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are on the platform team for *CivicAssist*, a fictional county services assistant served from a self-hosted large model. Finance asks whether speculative decoding will cut serving costs. Two vendors pitch draft models (a 3B model distilled from your target and a 7B general model with a higher benchmark score), and prompt lookup needs no draft model at all. You decide where speculative decoding pays:

1. Write the step that verifies drafted tokens, and show by simulation that the output still follows the large model's probabilities even when the draft is poor.
2. Compute how many tokens one verification yields, the speedup, the throughput left after the batch shrinks, and a sensible draft length.
3. Measure how much of a real model answer a free "prompt lookup" draft predicts, for answers copied from a document and for freely written text.
4. Recommend enable, reduce the draft length, or disable for each option, from throughput and measured acceptance rather than benchmark scores.

Estimated time: 70-80 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed. The three TODOs and Layer 1 run offline. We Do 3 (4 calls) and Layer 2 (at most 6 calls) use a model; without a model, We Do 3 reads hand-written placeholder text from `fixtures/targets.json`, which says nothing about how a real model behaves.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab, including `fixtures/`) and checks that the lab files and fixture files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 12 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). `requirements.txt` points at `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/7.1A_spec_decode_advisor/`, edit `starter.py` (TODO 1 `verify_draft`; TODO 2 `expected_tokens`, `speedup`, `net_throughput`, `best_k`; TODO 3 `replay_prompt_lookup`), and re-run the try cell and the decision-table cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=19, skipped=1)` (the 5 guided tests pass; the 19 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=1)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 6 model calls. `TestLive` passes when, in at least 2 of 3 paired runs, the G1 answer yields 1.4 or more tokens per step and more than the O1 answer. Without a model backend it is skipped. A skipped test is not a pass.
6. Optional, ungraded: the hosted-model comparison near the end needs a free `NVIDIA_API_KEY` in Colab Secrets (2 calls). Without a key it prints SKIP, and nothing else depends on it.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.1A_spec_decode_advisor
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
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1NmMSEDPpiAgexlwS8OS65DbWhUoJBfqm) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the TODO functions for TODO 1 (`verify_draft`), TODO 2 (`expected_tokens`, `speedup`, `net_throughput`, `best_k`) and TODO 3 (`replay_prompt_lookup`), plus the provided `advise` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 7 for TODO 1, 5 for TODO 2 and 7 for TODO 3 (all offline); 1 Layer 2 live test is skipped offline |
| [`spec_env.py`](spec_env.py) | Provided: the toy target and draft distributions, the county notice and four prompts, prompt lookup (`ngram_draft`), `sample`, `decide`, and the printers for the We Do steps |
| [`fixtures/`](fixtures/) | `targets.json` (hand-written placeholder answers used when no model is available) and `expected.json` |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin) |
