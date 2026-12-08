# Lab 10.3A: Train a Pairwise Reward Model and Catch It Being Gamed

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vdSgpUcn3BAMPxqBi7efOIUi9IZam6XI)

**Open the lab in Colab: https://colab.research.google.com/drive/1vdSgpUcn3BAMPxqBi7efOIUi9IZam6XI**

The live lab runs there: a hosted notebook with the CivicAnswer scenario, the four guided We Do steps (read one comparison, agreement at a glance, a reward model as a scoring function, and the reference policy), a checkpoint, the four TODOs with the full task and a hint ladder, try-it cells for each TODO, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The help line, its programs, the annotators and every draft in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are on the quality team for *CivicAnswer*, a fictional county help-line assistant that drafts answers to residents' benefit and permit questions. Four contract annotators compared 240 pairs of drafts, and the team plans to train a reward model that picks the best of several drafts before an answer goes out. An audit panel has also scored a held-out sample. Before the reranker ships, you check the annotators, train the reward model, and find out whether picking harder against it makes residents' answers better or just more confident.

1. Measure how far two annotators agree beyond chance (Cohen's kappa), and use it to find the annotator whose labels do not fit the team.
2. Train a reward model from "which answer is better?" labels, and report how often it agrees with those labelers and how often it agrees with an audit.
3. Work out which draft wins when you keep the best of n, and show that real quality rises, peaks and then falls as you select harder.
4. Build the KL-regularized version of the same selection and pick how strong the regularization should be.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs, the tables, the analyst report, and Layer 1 run offline. One optional cell and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, every graded part still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` has no third-party dependencies (standard library, Python 3.10+).
3. Open the Files pane, go to `repo/labs/10.3A_pairwise_reward_model/`, edit `starter.py` (TODO 1 `cohen_kappa`, TODO 2 `train_reward_model`, TODO 3 `best_of_n_probs`, TODO 4 `tilted_probs`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 28 tests` and `FAILED (errors=19, skipped=1)` (the 9 `TestGuided` and `TestGuidedSafeguards` tests pass; the 19 errors are your worklist); when finished, `Ran 28 tests` and `OK (skipped=1)`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Two `TestLive` tests run, using at most 12 model calls. The labeler pass mark, at least 9 of 12 agreeing with the audit, is pending the owner's review. Without a backend they skip, and a skipped test is not a pass.
6. With the reference solution, the best-of-n table includes `4 | 0.6363 | 0.6360 | 7.2055 | 1.5565`, and the KL sweep includes `beta 1.00 | KL 0.9640 | proxy 7.6667 | audit 1.5995`.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/10.3A_pairwise_reward_model
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Nothing needs to be installed for the graded parts. A model backend is optional locally and only for the optional live draft cell and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`; `bash labs/_kit/setup.sh` sets up the kit). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1vdSgpUcn3BAMPxqBi7efOIUi9IZam6XI) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `cohen_kappa`, TODO 2 `train_reward_model`, TODO 3 `best_of_n_probs`, TODO 4 `tilted_probs` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 28 tests (9 guided, 6 for TODO 1, 5 for TODO 2, 4 for TODO 3, 4 for TODO 4); the live class is skipped unless you pass `--live` |
| [`pref_data.py`](pref_data.py) | Synthetic preference pairs, draft pools, features, and scoring helpers |
| [`fixtures/`](fixtures/) | `live_examples.json`: hand-written synthetic plain and salesy answers for offline tests. Not model output |
| [`requirements.txt`](requirements.txt) | Comments only: no third-party dependencies |
