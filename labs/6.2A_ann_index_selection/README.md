# Lab 6.2A: Measure ANN Recall Against Exact Search and Pick Index Settings per Query Class

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1s4TGfA3hnCRckrWcosVUGlkVdIx6RfhP)

**Open the lab in Colab: https://colab.research.google.com/drive/1s4TGfA3hnCRckrWcosVUGlkVdIx6RfhP**

The live lab runs there: a hosted notebook with the PolicyDesk scenario and the vocabulary (exact vs ANN search, HNSW, M, efConstruction, ef, the three metrics), the four guided We Do steps (look at the collection, build one HNSW index, pay more while building, break the `ef` rule), a checkpoint, the four TODOs with the full task, a hint ladder, a try-it cell for exact search and Recall@10, your selection report (metric agreement, sweep, index plan, growth), the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** PolicyDesk, its passages, and its queries are made up. Do not paste agency data into the lab or the notebook.

## What you will learn

You are on the search team for *PolicyDesk*, a fictional state agency assistant. A vendor demo promises "95% accuracy at default settings", and a colleague wants dot product "because it is 50% faster." Staff send three kinds of queries with different recall targets, and leadership wants the cheapest settings that meet every target, measured on your own vectors:

1. Find the true nearest neighbors by exact search with cosine, dot product and L2 distance, and show when the three give the same answer.
2. Measure Recall@10: how many of the true top 10 a faster, approximate search actually found.
3. Sweep the HNSW search depth (`ef`) for several values of `M`, and tabulate recall, work per query, and memory.
4. Choose between flat search and HNSW, one `M` to build with, and an `ef` for each kind of query, from your own measurements.

Estimated time: 45-55 minutes. Status in `lab.md`: `maturity: draft`. No model is called anywhere in this lab, so no API key is needed, and no vector database has to be installed.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. Nothing to install and no key needed: this lab is standard-library Python 3.10+. `labkit.doctor()` may report no model backend; that is fine.
3. Open the Files pane, go to `repo/labs/6.2A_ann_index_selection/`, edit `starter.py` (TODO 1 `exact_search`; TODO 2 `recall_at_k`; TODO 3 `sweep`; TODO 4 `plan_index`), and re-run the try-it and report cells after each change.
4. Self-check: `!python3 test_lab.py`. Before editing, expect `Ran 21 tests` and `FAILED (errors=17)` (the 4 guided tests pass; the 17 errors are your worklist); when finished, `Ran 21 tests` and `OK`. There is no Layer 2: every objective is verified offline.
5. Your report (`selection_report()`) builds five indexes, so give it up to a minute.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/6.2A_ann_index_selection
python3 starter.py                        # the We Do steps, your TODO status, and the report
python3 test_lab.py                       # the self-check
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

There is nothing to install: `requirements.txt` holds only comments.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1s4TGfA3hnCRckrWcosVUGlkVdIx6RfhP) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `exact_search`, TODO 2 `recall_at_k`, TODO 3 `sweep`, TODO 4 `plan_index` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 5 for TODO 1, 3 for TODO 2, 4 for TODO 3 and 5 for TODO 4 (all offline) |
| [`vectors_data.py`](vectors_data.py), [`data/truth_top10.json`](data/truth_top10.json) | The synthetic vectors, and the true top 10 for each of the 50 queries |
| [`hnsw_index.py`](hnsw_index.py) | A small teaching HNSW index in plain Python. Do not change it |
| [`report_tools.py`](report_tools.py) | The demos and the report. Do not change it |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
