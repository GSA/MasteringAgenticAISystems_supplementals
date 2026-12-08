# Lab 6.1A: Hybrid Retrieval with Reciprocal Rank Fusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SmQQv8cc9c3gQ93wR_7j2LiuKuDjaA1C)

**Open the lab in Colab: https://colab.research.google.com/drive/1SmQQv8cc9c3gQ93wR_7j2LiuKuDjaA1C**

The live lab runs there: a hosted notebook with the Riverbend County Permits help-desk scenario, the four guided We Do steps (meet the knowledge base, watch each retriever fail on a different kind of question, look at the concept vector, and see a retrieval miss reach the model's answer), a checkpoint, the two TODOs with the full task, a hint ladder, the comparison table of dense, BM25 and hybrid retrieval across fusion weights, a cell that answers Q6 with your hybrid passages, the self-check, an analyst path with answers, a marked reference solution, the optional real-embeddings cell, and the independent challenge.

> **Synthetic data only.** Riverbend County, its permit office, forms, and fees are made up. Do not paste agency data into the lab, a prompt, or the notebook. Free model services may let the provider read and keep what you send.

## What you will learn

You support the help-desk assistant for *Riverbend County Permits*, a fictional county permit office. Residents ask in their own words ("my permit lapsed, can I extend it?") or quote a form code ("what does PX-4471 cost?"). The team's embedding search handles the first kind but keeps confusing PX-4471, PX-4417, and PX-4711, and a wrong fee quote means a rejected application. Before launch, you show with numbers whether adding keyword search through Reciprocal Rank Fusion fixes this, and which fusion weight to ship:

1. Explain, from printed rankings, why an embedding-style retriever and a keyword retriever (BM25) each miss a different kind of question.
2. Combine two rankings with weighted Reciprocal Rank Fusion (constant 60), with a fixed rule for ties and checks on bad input.
3. Measure recall@3 and MRR@3 on labeled questions and use them to compare dense, keyword, and hybrid retrieval at several fusion weights.
4. Show with a real model that a missed passage turns into a NOT FOUND or wrong answer, and check that answers cite only passages the model was given.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. The graded "embedding" is a stand-in: a hand-built 11-concept vector, not a learned model; an optional notebook cell repeats the measurement with a real model (`all-MiniLM-L6-v2`, about 90 MB download). Both TODOs, We Do steps 1 to 3, the comparison table and Layer 1 of the self-check run offline. We Do 4 (2 model calls), the hybrid Q6 answer (1 call) and Layer 2 (6 calls) use a model; without one, those steps say `SKIP` and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/6.1A_hybrid_rrf_retriever/`, edit `starter.py` (TODO 1 `rrf_fuse`; TODO 2 `evaluate`), and re-run the comparison-table and hybrid Q6 cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 19 tests` and `FAILED (errors=11, skipped=3)` (the 5 guided tests pass; the 11 errors are your worklist); when finished, `Ran 19 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes 6 model calls and passes when the three `TestLive` tests pass. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/6.1A_hybrid_rrf_retriever
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1SmQQv8cc9c3gQ93wR_7j2LiuKuDjaA1C) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `rrf_fuse`, TODO 2 `evaluate`, and the provided `hybrid_search` and `compare_table` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 6 for TODO 1 and 5 for TODO 2 (all offline); 3 Layer 2 live tests are skipped offline |
| [`retrievers.py`](retrievers.py) | Provided: the dense stand-in, BM25, `show_kb`, `explain`, and the answer check (`answer_with_context`, `check_answer`) |
| [`permit_kb.py`](permit_kb.py) | Provided: the 15 passages, the 8 labeled questions, the 11 concepts and lexicon, the answer prompt |
| [`fixtures/answers.json`](fixtures/answers.json) | Hand-written test strings for the answer check. No model produced them |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
