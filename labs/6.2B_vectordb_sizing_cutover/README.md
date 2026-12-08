# Lab 6.2B: Size a Vector Database Cluster and Gate an Embedding-Model Cutover Behind an Alias

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1mtOuEuoio-Ip1CKUviSXvqowdFKw1M2i)

**Open the lab in Colab: https://colab.research.google.com/drive/1mtOuEuoio-Ip1CKUviSXvqowdFKw1M2i**

The live lab runs there: a hosted notebook with the PermitAssist scenario, the four guided We Do steps (check the chapter's sizing sentence, meet the store and its idempotent collection creation, query with the wrong embedding model, rehearse the migration with and without dual writes), a checkpoint, the three TODOs with the full task and the exact gate reason strings, a hint ladder, the capacity report, the cutover report with rehearsals A, B and C and the alias swap and rollback, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Every document, person, and system in this lab is made up, and so is every measurement. Do not paste agency data into the lab or the notebook.

## What you will learn

You run the knowledge base behind *PermitAssist*, a fictional county permits help-desk agent. Its 8 million document chunks sit in a three-node, self-hosted vector database cluster with replication factor 2 and a 32 GiB memory limit per node, embedded by `embed-v1` (768 dimensions). A newer model, `embed-v2` (1024 dimensions), retrieved better in an offline test, and leadership wants the switch made this weekend with no downtime. Caseworkers keep adding and retracting guidance during the migration, and a careless cutover either serves retracted guidance or runs a node out of memory:

1. Estimate how much memory each node needs for a vector collection, from the number of vectors, their dimensions, the HNSW setting `maxConnections`, the replication factor and the node count, and compare it with a memory limit.
2. Measure golden-set recall@10 through a stable alias, and show that querying with the wrong embedding model fails either loudly or silently.
3. Rehearse a move to a new embedding model, with and without dual writes, and name the documents that go missing or come back after being retracted.
4. Write a cutover gate that answers SWAP or HOLD with reasons, then switch the alias and switch it back.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No model is called anywhere in this lab, so no API key is needed.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. Nothing to install and no key needed: this lab is standard-library Python 3.10+. `labkit.doctor()` may report no model backend or print a `SKIP` line; that is fine.
3. Open the Files pane, go to `repo/labs/6.2B_vectordb_sizing_cutover/`, edit `starter.py` (TODO 1 `estimate_memory`; TODO 2 `golden_recall`; TODO 3 `cutover_gate`), and re-run the capacity and cutover report cells after each change.
4. Self-check: `!python3 test_lab.py`. Before editing, expect `Ran 22 tests` and `FAILED (errors=17, skipped=1)` (the 4 guided tests pass; the 17 errors are your worklist); when finished, `Ran 22 tests` and `OK (skipped=1)`. There is no Layer 2: this lab makes no model calls.
5. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/6.2B_vectordb_sizing_cutover
python3 starter.py                        # We Do 1, then which TODOs are unfinished
python3 test_lab.py                       # the self-check
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

There is nothing to install: `requirements.txt` holds only comments.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1mtOuEuoio-Ip1CKUviSXvqowdFKw1M2i) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `estimate_memory`, TODO 2 `golden_recall`, TODO 3 `cutover_gate` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 5 for TODO 1, 5 for TODO 2 and 7 for TODO 3 (21 run, 1 skipped placeholder for Layer 2) |
| [`kb_env.py`](kb_env.py) | Provided: seeded synthetic chunks, three toy embedding models, golden queries, a synthetic load test. Do not change it |
| [`vstore.py`](vstore.py) | Provided: an in-memory vector store with collections, aliases and exact search. Do not change it |
| [`walkthrough.py`](walkthrough.py) | Provided: the We Do demos and the report printing. Do not change it |
| [`gate_inputs.py`](gate_inputs.py) | Provided: the check that every input to your gate can be read. Do not change it |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
