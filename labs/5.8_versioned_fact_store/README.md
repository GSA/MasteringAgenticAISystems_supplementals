# Lab 5.8: DeskFacts, a Versioned Fact Store

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1yXIGEILKTosG5qqXN5LN0mdRSlPSjx-j)

**Open the lab in Colab: https://colab.research.google.com/drive/1yXIGEILKTosG5qqXN5LN0mdRSlPSjx-j**

The live lab runs there: a hosted notebook with the Cedar Ridge County service-desk scenario, the guided We Do steps (similarity is not truth, extracting facts with the model, and the naive store), a checkpoint, the three TODOs with the full task, a hint ladder, a TODO-status check, an offline store built from the recorded extraction, the live store and the passage-versus-fact answer comparison, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Cedar Ridge County, DeskFacts, and every document in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You maintain *DeskFacts*, the knowledge store behind the IT service-desk assistant of fictional Cedar Ridge County. Seven documents describe the same handful of rules, and they contradict each other. You will:

1. Merge each extracted fact into a store as inserted, corroborated, superseded, rejected, or disputed, keeping where it came from and when it was valid.
2. Answer "what was the rule on this day?", including for a rule that has been announced but is not yet in force.
3. Flag current facts that no recent document confirms.
4. Compare answers grounded in passages with answers grounded in facts, and explain from printed results why similarity alone returns contradictory or outdated facts.

Estimated time: 40-45 minutes. Status in `lab.md`: `maturity: draft`. We Do 1, We Do 3, the offline store cell, and Layer 1 of the self-check run offline. We Do 2 (one model call), the live store (about 7 calls), the answer comparison (8 calls), and Layer 2 (at most 15 calls) use a model; without one, those cells say SKIP and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit). A free `GEMINI_API_KEY` in Colab Secrets is only an optional alternative backend.
3. Open the Files pane, go to `repo/labs/5.8_versioned_fact_store/`, edit `starter.py` (TODO 1 `upsert`; TODO 2 `as_of`; TODO 3 `stale_facts`), and re-run the try cell and the offline store cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=17, skipped=2)` (the 6 guided tests pass; the 17 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 15 model calls. Both `TestLive` tests pass when the model's extraction builds a store that answers password 14, VPN 4.2 on 2026-02-15, and VPN 5.0 today, and when the fact-grounded answers to the VPN and lockout questions pass, in at least 2 of 3 runs. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.8_versioned_fact_store
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # offline walkthrough, then one model call if you have a backend
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1yXIGEILKTosG5qqXN5LN0mdRSlPSjx-j) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `upsert`, TODO 2 `as_of`, TODO 3 `stale_facts`; plus the provided code that builds the store and answers questions |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 6 guided tests, 8 for TODO 1, 6 for TODO 2 and 3 for TODO 3 (all offline); 2 Layer 2 live tests are skipped offline |
| [`desk_data.py`](desk_data.py) | The seven documents, the name registry, prompts, and questions (read only) |
| [`desk_tools.py`](desk_tools.py) | The store types, normalizers, extraction, search, and printing (read only) |
| [`fixtures/extractions.json`](fixtures/extractions.json) | The expected extraction for each document, written by hand, not recorded from a model |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
