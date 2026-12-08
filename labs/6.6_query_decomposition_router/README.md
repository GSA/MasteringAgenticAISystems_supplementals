# Lab 6.6: Query Decomposition and Adaptive Retrieval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1wZAF0B-IU3Gd-7uxv0AkwhcIUSJGL9t6)

**Open the lab in Colab: https://colab.research.google.com/drive/1wZAF0B-IU3Gd-7uxv0AkwhcIUSJGL9t6**

The live lab runs there: a hosted notebook with the Commonwealth Compute Exchange help-desk scenario, the four guided We Do steps (the blended query, parsing the model's list, parallel retrieval and what it cannot hide, and asking a real model), a checkpoint, the two TODOs with the full task and a hint ladder, a cell that tries your functions, the decomposed synthesis, the offline strategy comparison, the workload on your model, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** The program, its prices, and its GPU instance types are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the help-desk assistant for *Commonwealth Compute Exchange*, a fictional state program that rents GPU time to agency research teams. Teams ask compound questions ("What's the difference between Kestrel K8 and Osprey O4 pricing, and which offers better value for fine-tuning?") alongside simple ones ("What is RAG?"). Today the assistant runs one search per question and quotes only half the facts a compound question needs. A proposal to decompose every question would add 600 ms to every answer. You build the decomposer and a router, and show with numbers which questions deserve which strategy:

1. Explain, from printed rankings, why one search for a multi-part question misses some of what it needs, and why a simple list parser loses sub-queries.
2. Gather evidence for several sub-queries under references such as `[2.1]`, flag the sub-queries that found nothing, and fall back to the original question when all of them do.
3. Build a router that decomposes compound questions, always retrieves for certain topics, and otherwise trusts the model only above a confidence threshold.
4. Compare three strategies by coverage, estimated latency, and model calls, and choose a fix for a confidence rating that was confidently wrong.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. The two TODOs, the strategy comparison and Layer 1 run offline. The model steps (We Do 4, the decomposed-synthesis cell, the live workload, and Layer 2) use a model; without one, those steps print `SKIP`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab, including `fixtures/`) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 30 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps are skipped. `requirements.txt` points at `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit). The lab code itself is standard library, Python 3.10+.
3. Open the Files pane, go to `repo/labs/6.6_query_decomposition_router/`, edit `starter.py` (TODO 1 `gather_evidence`; TODO 2 `route`), and re-run the "Try your functions" cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 22 tests` and `FAILED (errors=13, skipped=3)` (the 6 guided tests pass; the 13 errors are your worklist); when finished, `Ran 22 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests make at most 10 model calls. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/6.6_query_decomposition_router
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then says which TODOs are done
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1wZAF0B-IU3Gd-7uxv0AkwhcIUSJGL9t6) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the two TODO functions (`gather_evidence`, `route`) and the provided runners wired to them (`run_adaptive`, `compare_strategies`, `run_workload_live`) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 6 guided tests, 6 for TODO 1 and 7 for TODO 2 (all offline); 3 Layer 2 live tests are skipped offline |
| [`desk_tools.py`](desk_tools.py) | Provided code: search, parsing, prompts, checks, demos (read it, don't edit it) |
| [`desk_kb.py`](desk_kb.py) | The 12 passages, the 8 workload questions (W1 to W8), the always-retrieve patterns, and the cost model |
| [`fixtures/`](fixtures/) | `confidence.json` and `synthesis.json`: hand-written placeholder replies used by offline tests. None was recorded from a model |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin) |
