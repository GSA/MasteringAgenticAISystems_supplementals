# Lab 6.3B: Crash-Safe Knowledge-Base Loader

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/104GOT4JsN0kVRNZfE_etC1CLm8NiuCzS)

**Open the lab in Colab: https://colab.research.google.com/drive/104GOT4JsN0kVRNZfE_etC1CLm8NiuCzS**

The live lab runs there: a hosted notebook with the CountyAssist county benefits help-desk scenario, the three guided We Do steps (watch the old loader fail, backoff without waiting, the commit point), a checkpoint, the two TODOs (`load_batches`, `finalize_document`) with the full task and a hint ladder, a TODO status cell, the batch-size table and the three-night `pipeline_report()` with the audit and crash matrix, the self-check, optional cited-answers and live-test cells, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** The county, the help desk, the programs, and the policies are invented. Do not paste real or sensitive data into the lab, a prompt, or the notebook.

## What you will learn

You maintain the nightly loader for *CountyAssist*, a fictional county benefits help desk whose agent answers residents from a knowledge base. Last week the loader crashed halfway, was rerun, and the agent began quoting a 30-day appeal deadline that policy had already changed to 45 days, alongside a retired heating program. This week a document arrives with a malformed embedding. You build a loader that can crash at any moment and be rerun with nothing duplicated, stale, orphaned, or missed:

1. Diagnose the duplicates, stale chunks, orphans, and missed documents that an insert-only, auto-ID loader leaves behind, by auditing the index against the source.
2. Load chunk batches idempotently under stable, version-scoped IDs, retry timeouts, and isolate a malformed record into a dead letter list by splitting the batch.
3. Make each document visible across two stores in a crash-safe order: commit the version pointer, then remove old vectors; delete tombstoned documents; roll back and quarantine a partial version.
4. Show that the pipeline is idempotent by crashing it at every write and matching a clean run, then trace a retrieved chunk to its source version and run.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No graded part needs a model, a key, or a network call after the setup cell. The optional cited-answers cell (2 calls) and Layer 2 (at most 3 calls) use a model through labkit; without one, those steps say they are skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that all eight lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 6 calls for the optional steps; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the optional model steps are skipped. `requirements.txt` has no third-party dependencies.
3. Open the Files pane, go to `repo/labs/6.3B_crash_safe_loader/`, edit `starter.py` (TODO 1 `load_batches`; TODO 2 `finalize_document`), and re-run the TODO status and batch-size / `pipeline_report()` cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 33 tests` and `FAILED (errors=26, skipped=1)` (the 6 guided tests pass; the 26 errors are your worklist); when finished, `Ran 33 tests` and `OK (skipped=1)`.
5. Layer 2 (live, optional, not graded): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 3 model calls, asks a model to answer from your index, and checks that every citation is current. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+ and nothing to install:

```bash
cd labs/6.3B_crash_safe_loader
python3 starter.py                        # shows the old loader's damage, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/104GOT4JsN0kVRNZfE_etC1CLm8NiuCzS) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: `load_batches` (TODO 1), `finalize_document` (TODO 2), and the provided `run_pipeline`, `scenario_safe`, `crash_matrix`, `batch_size_table`, `pipeline_report` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 6 guided tests, 6 for TODO 1, 8 for TODO 2 finalize, 6 pipeline and 6 crash-safety tests (all offline); 1 Layer 2 live test is skipped offline |
| [`kb_env.py`](kb_env.py) | Provided: the synthetic feed, both stores (a dict with Milvus-like `upsert`/`insert`/`delete`, and `sqlite3` metadata), failure injection (`FaultPlan`), and the audit |
| [`kb_tools.py`](kb_tools.py) | Provided: retry with backoff, search (all rows vs current versions), lineage, audit helpers, and the scenarios and printers |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+); the optional model steps use labkit from `labs/_kit` |
