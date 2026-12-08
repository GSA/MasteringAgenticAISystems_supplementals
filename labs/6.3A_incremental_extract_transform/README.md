# Lab 6.3A: Incremental Extract and Transform

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rpbwuDAirr7BTm-60KJBvcPTBgIUhrqf)

**Open the lab in Colab: https://colab.research.google.com/drive/1rpbwuDAirr7BTm-60KJBvcPTBgIUhrqf**

The live lab runs there: a hosted notebook with the ClaimHelp benefits help-desk scenario, the four guided We Do steps (extract five source types, run the chapter-style baseline, prepare by format, normalize metadata), a checkpoint, the four TODOs (five functions) with the full task, a hint ladder, a cell that runs your stage on snapshot_1, the three nightly runs with the timestamp-versus-hash table and the baseline comparison, the self-check, an optional model-metadata cell, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** The commission, the assistant, and every document in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are the data engineer for *ClaimHelp*, a fictional help assistant run by the fictional Fairhaven State Workforce Commission. Its knowledge base is fed nightly from five places: web help pages, policy memos in Markdown, an FAQ spreadsheet export, a paginated articles API, and text exported from PDF memos. Last month ClaimHelp told one claimant to make three work search contacts a week and another to make five, because an old PDF copy of a memo sat beside the current one. You build the extract-and-transform stage that cleans the text, strips boilerplate, drops duplicates, and re-runs every night without re-sending unchanged documents to the embedding step:

1. Clean content pulled from web pages, Markdown memos, a spreadsheet export, a JSON API and PDF text into normalized text that still has its paragraphs.
2. Remove the lines that repeat across a source's documents without throwing away the documents that carry them.
3. Remove exact duplicates by hashing normalized text, and near duplicates with MinHash, keeping the newest copy.
4. Plan a nightly run from content hashes that is safe to repeat, and explain why "updated since last run" both over-reports and under-reports changes.

Estimated time: 45-60 minutes. Status in `lab.md`: `maturity: draft`. No graded part needs a model, a key, or a network call after the setup cell. The optional model-metadata cell (at most 12 calls) and Layer 2 (at most 6 calls) use a model; without one, those steps say they are skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab, including `data/snapshot_1/` and `data/snapshot_2/`) and checks that the lab files and all snapshot files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls for the optional steps; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the optional model steps are skipped. `requirements.txt` has no third-party dependencies.
3. Open the Files pane, go to `repo/labs/6.3A_incremental_extract_transform/`, edit `starter.py` (TODO 1 `clean_text`; TODO 2 `strip_boilerplate`; TODO 3 `minhash_signature` and `dedupe`; TODO 4 `plan_changes`), and re-run the "Your stage on snapshot_1" and nightly-runs cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=20, skipped=1)` (the 4 guided tests pass; the 20 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=1)`.
5. Layer 2 (live, optional, not graded): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 6 model calls and passes when the model gets the PDF memo's date and office right in at least 2 of 3 tries. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+ and nothing to install:

```bash
cd labs/6.3A_incremental_extract_transform
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1rpbwuDAirr7BTm-60KJBvcPTBgIUhrqf) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the five TODO functions (TODO 1 to TODO 4) and the provided `transform`, `run_pipeline`, `demo_runs`, `compare_pipelines` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 5 for TODO 1, 4 for TODO 2, 6 for TODO 3 and 5 for TODO 4 (all offline); 1 Layer 2 live test is skipped offline |
| [`etl_env.py`](etl_env.py) | Provided: the five extraction connectors, format-aware preparation, metadata normalization, the chapter-style baseline, and the printers for the We Do steps and demos |
| [`data/snapshot_1/`](data/snapshot_1/) | What the five sources held on the first night: `web/` (6 HTML files), `memos/` (3 Markdown), `faq.csv`, `api/` (2 JSON pages), `pdf_text/` (1 text export) |
| [`data/snapshot_2/`](data/snapshot_2/) | What the sources held two days later (same layout) |
| [`data/.gitattributes`](data/.gitattributes) | `* -text`: keeps git from converting line endings, so every data file, including the deliberately non-UTF-8 `legacy-notice.html`, is checked out byte for byte |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+); the optional model steps use labkit from `labs/_kit` |
