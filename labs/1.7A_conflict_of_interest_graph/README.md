# Lab 1.7A: Conflict-of-Interest Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10zBUAlGsAVY6YyzKXYWRTxguZeORxCp9)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/10zBUAlGsAVY6YyzKXYWRTxguZeORxCp9)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.7A_conflict_of_interest_graph` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 45–55 minutes. Model: Colab's built-in `google.colab.ai` (free, no key). The notebook's budget is 40 model calls; the optional Layer 2 test has its own limit of at most 18 calls. Every graded TODO can also be checked offline against six hand-written model replies.

**Synthetic data only.** Every authority, company, person, and filing in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support the procurement integrity unit of the fictional Riverbend Transit Authority, which is scoring three bids for a fleet-maintenance contract (RFP-2026-118). Disclosures arrive as short free-text filings, and each states only a few narrow facts, so no filing says "conflict" on its own. You turn them into a schema-checked knowledge graph (a small in-memory property graph that stands in for Neo4j) that shows when a bidder's executive has a relative invested in a competing bidder, and when two bidders share an investor. By the end you will be able to:

1. Check facts that a model extracted against a graph schema, and log why each rejected fact was rejected.
2. Link the different ways a filing writes a name to one identifier, and flag names you do not know for a person to review.
3. Write the four-hop traversal that finds conflicts of interest, returning each finding once, ranked by money at stake.
4. Explain from printed counts why `MERGE` can safely run twice, and why a pipeline that trusts raw model output misses conflicts.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/10zBUAlGsAVY6YyzKXYWRTxguZeORxCp9). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (which points at `labs/_kit/requirements.txt`: `openai==2.30.0`, used inside labkit), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=40, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. We Do runs `show_schema()`, `chain_map()`, `idempotency_demo()` (CREATE twice: 24 nodes, 44 edges, 2 rows; MERGE twice: 12 nodes, 22 edges, 1 row), the two-hop `common_investors` query (Northwind Capital, 12.0 and 7.5), and one live extraction of filing D4. Then edit `starter.py` in the Files pane (`repo/labs/1.7A_conflict_of_interest_graph/starter.py`) to implement TODO 1 `validate_triple`, TODO 2 `normalize_name` and `resolve_entity`, and TODO 3 `find_conflicts`. The pipeline cell runs `starter.run_pipeline(llm)` (six filings, one model request each) and `print_report`; both `CHECK` lines should read `PASS`. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 24 tests` and `OK (skipped=1)`: all 23 Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 5 for TODO 2, 4 for TODO 3, 3 for the whole pipeline). On the hand-written replies the report shows 18 triples extracted, 15 accepted, 3 rejected, `NEW:Person:theodore nand` flagged for review, and naive 23 nodes / 0 conflicts against validated 12 nodes / 2 conflicts.
6. Self-check, Layer 2 (optional, real model, at most 18 calls, no cache): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. `TestLive` passes when, in at least 2 of 3 runs, every filing is extracted, exactly the two expected conflicts are found, and Northwind Capital is the only common investor. It makes no call until your code passes on the recorded replies.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.print_report(solution.analyse(...))` on the hand-written replies and, with a model, `solution.run_pipeline(llm)`, plus an optional Layer 1 run with `LAB_MODULE=solution`. It does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` installs the kit's one dependency; or install it from this folder:

```bash
cd labs/1.7A_conflict_of_interest_graph
pip install -r requirements.txt   # -r ../_kit/requirements.txt: openai==2.30.0
python3 starter.py                # prints the schema, CREATE vs MERGE, and your TODO status
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 18 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the `TestLive` test is skipped. Success after the TODOs is `Ran 24 tests` and `OK (skipped=1)`.

Without a model, run the whole pipeline on the six hand-written replies:

```bash
python3 -c "from kg_core import recorded_extractions; from starter import analyse, print_report; \
print_report(analyse(recorded_extractions()))"
```

For the model steps and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, challenges, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (25 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/10zBUAlGsAVY6YyzKXYWRTxguZeORxCp9) is a longer 41-cell walkthrough with the full TODO wording and hint ladder, a Secrets status cell, starter stubs, a TODO progress probe, the expected report, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `validate_triple`, TODO 2 `normalize_name` and `resolve_entity`, TODO 3 `find_conflicts`; `build_graph`, `analyse`, and `run_pipeline` are provided |
| [`kg_core.py`](kg_core.py) | The six filings (`DOCS`), the registry, the schema, the in-memory property graph, the extraction prompt, the Cypher, and the report printers. Read it; do not edit it |
| [`fixtures/extract_replies.json`](fixtures/extract_replies.json) | Six hand-written model replies (one per filing) used offline and by Layer 1 |
| [`test_lab.py`](test_lab.py) | Self-check: 23 offline Layer 1 tests plus 1 live Layer 2 test |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`, used inside labkit) |
