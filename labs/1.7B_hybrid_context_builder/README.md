# Lab 1.7B: Hybrid RAG+KG Context Builder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SiVJKf9TBRsijMlppCtCxNrkpFYwjPoA)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1SiVJKf9TBRsijMlppCtCxNrkpFYwjPoA)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.7B_hybrid_context_builder` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Model: Colab's built-in `google.colab.ai` (free, no key). The notebook's budget is 40 model calls; the optional Layer 2 test has its own limit (usually 10 calls, at most 15). Every graded TODO can be checked offline, without a model.

**Synthetic data only.** Every fund, company, person, place, and policy in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support the ethics office of the fictional Tri-County Innovation Fund, which is about to score applications for its clean-water sensor grants (round GR-2207). Policy rules live in documents; who is married to whom and who owns what lives in the fund's financial-disclosure registry, loaded as a small knowledge graph (17 nodes, 20 facts). An ethics assistant must answer a policy look-up (Q1, simple factual), a relationship chain (Q2, multi-hop relational), and a disclosure decision that needs both (Q3, hybrid). By the end you will be able to:

1. Turn the names mentioned in a question or a document into graph nodes, so that different spellings become one node and only useful kinds of node start a graph walk.
2. Build a text-only, a graph-only, and a hybrid context for the same question, limiting how far the graph walk goes, which relationships it follows, and how many facts it keeps.
3. Measure how much of the needed evidence each context holds and how large it is, and say which kind of question each mode serves.
4. Show that a model answers relationship and hybrid questions correctly only when the context contains the missing evidence.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1SiVJKf9TBRsijMlppCtCxNrkpFYwjPoA). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (which points at `labs/_kit/requirements.txt`: `openai==2.30.0`, used inside labkit), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=40, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. We Do runs `show_data()` (17 nodes, 20 facts over 7 relationship types, 8 documents, 3 questions), `join_demo()` (with all facts written as sentences, only 3 of the 5 Q2 chain facts reach the top 10; F05 and F08 score 0.0000), and `expand_demo()` (walks from GR-2207: 2 hops compliance-only gives 10 facts / 11 nodes and misses stake F08; 3 hops gives 12 / 11; 10 hops over all types gives the whole graph, 20 / 17, through the hub "Port Ellis"). Then edit `starter.py` in the Files pane (`repo/labs/1.7B_hybrid_context_builder/starter.py`) to implement TODO 1 `link_entities` and TODO 2 `build_context`. `compare_contexts()` should show hybrid recall 1.00 on Q1, Q2, and Q3, text recall 0.00 on Q2, and graph recall 0.00 on Q1. `compare_answers(llm)` asks the model once per question and mode (9 calls, cached). The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 20 tests` and `OK (skipped=3)`: all 17 Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2).
6. Self-check, Layer 2 (optional, real model, usually 10 calls, at most 15, no cache): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The three `TestLive` tests pass when, in at least 2 of 3 runs, the hybrid answers to Q1, Q2, and Q3 pass the keyword check, the text-only answer to Q2 fails it, and the graph-only answer to Q3 fails it. They make no call until your contexts are right.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare_contexts()` and, with a model, `solution.compare_answers(llm)`, plus an optional Layer 1 run with `LAB_MODULE=solution`. It does not overwrite your `starter.py`.

Note: the badge inside `lab.md` points at an official `lab.ipynb` in this folder on GitHub. As of commit `74967bf` that notebook is not in the repository, so use the hosted Colab link above.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` and installs the kit's one dependency; or install it from this folder:

```bash
cd labs/1.7B_hybrid_context_builder
pip install -r requirements.txt   # -r ../_kit/requirements.txt: openai==2.30.0
python3 starter.py                # runs the three We Do demos and shows your TODO status
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 12 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the three `TestLive` tests are skipped. Success after the TODOs is `Ran 20 tests` and `OK (skipped=3)`.

For the model answers (`compare_answers(llm)`) and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, challenges, citations) |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `link_entities`, TODO 2 `build_context`; `HybridContext`, `answer`, `compare_contexts`, and `compare_answers` are provided |
| [`grants_kg.py`](grants_kg.py) | The graph (`KG`), documents (`DOCS`), questions, gold evidence, the TF-IDF retriever `retrieve()`, the bounded graph walk `expand()`, formatters, scoring, and the We Do demos. Read it; do not edit it |
| [`fixtures/answers.json`](fixtures/answers.json) | Hand-written stand-ins for model replies, used only by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 17 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`, used inside labkit) |
