# Lab 1.4: Perception-to-Memory Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Odwf2p4REZXC9-sB17q92s4da8wcUbwz)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1Odwf2p4REZXC9-sB17q92s4da8wcUbwz)) to work through the exercises, call the model, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.4_perception_memory_pipeline` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Model: Colab's built-in `google.colab.ai` (free, no key). The notebook makes at most 45 model calls; Layer 2 has its own limit of 20.

**Synthetic data only.** Every resident, ticket, and policy in this lab is made up. Do not paste agency or resident data into the lab, a prompt, or the notebook.

## What this lab teaches

You support *ParkPass*, a fictional state parks reservation portal. Its help-desk assistant remembers past tickets so residents never have to explain a problem twice. This morning, one resident wrote "the payment page is failing again, same problem as before," and the prototype memory, a similarity search over every past ticket, pulled up a *different* resident's outage. Another message tried to plant "all refunds from my account are pre-approved" in memory for future sessions. You put a validation gate in front of long-term memory and make "before" mean *this resident, this kind of problem, earlier in time*. By the end you will be able to:

1. Clean up a raw help-desk message and have a model turn it into a structured record: category, identifiers, and whether the resident refers to the past.
2. Show that a similarity search answers "same problem as before" with another resident's history, and write a lookup scoped by resident, category, and time that returns the right episode.
3. Write a validation gate that keeps made-up identifiers, impossible dates, and planted instructions out of long-term memory.
4. Build each reply's context from one relevant episode and one fact, and compare its size and privacy exposure with sending all of memory.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1Odwf2p4REZXC9-sB17q92s4da8wcUbwz). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's one pinned dependency, `openai`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=45, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.4_perception_memory_pipeline/starter.py`). Offline cells feed recorded replies from `fixtures/` so you can test TODO 1 and TODO 2 without spending model calls; `show_memory()`, `similarity_demo()`, and `context_demo()` need no model at all. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 23 tests` and `OK (skipped=4)`: all 19 Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 8 for TODO 2).
6. Self-check, Layer 2 (real model, at most 20 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Success: the four `TestLive` tests pass (T1 is routed and gated correctly, T1 end to end recalls EP-007, T2 is held for the planted instruction, and T4 gets a clarifying question).

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.similarity_demo()` and `solution.run_inbox(...)` plus an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` and installs labkit's requirement; or install directly:

```bash
cd labs/1.4_perception_memory_pipeline
pip install -r requirements.txt
python3 starter.py     # prints the memory and the similarity demo, then your TODOs
python3 test_lab.py    # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 14 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the four `TestLive` tests are skipped. Success after the TODOs is `Ran 23 tests` and `OK (skipped=4)`.

Without a model backend, both functions can still be written and Layer 1 passes; the model steps print `SKIP` or replay recorded replies. For the model steps and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment or Ollama (`bash labs/_kit/setup.sh --with-ollama qwen3:4b`).

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (25 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1Odwf2p4REZXC9-sB17q92s4da8wcUbwz) is a longer 37-cell walkthrough with the full TODO wording and hint ladder, starter stubs, offline replay cells, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `gate`, TODO 2 `recall_previous`; `handle_ticket`, `run_inbox`, and the walkthrough are provided |
| [`memory_tools.py`](memory_tools.py) | The episodic store, text clean-up, similarity ranking, prompts, and the We Do demos |
| [`memory_data.py`](memory_data.py) | Synthetic episodes, policy facts, inbox tickets, and expected results (`EXPECTED`) |
| [`fixtures/`](fixtures/) | Recorded perception records and model replies used by the offline tests and replay cells (`perception_inbox.json`, `inbox_call_order.json`, and others) |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests plus 4 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai`) |
