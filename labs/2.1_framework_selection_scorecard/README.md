# Lab 2.1: Framework Selection Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11kFTVLEbB8GV4IBcoGTNF8ZOm-Kvu1jn)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/11kFTVLEbB8GV4IBcoGTNF8ZOm-Kvu1jn)) to work through the exercises, run the model spikes, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/2.1_framework_selection_scorecard` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 45–50 minutes. Only the two spikes (We Do 3) and the optional Layer 2 test call a model. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 40 calls; each spike makes 3 to 9 calls, so a full run (both spikes, then Layer 2) makes 12 to 36. Spike replies are cached, so re-running a spike costs no calls.

**Synthetic data only.** Every agency (*Westmarch Office of Digital Services*), project, and notice in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You sit on the AI architecture review board of a fictional state agency. Eight teams (P1 to P8) have each proposed an agent and the framework they want to build it with (LangChain, LangGraph, CrewAI, AutoGen, or Semantic Kernel). Some chose by popularity, and two teams are unsure whether their workflow needs a revise loop. By the end you will be able to:

1. Rank five agent frameworks for a workflow with a weighted fit matrix whose every non-zero cell cites the chapter, applying the determinism veto and a simplest-first tie-break.
2. Flag architectural mismatches in a team's proposed framework using the chapter's contrastive cases (`OVER_ENGINEERING`, `UNNECESSARY_ABSTRACTION`, `CYCLES_AS_WORKAROUNDS`, `FORCED_ITERATION`, `DETERMINISM_VIOLATION`).
3. Measure how stable a recommendation is across 255 weight settings and label it ROBUST, SENSITIVE, or FRAGILE.
4. Run a small generate-validate spike and use its first-pass rate to decide whether a workflow needs a cycle, then re-rank.

The matrix scores what the chapter says. Frameworks change (as checked on 2026-12-07, Microsoft has archived AutoGen and names Microsoft Agent Framework as the successor to AutoGen and Semantic Kernel), so check a framework's current status before approving anything real. The full scenario, TODO wording, hint ladder, expected scorecard, analyst path, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/11kFTVLEbB8GV4IBcoGTNF8ZOm-Kvu1jn). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (which installs labkit's one dependency, `openai`, from `labs/_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=40, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you want Gemini instead, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: read the portfolio and the cited matrix (`show_portfolio()`, `show_matrix()`), score the worked example P2 by hand (LangGraph 1.0, LangChain 0.5), run the two spikes (`run_spike(llm, "faq")` for P1, `run_spike(llm, "notice")` for P8), and preview the board. Then edit `starter.py` in the Files pane (`repo/labs/2.1_framework_selection_scorecard/starter.py`) to implement TODO 1 `rank`, TODO 2 `audit`, and TODO 3 `weight_stability`, and re-run the board cell. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=2)`: all 20 Layer 1 tests print `ok` (5 guided and 5 for each TODO). Rows P2 to P7 of your scorecard must match the table in `lab.md`; P1 and P8 depend on your spike verdicts.
6. Self-check, Layer 2 (optional, real model, at most 18 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests pass when the FAQ spike passes at least 2 of 3 questions on the first try and the notice spike gets at least 2 of 3 notices to pass within three rounds.

The hosted notebook also includes a TODO summary and hint ladder, a cell that prints the starter stubs, the expected scorecard, an analyst path (no coding; runs the reference solution's scorecard on your spike evidence), a clearly marked reference-solution section (an optional Layer 1 run with `LAB_MODULE=solution`; it does not overwrite your `starter.py`), an optional independent challenge, and `labkit.report()` for the calls used.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` and installs labkit's requirement; or from this folder:

```bash
cd labs/2.1_framework_selection_scorecard
pip install -r requirements.txt   # installs labkit's one dependency (openai) via ../_kit/requirements.txt
python3 starter.py                # portfolio, one hand score, and the unfinished scorecard (no model calls)
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 15 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped (`FAILED (errors=15, skipped=2)`). Success after the TODOs is `Ran 22 tests` and `OK (skipped=2)`.

Without a model the spikes are skipped and the scorecard shows `spike not run` for P1 and P8. For the spikes and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, expected scorecard, analyst path, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (21 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/11kFTVLEbB8GV4IBcoGTNF8ZOm-Kvu1jn) is the live, more complete walkthrough (32 cells): scenario, a Secrets status cell, a TODO summary and hint ladder, printed starter stubs, the expected scorecard, a marked solution section, and an independent challenge. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `rank`, TODO 2 `audit`, TODO 3 `weight_stability` (`score`, `recommend`, and `board_report` are provided) |
| [`selection_data.py`](selection_data.py) | Provided: the five frameworks, four dimensions, the cited fit matrix, the veto, the mismatch codes, the what-ifs, the dated status notes, and the eight project profiles |
| [`board.py`](board.py) | Provided: printing for the portfolio, the matrix, and the scorecard with its what-ifs and project status |
| [`spike.py`](spike.py) | Provided: the generate-validate spike (`run_spike`), its fixed validators, and `apply_evidence`. Read it; do not edit it |
| [`fixtures/faq_ok.json`](fixtures/faq_ok.json), [`fixtures/notice_cyclic.json`](fixtures/notice_cyclic.json), [`fixtures/notice_linear.json`](fixtures/notice_linear.json) | Recorded model replies replayed by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 20 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai` dependency) |
