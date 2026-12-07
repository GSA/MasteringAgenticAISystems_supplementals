# Lab 2.4: Group Chat versus Crew

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1t2r3QO2nlfxTCuy_XgFSEMidzjVPOxHc)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1t2r3QO2nlfxTCuy_XgFSEMidzjVPOxHc>. Click the badge (or the link) to work through the exercises, run the model demos, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The hosted notebook is publicly viewable: anyone with the link can **view** it (view only, no editing). To run cells or edit `starter.py`, open it and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.4_groupchat_vs_crew` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 35–45 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). Real CrewAI (`crewai==1.15.50`) is used only in one optional, ungraded cell and is **not** in `requirements.txt`. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 60 calls: We Do 2 makes 4 calls, `compare()` asks for at most 28, and Layer 2 makes at most 19.

**Synthetic data only.** Harbor City, its Parks Department, Riverside Community Pool, the fees, the web address, and the phone number are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You are on the communications team of the fictional Harbor City Parks Department. Starting June 2, 2027, Riverside Community Pool passes renew online only, and residents need a public notice this week. You run the same job through a **group chat** (a Writer, an Editor, and a FactChecker talk until the FactChecker says `APPROVED`) and through a **crew** (an analyst, a writer, and an editor each deliver one task, optionally under a manager that checks every deliverable), then decide which design fits a notice that must be right before it is published. By the end you will be able to:

1. Let a model choose who speaks next in a group chat, check its choice, and fall back to taking turns when the choice is unusable.
2. Stop a group chat on approval, on a repeated message, or at a round limit, and count the calls that saves.
3. Run a crew of roles and tasks sequentially (each output passed on as it is) or hierarchically (each output checked, sent back with reasons, and the run halted if it still fails).
4. Compare the two designs on model calls, run-to-run variation, and the quality of what ships, and choose one for publish-critical work.

The chapter's AutoGen examples use a project Microsoft has since archived (Microsoft Agent Framework is its successor); this lab builds both designs in plain Python so selection, stopping, and state passing are visible. The full scenario, TODO wording, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1t2r3QO2nlfxTCuy_XgFSEMidzjVPOxHc) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you want Gemini instead (also what the optional CrewAI cell needs), add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: meet both teams (`show_team`), run a round-robin chat with no stopping rule and read `turns after first APPROVED` (4 model calls), and compare what each design sends to the model (`show_prompts`: `internal note visible: YES` for the chat, `NO` for the crew). Then edit `starter.py` in the Files pane (`repo/labs/2.4_groupchat_vs_crew/starter.py`) to implement TODO 1 (`select_speaker_auto`), TODO 2 (`check_termination`), and TODO 3 (`run_crew`, sequential and hierarchical). An offline cell tries each TODO on hand-written inputs with no model calls; then run `starter.compare(llm)` for the five-row comparison. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=2)`: all 20 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 6 for TODO 3).
6. Self-check, Layer 2 (real model, at most 19 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests must pass; a skipped test is not a pass.
7. Optional: the analyst path (the reference solution's live comparison plus an offline replay of the hand-written `seq_leak` and `hier_fix` fixtures showing the gate at work), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the ungraded real-CrewAI cell (`RUN_FRAMEWORK = True`; needs a Gemini key or Ollama, installs `crewai==1.15.50`, makes about 3 calls that labkit does not count, not yet tested in Colab), the independent challenge, and `labkit.report()` for the calls used (they should add up to 60 or fewer).

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.4_groupchat_vs_crew
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 16 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped (`Ran 22 tests`, `FAILED (errors=16, skipped=2)`). Success after the TODOs is `Ran 22 tests` and `OK (skipped=2)`.

Without a model, the offline tests and We Do steps 1 and 3 still work; We Do 2, `compare()`, and Layer 2 are skipped. For those and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama. For the optional CrewAI run, `pip install crewai==1.15.50` (Python 3.10 to 3.13) in a separate environment.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODOs, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (21 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1t2r3QO2nlfxTCuy_XgFSEMidzjVPOxHc) is the live, more complete walkthrough (38 cells): scenario and file table, a Secrets status cell, expected output for each We Do step, the full TODO rules and hint ladder, an offline TODO check, an offline gate replay for the analyst path, a marked solution section, notes on the optional CrewAI cell, and the independent challenge |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `select_speaker_auto`, TODO 2 `check_termination`, TODO 3 `run_crew` (`group_chat`, `compare`, and `main` are provided) |
| [`team_harness.py`](team_harness.py) | Provided: data types, prompts, the chat loop, the views, and the comparison table. Read it; do not edit it |
| [`notice_data.py`](notice_data.py) | Provided: the fact sheet (with its internal note), the agents, roles, and tasks, and the three checkers (`gate_facts`, `gate_draft`, `check_notice`). Read it; do not edit it |
| [`optional_crewai.py`](optional_crewai.py) | Optional, ungraded: the same three tasks as a sequential CrewAI crew; imports CrewAI only when run and prints `SKIP` if it is missing |
| [`fixtures/scripted_runs.json`](fixtures/scripted_runs.json) | Hand-written replies replayed by the offline tests (test fixtures, not recorded model output) |
| [`test_lab.py`](test_lab.py) | Self-check: 20 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`); CrewAI is deliberately not listed |
