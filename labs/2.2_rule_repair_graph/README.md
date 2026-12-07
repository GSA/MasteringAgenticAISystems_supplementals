# Lab 2.2: Self-Correcting Rule-Repair Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1kCTLmCRraRBwJXT9n-yV4uxBvXbUQjIa)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1kCTLmCRraRBwJXT9n-yV4uxBvXbUQjIa)) to work through the exercises, run the model demos, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/2.2_rule_repair_graph` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Framework: `langgraph==1.2.25`. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 60 calls: We Do 2 makes up to 4 calls, We Do 3 makes 3, trying your graph on FR-1 up to 3, `compare()` up to 9, and Layer 2 at most 18. Testing a rule never calls a model, and model-written rules are scored by a restricted evaluator, never run as Python.

**Synthetic data only.** The *Maple Hollow County Library*, its fine policy, and the tickets in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook. If LangSmith tracing is switched on in your shell (`LANGSMITH_TRACING=true`), unset it when running locally; the hosted notebook's setup cell switches it off.

## What this lab teaches

You maintain the fines calculator for a fictional county library. Its one-line overdue-fine rule fails 4 of 8 policy tests. You build a LangGraph agent that runs the tests, reads the failures, asks a model for a fix, and repeats, and that hands the ticket to a person when the tests contradict each other (ticket FR-2) instead of looping until the quota runs out. By the end you will be able to:

1. Write a routing function that sends a failed test run to analysis, a passing run to finalization, and an exhausted or untested run to a human.
2. Assemble a LangGraph `StateGraph` with `START`/`END`, static edges, a conditional edge that closes a repair cycle, and a checkpointer keyed by `thread_id`.
3. Fork a finished run from an earlier checkpoint with an edited state (a reviewer's hint), replaying only the later steps while the original history stays intact.
4. Diagnose a non-terminating cycle and a mid-run crash from checkpoint history, and judge when checkpoint overhead and LangGraph itself are worth their cost.

The full scenario, TODO wording, hint ladder, expected comparison table, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1kCTLmCRraRBwJXT9n-yV4uxBvXbUQjIa). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (`langgraph==1.2.25` plus labkit's `openai==2.30.0` from `labs/_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you want Gemini instead, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: test the old rule and the restricted evaluator (`show_tests`, `safe_eval`), watch the chapter's loop hit `GraphRecursionError` and a misspelled state key get dropped (`demo_chapter_loop`, `demo_unknown_key`), crash and resume a checkpointed run (`demo_resume`), and price the checkpoints (`measure_checkpoint_overhead`). Then edit `starter.py` in the Files pane (`repo/labs/2.2_rule_repair_graph/starter.py`) to implement TODO 1 `route_after_test`, TODO 2 `build_fix_graph`, and TODO 3 `fork_with_hint`, in order, and re-run the FR-1 and `compare()` cells. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 23 tests` and `OK (skipped=3)`: all 20 Layer 1 tests print `ok` (7 guided, 4 for TODO 1, 5 for TODO 2, 4 for TODO 3).
6. Self-check, Layer 2 (optional, real model, at most 18 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The three `TestLive` tests pass when FR-1 is fixed in at least 2 of 3 runs, FR-2 ends `needs_human` after exactly 3 calls, and a fork of an FR-1 run keeps the first run's last checkpoint.

The hosted notebook also includes the scenario and policy, expected output for each We Do step, a TODO summary and hint ladder, a cell that prints the starter stubs, the expected `compare()` table, an analyst path (no coding; runs the reference solution's comparison and checkpoint timing), a clearly marked reference-solution section (an optional Layer 1 run with `LAB_MODULE=solution`; it does not overwrite your `starter.py`), an optional independent challenge, and `labkit.report()` for the calls used.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then install this lab's pins from this folder:

```bash
cd labs/2.2_rule_repair_graph
pip install -r requirements.txt   # langgraph==1.2.25, plus labkit's openai pin via ../_kit/requirements.txt
python3 starter.py                # tests the old rule, prints the chapter graph, times checkpoints, lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the seven `TestGuided` tests pass, 13 tests are reported as `ERROR` with `NotImplementedError` (TODO 3's tests report `TODO 2` until your graph exists), and the three `TestLive` tests are skipped (`Ran 23 tests`, `FAILED (errors=13, skipped=3)`). Success after the TODOs is `Ran 23 tests` and `OK (skipped=3)`.

Without a model, the offline tests, We Do steps 1 and 4, and the misspelled-key demo in step 2 still work; the loop and resume demos and `compare()` are skipped. For those and for `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, expected comparison, analyst path, independent challenge, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (24 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1kCTLmCRraRBwJXT9n-yV4uxBvXbUQjIa) is the live, more complete walkthrough (38 cells): scenario and policy, a Secrets status cell, expected output for each We Do step, a TODO summary and hint ladder, printed starter stubs, the expected comparison table, a marked solution section, and an independent challenge. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `route_after_test`, TODO 2 `build_fix_graph`, TODO 3 `fork_with_hint` (`compare` and the walk-through are provided) |
| [`repair_graph.py`](repair_graph.py) | Provided: the `FixState` schema with its `operator.add` reducer, the nodes, the chapter's graph, the crash/resume and overhead demos, and history printing. Read it; do not edit it |
| [`fines_env.py`](fines_env.py) | Provided: tickets FR-1 and FR-2, the policy tests, and the restricted allow-list evaluator (`safe_eval`). Read it; do not edit it |
| [`fixtures/replies.json`](fixtures/replies.json) | Recorded model replies (`partial`, `good`, `fenced_good`, `prose_good`) replayed by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 20 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai`) and `langgraph==1.2.25` |
