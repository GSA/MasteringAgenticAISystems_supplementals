# Lab 2.6: Tool-Call Dispatcher

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tGsO19CQF53jk_1Pj8WCCqAV9Nte4qGM)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1tGsO19CQF53jk_1Pj8WCCqAV9Nte4qGM>. Click the badge (or the link) to work through the exercises, run the model steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.6_tool_call_dispatcher` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 60–75 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`; the native adapter in `toolproto.py` uses the same `openai` package). The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 60 calls; one run of the whole notebook uses at most 59 model calls (We Do 3 one per path, We Do 4 four, the booking try at most 5, the path comparison at most 10 per path, Layer 2 at most 18, the analyst report at most 10). Native function-calling requests go straight to the provider and are counted separately by `toolproto.print_native_usage()`, not by `labkit.report()`. This lab is marked `maturity: draft` in `lab.md`.

**Synthetic data only.** PermitDesk, the county permit office, its permits, addresses, and inspectors are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You are on the digital services team for *PermitDesk*, the assistant of a fictional county permit office that answers applicants and books inspections. The prototype trusted the model's tool calls: it crashed on a misspelled tool name, answered only the first of three permit lookups, and once emailed an applicant about an inspection that was never booked. You write the dispatcher that sits between any model and the office's five tools (three read-only, two that change something), so the same code is safe whether calls arrive through native function calling or from a model that can only write JSON text. By the end you will be able to:

1. Check a tool call that a model proposed (tool name, arguments written as JSON text, schema limits) and turn every problem into an error result instead of a crash.
2. Run all the calls in one model reply so that every call id gets exactly one answer, lookups happen at the same time, and changes happen one at a time and stop after a failure.
3. Write the tool-calling round trip once and run it both on native function calling and on a model that can only write JSON text.
4. Compare the two paths, and the `tool_choice` settings (`auto`, `none`, `required`, a named function), by success, model calls and calls per reply.

The full scenario, TODO rules and exact error messages, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1tGsO19CQF53jk_1Pj8WCCqAV9Nte4qGM) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`), used through the lab's **prompted-JSON** adapter, and that path is enough for everything graded. Plain Colab AI only returns text, so it has no native function calling; the path cell prints `SKIP: no tools backend`. To add the **native** function-calling path, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup and path cells. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: read the five tools and a native reply whose `arguments` are JSON strings (`show_tools`, `show_wire`), follow one scripted round trip offline (`demo_round_trip`), make one live turn per path, and compare four `tool_choice` settings (4 model calls). Then edit `starter.py` in the Files pane (`repo/labs/2.6_tool_call_dispatcher/starter.py`) to implement TODO 1 (`check_call`), TODO 2 (`execute_calls`), and TODO 3 (`run_tool_loop`). An offline cell runs one TODO's tests at a time; then try your loop on the booking request (at most 5 model calls) and run `toolviews.compare_paths(starter, llm, tool_llm)`. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 25 tests` and `OK (skipped=2)`: all 23 Layer 1 tests print `ok` (5 guided, 6 for each TODO).
6. Self-check, Layer 2 (real model, at most 18 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests must pass on the path the output names (native if you have a tools backend, otherwise prompted); the booking task must end in the right office state in at least 2 of 3 runs. A skipped test is not a pass.
7. Optional: the analyst path (the reference solution's `analyst_report`: a scripted round trip, a scripted booking that fails so its notice is skipped, and one comparison table, at most 10 model calls), an offline replay of the scripted replies in `fixtures/` through the reference solution on both adapters, a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` plus `toolproto.print_native_usage()` for the calls used.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.6_tool_call_dispatcher
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 18 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped (`Ran 25 tests`, `FAILED (errors=18, skipped=2)`). Success after the TODOs is `Ran 25 tests` and `OK (skipped=2)`.

Without a model, the offline tests, the tool table, the wire view, and the scripted round trip still work; the live We Do steps, the booking try, the path comparison rows, and Layer 2 are skipped. For those and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment (which gives both the prompted and the native path), or Ollama with a model that supports tools.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODOs with exact error messages, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (28 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1tGsO19CQF53jk_1Pj8WCCqAV9Nte4qGM) is the live, more complete walkthrough (43 cells): scenario and file table, a Secrets status cell, expected output for each We Do step, the full TODO rules and hint ladder, a per-TODO offline test cell, cells that skip cleanly without a model, an offline replay of scripted replies for the analyst path, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `check_call`, TODO 2 `execute_calls`, TODO 3 `run_tool_loop` (`analyst_report` and `main` are provided) |
| [`permit_office.py`](permit_office.py) | Provided: the made-up permits and inspectors, the five tools (`TOOLS`, `PARALLEL_SAFE`), the `PermitOffice` with its registry, the questions, and the answer checkers. Read it; do not edit it |
| [`toolproto.py`](toolproto.py) | Provided: the wire format (`ToolCall`, `Turn`, `RunResult`), the native and prompted-JSON adapters, path selection, and test helpers. Read it; do not edit it |
| [`toolviews.py`](toolviews.py) | Provided: the printouts, the `tool_choice` comparison, the timing line, and the path comparison table. Read it; do not edit it |
| [`fixtures/`](fixtures/) | Hand-written sample model replies (`native_bad_calls.json`, `native_chain.json`, `native_failed_write.json`, `native_full_response.json`, `native_loop.json`, `native_parallel_status.json`, `prompted_chain.json`, `prompted_parallel_turn.json`) replayed by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 23 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
