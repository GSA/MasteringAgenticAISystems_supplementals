# Lab 2.3: LangChain Permit-Desk Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1VZoO0B2im9Qz1ayHoFBQg6W3MdCvB--2)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1VZoO0B2im9Qz1ayHoFBQg6W3MdCvB--2)) to work through the exercises, run the model demos, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/2.3_permit_desk_agent` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Frameworks: `langchain==1.5.2` (`create_agent`), `langchain-core==1.9.2`, `langgraph==1.2.25`. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 60 calls: We Do 2 makes up to 3 calls, We Do 3 up to 2, each `compare()` up to 18, and Layer 2 at most 19. Plain `colab_ai` has no tool-calling interface, so `desk_model.py` lets a text-only model call tools by prompting for JSON.

**Synthetic data only.** Riverbend City, its handbook, notices, and permits are made up. Do not paste agency data into the lab, a prompt, or the notebook. If LangSmith tracing is switched on in your shell (`LANGSMITH_TRACING=true`), unset it when running locally; the hosted notebook's setup cell switches it off.

## What this lab teaches

You support the fictional Riverbend City permit help desk, where a LangChain agent answers residents from three tools: the permit handbook, the weekly notices, and the permit records system. In its trial week it quoted a fee waiver that a notice had suspended, crashed when the records system timed out, and forgot which permit "its inspection" meant. You fix the tools and the conversation handling. By the end you will be able to:

1. Write tool descriptions that state purpose, when to use the tool, input format, return value, and an example, and show they steer the model's first tool call.
2. Make a tool fail gracefully: raise `ToolException` with a corrective message, enable `handle_tool_error`, and return "not found" as a normal result.
3. Run a `create_agent` desk as a zero-shot agent and as a conversational agent on one `thread_id`, and read its message trace for model calls, tools used, tool errors, and stop reason.
4. Explain what `create_agent` does that a hand-written loop must do, and name the signals that call for LangGraph instead.

The chapter uses LangChain's older names (`AgentExecutor`, `initialize_agent`, `max_iterations`, `ConversationBufferMemory`); `langchain` 1.5.2 replaces them with `create_agent`, `ModelCallLimitMiddleware(run_limit=...)`, and a checkpointer (`InMemorySaver`) plus a `thread_id`. The full scenario, TODO wording, hint ladder, expected comparison table, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1VZoO0B2im9Qz1ayHoFBQg6W3MdCvB--2). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (`langchain==1.5.2`, `langchain-core==1.9.2`, `langgraph==1.2.25`, plus labkit's `openai==2.30.0` from `labs/_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you want Gemini instead, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: see the tool catalog exactly as the model sees it, with lint problems (`show_tools`, `convert_to_openai_tool`), watch `create_agent` run the model-and-tools loop (`build_desk`, `print_trace`), and watch the trial-week desk crash on permit 977 (`demo_fragile`). Then edit `starter.py` in the Files pane (`repo/labs/2.3_permit_desk_agent/starter.py`) to implement TODO 1 (the `search_notices` and `get_permit_status` docstrings), TODO 2 (`get_permit_status` with `handle_tool_error = True`), and TODO 3 (`ask`). An offline cell calls your status tool directly with sample IDs; then run `compare()` to see the trial-week desk and yours side by side. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=3)`: all 19 Layer 1 tests print `ok` (7 guided, 3 for TODO 1, 5 for TODO 2, 4 for TODO 3).
6. Self-check, Layer 2 (optional, real model, at most 19 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The three `TestLive` tests pass when your descriptions pick the right tool and ID format in at least 2 of 3 trials, the trial-week description cannot produce the full ID, and in at least 1 of 2 trials your desk retries after the timeout and then answers the follow-up.

The hosted notebook also includes the scenario, the chapter-to-LangChain-1.5 name map, expected output for each We Do step, a TODO summary and hint ladder, the expected `compare()` table, an analyst path (no coding; runs the reference solution's comparison, or replays the recorded replies when no model is connected), a clearly marked reference-solution section (an optional Layer 1 run with `LAB_MODULE=solution`; it does not overwrite your `starter.py`), an optional independent challenge, and `labkit.report()` for the calls used.

## Run the lab locally (offline)

You need Python 3.11+ (`langchain` 1.5 does not install on 3.10) and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then install this lab's pins from this folder:

```bash
cd labs/2.3_permit_desk_agent
pip install -r requirements.txt   # langchain==1.5.2, langchain-core==1.9.2, langgraph==1.2.25, plus labkit's openai pin via ../_kit/requirements.txt
python3 starter.py                # prints both tool catalogs with lint problems and your unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the seven `TestGuided` tests pass, the three `TestTodo1Descriptions` tests `FAIL`, nine TODO 2 and TODO 3 tests are reported as `ERROR` with `NotImplementedError`, and the three `TestLive` tests are skipped (`Ran 22 tests`, `FAILED (failures=3, errors=9, skipped=3)`). Success after the TODOs is `Ran 22 tests` and `OK (skipped=3)`.

Without a model, the offline tests and We Do step 1 still work; the agent demos and `compare()` are skipped. For those and for `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, expected comparison, analyst path, independent challenge, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (21 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1VZoO0B2im9Qz1ayHoFBQg6W3MdCvB--2) is the live, more complete walkthrough (37 cells): scenario and name map, a Secrets status cell, expected output for each We Do step, a TODO summary and hint ladder, an offline status-tool check, the expected comparison table, an offline replay for the analyst path, a marked solution section, and an independent challenge. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 (two docstrings), TODO 2 `get_permit_status`, TODO 3 `ask` (`build_desk`, `demo_fragile`, `probe_selection`, and `compare` are provided) |
| [`desk_env.py`](desk_env.py) | Provided: the handbook, notices, permit records system (the first RB-2026-00977 lookup times out), trial-week tools, the description checker `lint_description`, and printing. Read it; do not edit it |
| [`desk_model.py`](desk_model.py) | Provided: lets a text-only model call tools by prompting for JSON. Read it; do not edit it |
| [`fixtures/replies.json`](fixtures/replies.json) | Recorded model replies replayed by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai`), `langchain==1.5.2`, `langchain-core==1.9.2`, `langgraph==1.2.25` |
