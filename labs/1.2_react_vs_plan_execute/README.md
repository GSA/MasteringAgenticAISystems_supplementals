# Lab 1.2: ReAct versus Plan-and-Execute

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/15u-TUCenmjaXiqqnsgobnbaD5sqUmgy8)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/15u-TUCenmjaXiqqnsgobnbaD5sqUmgy8)) to work through the exercises, call the model, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.2_react_vs_plan_execute` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 60–75 minutes. Model: Colab's built-in `google.colab.ai` (free, no key).

**Synthetic data only.** Every service, log line, and query in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

An operations copilot for *BenefitsConnect*, a fictional state benefits portal, works two tickets: a weekly uptime summary that always takes the same steps, and a `payment-api` outage where each clue decides the next check. You build a ReAct loop and compare it with a provided Plan-and-Execute agent. By the end you will be able to:

1. Parse a model's ReAct step into a tool action or a final answer, discarding any observation the model invented.
2. Validate a tool call against a schema registry and return the errors to the model as an observation instead of crashing.
3. Implement a ReAct loop that stops with an explicit reason: final answer, step limit, or detected loop.
4. Compare ReAct and Plan-and-Execute on a predictable and an adaptive ticket by success and LLM calls, and choose a pattern for each.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/15u-TUCenmjaXiqqnsgobnbaD5sqUmgy8). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's one pinned dependency, `openai`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.2_react_vs_plan_execute/starter.py`). An offline replay cell runs your `react` on the hand-written replies in `fixtures/react_incident_ok.json`, so you can test the loop without spending model calls. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=3)`.
6. Self-check, Layer 2 (real model, about 19 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Success: the three `TestLive` tests pass.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare(llm)` and an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` and installs labkit's requirement; or install directly:

```bash
cd labs/1.2_react_vs_plan_execute
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # Layer 1: offline self-check
```

Before you change anything, the three `TestGuided` tests pass, 16 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the three `TestLive` tests are skipped. Success after the TODOs is `Ran 22 tests` and `OK (skipped=3)`.

Without a model backend, all three functions can still be written and Layer 1 passes; the model steps print `SKIP`. For the model steps and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment or Ollama (`bash labs/_kit/setup.sh --with-ollama qwen3:4b`).

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (22 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/15u-TUCenmjaXiqqnsgobnbaD5sqUmgy8) is a longer 34-cell walkthrough with the full TODO wording and hint ladder, starter stubs, an offline replay cell, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `parse_step`, TODO 2 `check_call`, TODO 3 `react`; `compare` and the walkthrough are provided |
| [`ops_env.py`](ops_env.py) | The six synthetic tools, their schemas (`REGISTRY`), the two tickets, and the answer checks |
| [`lab_support.py`](lab_support.py) | Provided ReAct prompt builder, Plan-and-Execute, `show_run`, and the comparison table |
| [`fixtures/`](fixtures/) | Hand-written model replies used by the offline tests (`react_incident_ok`, `react_bad_args`, `react_format_error`, `react_invented_obs`, `react_loop`) |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai`) |
