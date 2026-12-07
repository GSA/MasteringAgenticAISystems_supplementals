# Lab 1.5B: Resumable Travel-Desk Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1qoRMx53QPfauR2rNwrr46C8rxBFW7MyL)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1qoRMx53QPfauR2rNwrr46C8rxBFW7MyL)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.5B_resumable_travel_graph` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Model: Colab's built-in `google.colab.ai` (free, no key). The notebook's budget is 60 model calls; the Layer 2 test makes at most 18 (capped at 20).

**Synthetic data only.** Every request, fare, carrier, and department in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support *TravelDesk*, the internal travel copilot of the fictional Northvale Department of Field Services. It routes each employee request (book flights, answer a reimbursement or policy question, or hand the request to a human coordinator) and prices multi-city trips through a fare service that rate-limits under load. When the fare service returned 429 errors on the second leg of a Sacramento → Denver → Chicago trip, the stateless prototype started the whole request over, three times. You rebuild TravelDesk as a stateful graph on a small, readable graph runner (`minigraph.py`, with LangGraph-style method names) that resumes where it stopped and never sends a grievance to an automated answer. By the end you will be able to:

1. Write a workflow step that returns only what it changed, so the list of searched flight legs grows by exactly one per step, with nothing duplicated and the old state left alone.
2. Write the function that picks the branch for a request, so that it copes with how a model really formats an answer and sends anything unclear to a person.
3. After a failure, carry on from the last saved step, retry only failures that can go away, and stop after a set number of attempts.
4. Compare starting over with resuming, on the same failure, by attempts, model calls, fare calls and repeated steps, and say when the extra machinery is worth it.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1qoRMx53QPfauR2rNwrr46C8rxBFW7MyL). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (which pulls in `labs/_kit/requirements.txt`, i.e. `openai==2.30.0` used inside labkit), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.5B_resumable_travel_graph/starter.py`) to implement TODO 1 `search_next_leg`, TODO 2 `route_request`, and TODO 3 `run_with_recovery`. `show_data()`, the graph `describe()`, and `demo_shallow_copy()` need no model; the stateless demo, `demo_routing(llm)`, the recovery run, and `compare(llm)` use the model (repeated prompts are answered from labkit's `.labkit_cache/`, but every request an agent makes is still counted). The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline, scripted replies from `fixtures/`): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=2)`: all 20 Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 4 for TODO 2, 6 for TODO 3). `starter.compare(llm)` should show R1 stateless `completed · 3 attempts · 6 LLM calls · 6 fare calls · 6 repeated steps` versus R1 stateful `3 · 2 · 4 · 0`, with R2–R4 costing 1 model call in both designs; in the outage block the stateful run hands over `current_step=leg_1_searched` at resume point checkpoint 3.
6. Self-check, Layer 2 (real model, at most 18 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests should pass: routing (R4 reaches `human_review`) and recovery (R1 completes through the two failures with 2 model calls, 4 fare calls, and `$487`).

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare(llm)` plus an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` sets up labkit; or install the requirements directly:

```bash
cd labs/1.5B_resumable_travel_graph
pip install -r requirements.txt   # pulls in ../_kit/requirements.txt (openai==2.30.0)
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 15 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped. Success after the TODOs is `Ran 22 tests` and `OK (skipped=2)`.

Without a model backend, the offline tests and We Do steps 1, 3, and 4 still work; the model steps print `SKIP`. For the model steps, `compare(llm)`, and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (25 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1qoRMx53QPfauR2rNwrr46C8rxBFW7MyL) is a longer 39-cell walkthrough with the full TODO wording and hint ladder, starter stubs, a TODO progress probe, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `search_next_leg`, TODO 2 `route_request`, TODO 3 `run_with_recovery`; `build_travel_graph` and `compare` are provided |
| [`travel_agent.py`](travel_agent.py) | The state schema (`TravelState`, with the `Annotated[list[dict], add]` accumulator), prompts, the other graph nodes, `CountingLLM`, `RunResult`, and the graph wiring. Read it; do not edit it |
| [`minigraph.py`](minigraph.py) | The small graph runner: reducers, edges, conditional edges, checkpoints. Read it; do not edit it |
| [`travel_env.py`](travel_env.py) | The four synthetic requests, the fares for two legs, and the fare service (`FareAPI`) that fails on a fixed plan |
| [`travel_tools.py`](travel_tools.py) | The stateless prototype, the demos (`show_data`, `demo_shallow_copy`, `demo_routing`), `print_result`, and the comparison |
| [`test_lab.py`](test_lab.py) | Self-check: 20 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`fixtures/`](fixtures/) | Hand-written model replies used by the offline tests (`classify_replies.json`, `itinerary_reply.json`) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt`: the repo-local labkit's dependency (`openai==2.30.0`) |
