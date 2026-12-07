# Lab 2.8: Retry-and-Fallback Ladder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1fbAtzJPbWa_M9Tu5SPA5Qn-bAZstIwlo)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1fbAtzJPbWa_M9Tu5SPA5Qn-bAZstIwlo>. Click the badge (or the link) to work through the exercises, run the model steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.8_retry_fallback_ladder` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The notebook connects to Colab's built-in `google.colab.ai` (free, no key, text only) with `needs={"text"}` and a budget of 50 calls. Injected faults cost no model calls, `labkit` answers repeats from its cache, and the lab sends at most 30 uncached calls through one connection; Layer 2 adds at most 19. This lab is marked `maturity: draft` in `lab.md`. Lab 8.2B (circuit breaker) is helpful background, not required.

**Synthetic data only.** PermitPath, its permits, and its faults are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You are on the digital services team for *PermitPath*, a fictional city permit portal whose assistant turns a permit record into a two-sentence status update. On the Friday before a fee change, the model provider starts returning rate limits, timeouts, credential errors, and one garbled reply. Today's code retries every request up to five times, two seconds apart, whatever the error, and then shows a blank answer: in the replay, 7 of 12 applicants wait up to 33 seconds for nothing, and one gets garbage. You rebuild the call path so every applicant gets an honest answer quickly. By the end you will be able to:

1. Decide from what an error *means* whether to retry it, fall back to something else, or stop, including two errors that share HTTP status 429 (`RateLimited` and `QuotaExhausted`).
2. Compute capped exponential backoff delays with jitter, and show that jitter keeps many clients from retrying at the same instant (the herd peak drops from 100 retries per 0.1 seconds to 23).
3. Build a ladder that retries, then falls back to another model, a dated cached update, or the bare record, and always says when the answer is degraded.
4. Compare two policies by answered requests, retry yield, and waiting time, and decide where fallback options must run (a fallback in the same failure domain is not a fallback).

Waiting is simulated: `rt.clock.sleep` moves a virtual clock, so a 33-second wait takes no real time. The full scenario, TODO rules, Outcome contract, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1fbAtzJPbWa_M9Tu5SPA5Qn-bAZstIwlo) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=50, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you prefer another text model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: the error catalog (`show_errors()`), the fault schedule (`show_schedule("deadline_day")`), today's policy (`run_naive(llm)`: 4 answered, 1 garbage, 7 empty, 31 retries with a 10% retry yield, 98.6 simulated seconds, 4 real calls), and the thundering herd (`herd_demo()`). Then edit `starter.py` in the Files pane (`repo/labs/2.8_retry_fallback_ladder/starter.py`) to implement TODO 1 (`classify_error`), TODO 2 (`backoff_delay`), and TODO 3 (`resilient_call`). An offline cell runs one TODO's tests at a time; then follow request `R04` down your ladder with `try_one(llm, "R04")` and run `compare(llm)`. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 24 tests` and `OK (skipped=2)`: all 22 Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 5 for TODO 2, 9 for TODO 3).
6. Self-check, Layer 2 (real model, at most 19 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests must pass: on deadline day every applicant gets a labeled answer and at least 8 come from a model, and in a region outage the diverse chain serves all three requests from `model-b`. A skipped test is not a pass.
7. Optional: the analyst path (the reference solution's `compare(llm)` table and three questions), an offline replay of that comparison through the reference solution with a scripted stand-in model (no model calls), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used (50 or fewer).

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.8_retry_fallback_ladder
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # shows the We Do material, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the three `TestGuided` tests pass, 19 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped (`Ran 24 tests`, `FAILED (errors=19, skipped=2)`). Success after the TODOs is `Ran 24 tests` and `OK (skipped=2)`.

Without a model, the error catalog, the fault schedules, the herd demo, and the offline tests still work; `run_naive`, `try_one`, `compare`, and Layer 2 print `SKIP`. For those and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, how the simulation works, We Do, TODOs, Outcome contract, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (23 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1fbAtzJPbWa_M9Tu5SPA5Qn-bAZstIwlo) is the live, more complete walkthrough (40 cells): scenario, simulation rules and file table, a Secrets status cell, expected output for each We Do step, a checkpoint test run, the full TODO rules, Outcome contract and hint ladder, a per-TODO offline test cell, the expected comparison table, an offline scripted replay of the comparison, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `classify_error`, TODO 2 `backoff_delay`, TODO 3 `resilient_call` (the We Do steps, batch runner, `try_one`, `compare`, and `main` are provided) |
| [`permit_env.py`](permit_env.py) | Provided simulation: the 12 permit requests, the fault catalog and schedules (`deadline_day`, `region_outage`), the cache and notices, `FaultyProvider`, the simulated clock, the retry budget, today's `naive_call`, and `herd_peak`. Read it; do not edit it |
| [`test_lab.py`](test_lab.py) | Self-check: 22 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
