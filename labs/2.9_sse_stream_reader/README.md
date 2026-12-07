# Lab 2.9: Streaming Answer Reader

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1l_suSzDhuo_BEgxY2YWfIm7-k-bPEYwZ)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1l_suSzDhuo_BEgxY2YWfIm7-k-bPEYwZ>. Click the badge (or the link) to work through the exercises, run the model steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.9_sse_stream_reader` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 35–45 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with `needs={"text", "stream"}` and a budget of 30 calls. There is no web server and no network in the exercise itself: a chain of Python generators carries the same bytes a streaming HTTP response would, so the graded core runs without any model. This lab is marked `maturity: draft` in `lab.md`.

**Synthetic data only.** Lumen City Transit, its riders, and its refund rules are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You are on the digital services team at *Lumen City Transit*, a fictional transit authority. Riders stare at an empty chat bubble for six to nine seconds and tap Retry; a streaming pilot fixed the wait but showed garbled text like "L�nea Verde" and answers that stopped halfway with no error. You build the stream reader the web and mobile teams will port. By the end you can:

1. Parse a Server-Sent Events (SSE) byte stream incrementally, so events, lines, and UTF-8 characters split across network chunks come out exactly as sent.
2. Measure first feedback, time to first token (TTFT), and total time with an injectable clock, counting only non-empty content.
3. Classify how a stream ended (`complete`, `error`, `disconnected`, `cancelled`) and close the upstream source when you stop early (no zombie streams).
4. Compare batch and streaming delivery of the same answer on a live model and explain perceived versus actual latency from the measured numbers.

The pipeline is `serve_sse` (server) → `rechunk` (network) → `client_events` (your parser) → your `consume`. Four recorded streams (`clean`, `clean_crlf`, `error_midstream`, `truncated`) replay on a fake clock, so the graded numbers are exact. The full scenario, TODO rules, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1l_suSzDhuo_BEgxY2YWfIm7-k-bPEYwZ) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text", "stream"}, call_budget=30, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you prefer another model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: look at the wire (`stream_env.show_wire("clean")`: 11 segments, three of them split a character), the framing rules (`stream_env.demo_framing()`), and batch versus stream on the live model (`starter.compare_batch_stream(llm)`, 2 calls). Then edit `starter.py` in the Files pane (`repo/labs/2.9_sse_stream_reader/starter.py`) to implement TODO 1 (`SSEParser.feed`) and TODO 2 (`consume`). Offline cells run one TODO's tests at a time and replay the four recorded streams (`starter.replay_table()`); then run your reader on the live model and cancel it after 0.85 s (`starter.run_pipeline(llm, stop_after_s=0.85)`, 2 calls). A paced stand-in model lets you see the same pipeline and the cancel with no backend. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 24 tests` and `OK (skipped=4)`: all 20 Layer 1 tests print `ok` (4 guided, 6 for TODO 1, 10 for TODO 2).
6. Self-check, Layer 2 (real model, at most 12 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The four `TestLive` tests must pass; a skipped test is not a pass in Colab. If `test_live_ttft_before_total` reports `chunks=1` or `chunks=2`, the backend buffered its output; Layer 1 is the test of your code.
7. Optional: the analyst path (the reference solution's `report(llm)`, 4 calls, and three questions), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used (30 or fewer).

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.9_sse_stream_reader
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # replays the recorded streams, or says which TODOs are left
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 16 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the four `TestLive` tests are skipped (`Ran 24 tests`, `FAILED (errors=16, skipped=4)`). Success after the TODOs is `Ran 24 tests` and `OK (skipped=4)`.

Without a model, the wire and framing demos, the recorded-stream replay, and the offline tests still work; the batch-versus-stream table prints a made-up `EXAMPLE`, and the live cells and Layer 2 print `SKIP`. For those and for `python3 test_lab.py --live`, set up one backend that supports streaming from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODO rules, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (25 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1l_suSzDhuo_BEgxY2YWfIm7-k-bPEYwZ) is the live, more complete walkthrough (38 cells): an SSE primer, the simulation and file table, a Secrets status cell, expected output for each We Do step, a checkpoint test run, the full TODO rules and hint ladder, per-TODO offline test cells, the expected replay table, a paced offline stand-in for the pipeline and cancel, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `SSEParser.feed`, TODO 2 `consume` (`StreamResult`, `run_pipeline`, `replay_table`, and `report` are provided) |
| [`stream_env.py`](stream_env.py) | Provided simulation: `Event`, `LineInterpreter`, `encode_event`, the fake clock, replay sources, `serve_sse`, `rechunk`, `client_events`, `compare_batch_stream`, the analyst report, and the We Do helpers. Read it; do not edit it |
| [`fixtures/streams.json`](fixtures/streams.json) | The four recorded streams (network segments with arrival times) |
| [`fixtures/live_sample.json`](fixtures/live_sample.json) | Made-up batch-versus-stream example shown when no model is available |
| [`test_lab.py`](test_lab.py) | Self-check: 20 offline Layer 1 tests plus 4 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
