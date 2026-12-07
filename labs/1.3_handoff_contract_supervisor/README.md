# Lab 1.3: Handoff Contract Supervisor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JTtt_EYe_f5c7A1iT3T07AAxeIL_Byxh)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1JTtt_EYe_f5c7A1iT3T07AAxeIL_Byxh)) to work through the exercises, call the model, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.3_handoff_contract_supervisor` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 75–90 minutes. Model: Colab's built-in `google.colab.ai` (free, no key). A full run makes about 28 model calls, and at most 58.

**Synthetic data only.** Every resident, permit, article, and message in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support the *Riverton Permit Help Desk*, a fictional city service where five AI agents (intake, retrieval, classifier, responder, escalation) answer residents' tickets about permit fees, inspections, and portal logins. Last month a $1,250 refund went out without the required supervisor approval, and one ticket bounced between two agents until a watchdog killed it. You build the supervisor that checks every handoff, contains failures, and leaves a trail you can debug, then decide whether five agents were worth it. By the end you will be able to:

1. Check a message that one agent hands to another: who sent it, for which ticket, and whether its fields, units, empty values, and cited sources are what the receiver expects.
2. Write the supervisor step that contains a failing agent (retry once, use a plain-code substitute, or stop the ticket) within a limit on model calls per ticket.
3. Read a mixed-up message log one ticket at a time and name the agent that caused a failure, the agents it affected, and any loop.
4. Compare five agents with one agent on accuracy, model calls, and tokens, and say when the five-agent design is worth it.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1JTtt_EYe_f5c7A1iT3T07AAxeIL_Byxh). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's one pinned dependency, `openai`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`). If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.3_handoff_contract_supervisor/starter.py`). Two offline replay cells feed hand-written replies from `fixtures/replies.json` to the unguarded pipeline and to your supervisor, so you can test TODO 1 and 2 without spending model calls; the log diagnosis (TODO 3) needs no model at all. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 27 tests` and `OK (skipped=2)`: all 25 Layer 1 tests print `ok` (7 guided, 7 for TODO 1, 6 for TODO 2, 5 for TODO 3).
6. Self-check, Layer 2 (real model, at most 16 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Success: both `TestLive` tests pass (T2 and T6 escalate for the right reasons, and the version 2 field renaming is contained).

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare(llm)` and `solution.diagnose(load_log())` plus an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` and installs labkit's requirement; or install directly:

```bash
cd labs/1.3_handoff_contract_supervisor
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # Layer 1: offline self-check
```

Before you change anything, the seven `TestGuided` tests pass, 18 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped. Success after the TODOs is `Ran 27 tests` and `OK (skipped=2)`.

Without a model backend, all three functions can still be written and Layer 1 passes; the model steps print `SKIP`. For the model steps and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment or Ollama (`bash labs/_kit/setup.sh --with-ollama qwen3:4b`).

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (23 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1JTtt_EYe_f5c7A1iT3T07AAxeIL_Byxh) is a longer 39-cell walkthrough with the full TODO wording and hint ladder, starter stubs, offline replay cells, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `check_handoff`, TODO 2 `run_step`, TODO 3 `diagnose`; `run_supervised`, `compare`, and the walkthrough are provided |
| [`desk_agents.py`](desk_agents.py) | The five agents, their contracts (`CONTRACTS`) and fallbacks (`FALLBACKS`), the routes, and the We Do helpers |
| [`desk_runtime.py`](desk_runtime.py) | Ticket outcomes, printed traces and diagnosis tables, and the five-agent versus single-agent comparison |
| [`desk_data.py`](desk_data.py) | Synthetic tickets, knowledge-base articles, accounts, and limits (`AUTHORITY_LIMIT_USD`, `LOOP_THRESHOLD`) |
| [`data/incident_log.json`](data/incident_log.json) | Last month's interleaved message log (conversations corr-T7, corr-T8, corr-T9) |
| [`fixtures/replies.json`](fixtures/replies.json) | Hand-written model replies used by the offline tests and replay cells |
| [`test_lab.py`](test_lab.py) | Self-check: 25 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai`) |
