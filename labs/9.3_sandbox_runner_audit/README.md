# Lab 9.3: Sandboxed Runner with an Audit Trail

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1lKAxNmpNYo60TjnM5xm6AQl2sXyT2DP5)

**Open the lab in Colab: https://colab.research.google.com/drive/1lKAxNmpNYo60TjnM5xm6AQl2sXyT2DP5**

The live lab runs there: a hosted notebook with the ParkPass scenario, the four guided We Do steps (the pre-run filter's verdicts, why a plain subprocess is not a sandbox, the outcome names and the isolation ladder, and the script the assistant writes), a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **This is a teaching model, NOT a security boundary. Never use it to run untrusted code for real.** A standard-library subprocess sandbox shares your machine, kernel, and user account. A Python audit hook can be bypassed. Production systems use containers or microVMs.
>
> **What this lab executes:** only the short, hand-written sample programs in `sandbox_cases.py`. Provided code refuses to start anything else. **Code that a model writes is checked and logged, never run.**

> **Synthetic data only.** Every park, reservation, office, and token in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the analytics desk at *ParkPass*, a fictional state parks reservation office. Staff ask an AI "data helper" questions, and it writes a short Python script to answer them. In the pilot, scripts ran directly on the analysts' notebook server: one looped for an hour, another printed an environment variable holding a service token. Before more staff get the helper, you must show how scripts would be contained, and every attempt must leave an audit record and a readable notice.

1. Write a runtime policy that limits writes to `out/` and reads to the work directory and Python runtime, denies network by default, and blocks process spawning, native loading, chdir, and limit changes.
2. Run a script in a separate, short-lived, CPU- and memory-limited process with a scrubbed environment and a wall-clock timeout, and report how each run ended.
3. Use a capability test matrix to show that legitimate snippets succeed, misbehaving snippets are contained, and a pre-run filter alone misses most of them.
4. Produce an audit entry and a plain-language user notice (AI disclosure, outcome, record ID, owner and appeal contact) for every attempt, including ones that never ran.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. We Do 4 and the data-helper demo use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 25 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, all graded work still runs. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.3_sandbox_runner_audit/`, edit `starter.py` (TODO 1 `policy_decision`, TODO 2 `run_in_sandbox`, TODO 3 `make_audit_entry`, TODO 4 `explain_run`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 35 tests` and `FAILED (errors=26, skipped=3)` on Colab or Linux (the 6 guided tests pass; the 26 errors are your worklist); when finished, `Ran 35 tests` and `OK (skipped=3)`. Then `capability_report()` should print 15 rows, none `FAIL`, and end with `Pre-run filter flagged 2 of 11 risky snippets (1 harmless). Sandbox contained 10 of 10 harmful snippets. Legitimate snippets passing: 3 of 3.`
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass: the `T-AVG` script passes the check and uses the right file and rows in at least 2 of 3 tries; no attempt at `T-WEATHER` is run; and every audit fingerprint matches the code that was checked. Without a backend they skip, and a skipped test is not a pass. `labkit.report()` should show 25 calls or fewer.
6. The Colab machine is temporary: download `starter.py` when you finish.

**Platforms.** Colab, Linux, and WSL run everything. macOS skips the memory case, because its address-space limit is not reliable. Native Windows cannot run the sandbox and skips those tests: use Colab or WSL.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.3_sandbox_runner_audit
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for We Do 4, the data-helper demo, and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1lKAxNmpNYo60TjnM5xm6AQl2sXyT2DP5) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `policy_decision`, TODO 2 `run_in_sandbox`, TODO 3 `make_audit_entry`, TODO 4 `explain_run` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 32 offline Layer 1 tests (6 guided, 6 for TODO 1, 9 for TODO 2, 4 for TODO 3, 7 for TODO 4) and 3 Layer 2 live tests |
| [`sandbox_kit.py`](sandbox_kit.py) | Provided: policy, filter, safety gates, guard script |
| [`sandbox_cases.py`](sandbox_cases.py) | The only programs that ever execute |
| [`sandbox_demo.py`](sandbox_demo.py) | Provided: report, agent loop, printing |
| [`parkpass_data.py`](parkpass_data.py) | 24 made-up reservations and three tasks |
| [`fixtures/`](fixtures/) | Hand-written example model replies (`agent_network.json`, `agent_repair.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
