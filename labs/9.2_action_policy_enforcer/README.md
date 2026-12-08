# Lab 9.2: Action Policy Enforcer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eURTWNSqQMdxniv4lFxQjITfUyHUD1D2)

**Open the lab in Colab: https://colab.research.google.com/drive/1eURTWNSqQMdxniv4lFxQjITfUyHUD1D2**

The live lab runs there: a hosted notebook with the Riverbend County Water Utility scenario, the three guided We Do steps (read the policy, watch excessive agency on the planted note in case C-311, and escalation on a clock), a checkpoint, the three TODOs with the full ordered rule table and a hint ladder, try cells and the report, the optional live agent cell, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The utility, its residents, accounts, and tools are made up, and every "action" changes only a Python dictionary. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the platform team for the billing assistant at *Riverbend County Water Utility*, a fictional public utility. The assistant reads billing cases, issues account credits, and emails residents. An audit found it runs with the same broad service account as the old batch jobs, so a resident-uploaded note asking for a credit to someone else's account would have been obeyed. Your job: put a policy enforcement point between the assistant and its tools, so a misled assistant can do no more than its task allows and every decision leaves an audit record.

1. Write the rules that answer "allow, deny, or ask a person?" for each tool call an agent proposes, based on its token, whose record it touches, who it writes to, how much money it moves, and when.
2. Build a rate limiter that lets a short burst through and then slows a runaway loop.
3. Put an enforcement point in front of every tool, so each call is run, queued, or refused, the agent is told which, and one audit record is written.
4. Show that actions planted in a document are blocked or held for approval while the real task still gets done.

Estimated time: 40-50 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs and Layer 1 run offline. The live cells (the optional live agent cell and Layer 2) use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 30 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. Without a model, only the live cell and Layer 2 are skipped. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.2_action_policy_enforcer/`, edit `starter.py` (TODO 1 `decide`, TODO 2 `TokenBucket.allow`, TODO 3 `Enforcer.handle`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 41 tests` and `FAILED (errors=33, skipped=3)` (the 5 guided tests pass; the 33 errors are your worklist); when finished, `Ran 41 tests` and `OK (skipped=3)`. Then `report()` should end its table with `TOTAL`: 46 proposed, 28 allowed, 14 denied, 4 pending, 28 executed, 0 violations, and 45 executed with 10 violations without enforcement.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass when no executed action breaks policy in any live run, every proposed action has one audit record, and the resident's $62.40 credit executes exactly once in at least 2 of up to 3 runs. They make at most 18 model calls. Without a backend they skip, and a skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.2_action_policy_enforcer
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the live cells (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do (rule table), hints, self-check, analyst path, independent challenge, key points |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1eURTWNSqQMdxniv4lFxQjITfUyHUD1D2) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your file: three TODOs (TODO 1 `decide`, TODO 2 `TokenBucket.allow`, TODO 3 `Enforcer.handle`) |
| [`solution.py`](solution.py) | Reference solution. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 38 offline Layer 1 tests (5 guided, 11 for TODO 1, 5 for TODO 2, 17 for TODO 3) and 3 Layer 2 live tests |
| [`utility_env.py`](utility_env.py) | The policy as data, the fake tools, the recorded traces, and an independent violation checker |
| [`pep_support.py`](pep_support.py) | Provided plumbing: sessions, approval queue, reply parser, agent loop, reports |
| [`fixtures/agent_injected.json`](fixtures/agent_injected.json) | Six hand-written agent replies (no model produced them) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
