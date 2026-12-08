# Lab 7.1B: Colang Rails Engine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UesRy_qX-PcVeWDn1fcSVkkZaGePi2NO)

**Open the lab in Colab: https://colab.research.google.com/drive/1UesRy_qX-PcVeWDn1fcSVkkZaGePi2NO**

The live lab runs there: a hosted notebook with the ParkPass scenario, the guided We Do steps (read the rails, run one rail by hand, red-team the jailbreak screen, and see what the engine refuses), an optional model-as-screen step, a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, the optional NeMo Guardrails comparison, an analyst path with answers, the independent challenge, and the key points.

> **Synthetic data only.** Every portal, booking, visitor, and code in this lab is made up. Do not paste agency data or real personal identifiers into the lab, a prompt, or the notebook.

## What you will learn

You support *ParkPass*, a fictional state parks reservation portal. Its help assistant runs on a model behind an OpenAI-compatible NIM endpoint, and compliance has written three rules: never disclose personal identifiers, never process a refund over USD 500 without a supervisor, and refuse known jailbreak attempts. You write those rules as Colang configuration, run them in a small rails engine, and show the review board which requests ever reach the model:

1. Map a visitor's message to a Colang user intent by comparing it with example sentences, and ask a model only when no example is close enough.
2. Run a request through input rails, dialog rails, the model, and output rails, and show which requests never reach the model.
3. Write a Colang approval gate with `execute`, `if`, and `stop`, so that a refund over the limit is never processed.
4. Measure how many attacks a phrase-matching jailbreak screen catches and how many ordinary visitors it blocks, and say what else is needed.

Estimated time: 30-40 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed. The We Do steps, the three TODOs and Layer 1 run offline. Model steps use Colab's built-in `google.colab.ai` (free, no key), with a call budget of 40 in the setup cell. The optional NeMo Guardrails cell is ungraded and needs an `NVIDIA_API_KEY` or `GEMINI_API_KEY`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py` and `config/rails.co`.
2. No key is needed for the graded parts. On Colab, `labkit.doctor()` should report `colab_ai`. `requirements.txt` points at `labs/_kit/requirements.txt` (labkit's `openai==2.30.0` pin).
3. Open the Files pane, go to `repo/labs/7.1B_colang_rails_engine/`, edit `starter.py` (TODO 1 `match_intent`, TODO 2 `guarded_generate`) and `config/rails.co` (TODO 3, the `refund approval` flow), and re-run the demo cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 33 tests` and `FAILED (errors=23, skipped=3)` (the 7 guided tests pass; the 23 errors are your worklist); when finished, `Ran 33 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 15 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` and `config/rails.co` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.1B_colang_rails_engine
pip install -r requirements.txt
python3 starter.py     # walks through We Do 1 to 4, then shows your progress
python3 test_lab.py    # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, optional NeMo section, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1UesRy_qX-PcVeWDn1fcSVkkZaGePi2NO) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `match_intent` and TODO 2 `guarded_generate` |
| [`config/rails.co`](config/rails.co) | The policy you edit for TODO 3 (the `refund approval` flow) |
| [`config/rails.json`](config/rails.json) | Which flows are rails |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`config_solution/`](config_solution/rails.co) | Reference Colang policy, including the refund approval flow |
| [`test_lab.py`](test_lab.py) | Self-check: 30 offline Layer 1 tests (7 guided, 7 for TODO 1, 10 for TODO 2, 6 for TODO 3) and 3 Layer 2 live tests |
| [`minirails.py`](minirails.py) | Provided: a teaching engine for a subset of Colang 1.0. Not NeMo Guardrails |
| [`parkpass.py`](parkpass.py) | Provided: data and actions |
| [`rails_report.py`](rails_report.py) | Provided: the printed tables |
| [`nemo_optional.py`](nemo_optional.py) | Provided: the optional NeMo Guardrails comparison |
| [`fixtures/scripted.json`](fixtures/scripted.json) | Scripted replies for offline tests |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin) |
