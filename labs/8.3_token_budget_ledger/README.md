# Lab 8.3: Token Cost Ledger

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1hjjmCJLwGgKe9VrCRoxS2jPwvNuwLiql)

**Open the lab in Colab: https://colab.research.google.com/drive/1hjjmCJLwGgKe9VrCRoxS2jPwvNuwLiql**

The live lab runs there: a hosted notebook with the Harborview County scenario, the three guided We Do steps (asymmetry and compounding, whether `len/4` is a token count, and the three-tier drill-down), a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, the live budget-guard demo, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The county, its offices, the traffic, and every price in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the shared AI assistant platform for *Harborview County*, a fictional county. Three program offices share it: permits (FAQ chat), benefits (case summaries), and records (letter drafting). Finance wants each office's model spending priced correctly, forecast before month-end, and capped. Last month the benefits office's daily bill nearly tripled after a prompt change, and nobody noticed until a threshold alert fired days later.

1. Price one model call from its four kinds of token (uncached input, cached read, cache write, output), and refuse a usage record that cannot be right.
2. Simulate a provider's prompt-prefix cache, and decide from the hit rate and the break-even point whether caching saves money or costs money.
3. Build a budget guard for each office that tracks burn rate and month-end forecast, raises each alert once, and stops a call that would not fit.
4. Trace a cost spike from the whole organization down to single requests, and meter real calls while saying honestly whether each token count was reported or estimated.

Estimated time: 45-60 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs and Layer 1 run offline. The live cells (the recount probe, `demo_live`, and Layer 2) use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 24 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/8.3_token_budget_ledger/`, edit `starter.py` (TODO 1 `price_usage`, TODO 2 `simulate_prefix_cache` and `break_even_hit_rate`, TODO 3 `BudgetGuard`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 30 tests` and `FAILED (errors=24, skipped=2)` (the 4 guided tests pass; the 24 errors are your worklist); when finished, `Ran 30 tests` and `OK (skipped=2)`. Then `show_cache_reports()` should show steady traffic 43 hits and 9 writes, hit rate 82.69%, savings 35.35%, and break-even hit rate 21.74%, and `show_replay()` should print exactly two alerts: `day 12 benefits forecast (cas-12-06)` and `day 14 benefits threshold:50 (cas-14-02)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass when two metered calls carry the right `reported` or `estimated` tag, and a small sandbox budget blocks a call. They make at most 10 model calls. Without a backend they skip, and a skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/8.3_token_budget_ledger
pip install -r requirements.txt
python3 starter.py                        # We Do steps, TODO status
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the live cells (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1hjjmCJLwGgKe9VrCRoxS2jPwvNuwLiql) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `price_usage`, TODO 2 `simulate_prefix_cache` and `break_even_hit_rate`, TODO 3 `BudgetGuard` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 28 offline Layer 1 tests (4 guided, 5 for TODO 1, 6 for TODO 2, 8 for the TODO 3 guard, 5 that try to overspend) and 2 Layer 2 live tests |
| [`ledger_tools.py`](ledger_tools.py) | Provided: helpers, the three-tier drill-down, the meter, cache and replay reports |
| [`econ_data.py`](econ_data.py) | Provided: the FRC-26 rate card, monthly budgets, the 14-day log, and the traffic traces |
| [`fixtures/recorded_counts.json`](fixtures/recorded_counts.json) | Token counts recorded with OpenAI's open `tiktoken` tokenizer |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
