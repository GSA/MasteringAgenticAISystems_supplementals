# Lab 5.11: Rule Engine and Rule-Base Validator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1CsNfOk7OgKEz9YRwG_76IUWCbh7PlENO)

**Open the lab in Colab: https://colab.research.google.com/drive/1CsNfOk7OgKEz9YRwG_76IUWCbh7PlENO**

The live lab runs there: a hosted notebook with the Harbor County Winter Heating Assistance scenario, the four guided We Do steps (read the knowledge base, an engine with no memory, the agenda and your strategy predictions, backward chaining), a checkpoint, the four TODOs with the full task, a hint ladder, cells that run your engine on CASE_B, show the strategy and contradiction-policy tables and the explanation, run the validator before and after the `R02` boundary fix, and gate a model's translation of the amendment, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The county, the program, the rules, the households, and the amendment in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook. Free model services may let the provider read and keep what you send.

## What you will learn

You support the eligibility team for *Harbor County Winter Heating Assistance*, a fictional county program. A caseworker-facing agent triages applications with twelve rules that policy staff wrote over two years, and every decision letter must cite the rules behind it. Last week a resident with a shutoff notice and an open overpayment hold was approved without review, and an applicant at exactly 150 percent of the guideline got no decision at all. Now policy staff want an LLM to turn a new amendment into rules. Before anyone trusts that, you will build the engine, its explanations, and a validator that catches these defects:

1. Pick the next rule to fire when several match, under five strategies: order of entry, priority, specificity, recency, and a hybrid of the last three.
2. Build a forward-chaining engine that keeps rules apart from case facts, never repeats a firing, handles contradictions, records every cycle, and always stops.
3. Explain any conclusion: which rules and inputs produced it, and which rules were overruled.
4. Check a rule base for rules that can never fire, redundant rules, rules that disagree, and cases no rule decides, and use that check on rules a model wrote.
5. Compare backward and forward chaining on the same household.

Estimated time: 65-80 minutes. Status in `lab.md`: `maturity: draft`. All four TODOs, the We Do steps, the engine, table, explanation and validator cells, and Layer 1 of the self-check run offline. The amendment review (at most 3 model calls), the analyst path's amendment step and Layer 2 (at most 9 calls) use a model; without one, those steps say `SKIP` and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/5.11_rule_engine_validator/`, edit `starter.py` (TODO 1 `resolve`; TODO 2 `run`; TODO 3 `explain`; TODO 4 `validate`), and re-run the engine, table, explanation and validator cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 31 tests` and `FAILED (errors=24, skipped=2)` (the 5 guided tests pass; the 24 errors are your worklist); when finished, `Ran 31 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It asks the model for three translations (at most 9 calls) and passes when the two `TestLive` tests pass. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.11_rule_engine_validator
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1CsNfOk7OgKEz9YRwG_76IUWCbh7PlENO) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `resolve`, TODO 2 `run`, TODO 3 `explain`, TODO 4 `validate` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 6 for TODO 1, 7 for TODO 2, 4 for TODO 3 and 7 for TODO 4 (all offline); 2 Layer 2 live tests are skipped offline |
| [`rules_kit.py`](rules_kit.py) | Provided: rule data types, the condition interpreter, the We Do tools (`naive_run`, `activations`, `prove`), candidate parsing |
| [`policy_data.py`](policy_data.py) | Provided: the 12 rules, test households `CASE_A` and `CASE_B`, the 96-case grid, the amendment, `fixed_rules()` |
| [`lab_reports.py`](lab_reports.py) | Provided: the printed tables (`strategy_table`, `contradiction_table`, `amendment_review`, `report`) |
| [`fixtures/amendment_reply.json`](fixtures/amendment_reply.json) | A hand-written example model reply for the amendment, so the offline tests never change. No model produced it |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
