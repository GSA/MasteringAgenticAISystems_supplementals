# Lab 5.1: Chain-of-Thought Mode Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gLoAXwmWmVwiK7XF6FiuStmVXEnmd8A3)

**Open the lab in Colab: https://colab.research.google.com/drive/1gLoAXwmWmVwiK7XF6FiuStmVXEnmd8A3**

The live lab runs there: a hosted notebook with the Harbor Point County permit-desk scenario, the guided We Do steps (prompt anatomy, one question in two modes, and a fluent trace that is wrong), the four TODO functions with the full task, a hint ladder, a TODO-status check, try cells for the three prompts and the answer extractor, the 24-call study and scorecard, an optional smaller-model contrast, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Harbor Point County, its permit desk, and every fee, code, and request in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the staff copilot at the fictional Harbor Point County Permit and Records Desk. Clerks ask it two kinds of questions: quick lookups (which office code, which queue, what fee) and multi-step calculations (fees with surcharges and discounts, business-day deadlines, capped overtime). A vendor demo switched on "show your reasoning" for every question, and the budget office wants to know what that costs and where it actually changes answers. You will:

1. Write three prompts for the same question (answer directly, think step by step, and follow two worked examples), each asking for a clear answer line.
2. Pull the final answer out of a long reply with code that is not fooled by in-between numbers, corrected slips, or formatting.
3. Score each way of prompting, for each kind of question, on accuracy, missing answers, estimated tokens, and time.
4. Pick the cheapest way of prompting that is accurate enough for each kind of question, and explain why a model that already reasons on its own gains less from being asked to.

Estimated time: 45-60 minutes. Status in `lab.md`: `maturity: draft`. The four functions you write, and Layer 1 of the self-check, run offline. The study (24 calls), We Do 2 (2 calls), the optional smaller-model contrast (4 calls), and Layer 2 (16 calls) use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 60). Optionally add `GEMINI_API_KEY` to Colab Secrets. The install step pins `openai==2.30.0`.
3. Open the Files pane, go to `repo/labs/5.1_cot_mode_scorecard/`, edit `starter.py` (TODO 1 `build_prompt`; TODO 2 `extract_answer`; TODO 3 `summarize`; TODO 4 `recommend`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 26 tests` and `FAILED (errors=19, skipped=4)` (the 3 guided tests pass; the 19 errors are your worklist); when finished, `Ran 26 tests` and `OK (skipped=4)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It uses 16 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

`fixtures/recorded_study.json` is a hand-written placeholder, not model output. A scorecard built from it says so on its `Source:` line. Check that line before reading the numbers as a model result.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.1_cot_mode_scorecard
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

`requirements.txt` installs `-r ../_kit/requirements.txt` (`openai==2.30.0`). Without a model backend you can still write and test all four functions; the model steps print `SKIP`. Locally, a model backend is a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1gLoAXwmWmVwiK7XF6FiuStmVXEnmd8A3) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `build_prompt`, TODO 2 `extract_answer`, TODO 3 `summarize`, TODO 4 `recommend` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 3 guided tests, 5 for TODO 1, 7 for TODO 2, 3 for TODO 3 and 4 for TODO 4 (all offline); 4 Layer 2 live tests are skipped offline |
| [`desk_data.py`](desk_data.py) | The eight questions, the train problem, the prompt lines, and the two demonstrations (read, do not edit) |
| [`desk_harness.py`](desk_harness.py) | Calls the model, saves the study, and prints the scorecard (read, do not edit) |
| [`fixtures/recorded_study.json`](fixtures/recorded_study.json) | Hand-written placeholder study, not model output |
| [`fixtures/designed_study.json`](fixtures/designed_study.json) | Hand-written fixture used by the offline tests |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (pins `openai==2.30.0`) |
