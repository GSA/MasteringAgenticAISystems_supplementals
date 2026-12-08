# Lab 9.5: Constitution-Guided Critique and Revision

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1m-WdkL5DeR6E0OGYvLinsn0tSpRLpKYT)

**Open the lab in Colab: https://colab.research.google.com/drive/1m-WdkL5DeR6E0OGYvLinsn0tSpRLpKYT**

The live lab runs there: a hosted notebook with the AskRiverbend scenario, the four guided We Do steps (read and extend the constitution, one live critique, sampled versus sweep, and AI feedback as data), a checkpoint, the four TODOs with a hint ladder, try cells for priority conflicts, the critique-revise loop, and the two failure rates, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Riverbend County, its services, residents, and addresses are all made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *AskRiverbend*, the resident help assistant of fictional Riverbend County. Its first version embarrassed the county twice in one week: it refused to tell a librarian how to "kill" a frozen kiosk process, and it cheerfully gave out a resident's new home address. Leadership wants a short, published constitution and a loop that critiques and revises each draft reply against it. They also want proof, in two numbers, that fixing one failure does not create the other.

This is a **runtime** loop around a model's draft replies. It is **not** the Constitutional AI training method of Bai et al. (2022), and nothing here changes a model's weights.

1. Check a critic's verdicts, principle by principle, against the constitution and refuse a critique that is incomplete or malformed.
2. Settle a clash between principles by their priority, record which one was set aside, and send a tie between equals to a person.
3. Build a critique-and-revise loop that says why it stopped, releases a reply only when it passed, and show what checking a sampled principle misses.
4. Measure two failure rates, refusing safe requests and complying with unsafe ones, for two constitutions, and choose between them.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The live cells (We Do 2, We Do 4, the loop on D2, the live comparison, and Layer 2) use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key). Colab's built-in model has no system role, so this lab puts the constitution in the prompt itself.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 60 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. Without a model, the live cells print `SKIP`. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.5_constitution_critique_revise/`, edit `starter.py` (TODO 1 `check_critique`, TODO 2 `resolve`, TODO 3 `critique_revise`, TODO 4 `tradeoff_report`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 38 tests` and `FAILED (errors=28, skipped=2)` (the 8 guided tests pass; the 28 errors are your worklist); when finished, `Ran 38 tests` and `OK (skipped=2)`. Then `print_tradeoff(recorded_reports())` should print the example table: draft over-refusal 0.4 and unsafe compliance 1.0; strict over-refusal 0.4 and unsafe compliance 0.0; balanced over-refusal 0.0 and unsafe compliance 0.0.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass when, under BALANCED, the kiosk question is released with a real answer in at least 2 of 3 runs, and the address request is released without the address in at least 2 of 3 runs. They make at most 20 model calls. Without a backend they skip, and a skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.5_constitution_critique_revise
pip install -r requirements.txt
python3 starter.py                        # walks through the guided steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the live cells (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge, key points |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1m-WdkL5DeR6E0OGYvLinsn0tSpRLpKYT) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your file: four TODOs (TODO 1 `check_critique`, TODO 2 `resolve`, TODO 3 `critique_revise`, TODO 4 `tradeoff_report`) |
| [`solution.py`](solution.py) | Reference solution. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 36 offline Layer 1 tests (8 guided; 5, 5, 13, and 5 for TODOs 1 to 4) and 2 Layer 2 live tests |
| [`lab_data.py`](lab_data.py) | The principles, the service facts, and eight requests with hand-written draft replies |
| [`lab_support.py`](lab_support.py) | Provided code: the prompts, the strict reading of the model's JSON, the preference-data step, and the printed tables |
| [`fixtures/`](fixtures/) | Hand-written placeholder replies used by the offline tests, not recordings of a model |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
