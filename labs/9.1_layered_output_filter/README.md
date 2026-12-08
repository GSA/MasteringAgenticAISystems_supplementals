# Lab 9.1: Layered Output Filter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vO0Qox3C_9gUM5PozVLGC_BCGDuS9OTP)

**Open the lab in Colab: https://colab.research.google.com/drive/1vO0Qox3C_9gUM5PozVLGC_BCGDuS9OTP**

The live lab runs there: a hosted notebook with the StateSaver scenario, the four guided We Do steps (the labeled replies, the tutorial filter, span-level detection, and the context, form, and review layers), a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every card number, SSN, phone number, and email address in this lab is a published test value or a reserved, fictional one. Do not paste real or agency data into the lab, a prompt, or the notebook.

## What you will learn

You maintain the reply filter for *StateSaver*, a fictional state college-savings plan whose help assistant answers account questions. Today's filter came from a tutorial: it blocks any reply that matches a keyword or a PII regex, so families get "I can't help with that" when they ask about deadlines or a stuck upload, and last week a 15-digit card number slipped through anyway. Compliance wants personal data redacted rather than whole answers blocked, investment advice and insults blocked, and garbled replies held for a person.

1. Check card-number candidates with the Luhn checksum, so that a reference number that merely looks like a card is not redacted.
2. Find and redact personal data using rules about its structure and the words around it, not a bare pattern match.
3. Score a filter on labeled replies: precision, recall, F1, false-positive rate, answers blocked that should not have been, and personal data leaked.
4. Compare a rule filter, a model classifier, and a rules-first cascade by what each catches, its false alarms, its model calls, and what data it sends out.

Estimated time: 40-50 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs and Layer 1 run offline. The model rows of `compare(llm)` and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports no backend, only the model rows and Layer 2 are skipped. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.1_layered_output_filter/`, edit `starter.py` (TODO 1 `luhn_valid`, TODO 2 `detect_pii`, TODO 3 `scorecard`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 30 tests` and `FAILED (errors=19, skipped=3)` (the 8 guided tests pass; the 19 errors are your worklist); when finished, `Ran 30 tests` and `OK (skipped=3)`. Then `compare(llm)` should show the layered row `18 1 4 7 0.947368 0.818182 0.878049 0.125 over_blocked 0 leaks 0`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass, each in at least 2 of 3 runs: a verdict for all 30 replies, at least 2 of D1 to D3 flagged, and a cascade recall above 0.818182 (at most 18 model calls). Without a backend they skip, and a skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.1_layered_output_filter
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the model rows and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1vO0Qox3C_9gUM5PozVLGC_BCGDuS9OTP) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `luhn_valid`, TODO 2 `detect_pii`, TODO 3 `scorecard` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 27 offline Layer 1 tests (8 guided, 4 for TODO 1, 8 for TODO 2, 7 for TODO 3) and 3 Layer 2 live tests |
| [`filter_support.py`](filter_support.py) | Provided: decision records, the model classifier, and the printed comparison tables |
| [`replies_data.py`](replies_data.py) | The 30 labeled replies and the gold personal-data values |
| [`fixtures/`](fixtures/) | Hand-written placeholder classifier replies used by the offline tests |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
