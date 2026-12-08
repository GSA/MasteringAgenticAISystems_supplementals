# Lab 5.10: Expected-Utility Triage

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18LMndHVcnxGdKynuQkn6plAEnk7lk2Ur)

**Open the lab in Colab: https://colab.research.google.com/drive/18LMndHVcnxGdKynuQkn6plAEnk7lk2Ur**

The live lab runs there: a hosted notebook with the GrantDesk scenario, the guided We Do steps (the chapter's portfolios, the triage problem, and the document-check update), a checkpoint, the three TODOs with the full task, a hint ladder, a TODO-status check, the decision-region and triage reports, an optional calibration cell that compares model-written probabilities with audit rates, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Every application, cost, and audit rate in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the intake agent for *GrantDesk*, a fictional county program that pays $3,000 recovery grants to small businesses after a flood. For each application the agent may auto-approve, ask for more documents, or escalate to a caseworker. Today it auto-approves anything rated 0.80 or higher. You will:

1. Encode a risk-averse, risk-neutral, or risk-seeking attitude as a utility function over dollar outcomes, and convert expected utility back to a certainty equivalent in dollars.
2. Compute the expected utility of approving, escalating, and asking for documents first, where the document check updates the probability before the follow-up choice.
3. Choose the maximum-expected-utility action with a conservative tie-break and show what it saves against a fixed 0.80 auto-approve threshold.
4. Test whether each decision survives a plus-or-minus 0.03 error in the probability, fall back to the safer action when it does not, and compare model-estimated probabilities with reference rates.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The six TODO functions, the We Do steps, the reports, and Layer 1 of the self-check run offline. The optional calibration cell (8 calls, 16 at most) and Layer 2 (at most 20 calls) use a model; without one, those cells say SKIP and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed for any graded part. The setup cell connects to a text model with a budget of 40 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the optional calibration cell and Layer 2 are skipped. This lab's `requirements.txt` installs nothing (standard library only). A free `GEMINI_API_KEY` in Colab Secrets is only an optional alternative backend.
3. Open the Files pane, go to `repo/labs/5.10_expected_utility_triage/`, edit `starter.py` (TODO 1 `utility` and `certainty_equivalent`; TODO 2 `follow_up` and `evaluate_actions`; TODO 3 `pick` and `sensitivity`), and re-run the TODO-status cell and the reports cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=18, skipped=3)` (the 4 guided tests pass; the 18 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 20 model calls. It is informative only and does not count toward success. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.10_expected_utility_triage
python3 starter.py                        # We Do walkthrough, TODO status, then the reports
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Python 3.10+ is all the graded part needs; there is nothing to install. To try the optional model estimates locally, also run `pip install -r ../_kit/requirements.txt` and set up one backend as described in `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/18LMndHVcnxGdKynuQkn6plAEnk7lk2Ur) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `utility` and `certainty_equivalent`, TODO 2 `follow_up` and `evaluate_actions`, TODO 3 `pick` and `sensitivity`; plus the provided building blocks and reports |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 4 guided tests, 5 for TODO 1, 5 for TODO 2 and 8 for TODO 3 (all offline); 3 Layer 2 live tests are skipped offline |
| [`grant_data.py`](grant_data.py) | The eight applications, costs, document-check rates, and the three risk profiles (read only) |
| [`fixtures/estimates_scripted.json`](fixtures/estimates_scripted.json) | Hand-written test replies, one per case, for the scripted calibration check |
| [`fixtures/estimate_reply_recorded.json`](fixtures/estimate_reply_recorded.json) | A hand-written placeholder reply for G-104, not recorded from a model |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
