# Lab 5.3: Self-Consistency Voter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10R71ga_-ZTetGP05DoTzTQQJ0Uc6gdOp)

**Open the lab in Colab: https://colab.research.google.com/drive/10R71ga_-ZTetGP05DoTzTQQJ0Uc6gdOp**

The live lab runs there: a hosted notebook with the Riverbend County BenefitCalc scenario, the guided We Do steps (load the sample bank, read ten chains, the last-number shortcut, what k samples cost, and optional live sampling), the four TODO functions with the full task, a hint ladder, a TODO-status check, your report tables, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Riverbend County, BenefitCalc, and every question and amount in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *BenefitCalc*, a fictional assistant that answers caseworkers' calculation questions for the Riverbend County benefits office. Before go-live, the team recorded ten sampled reasoning chains for each of 40 test questions with known answers. Leadership wants three decisions: how many samples to pay for, whether to weight votes by reasoning quality, and which answers may reach residents without a caseworker's review. You will:

1. Extract and normalize the final answer from a sampled reasoning chain, abstaining when the chain gives no answer.
2. Aggregate sampled answers by majority and quality-weighted vote, reporting the vote share as confidence and flagging ties.
3. Implement adaptive sampling that stops when the first samples agree or when more samples cannot change the winner, and measure the samples saved.
4. Route answers by agreement (answer, answer with review, escalate) and identify where high agreement hides a systematic error.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`. The four functions you write, We Do steps 1 to 3, the report, and Layer 1 of the self-check run offline. We Do step 4 (10 model calls) and Layer 2 (at most 20 model calls) are optional and use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed for any graded part. The setup cell looks for a model that can set a temperature. On a fresh free Colab, `labkit.doctor()` reports that none fits, and the next cell connects to Colab's built-in `google.colab.ai` (`colab_ai`, free, no key) for the optional live cells. That is expected. Plain Colab cannot set a temperature, so those cells use prompt ensembling (five instruction variants), which is **not** temperature sampling. Optionally add a free `GEMINI_API_KEY` to Colab Secrets before the setup cell, or use Ollama locally, for true temperature sampling. `requirements.txt` installs nothing: the lab is Python 3.10+ standard library only.
3. Open the Files pane, go to `repo/labs/5.3_self_consistency_voter/`, edit `starter.py` (TODO 1 `extract_answer`; TODO 2 `vote`; TODO 3 `adaptive_vote`; TODO 4 `route`), and re-run the try cell and the report cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 32 tests` and `FAILED (errors=22, skipped=4)` (the 6 guided tests pass; the 22 errors are your worklist); when finished, `Ran 32 tests` and `OK (skipped=4)`.
5. Layer 2 (live, optional, not graded): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 20 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.3_self_consistency_voter
python3 starter.py                        # We Do steps 1 to 3, then your report (TODOs are listed)
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Nothing needs to be installed for the graded part. For the optional live cells on a local key or Ollama, also run `pip install -r ../_kit/requirements.txt`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/10R71ga_-ZTetGP05DoTzTQQJ0Uc6gdOp) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `extract_answer`, TODO 2 `vote`, TODO 3 `adaptive_vote`, TODO 4 `route` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 6 guided tests, 6 for TODO 1, 6 for TODO 2, 6 for TODO 3 and 4 for TODO 4 (all offline); 4 Layer 2 live tests are skipped offline |
| [`sample_bank.py`](sample_bank.py) | The 40 fictional questions and ten recorded chains each (provided) |
| [`voter_tools.py`](voter_tools.py) | Result types, the We Do helpers, and the report (provided) |
| [`live_sc.py`](live_sc.py) | Optional live sampling, in temperature mode or prompt-ensemble mode (provided) |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
