# Lab 5.13: Hybrid Refund Arbiter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JjxmfKD2ZZEvbm1tlSIjtrnMUQSmccpI)

**Open the lab in Colab: https://colab.research.google.com/drive/1JjxmfKD2ZZEvbm1tlSIjtrnMUQSmccpI**

The live lab runs there: a hosted notebook with the PermitPoint fee-refund desk scenario, the four guided We Do steps (meet the three components, let the scorer decide alone, ask the case reader, chain rules and scorer into a pipeline), a checkpoint, the three TODOs with the full task, a hint ladder, a cell that decides four requests with your arbiter and shows its trace, the comparison of the five designs with the veto audit and the confidence-band sweep, an optional live-model cell, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Every applicant, request, rule, and decision in this lab is made up. The scorer's probabilities and the recorded model replies in `fixtures/llm_replies.json` were written by hand; no model produced them. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are on the operations team for *PermitPoint*, a fictional city permit portal. Its fee-refund desk has three decision components: the refund rulebook, a scorer trained on 2023 decisions, and an LLM case reader. Used alone, the scorer and the LLM approve refunds the rulebook forbids, and the rulebook alone sends 36 of 60 weekly requests to two overworked reviewers. You will build one hybrid design with zero rulebook violations, a stated basis for every decision, and a cost leadership can defend:

1. Convert an LLM component's free-text verdict into a typed signal that keeps its confidence and lean, treating malformed output as uncertainty instead of crashing.
2. Implement an arbiter that applies rule vetoes first, trusts the scorer only in its confident band, calls the LLM only for uncertain cases, and escalates on low confidence, malformed output, or disagreement, with a trace for every decision.
3. Score rules-only, scorer-only, LLM-only, pipeline, and hybrid policies on accuracy, escalations, rule violations, LLM calls, cost, and auditable share.
4. Use the comparison, the veto audit, and a confidence-band sweep to recommend an architecture and name the rule that needs maintenance.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. All three TODOs, the We Do steps, the reports, and Layer 1 of the self-check run offline. We Do 3 (2 calls), the optional live cell (about 16 calls) and Layer 2 (at most 8 calls) use a model; without one, those steps use the recorded replies or say `SKIP`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/5.13_hybrid_refund_arbiter/`, edit `starter.py` (TODO 1 `read_llm_verdict`; TODO 2 `arbitrate`; TODO 3 `scorecard`), and re-run the four-requests cell and the reports cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 29 tests` and `FAILED (errors=22, skipped=4)` (the 3 guided tests pass; the 22 errors are your worklist); when finished, `Ran 29 tests` and `OK (skipped=4)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 8 model calls, and the four `TestLive` tests pass or are skipped because there is no model. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.13_hybrid_refund_arbiter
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
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1JjxmfKD2ZZEvbm1tlSIjtrnMUQSmccpI) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `read_llm_verdict`, TODO 2 `arbitrate`, TODO 3 `scorecard`; also the provided `llm_only` baseline, `run_policy`, `compare`, `veto_audit`, `sweep` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 3 guided tests, 7 for TODO 1, 10 for TODO 2 and 5 for TODO 3 (all offline); 4 Layer 2 live tests are skipped offline |
| [`desk.py`](desk.py) | Provided: the `Signal` and `Decision` record types, the baselines that need no TODO, the model-call wrappers, and the printing helpers |
| [`refund_data.py`](refund_data.py) | Provided: the 60 requests with reviewer decisions, the rulebook, the scorer's probabilities, the cost card, `CONFIG` |
| [`fixtures/llm_replies.json`](fixtures/llm_replies.json) | Hand-written recorded replies, one per request, so the offline parts never change. No model produced them |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
