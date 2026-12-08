# Lab 6.5: RAG Readiness Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Ma3wRk-7eapUlUAe0pJ_VlEPVzCKa_VS)

**Open the lab in Colab: https://colab.research.google.com/drive/1Ma3wRk-7eapUlUAe0pJ_VlEPVzCKa_VS**

The live lab runs there: a hosted notebook with the GrantDesk scenario, the four guided We Do steps (run the pipeline live, read the week 5 log, compare cache keys, and see claims with no numbers), a checkpoint, the three TODOs with the full task and a hint ladder, the weekly review of week 1 against week 5, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** The grant program, its handbook, forms, help line, applicants and every log line in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run *GrantDesk*, the question-answering assistant for the fictional Harbor State Small Business Resilience Grant. In week 5, dashboards show green on latency, cost, and errors, yet help-line complaints doubled: applicants were told the old $25,000 cap and the old form for the 2027 cycle. You score the service on four production dimensions and trace each failure to the retrieval layer or the generation layer:

1. Check every factual claim in an answer for a citation to a retrieved section that really contains its numbers and form codes.
2. Read a query log and say, for each failed query, whether retrieval or generation let the applicant down.
3. Turn a query log into a scorecard with four dimensions (performance, quality, cost and reliability) and decide whether the next release may ship.
4. Show how the choice of cache key changes cost per query, and where a model must act as a judge because an exact check cannot.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`. The three TODOs, the two exported logs, the cache comparison and Layer 1 run offline. The live steps (We Do 1, We Do 4, the live part of `weekly_review`, and Layer 2) use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab, including `fixtures/`) and checks that the lab files and fixture files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the live steps are skipped. `requirements.txt` points at `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/6.5_rag_readiness_scorecard/`, edit `starter.py` (TODO 1 `check_citations`; TODO 2 `attribute_failure`; TODO 3 `readiness_scorecard`), and re-run the weekly-review cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=17, skipped=2)` (the 6 guided tests pass; the 17 errors are your worklist); when finished, `Ran 25 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 17 model calls. The two `TestLive` tests pass when at least 4 of the live answers to Q01, Q02, Q03, Q07 and Q08 are labeled `"ok"`, and the judge agrees with at least 5 of the 6 hand-labeled claims. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/6.5_rag_readiness_scorecard
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1Ma3wRk-7eapUlUAe0pJ_VlEPVzCKa_VS) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the three TODO functions (`check_citations`, `attribute_failure`, `readiness_scorecard`) and the provided `weekly_review` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 6 guided tests, 5 for TODO 1, 6 for TODO 2 and 6 for TODO 3 (all offline); 2 Layer 2 live tests are skipped offline |
| [`rag_env.py`](rag_env.py) | Provided: the handbook, the golden set, the readiness limits (`SLO`), the exported logs, and helpers |
| [`rag_pipeline.py`](rag_pipeline.py) | Provided: retrieval, answering, caching, the judge, and the printers for the We Do steps and the scorecard |
| [`make_fixtures.py`](make_fixtures.py) | Regenerates the exported logs. You do not need to run it |
| [`fixtures/`](fixtures/) | `traces_week1.jsonl` and `traces_week5.jsonl` (20 queries each) and `live_q03_reply.json` |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's `openai==2.30.0` pin) |
