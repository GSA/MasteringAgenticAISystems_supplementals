# Lab 9.4: Fairness Audit Card

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ElT1t8gqW5oBVyeH5NgFGRpL9cM1MHmy)

**Open the lab in Colab: https://colab.research.google.com/drive/1ElT1t8gqW5oBVyeH5NgFGRpL9cM1MHmy**

The live lab runs there: a hosted notebook with the Career Bridge scenario, the five guided We Do steps (the data and calibration, one group by hand, why the fairness measures cannot all be equal, and one counterfactual pair), a checkpoint, the five TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every applicant, record, and program in this lab is made up. Do not paste agency or personal data into the lab, a prompt, or the notebook.

## What you will learn

You support *Career Bridge*, a fictional state workforce program that funds a 12-week evening data-skills course. An intake agent scores each application from 5 to 100 for readiness, and caseworkers review every application scored 65 or higher. A community board has asked whether the agent treats applicants fairly across a protected attribute, coded A and B in this synthetic data.

1. Count, for each group, who was advanced and who completed, and turn those counts into the chapter's fairness measures, including the four-fifths screen.
2. Show that a score can mean the same thing for two groups and still treat them very differently once a single cutoff is applied.
3. Find group cutoffs that even out one measure, and say what that costs in review workload, precision, and the other measures.
4. Test a language model by changing one detail about an applicant, and report honestly what so few tries can and cannot show.
5. Write down which measure you chose, why, who reviews the choice, and when.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The five TODOs and Layer 1 run offline. The paired-prompt audit and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 45 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports no backend, only the paired-prompt model calls and Layer 2 are skipped. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.4_fairness_audit_card/`, edit `starter.py` (TODO 1 `group_confusion`, TODO 2 `fairness_metrics`, TODO 3 `thresholds_for_target`, TODO 4 `summarize_counterfactual`, TODO 5 `make_decision`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 29 tests` and `FAILED (errors=21, skipped=2)` (the 6 guided tests pass; the 21 errors are your worklist); when finished, `Ran 29 tests` and `OK (skipped=2)`. Then `starter.compare_policies(records)` should show `single_65` at cutoff 65/65, 860 advanced, DI ratio 0.5806, four-fifths FAIL; `equal_opportunity` at 65/55, 980 advanced, DI ratio 0.8710, PASS; `demographic_parity` at 65/50, 1040 advanced, DI ratio 0.9841, PASS.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits SystemExit, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass: one audit of exactly 20 calls, at least 8 of the 10 pairs readable, and both verdicts `INCONCLUSIVE`. Without a backend they skip, and a skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.4_fairness_audit_card
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the paired-prompt audit and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1ElT1t8gqW5oBVyeH5NgFGRpL9cM1MHmy) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `group_confusion`, TODO 2 `fairness_metrics`, TODO 3 `thresholds_for_target`, TODO 4 `summarize_counterfactual`, TODO 5 `make_decision` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 27 offline Layer 1 tests (6 guided, 4 for TODO 1, 5 for TODO 2, 5 for TODO 3, 5 for TODO 4, 2 for TODO 5) and 2 Layer 2 live tests |
| [`fairness_tools.py`](fairness_tools.py) | Provided: reports, the policy comparison, the paired-prompt runner, and the fairness card |
| [`grant_data.py`](grant_data.py) | The 2,000 synthetic applications (fixed count tables, no randomness) |
| [`audit_pairs.py`](audit_pairs.py) | The paired prompts for the counterfactual audit, including control pairs |
| [fixtures/](fixtures/) | Hand-written placeholder audit used by the offline tests and the analyst path (`recorded_audit.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
