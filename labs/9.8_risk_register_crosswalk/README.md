# Lab 9.8: Risk Register Validation and Crosswalk

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1oxj3nrFa9ewlFlvqqYjCnpGy2C6jXAjG)

**Open the lab in Colab: https://colab.research.google.com/drive/1oxj3nrFa9ewlFlvqqYjCnpGy2C6jXAjG**

The live lab runs there: a hosted notebook with the HomeAssist scenario, the five guided We Do steps (meet the system, meet the catalog, read the heat map, see one validation rule, and optionally ask a model for proposals), a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The office, the county, the system, and every reading in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

> **A teaching map, not a compliance tool.** The crosswalk in this lab is a teaching judgement. It is not an official equivalence between the frameworks, coverage on it is not proof of compliance, and nothing here is legal advice. For real work use the primary texts, the licensed ISO standard, and your counsel.

## What you will learn

You are on the risk team for *HomeAssist*, a fictional AI agent at the fictional Lakemont County Housing Assistance Office. It answers public questions, pre-screens rental-assistance applications for caseworkers, and books inspections. The team wants a fourth feature that emails applicants for missing documents and closes applications with no reply in 30 days, and a partner plans to license HomeAssist to a twinned EU city. Before the AI Governance Board votes, you must turn the risk register into evidence: real NIST AI RMF subcategories, owned and measurable mitigations, residual risk from actual readings, and the ISO/IEC 42001 and EU AI Act obligations left uncovered.

1. Check that each risk-register entry names real NIST AI RMF subcategories and has a mitigation that someone owns and can measure.
2. Compute risk before and after controls, counting a control only when a recent reading shows it working.
3. Decide each risk against the limits that governance set, including who may accept a risk and until when.
4. Crosswalk a register to ISO/IEC 42001 and to EU AI Act obligations, and report what is left open.
5. Use your own validator to accept, repair, or reject risks that a model proposes for a new feature.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The proposal, triage, and Layer 2 steps use a model if one is available. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 25 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the proposal, triage, and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.8_risk_register_crosswalk/`, edit `starter.py` (TODO 1 `validate_risk`, TODO 2 `mitigation_status`, TODO 3 `assess_risk`, TODO 4 `crosswalk_coverage`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 34 tests` and `FAILED (errors=28, skipped=2)` (the 4 guided tests pass; the 28 errors are your worklist); when finished, `Ran 34 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Both `TestLive` tests pass (at most 12 model calls): in at least 2 of 3 runs, at least 3 proposals survive your validator and pass an independent check. Without a backend they skip, and a skipped test is not a pass. The lab is complete without this, because Layer 1 tests triage with scripted replies. `labkit.report()` should show 25 calls or fewer.
6. `register_report()` prints `within_appetite` 3, `blocked` 1, `accepted_exception` 1, `action_required` 4; 3 invalid entries with 7 problems; `missing_functions: GOVERN`; and, for the eligibility pre-screen, `nothing points at: EU-11, EU-12, EU-15`.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.8_risk_register_crosswalk
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the proposal, triage, and Layer 2 steps (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1oxj3nrFa9ewlFlvqqYjCnpGy2C6jXAjG) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `validate_risk`, TODO 2 `mitigation_status`, TODO 3 `assess_risk`, TODO 4 `crosswalk_coverage` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 32 offline Layer 1 tests (4 guided, 11 for TODO 1, 5 for TODO 2, 6 for TODO 3, 6 for TODO 4) and 2 Layer 2 live tests |
| [`register_tools.py`](register_tools.py) | Provided helpers: IDs, scales, EU tiers, printing, and model calls |
| [`register_data.py`](register_data.py) | Loads the fictional office's profile, policy, register, readings, and crosswalk |
| [`data/`](data/) | The profile, policy, register, readings, and crosswalk, plus [`CROSSWALK_NOTES.md`](data/CROSSWALK_NOTES.md) (where the crosswalk comes from and what was not verified) |
| [`fixtures/`](fixtures/) | Hand-written sample proposals (`proposals_document_followup.json`) and a scripted repair reply (`repair_reply.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
