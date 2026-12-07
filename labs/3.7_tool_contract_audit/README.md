# Lab 3.7: Tool Contract Audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1LqudBRAOkOdBEoGTCUzli-fCkRIg8n7H)

**Open the lab in Colab: https://colab.research.google.com/drive/1LqudBRAOkOdBEoGTCUzli-fCkRIg8n7H**

The live lab runs there: a hosted notebook with the scenario, the four guided We Do steps (including one live model proposal), the three TODOs with a hint ladder, the self-check, the documentation ablation, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** ClaimLine, the Northwest Benefits Exchange, and every claim, payment, email address, and phone number here are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support *ClaimLine*, the assistant of a fictional benefits exchange, whose reviewer marked 26 of 93 tool calls as wrong even though schema validation was in place. You will:

1. Lint a tool catalog for missing pieces, look-alike descriptions, and drifting parameter names.
2. Write the checks a schema cannot make (grounding, precondition, duplicate non-idempotent call) and compare how many bad calls each layer catches.
3. Join audit-log findings with catalog gaps into a ranked documentation backlog that separates confirmed gaps from items to investigate.
4. Run a documentation ablation (shipped versus fixed catalog) on a live model and judge how far to trust the difference.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. The model is used in We Do 4, the ablation, and Layer 2.
3. Open the Files pane, go to `repo/labs/3.7_tool_contract_audit/`, edit `starter.py` (TODO 1 to 3), and re-run the report cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 24 tests` and `FAILED (errors=18, skipped=2)`; when finished, `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/3.7_tool_contract_audit
pip install -r requirements.txt
python3 starter.py                        # optional: runs the audit once your TODOs are done
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

We Do 4, the ablation, and Layer 2 need one model backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`). Without one they print a `SKIP` line and everything else still works. Layer 2: `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1LqudBRAOkOdBEoGTCUzli-fCkRIg8n7H) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `lint_tool`, TODO 2 `semantic_check`, TODO 3 `doc_backlog` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (2 skipped offline) |
| [`audit_tools.py`](audit_tools.py) | Provided: schema check, catalog lint helpers, audit log runner, printers, and the ablation |
| [`claimline_data.py`](claimline_data.py) | Provided: the fictional ClaimLine tool catalogs (v1 and v2), contract, and the 93-call reviewed log |
| [`fixtures/`](fixtures) | Provided: `ablation_scripted.json`, `lint_v1.json`, `log_findings.json` (saved data used by the offline tests) |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
