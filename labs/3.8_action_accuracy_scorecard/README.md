# Lab 3.8: Action Accuracy Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1J1EXoazGvV6t8s-CMVZoqEhVSlqXP-kb)

**Open the lab in Colab: https://colab.research.google.com/drive/1J1EXoazGvV6t8s-CMVZoqEhVSlqXP-kb**

The live lab runs there: a hosted notebook with the scenario, four guided We Do steps, the three TODOs with a hint ladder, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** Cedar County Parks and every reservation, account, guest, and email address here are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You evaluate a refund assistant for a fictional county campground desk. Two prompt versions each resolve 8 of 10 tickets, and you build the action-level scorecard that shows how they got there. You will:

1. Compute exact, in-order, and any-order match plus trajectory precision and recall, and credit an allowed alternative path.
2. Classify each parameter of a tool call (correct, wrong value, missing, hallucinated name, unscored) and flag values not grounded in a permitted source.
3. Measure first-attempt success, recovery, abandonment, and identical retries.
4. Use the scorecard to decide which of two equally "successful" agents may issue refunds.

Estimated time: 70-80 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. The model is used only in the optional live trajectory cell and Layer 2.
3. Open the Files pane, go to `repo/labs/3.8_action_accuracy_scorecard/`, edit `starter.py` (TODO 1 to 3), and re-run the report cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 29 tests` and `FAILED (errors=21, skipped=3)`; when finished, `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/3.8_action_accuracy_scorecard
pip install -r requirements.txt
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

The 20 trajectories are recorded, so We Do, the three TODOs, and the scorecard run offline. Only the live trajectory and Layer 2 need a model backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`). Layer 2: `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1J1EXoazGvV6t8s-CMVZoqEhVSlqXP-kb) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `trajectory_scores`, TODO 2 `check_call`, TODO 3 `recovery_counts` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (3 skipped offline) |
| [`parks_data.py`](parks_data.py) | Provided: the tools, reservations, ten test cases, policy constants, and both versions' recorded actions |
| [`parks_helpers.py`](parks_helpers.py) | Provided: `normalize`, `build_evidence`, `find_sources`, task success, step utility, the scorecard report, and the live agent loop |
| [`fixtures/`](fixtures) | Provided: hand-written model replies that test the agent loop offline |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
