# Lab 4.2: Canary Rollout Controller

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1L7HUKS8K_gp5djwapVvXjZuAOPvRB71F)

**Open the lab in Colab: https://colab.research.google.com/drive/1L7HUKS8K_gp5djwapVvXjZuAOPvRB71F**

The live lab runs there: a hosted notebook with the ParkPass Help scenario, the guided We Do steps (meet the traffic, plan the evidence, try the rule as written, and an optional live paired sample), the three TODOs with a hint ladder and a try cell, a window-by-window rollout timeline, the comparison of three rollout policies on three releases, the self-check, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The parks, visitors, prompts, and traffic in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run releases for *ParkPass Help*, a fictional state-parks reservation assistant that handles about 48,000 conversations a day in summer booking season. Three prompt releases are queued: a concise rewrite, a "call the booking tool first" rewrite, and a shortcut that answers without checking the fee table. Each goes out as a canary beside the stable v2.3 prompt. You will build the controller that decides, every 30 minutes, whether a canary rolls back, waits for more evidence, or moves to the next stage. You will:

1. Summarize a stream of conversation records into sample size, success rate, nearest-rank p95 latency, and mean judged quality.
2. Decide ROLLBACK, WAIT, or PASS for a canary against the stable version using latency, success, and quality thresholds, a minimum-sample rule, and a significance test.
3. Drive a staged 5%, 25%, 50% canary rollout on a simulated clock that rolls back, pauses for a human, or promotes, and report its blast radius.
4. Compare naive, operations-only, and gated rollout policies on three releases and choose one using decision time, exposure, and false-rollback rate.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed, and no graded part needs a model. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit). Optionally add `GEMINI_API_KEY` to Colab Secrets. Only the optional live paired sample (8 model calls) and Layer 2 (8 model calls, 16 at most) use a model; the budget is 24 calls.
3. Open the Files pane, go to `repo/labs/4.2_canary_rollout_controller/`, edit `starter.py` (TODO 1 `p95` and `summarize`, TODO 2 `canary_verdict`, TODO 3 `run_rollout`), and re-run the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 23 tests` and `FAILED (errors=18, skipped=1)` (the 5 guided tests pass; the 18 errors are your worklist); when finished, `Ran 23 tests` and `OK (skipped=1)`. Then compare `starter.compare_releases()` with the comparison table in `lab.md` (section "Self-Check").
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Without a model backend the live tests are skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.2_canary_rollout_controller
pip install -r requirements.txt           # installs nothing: standard library only, Python 3.10+
python3 starter.py                        # the We Do output, then the unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded works offline: the traffic is simulated by `rollout_env.py` with a fixed seed, so every run prints the same numbers. Only the optional live paired sample and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); for those, also run `pip install -r ../_kit/requirements.txt` and see `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1L7HUKS8K_gp5djwapVvXjZuAOPvRB71F) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `p95` and `summarize`, TODO 2 `canary_verdict`, TODO 3 `run_rollout` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 5 for TODO 1, 7 for TODO 2, and 6 for TODO 3 (all offline); the Layer 2 live tests are skipped offline |
| [`rollout_env.py`](rollout_env.py) | Provided: the traffic simulator, the three releases, and the three policies (read, do not edit) |
| [`rollout_views.py`](rollout_views.py) | Provided: the printed tables and the optional live paired sample (read, do not edit) |
| [`fixtures/paired_rows.json`](fixtures/paired_rows.json) | Eight hand-written replies that test the scoring code |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+) |
