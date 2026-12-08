# Lab 7.5: Voice Turn Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18Tp5MVYqZK5-kLDSvgKeb4DJjMIy8z_j)

**Open the lab in Colab: https://colab.research.google.com/drive/18Tp5MVYqZK5-kLDSvgKeb4DJjMIy8z_j**

The live lab runs there: a hosted notebook with the Harbor County Water Utility scenario, the guided We Do steps (read one call, count errors the naive way, add up the latency, and look for a better guess), a checkpoint, the four TODOs with the full task and a hint ladder, the alignment, boost-sweep and scorecard cells, an optional model step that fills a work order, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** Every call, caller, and system in this lab is made up. The six "recordings" were written by hand: no audio exists and no speech service was called. Do not paste real customer or agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the voice agent on the *Harbor County Water Utility Service Line*, a fictional line where residents report water problems. Callers describe what they see and where, a speech recognizer turns it into text, and an LLM agent fills a work order for a field crew. Last week the agent logged "backlog prevent her" for a caller whose landlord had installed a backflow preventer, and callers complain about the pause before the agent answers. Before the pilot goes county-wide, you measure both problems on six recorded test calls and recommend one configuration:

1. Put what the caller said and what the recognizer wrote into one common form, then count the substitutions, deletions, and insertions that make up the word error rate (WER).
2. Boost domain words in a recognizer's ranked guesses, and see what that does to WER, to missed terms, and to terms that appear when nobody said them.
3. Work out how long a caller waits for the agent's voice, both when the agent waits for the final transcript and when it starts early.
4. Pick a speech configuration for a live line, and name the error that still needs the agent to read something back to the caller.

Estimated time: 70-80 minutes. Status in `lab.md`: `maturity: draft`. No GPU or API key is needed for any graded part. One optional step can use Colab's built-in `google.colab.ai` (free, no key). The setup cell uses a call budget of 20.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed for the graded parts. A "no backend" message from `labkit.doctor()` is fine. `requirements.txt` holds only comments.
3. Open the Files pane, go to `repo/labs/7.5_voice_turn_scorecard/`, edit `starter.py` (TODO 1 `normalize`, TODO 2 `align`, TODO 3 `rescore_nbest`, TODO 4 `turn_latency`), and re-run the try, boost-sweep and scorecard cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 28 tests` and `FAILED (errors=21, skipped=2)`; when finished, `Ran 28 tests` and `OK (skipped=2)`.
5. Layer 2 (optional, not part of success): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Two checks on a real model, at most 12 calls. Without a model they are skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.5_voice_turn_scorecard
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py
```

There is nothing to install: `requirements.txt` holds only comments. To try the optional model step locally, also run `pip install -r ../_kit/requirements.txt` and set up one backend from `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/18Tp5MVYqZK5-kLDSvgKeb4DJjMIy8z_j) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | The four functions you write: TODO 1 `normalize`, TODO 2 `align`, TODO 3 `rescore_nbest`, TODO 4 `turn_latency` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 26 offline Layer 1 tests and 2 optional Layer 2 live tests |
| [`voice_reports.py`](voice_reports.py) | Provided helpers, reports, and the optional model step |
| [`voice_checks.py`](voice_checks.py) | Provided input checks: bad data raises, it is never skipped |
| [`voice_data.py`](voice_data.py) | The six synthetic calls and the lab's constants |
| [`requirements.txt`](requirements.txt) | No third-party dependencies. Standard library only, Python 3.10+ |
