# Lab 3.5: Few-Shot Prompt Optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1yf7y3HI0vKv87Zjk2ZKbZBKEHGpGZpZV)

**Open the lab in Colab: https://colab.research.google.com/drive/1yf7y3HI0vKv87Zjk2ZKbZBKEHGpGZpZV**

The live lab runs there: a hosted notebook with the scenario, the guided We Do steps, the three TODOs with a hint ladder, the self-check, an analyst path, a marked reference solution, and the optional live study on a real model.

> **Synthetic data only.** The Harbor County Benefits Contact Center, its residents, the messages, and the logs are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You maintain the message router of a fictional benefits contact center. It sends each resident message to one of four queues (BILLING, TECH, ACCOUNT, ESCALATE) and keeps missing two unwritten house rules (hearings, terminations and near deadlines go to ESCALATE; login and verification-code problems go to ACCOUNT). You will build the optimizer that decides with evidence:

1. Curate a demonstration pool from 33 logged decisions by objective outcome, not ratings, record a reason for every rejected record, and export the pool as SFT records.
2. Select examples similar to each new message with a per-label cap and the closest match last.
3. Search prompt configurations on a dev set only, break ties on prompt tokens, evaluate the test set once, and flag dev-set optimism.
4. Compare zero-shot, one clarifying sentence, fixed few-shot, and similar few-shot on a real model, and decide what to ship and whether fine-tuning is warranted.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo, so re-running it is safe.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit); `labkit.doctor()` should report it. Optionally add `GEMINI_API_KEY` to Colab Secrets. One pass makes about 55 model calls, capped at 60 in the notebook cells.
3. Open the Files pane, go to `repo/labs/3.5_fewshot_prompt_optimizer/`, edit `starter.py` (TODO 1 to 3), and re-run the report cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 25 tests` and `FAILED (errors=16, skipped=3)`; when finished, `OK (skipped=3)`.
5. Layer 2 (live, 14 model calls): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`).
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally

You need Python 3.10+. Work from this repository checkout so `labs/_kit` exists (`requirements.txt` pulls in `../_kit/requirements.txt`):

```bash
cd labs/3.5_fewshot_prompt_optimizer
pip install -r requirements.txt
python3 starter.py                        # shows the data and the simulation, lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

The model cells and Layer 2 need one backend (a free `GEMINI_API_KEY`, or Ollama; run `bash labs/_kit/setup.sh` and see `labs/_kit/README.md`). Without one, they print a `SKIP` line and everything else still works. Layer 2 offline: `python3 test_lab.py --live` with a backend.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1yf7y3HI0vKv87Zjk2ZKbZBKEHGpGZpZV) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `curate_pool`, TODO 2 `select_demos`, TODO 3 `optimize` |
| [`router_data.py`](router_data.py) | Provided: the queues, the dev and test messages, and the logged decisions |
| [`router_tools.py`](router_tools.py) | Provided: prompt layout, label parser, BM25 scoring, simulation |
| [`router_reports.py`](router_reports.py) | Provided: the printed tables |
| [`fixtures/zero_shot_dev.json`](fixtures/zero_shot_dev.json) | Provided: a saved set of zero-shot dev replies |
| [`test_lab.py`](test_lab.py) | Self-check: Layer 1 offline tests plus Layer 2 live tests (3 skipped offline) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | Includes `../_kit/requirements.txt` (labkit) |
| `.gitignore` | Ignores the files the lab writes (`sft_router*.jsonl`, `zero_shot_dev.json`) |
