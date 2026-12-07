# Lab 5.2: Tree-of-Thought Search Controller

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1TJqZcf4Yhn3zd_t2IR71Sd520eB5ZOSN)

**Open the lab in Colab: https://colab.research.google.com/drive/1TJqZcf4Yhn3zd_t2IR71Sd520eB5ZOSN**

The live lab runs there: a hosted notebook with the Westbrook Office of Digital Services review-board scenario, the guided We Do steps (a thought is one operation, the size of the tree, the greedy replay of the chapter, and meeting the model), the three TODO functions with the full task, a hint ladder, a TODO-status check, a try cell that replays the chapter with your searches, the offline comparison of eight search settings, the live ToT-against-a-single-call cell, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The agency, the vendor, and the situation in this lab are made up, and the puzzles are number games. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You sit on the AI review board of the fictional Office of Digital Services, State of Westbrook. A vendor wants to switch on a "deep reasoning mode" (Tree-of-Thought) for every request the agency's assistant handles. Before anyone signs, the board wants evidence on a task whose answers can be checked exactly: the Game of 24. You will:

1. Write a breadth-first Tree-of-Thought search that keeps the best few states at each step, merges repeats, stops at a call budget, and reproduces the chapter's worked example call by call.
2. Write a depth-first search that follows the most promising state, backs up from dead ends, and shows what a stricter or looser pruning threshold costs.
3. Measure how often a state rater is wrong: how many good branches it throws away, and how many dead ends it keeps.
4. Compare search settings and a single model call by puzzles solved and calls spent, and recommend a setting with a call budget.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. The three functions you write, We Do steps 1 to 3, the offline comparison, and Layer 1 of the self-check run offline. We Do 4 (5 calls), the live comparison (up to 16 calls), and Layer 2 (at most 15 calls) use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 40). Optionally add `GEMINI_API_KEY` to Colab Secrets. `requirements.txt` installs `-r ../_kit/requirements.txt` (pins `openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/5.2_tot_search_controller/`, edit `starter.py` (TODO 1 `bfs_search`; TODO 2 `dfs_search`; TODO 3 `calibration_report`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 26 tests` and `FAILED (errors=15, skipped=3)` (the 8 guided tests pass; the 15 errors are your worklist); when finished, `Ran 26 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 15 model calls and does not require the search to find a solution. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

The files in `fixtures/` are hand-written example replies used by the tests, not recordings of a model.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.2_tot_search_controller
pip install -r requirements.txt
python3 starter.py                        # We Do steps, TODO status, comparison; up to 21 live calls if a model is found
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Without a model backend you can still write and test all three functions; the model steps print `SKIP`. Locally, a model backend is a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1TJqZcf4Yhn3zd_t2IR71Sd520eB5ZOSN) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `bfs_search`, TODO 2 `dfs_search`, TODO 3 `calibration_report` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 8 guided tests, 6 for TODO 1, 5 for TODO 2 and 4 for TODO 3 (all offline); 3 Layer 2 live tests are skipped offline |
| [`game24.py`](game24.py) | The rules, an exact solver, the puzzles, and two rule-based raters (provided) |
| [`tot_parts.py`](tot_parts.py) | Proposers, evaluators, the call meter, and a finished greedy search (provided) |
| [`tot_demo.py`](tot_demo.py) | The We Do steps, live cells, and the comparison table (provided) |
| [`fixtures/propose_reply.json`](fixtures/propose_reply.json) | Hand-written placeholder proposer reply |
| [`fixtures/single_pass_reply.json`](fixtures/single_pass_reply.json) | Hand-written placeholder single-pass reply |
| [`fixtures/value_replies.json`](fixtures/value_replies.json) | Hand-written placeholder rating replies |
| [`fixtures/vote_reply.json`](fixtures/vote_reply.json) | Hand-written placeholder vote reply |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (pins `openai==2.30.0`) |
