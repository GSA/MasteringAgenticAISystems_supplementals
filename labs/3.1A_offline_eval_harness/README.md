# Lab 3.1A: Offline Evaluation Harness with a Baseline Gate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bxMnCOH3NI1FDHHor0NJTWKQ1hBIY1yd)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1bxMnCOH3NI1FDHHor0NJTWKQ1hBIY1yd>. Click the badge (or the link) to work through the exercises, run the live model steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/3.1A_offline_eval_harness` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 50–60 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The graded work needs no model: three recorded agent versions replay on a fake clock. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with `needs={"text"}` and a budget of 30 calls, used only by the optional live run (8 calls) and the Layer 2 checks (at most 14 calls). This lab is marked `maturity: draft` in `lab.md`.

**Synthetic data only.** Alder Bay, its services, its fees, and its residents' questions are all made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support the services desk assistant for *Alder Bay*, a fictional city. Residents ask it about office hours, fees, pickup schedules, and permits, and it must hand complaints, emergencies, and legal questions to staff. Two candidate changes are waiting: v2, a cheaper and faster model, and v3, a new tool configuration. Instead of eyeballing a few answers, you build the offline evaluation that decides. By the end you can:

1. Validate an evaluation dataset and explain why checking expected facts beats string similarity for grading agent answers.
2. Implement a harness that runs an agent over every case, times it with an injectable clock, survives crashes, and labels each case with an outcome (`pass`, `wrong_answer`, `wrong_action`, `timeout`, `crash`, `invalid_output`).
3. Compute task success rate (TSR), error rate, nearest-rank P50/P95/P99 latency, cost per success, and TSR by difficulty.
4. Implement a baseline gate that returns `APPROVE`, `BLOCK`, or `HUMAN_REVIEW` and refuses to compare runs on different datasets.

The versions you evaluate are recorded runs (`desk_data.py`) on 50 labelled questions, with v1 as the production baseline. The full scenario, TODO rules, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1bxMnCOH3NI1FDHHor0NJTWKQ1hBIY1yd) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=30, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you prefer another model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: validate the dataset (no problems in `data/eval_cases.json`, four in `data/eval_cases_broken.json`), compare three graders (`starter.scoring_demo()`: the fuzzy rule accepts a wrong weekday at 0.973 and rejects a correct paraphrase at 0.718), watch a naive loop die after 29 of 50 cases on v3, and read the gate thresholds and their units. Then edit `starter.py` in the Files pane (`repo/labs/3.1A_offline_eval_harness/starter.py`) to implement TODO 1 (`run_suite`), TODO 2 (`compute_metrics`), and TODO 3 (`gate`). Each TODO has its own offline test cell, and `starter.report()` prints the comparison table and both gate verdicts. An optional cell runs your harness on 8 cases with the live model (8 calls). The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 25 tests` and `OK (skipped=3)`: all 22 Layer 1 tests print `ok` (4 guided, 7 for TODO 1, 5 for TODO 2, 6 for TODO 3).
6. Self-check, Layer 2 (real model, at most 14 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The three `TestLive` tests must pass; a skipped test is not a pass in Colab. A failed or empty model call fails the check; if the cause was a rate limit or an outage, run it again later.
7. Optional: the analyst path (the reference solution's `report()` on the three recorded versions, no model calls, and three questions with answers), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used.

Expected results when the TODOs are done: v1 `TSR 90.0%`, `errors 2.0%`, `P95 2500`; `Gate v2 vs v1: HUMAN_REVIEW` (`TSR -4.0 pts`, `P95 latency -38.0%`, `cost -60.0%`); `Gate v3 vs v1: BLOCK` (`error rate 12.0% exceeds the 5.0% limit`).

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/3.1A_offline_eval_harness
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 18 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the three `TestLive` tests are skipped (`Ran 25 tests`, `FAILED (errors=18, skipped=3)`). Success after the TODOs is `Ran 25 tests` and `OK (skipped=3)`. You can check one TODO at a time, for example `python3 test_lab.py TestTodo2Metrics`.

Without a model, everything except the live run and Layer 2 works; those print `SKIP`. For them and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama. With a backend and a finished TODO 1, `python3 starter.py` makes 8 model calls.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODO rules, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (23 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1bxMnCOH3NI1FDHHor0NJTWKQ1hBIY1yd) is the live, more complete walkthrough (41 cells): the scenario and file table, a Secrets status cell, expected output for each We Do step, a checkpoint test run, the full TODO rules and hint ladder, per-TODO offline test cells, the expected report, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `run_suite`, TODO 2 `compute_metrics`, TODO 3 `gate` (loaders, graders, `naive_run`, `evaluate`, `report`, the McNemar test, and the live helpers are provided) |
| [`desk_data.py`](desk_data.py) | Provided data: the recorded runs of v1, v2, and v3, the fake clock, the replay agent, and the fact sheet and prompt for the live agent. Read it; do not edit it |
| [`data/eval_cases.json`](data/eval_cases.json) | The 50 labelled cases (question, intent, difficulty, reference answer, expected action, facts, and forbidden phrases) |
| [`data/eval_cases_broken.json`](data/eval_cases_broken.json) | A dataset broken on purpose: validation reports four problems |
| [`test_lab.py`](test_lab.py) | Self-check: 22 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
