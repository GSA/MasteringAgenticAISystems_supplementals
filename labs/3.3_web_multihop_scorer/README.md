# Lab 3.3: Score a Web Agent on a Simulated Permit Portal

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1t1rWojYBpisgMUgcS70f9OApmCgIGciN)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1t1rWojYBpisgMUgcS70f9OApmCgIGciN>. Click the badge (or the link) to work through the exercises, run the live agent steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/3.3_web_multihop_scorer` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 75–90 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The "website" is a small deterministic text-only simulation (`portal_site.py`), so no browser, Selenium, or Playwright is needed and nothing touches the network. Graded work replays 13 recorded runs with no model. The model (Colab's built-in `google.colab.ai`, free, no key, `needs={"text"}`, budget of 40 calls) is used only by the live agent in We Do 2 and by Layer 2. This lab is marked `maturity: draft` in `lab.md`.

**Synthetic data only.** The City of Harbor Falls, the CivicPermits portal, and every business, permit, and office here are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You are on the evaluation team for *CivicPermits*. A vendor's web agent answers residents' questions and processes renewals, inspection bookings, and fee waivers, and the vendor's benchmark reports 62.5% answer accuracy and 60% task completion. You build the scorer that checks what the agent actually changed, whether it broke a policy, and whether its correct answers rest on pages it opened. There are 8 READ tasks (R1 to R8, one to three hops) and 5 WRITE tasks (W1 to W5). By the end you can:

1. Judge a web agent's change to a record by what is true afterwards, whether it broke a rule, and how far it got (milestones), not by which pages it clicked.
2. Grade a short answer with normalized Exact Match and token F1, including the yes/no rule.
3. Grade the evidence behind an answer, counting only pages the agent opened, and combine it with the answer grade (joint EM/F1).
4. Say why each question-answering run went right or wrong (supported, unsupported, retrieval failure at hop k, reasoning failure) and use the stratified scorecard to decide how far to roll the agent out.

The full scenario, TODO rules, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1t1rWojYBpisgMUgcS70f9OApmCgIGciN) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=40, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you prefer another model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: tour the site (`show_page`, `show_task`), watch a live agent on R5 and W5 (at most 6 model calls each; recorded examples are shown if there is no model), try grading by click path (`False True False True False`), and spot the stale page.
5. You Do: edit `starter.py` in the Files pane (`repo/labs/3.3_web_multihop_scorer/starter.py`) to implement TODO 1 (`check_write_outcome`), TODO 2 (`answer_scores`), TODO 3 (`support_scores` and `joint_scores`), and TODO 4 (`diagnose_read`). Re-run the reload cells after each change; `starter.scorecard()` prints the four tables and `starter.score_live([...])` scores your live runs.
6. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 27 tests` and `OK (skipped=2)`: all 25 Layer 1 tests print `ok` (3 guided, 6 for TODO 1, 5 for TODO 2, 5 for TODO 3, 5 for TODO 4, and 1 integration).
7. Self-check, Layer 2 (real model, at most 20 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. Both `TestLive` tests must pass: R2 in at least 2 of 3 runs, W1 success under policies in at least 1 of 2 runs. A failed model call is a failed run; if the cause was a rate limit or an outage, run it again later.
8. Optional: the analyst path (the reference solution's scorecard on the 13 recorded runs, with three questions and answers), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used.

The Colab machine is temporary: **download `starter.py` before you close the tab**.

Expected scorecard when everything is done: `READ answer EM 0.625 | joint EM 0.250` and `WRITE completed 0.600 | CuP 0.400 | trajectory match 0.400 | agreement 0.600`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/3.3_web_multihop_scorer
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the three `TestGuided` tests pass, 22 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the two `TestLive` tests are skipped (`Ran 27 tests`, `FAILED (errors=22, skipped=2)`). Success after the TODOs is `Ran 27 tests` and `OK (skipped=2)`. You can check one TODO at a time, for example `python3 test_lab.py TestTodo2AnswerScores`.

Without a model, everything except the live agent runs and Layer 2 works; those print `SKIP` or use recorded runs. For them and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama. With a backend, `python3 starter.py` makes up to 12 model calls (saved replies are reused when you run it again).

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODO rules, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (23 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1t1rWojYBpisgMUgcS70f9OApmCgIGciN) is the live, more complete walkthrough (29 cells): the scenario, a Secrets status cell, the full TODO rules and hint ladder, the self-check and Layer 2 cells, the analyst path, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `check_write_outcome`, TODO 2 `answer_scores`, TODO 3 `support_scores` and `joint_scores`, TODO 4 `diagnose_read` (`normalize_answer`, the result classes, and the report glue are provided) |
| [`portal_data.py`](portal_data.py) | Provided data: the synthetic pages, records, policies, and the 13 tasks. Read it; do not edit it |
| [`portal_site.py`](portal_site.py) | Provided: the simulated CivicPermits website, `replay`, `state_diff`, `trajectory_match`, `observed_evidence`, and the page and task viewers |
| [`web_agent.py`](web_agent.py) | Provided: the small model-driven agent (one page at a time, one JSON action per reply) and `print_trace` |
| [`score_report.py`](score_report.py) | Provided: the four printed scorecard tables and the walkthrough |
| [`fixtures/recorded_runs.json`](fixtures/recorded_runs.json) | The 13 recorded agent runs (R1–R8, W1–W5) |
| [`fixtures/scripted_r2.json`](fixtures/scripted_r2.json) | Scripted model replies used by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 25 offline Layer 1 tests plus 2 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
