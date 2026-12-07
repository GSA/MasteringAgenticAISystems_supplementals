# Lab 5.4: An HTN Planner That Checks and Repairs Plans

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/175H2QGSk5dhY-59BFDGRJK0ARSZAIp9s)

**Open the lab in Colab: https://colab.research.google.com/drive/175H2QGSk5dhY-59BFDGRJK0ARSZAIp9s**

The live lab runs there: a hosted notebook with the Riverbend Regional Services Agency training-summit scenario, the guided We Do steps (the operators and method library, the size of the search, one plan scheduled two ways, the caterer cancelling, and asking a model for a plan), the three TODO functions with the full task, a hint ladder, a TODO-status check, a try cell that prints your planner's trace, the repair demo and the checker's verdict on four hand-written example replies, the optional live proposal check, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The agency, venues, and prices in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support the events copilot at the fictional Riverbend Regional Services Agency, which is planning its 2027 caseworker training summit (140 attendees, $4,500 budget). Leadership wants every plan, whoever proposes it, checked against the agency's approved playbook before money is committed, and failures repaired at the smallest scope that works. You will:

1. Break a goal into steps with a playbook of methods, and back up to try another method when a later step turns out to be impossible.
2. Check a proposed plan, whoever wrote it, against what the agent can do, the playbook, each step's preconditions, a budget that all steps share, and the goal, and report every problem with a code.
3. When a step fails, rebuild only the smallest part of the plan that makes the rest work again, and move up a level only when you have to.
4. Compare plans by how large the search is, how long the work takes, and how much finished work survives a failure, then choose a repair policy.

Estimated time: 65-80 minutes. Status in `lab.md`: `maturity: draft`. The three functions you write, We Do steps 1 to 4, the repair demo, the fixture comparison, and Layer 1 of the self-check run offline. We Do step 5 (1 call), the live proposal comparison (4 calls), and Layer 2 (6 calls) use a model.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 20). Optionally add a free `GEMINI_API_KEY` to Colab Secrets. `requirements.txt` installs `-r ../_kit/requirements.txt` (pins `openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/5.4_htn_planner_repair/`, edit `starter.py` (TODO 1 `expansions`; TODO 2 `check_network`; TODO 3 `repair`), and re-run the status cell, the try cell, and the repair cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 26 tests` and `FAILED (errors=19, skipped=2)` (the 5 guided tests pass; the 19 errors are your worklist); when finished, `Ran 26 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes 6 model calls. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

The files in `fixtures/` are hand-written plan trees and example replies used by the tests, not recordings of a model.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.4_htn_planner_repair
pip install -r requirements.txt
python3 starter.py                        # walks through We Do steps 1 to 4, then lists the TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Without a model backend you can still write and test all three functions; the model steps print `SKIP`. Locally, a model backend is a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/175H2QGSk5dhY-59BFDGRJK0ARSZAIp9s) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `expansions`, TODO 2 `check_network`, TODO 3 `repair` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 7 for TODO 1, 7 for TODO 2 and 5 for TODO 3 (all offline); 2 Layer 2 live tests are skipped offline |
| [`summit_domain.py`](summit_domain.py) | The 14 operators, the method library, the goal, and the failure scenarios (provided) |
| [`htn_core.py`](htn_core.py) | Plan trees, scheduling, execution, and the model prompt and parser (provided) |
| [`htn_report.py`](htn_report.py) | Printed tables and the demos that call your code (provided) |
| [`fixtures/plan_community_center.json`](fixtures/plan_community_center.json) | The community-center plan tree used for the schedule and failure steps |
| [`fixtures/recorded_proposals.json`](fixtures/recorded_proposals.json) | Four hand-written example replies (not model output) |
| [`fixtures/proposal_auditorium.json`](fixtures/proposal_auditorium.json), [`fixtures/proposal_duplicate.json`](fixtures/proposal_duplicate.json), [`fixtures/proposal_free_flat.json`](fixtures/proposal_free_flat.json), [`fixtures/proposal_method_errors.json`](fixtures/proposal_method_errors.json), [`fixtures/proposal_overbudget.json`](fixtures/proposal_overbudget.json) | Hand-written plan trees used by the checker tests |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (pins `openai==2.30.0`) |
