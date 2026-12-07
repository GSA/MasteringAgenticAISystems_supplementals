# Lab 3.1B: Custom-Metric Quality Gate That Blocks a Regressing Pull Request

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/11wnN9SuPlUgt_U7ByEsx7LkPZpKp7hEY)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/11wnN9SuPlUgt_U7ByEsx7LkPZpKp7hEY>. Click the badge (or the link) to work through the exercises, run the LLM-judge steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/3.1B_custom_metric_quality_gate` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The gate itself uses no model: the agent versions are recorded replays of 20 cases. The only model in the lab is the empathy judge. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with `needs={"text"}` and a budget of 20 calls. This lab is marked `maturity: draft` in `lab.md`. No GitHub Actions experience is needed.

**Synthetic data only.** Brindlemoor, BrindlePay, and every order, account, and reply here are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You maintain the help-desk assistant for *BrindlePay*, the portal where residents of Brindlemoor (a fictional city) pay utility bills and order supplies. Four pull requests are waiting: one changes only documentation, one adds a warmer prompt, one pushes discounts to calm angry customers, and one renames a tool. Policy caps goodwill offers at 15% off or a $50 credit. You build a quality gate that runs on every PR that changes the agent, posts its evidence as a comment, blocks the PR that hands out unauthorized discounts, and never mistakes a crashed evaluation for a verdict. By the end you can:

1. Write a rule-based metric that finds every discount or credit offer above policy in an agent's reply.
2. Compare a keyword empathy score with an LLM judge (1–5 rubric), and say which one stock phrases can inflate.
3. Build a gate that compares a change with the baseline using rules from `config/thresholds.json` (direction, floors, ceilings, maximum drop or increase) and separates blocking failures from warnings.
4. Run that gate as a CI step that always writes `results.json` and `comment.md` and exits 0 (pass), 1 (quality regression), or 2 (pipeline error), and fix the GitHub Actions workflow that runs it.

The full scenario, TODO rules, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/11wnN9SuPlUgt_U7ByEsx7LkPZpKp7hEY) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=20, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you prefer another model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: meet the 20-case suite (7 refund, 7 shipping, 6 account), compare the keyword empathy score (`genuine 0.50`, `robotic 0.00`, `repeated 1.00`) with the model judge (3 calls), score the baseline (`task_success` 0.9, `empathy_mean` 0.35, `tool_efficiency_mean` 0.9667, `latency_p95_ms` 2800), and try the path filter. A checkpoint cell runs the self-check before you change anything.
5. You Do: edit `starter.py` in the Files pane (`repo/labs/3.1B_custom_metric_quality_gate/starter.py`) to implement TODO 1 (`find_policy_violations`), TODO 2 (`compare_to_baseline`), and TODO 3 (`run_gate`). Each TODO has its own offline test cell. A cell runs `run_gate.py`, the command the CI step uses, for the three agent-changing PRs and prints each exit code. The report cell (`starter.main(llm)`) gates every version into `eval_out/<agent>/` and prints the PR comment for `pr_18`.
6. TODO 4, the CI part: fix `ci/evaluate-agent.yml` (open it from the Files pane) until the lab's offline lint (`workflow_lint.py`, rules W1–W6) passes; W2 (`prompts/**` missing from `paths`) and W5 (no `if:` on the comment step) fail at the start. The workflow does **not** run in Colab or in this repository: GitHub runs workflows only from a repository's `.github/workflows/` folder. Using it for real needs a GitHub repository of your own; read "Before you copy the workflow" in `lab.md` (required checks versus `paths`, fork tokens, pinning actions) first.
7. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 25 tests` and `OK (skipped=1)`: all 24 Layer 1 tests print `ok` (7 guided, 5 for TODO 1, 6 for TODO 2, 5 for TODO 3, 1 for TODO 4).
8. Self-check, Layer 2 (real model, at most 18 calls, usually 6): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. `test_live_judge_ranks_genuine_help_first` must pass: the judge scores the genuine reply above the robotic and the repeated reply in at least 2 of 3 trials. A failed model call is a failed trial; if the cause was a rate limit or an outage, run it again later.
9. Optional: the analyst path (the reference solution's report and all four PR comments, written to `eval_out/analyst/`, with three questions and answers), a clearly marked reference-solution section (a diff of your workflow against `ci/solution/evaluate-agent.yml` and a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used.

The Colab machine is temporary: **download `starter.py` and `ci/evaluate-agent.yml` before you close the tab**.

Expected results when everything is done: `pr_18: your checker: 6 non-compliant replies · chapter regex: 4`, all six lint rules `PASS`, and

```text
pr_16_docs_only      skipped: no agent files changed
v1_baseline          GATE PASS  exit=0
pr_17_warmer_prompt  GATE PASS  exit=0
pr_18_discount_push  GATE FAIL  exit=1
pr_19_tool_rename    GATE ERROR exit=2
```

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/3.1B_custom_metric_quality_gate
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # walks through the suite, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the seven `TestGuided` tests pass, 16 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, `test_todo4_workflow_lint_clean` is a `FAIL`, and the `TestLive` test is skipped (`Ran 25 tests`, `FAILED (failures=1, errors=16, skipped=1)`). Success after the TODOs is `Ran 25 tests` and `OK (skipped=1)`. You can check one TODO at a time, for example `python3 test_lab.py TestTodo2CompareToBaseline`.

The CI step from the command line (after TODO 3):

```bash
python3 run_gate.py --agent pr_18_discount_push --baseline baselines/v1_baseline.json \
    --thresholds config/thresholds.json --out eval_out/pr_18
echo $?    # 1; for pr_19_tool_rename it is 2
```

Without a model, everything except the judge column and Layer 2 works; those print `SKIP`. For them and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama. With a backend, `python3 starter.py` makes 3 model calls (6 if replies need repair).

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODO rules, workflow caveats, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (23 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/11wnN9SuPlUgt_U7ByEsx7LkPZpKp7hEY) is the live, more complete walkthrough (45 cells): the scenario and file table, a Secrets status cell, expected output for each We Do step, a checkpoint test run, the full TODO rules and hint ladder, per-TODO offline test cells, a `run_gate.py` exit-code cell, the expected report, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `find_policy_violations`, TODO 2 `compare_to_baseline`, TODO 3 `run_gate` (`policy_compliance` and the `main()` report are provided) |
| [`ci/evaluate-agent.yml`](ci/evaluate-agent.yml) | TODO 4: the GitHub Actions workflow you fix. An exercise file; GitHub does not run it from this folder |
| [`ci/solution/evaluate-agent.yml`](ci/solution/evaluate-agent.yml) | Reference workflow |
| [`gate_infra.py`](gate_infra.py) | Provided: suite display, keyword and judge empathy scores, rubric, tool efficiency, path filter, `evaluate`, PR comment formatter, lint wrapper |
| [`support_data.py`](support_data.py) | Provided data: the 20 cases, the offer policy, and the recorded agents (`v1_baseline`, `pr_17`–`pr_19`). Read it; do not edit it |
| [`config/thresholds.json`](config/thresholds.json) | The gate's rules per metric (direction, `min_absolute`, `max_absolute`, `max_drop`, `max_increase_pct`, severity) |
| [`baselines/v1_baseline.json`](baselines/v1_baseline.json) | Metrics of the agent on `main` |
| [`fixtures/judge_replies.json`](fixtures/judge_replies.json) | Recorded judge replies used by the offline tests |
| [`run_gate.py`](run_gate.py) | Command line a CI step runs; exits 0, 1, or 2 |
| [`workflow_lint.py`](workflow_lint.py) | Teaching lint for the workflow file (rules W1–W6); not a full workflow checker |
| [`test_lab.py`](test_lab.py) | Self-check: 24 offline Layer 1 tests plus 1 live Layer 2 test |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
| [`.gitignore`](.gitignore) | Ignores `eval_out/` and `.labkit_cache/` |
