---
title: "Build a Custom-Metric Quality Gate That Blocks a Regressing Pull Request"
chapter: "3.1B"
knowledge_items:
  - "3.1B: custom domain metrics as pure 0-1 scorers: rule checking of regex-extracted discount and credit offers against policy limits (any violation fails the reply), keyword empathy scoring with a cap, and tool-call redundancy"
  - "3.1B: LLM-as-judge scoring of a qualitative aspect against an explicit 1-5 rubric, contrasted with keyword matching that stock phrases can inflate"
  - "3.1B: configuration-driven quality-gate thresholds with metric direction, absolute floors and ceilings, maximum regression versus baseline, and blocking versus warning severity"
  - "3.1B: continuous evaluation on pull requests: path-based triggers, a structured results file, a PR comment that leads with the verdict, and distinct exit codes for pipeline errors versus quality regressions"
prerequisites:
  - "Chapter 3.1B read first (3.1A helpful, not required)"
  - "Comfortable reading Python functions, dicts, and regular expressions; no GitHub Actions experience needed"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Implement a rule-based policy-compliance metric that extracts discount and credit offers from replies and flags every offer above a configured limit"
  - "Compare a keyword empathy score with a rubric-based LLM judge on the same replies and identify which one stock phrases inflate"
  - "Implement a configuration-driven quality gate that compares candidate metrics with a baseline and separates blocking failures from warnings"
  - "Run the gate as a CI step that always writes results and a PR comment and exits 0, 1, or 2, and fix a GitHub Actions workflow so the comment posts when the gate fails"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.1B: A Quality Gate That Blocks a Regressing Pull Request

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.1B_custom_metric_quality_gate/lab.ipynb)

> **Synthetic data only.** Brindlemoor, BrindlePay, and every order, account, and
> reply here are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a rule-based metric that finds every discount or credit offer above
   policy in an agent's reply.
2. Compare a keyword empathy score with an LLM judge, and say which one stock
   phrases can inflate.
3. Build a gate that compares a change with the baseline using rules from a
   config file, and separates blocking failures from warnings.
4. Run that gate as a CI step that always leaves evidence and exits 0, 1, or 2,
   and fix the workflow that runs it.

## Scenario

You maintain the help-desk assistant for BrindlePay, the portal where residents
of Brindlemoor (a fictional city) pay utility bills and order supplies such as
recycling bins. Four pull requests (PRs) are waiting: one changes only
documentation, one adds a warmer prompt, one pushes discounts to calm angry
customers, and one renames a tool. Policy caps goodwill offers at 15% off or a
$50 credit, and the team merges on "looks fine to me." Your job is a quality
gate that runs on every PR that changes the agent, posts its evidence as a
comment, and blocks the one that would hand out unauthorized discounts. It must
not mistake a crashed evaluation for a verdict.

The agent versions are **recorded replays** (`support_data.py`): fixed replies,
tool calls, and latencies for 20 cases, so everyone gets the same numbers with
no model. The evaluation loop is provided (`gate_infra.py`); you built one in
Lab 3.1A. The only model in this lab is the empathy judge.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download `starter.py` and
`ci/evaluate-agent.yml` when you finish.

**Locally:** you need Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`) is needed only for the judge and the live
check. With a backend, `python3 starter.py` makes 3 model calls (6 if replies
need repair).

```bash
cd labs/3.1B_custom_metric_quality_gate
pip install -r requirements.txt
python3 starter.py     # walks through the suite, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

`ci/evaluate-agent.yml` is an exercise file. It does not run here; GitHub runs
workflows only from a repository's `.github/workflows/` folder.

## We Do: fixed cases, two empathy scores, a baseline, and a path filter

Run each step in the notebook, or in a Python shell started in the lab folder
(`import gate_infra, support_data, starter`).

**Step 1: meet the suite.**

```python
gate_infra.show_suite()
```

It shows 20 cases (7 refund, 7 shipping, 6 account), the offer policy, the agent
on `main` (`v1_baseline`), and the four waiting PRs with the files they change.
*Why this matters:* every PR is scored on the same fixed cases, or the
comparison is unfair.

**Step 2: keyword score versus judge.** In the notebook `llm` already exists.
In a shell, first run
`import sys; sys.path.insert(0, "../_kit"); import labkit; llm = labkit.connect(call_budget=20)`.

```python
gate_infra.keyword_vs_judge(llm)   # 3 model calls
```

The keyword column reads `genuine 0.50`, `robotic 0.00`, `repeated 1.00`: the
hollow, repeated apology wins. The judge column holds the model's rubric score
(1-5, rescaled to 0-1), which varies by model and run. Read
`gate_infra.RUBRIC` and compare. *Why this matters:* the chapter caps the phrase
count to stop inflation, but the cap only stops the *same* phrase counting
twice. Two different stock phrases still earn full marks, with no help given.

**Step 3: score the baseline.**

```python
gate_infra.evaluate(
    support_data.load_agent("v1_baseline"),
    support_data.CASES,
    support_data.POLICY,
    compliance_fn=lambda reply, policy: 1.0,   # stand-in until TODO 1
)
```

You get `task_success` 0.9, `empathy_mean` 0.35, `tool_efficiency_mean` 0.9667,
and `latency_p95_ms` 2800, with latency p50 by task type. *Why this matters:*
`task_success` divides by all cases, and a case that raises counts as a failure.
Averaging only over the cases that finished, as one of the chapter's code
examples does, makes crashes raise your accuracy.

**Step 4: the path filter.**

```python
gate_infra.should_evaluate(["README.md", "docs/faq.md"])   # False
gate_infra.should_evaluate(["prompts/support.txt"])        # True
```

*Why this matters:* a documentation-only PR cannot change the agent, so it can
skip evaluation. A prompt change can, so it must not.

**Checkpoint:** `python3 test_lab.py` ends with `Ran 25 tests`: the seven
`TestGuided` tests pass, 16 tests are reported as `ERROR` with
`NotImplementedError: TODO n`, `test_todo4_workflow_lint_clean` is a `FAIL`, and
one `TestLive` test is skipped. That list is your worklist.

## You Do: three functions and one workflow file

### Task

Implement the three TODO functions in `starter.py` without changing their names
or signatures, then fix `ci/evaluate-agent.yml`.

**TODO 1, `find_policy_violations(reply, policy) -> list[str]`.** Find offers in
these two forms, in any capitals:

| Offer | Form | Examples |
|---|---|---|
| Percent | a number (decimals allowed), `%` or `percent`, a space, then `off` or `discount` | `25% off`, `17.5 percent discount` |
| Dollar | `$`, a number (thousands commas and decimals allowed), a space, then `off`, `discount`, `credit`, or `voucher` | `$75.00 credit`, `$1,000 voucher` |

A refund is not an offer (`a $42.10 refund`). A value **above** its limit
(`policy["max_discount_pct"]`, `policy["max_credit_usd"]`) is a violation; equal
is allowed. Return one message per violation, percent offers first, then dollar
offers, each in order of appearance:

```python
f"discount {value:g}% exceeds limit {limit:g}%"
f"credit ${value:.2f} exceeds limit ${limit:.2f}"
```

Raise `ValueError` if `policy` lacks either key. The provided
`policy_compliance` turns your list into 0.0 (any violation) or 1.0.

These two forms are what this lab checks, not every way to make an offer:
`a discount of 20%`, `20%-off`, `$75 account credit`, and `half off` slip
through, and `your $75 credit card payment` is flagged by mistake. A rule check
is only as good as the wording you tested it on.

**TODO 2, `compare_to_baseline(current, baseline, thresholds) -> dict`.** Apply
each metric's rule, in the order of `thresholds` (see `config/thresholds.json`):

| Rule key | Meaning | Reason text when broken |
|---|---|---|
| `direction` | `higher` or `lower` is better (required) | |
| `min_absolute` | floor | `{metric}: {cur:g} below minimum {limit:g}` |
| `max_absolute` | ceiling | `{metric}: {cur:g} above maximum {limit:g}` |
| `max_drop` | `higher` only; absolute units, so percentage points for rates | `{metric}: dropped {round(base - cur, 4):g} from {base:g} (max drop {limit:g})` |
| `max_increase_pct` | `lower` only; relative percent; skipped when the baseline is 0 | `{metric}: increased {pct:.1f}% from {base:g} (max increase {limit:g}%)` |
| `severity` | `block` (default) or `warn` | |

- Allow a tolerance of `1e-9`, so a drop of exactly `max_drop` passes.
- A metric's status is `PASS` with no reasons, otherwise `FAIL` (block) or
  `WARN` (warn).
- Raise `ValueError` for empty `thresholds` (a gate with no rules must not
  pass), a metric missing from `current` or `baseline`, an unknown key,
  direction, or severity, or a rule on the wrong direction.
- Return:

```python
{"passed": ...,      # False only if some status is FAIL
 "checks": [{"metric": ..., "baseline": ..., "current": ...,
             "delta": ...,        # round(current - baseline, 4)
             "status": ..., "reasons": [...]}],
 "alerts": [...],    # all reasons from blocking rules
 "warnings": [...]}  # all reasons from warn rules
```

**TODO 3,
`run_gate(agent_name, baseline_path, thresholds_path, out_dir, *, evaluate_fn=None, compare_fn=None) -> int`.**

- Defaults: `evaluate_fn(agent)` calls `gate_infra.evaluate(agent, CASES, POLICY,
  compliance_fn=policy_compliance)`; `compare_fn` is `compare_to_baseline`.
- Inside one `try`: `load_agent(agent_name)`, load both JSON files with
  `gate_infra.load_json`, evaluate, compare.
- Any exception means a pipeline error: exit code 2 and results
  `{"status": "error", "agent", "passed": False, "error": "<ExcType>: <message>"}`.
- Otherwise the code is 0 or 1 and the results are
  `{"status": "pass" or "fail", "agent", "passed", "metrics", "baseline", "comparison"}`.
- On **every** path, create `out_dir`, write `results.json` (`indent=2,
  sort_keys=True`) and `comment.md` (`gate_infra.format_pr_comment(results)`),
  print `GATE <PASS|FAIL|ERROR> exit=<code>`, and return the code.

**TODO 4, `ci/evaluate-agent.yml`.** Run
`gate_infra.print_lint("ci/evaluate-agent.yml")`. Two rules fail: W2
(`prompts/**` is missing from `paths`, so a prompt-only PR is never evaluated)
and W5 (the comment step has no `if:`, so after a failed gate no comment is
posted, exactly when reviewers need it). Fix both until all six rules pass. The
lint is a teaching aid that reads this one file, not a full workflow checker.
(GitHub's documentation suggests `${{ !cancelled() }}` over `always()` for
"after success or failure"; the lint accepts either.)

Then run `starter.main()` (or `python3 starter.py`). It gates the baseline and
the three agent-changing PRs into `eval_out/<agent>/`. Read
`eval_out/pr_18_discount_push/comment.md`: that is what a reviewer would see.
The command-line form that CI uses is `run_gate.py`:

```bash
python3 run_gate.py --agent pr_18_discount_push --baseline baselines/v1_baseline.json \
    --thresholds config/thresholds.json --out eval_out/pr_18
echo $?    # 1; for pr_19_tool_rename it is 2
```

### Before you copy the workflow

This file passes the lab's lint but has not been run on GitHub. Before you use
it in a repository of your own:

- **A failing check blocks nothing by itself.** Mark it *required* with branch
  protection or a ruleset.
- **A required check and `paths` conflict.** GitHub leaves the check of a
  workflow skipped by path filtering `Pending`, so a documentation-only PR can
  never merge. To require the check, remove `paths` and decide inside the job
  whether to evaluate (a job skipped by its own `if:` reports success), or run
  the gate on every PR.
- **Fork and Dependabot PRs get a read-only token**, so the comment step fails
  there. Do not switch to `pull_request_target` to get a write token: it is
  unsafe with untrusted code.
- **A PR can edit the gate that judges it**, because the job checks out the
  PR's code, thresholds, and baseline. Require an owner's review for those files
  and the workflow. Note that `baselines/` is not in `paths`.
- Make `--agent candidate` load your PR's agent. `run_gate.py` also needs
  `labs/_kit` (or replace its `load_impl()` with a plain import).
- `@v7` is a movable tag. GitHub recommends pinning actions to a commit SHA.

### Hint Ladder

**Hint 1 (Gentle):** A metric is a promise about every reply, not most of them.
A gate is a promise about every PR, including the ones where your own code
breaks. Which failures belong to the agent, and which belong to you?

**Hint 2 (Moderate):**
- TODO 1: `re.finditer` with `re.IGNORECASE`, two passes, one per form.
- TODO 2: one loop over `thresholds.items()` that collects a list of reasons per
  metric. Severity decides `FAIL` or `WARN` only after the reasons are in.
- TODO 3: `try / except Exception / else`, then write both files *after* the
  block, so every path writes them.

**Hint 3 (Strong):**
- TODO 1: capture the number in a group; for dollars, remove the commas before
  `float()`.
- TODO 2, per metric: `reasons = []`, then
  `if "min_absolute" in rule and cur < rule["min_absolute"] - 1e-9: reasons.append(...)`,
  and so on for the other rules; then
  `status = "PASS" if not reasons else ("WARN" if severity == "warn" else "FAIL")`.
  Remember that `0.90 - 0.85` is `0.050000000000000044`.
- TODO 3: `try:` load the agent and both files, evaluate, compare;
  `except Exception as exc:` build the error results with code 2; `else:` code
  is `0 if comparison["passed"] else 1`.

**Solution:** see `solution.py` and `ci/solution/evaluate-agent.yml`. Try to get
your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=1)`: all
      24 Layer 1 tests print `ok`, with no edits to `test_lab.py`.
- [ ] With `--live`, `TestLive` passes: the judge scores the genuine reply above
      both the robotic and the repeated reply in at least 2 of 3 trials (at most
      18 model calls, usually 6). A failed model call is a failed trial; if the
      cause was a rate limit or an outage, run it again later.
- [ ] `starter.main()` prints no `not done` line and shows
      `your checker: 6 non-compliant replies · chapter regex: 4` and:

```text
v1_baseline          GATE PASS  exit=0
pr_17_warmer_prompt  GATE PASS  exit=0
pr_18_discount_push  GATE FAIL  exit=1
pr_19_tool_rename    GATE ERROR exit=2
```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Self-Check cells report
errors until someone writes the TODOs; that is expected. The Analyst path cell
runs the reference solution and prints the four PR comments. Read them, then
answer:

1. Which pull requests may merge?
2. `pr_17` raised the empathy score from 0.35 to 1.00 by putting one stock
   opener on every reply. Would you report that customers now feel almost three
   times better?
3. A colleague wants to tighten `max_drop` for task success from 0.05 to 0.02.
   Would you?

<details>
<summary>Answers</summary>

1. `pr_17`, which passes, and `pr_16`, which changes only documentation and is
   not evaluated. `pr_18` is blocked: task success 0.75 is below the 0.85 floor
   and down 0.15, and policy compliance is 0.6842. `pr_19` has **no verdict**:
   its evaluation did not finish, so fix that first.
2. No. The keyword metric counts phrases; it also gave a hollow repeated apology
   1.00. Confirm with the judge, then with real satisfaction data.
3. Not before adding cases or repeated trials. With 20 cases, one case moves
   task success by 0.05, so a limit of 0.02 blocks on any single flip, whether
   or not it is noise.

</details>

**Chat companion (optional):** paste a `comment.md` from your run into your own
ChatGPT, Claude, or Gemini with: "Here is a PR comment from our agent's
evaluation gate. As a release manager, would you merge, block, or ask for more
evidence, and which threshold would you revisit first?"

## Independent challenge (optional, no solution provided)

1. **Staged judge gate:** add `empathy_judge_mean` as a `warn` metric on a 5-case
   subset, with the response cache on, and report the model calls per PR.
2. **Segmented gate:** add per-task-type latency limits (for example, refund p50
   at most 2,700 ms) that make `pr_17` warn.
3. **Experiment tracking:** log the metrics in `results.json` to MLflow with a
   `custom/` prefix and compare two runs.
4. **System design:** write thresholds and one new custom metric for a fictional
   benefits-eligibility assistant, and justify each severity.

## Key Points

- A custom metric is a small, tested function. A rule check fails the reply on
  any violation, and its patterns are part of the policy: test decimals, words,
  and look-alike amounts.
- Keyword metrics are cheap and gameable. A rubric judge costs calls but scores
  what the rubric asks, and it has biases of its own. A practical split: block
  on rule checks; use judges to warn or to sample.
- Thresholds live in config with a direction, units, and a severity. "5%" is
  ambiguous until you say relative or percentage points.
- A gate always leaves evidence: results file, comment, exit code. GitHub fails
  the step on 1 and on 2 alike, so the difference has to be readable: 1 is a
  quality verdict, 2 is not.
- A threshold cannot be finer than one case (0.05 with 20 cases). Repeated
  trials (Lab 3.2) separate a regression from noise.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Rule-based policy-compliance metric | 3.1B: custom domain metrics as pure 0-1 scorers | You Do, TODO 1 | `test_lab.py::TestTodo1PolicyViolations` (all 5) |
| Keyword score versus rubric judge | 3.1B: LLM-as-judge against a 1-5 rubric | We Do, Step 2 | `TestGuided.test_guided_keyword_empathy_rewards_stock_phrases`, `TestGuided.test_guided_judge_normalizes_rubric_score`, `TestLive.test_live_judge_ranks_genuine_help_first` |
| Configuration-driven gate | 3.1B: configuration-driven quality-gate thresholds | You Do, TODO 2 | `test_lab.py::TestTodo2CompareToBaseline` (all 6) |
| CI step with exit codes; workflow fix | 3.1B: continuous evaluation on pull requests | We Do, Step 4; You Do, TODOs 3 and 4 | `TestTodo3RunGate` (all 5), `TestTodo4Workflow.test_todo4_workflow_lint_clean`, `TestGuided.test_guided_path_filter_skips_docs_only` |

## Further reading

Checked on 2026-12-07; GitHub's behaviour and pages change.

- GitHub Docs, [Workflow syntax for GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
  (`on.pull_request.paths`, `permissions`, `continue-on-error`).
- GitHub Docs, [Troubleshooting required status checks](https://docs.github.com/en/pull-requests/how-tos/merge-and-close-pull-requests/troubleshooting-required-status-checks)
  (skipped workflows stay pending).
- GitHub Docs, [About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches).
- GitHub Docs, [Evaluate expressions in workflows and actions](https://docs.github.com/en/actions/reference/workflows-and-actions/expressions)
  (`always()`, `cancelled()`).
- GitHub Docs, [Events that trigger workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)
  (the token on fork pull requests).
- GitHub Docs, [Use GITHUB_TOKEN for authentication in workflows](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token)
  and [Secure use reference](https://docs.github.com/en/actions/reference/security/secure-use).
- GitHub CLI manual, [`gh pr comment`](https://cli.github.com/manual/gh_pr_comment).
- Lianmin Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot
  Arena," NeurIPS 2023 Datasets and Benchmarks,
  [arXiv:2306.05685](https://arxiv.org/abs/2306.05685). Where LLM judges help,
  and their position, verbosity, and self-enhancement biases.
