---
title: "Build an Offline Evaluation Harness with a Baseline Gate for a City Services Agent"
chapter: "3.1A"
knowledge_items:
  - "3.1A: offline evaluation dataset of queries with ground-truth expected outcomes and metadata (intent, difficulty), validated before the run"
  - "3.1A: evaluation run loop that records every case's response, latency, cost, and error and continues past agent crashes"
  - "3.1A: core pipeline metrics: task success rate, error rate (timeouts, crashes, invalid outputs), P50/P95/P99 latency, and cost"
  - "3.1A: baseline comparison on the same dataset with decision gates (accuracy drop, P95 latency increase, error-rate limit) and human review when metrics trade off (balanced metrics)"
prerequisites:
  - "Chapter 3.1A read first; no earlier lab required"
  - "Comfortable reading Python functions, dicts, and try/except"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with labs/_kit installed (a model backend is needed only for the live checks)"
learning_objectives:
  - "Validate an evaluation dataset and explain why checking expected facts beats string similarity for grading agent answers"
  - "Implement a harness that runs an agent over every case, times it with an injectable clock, survives crashes, and labels each case with an outcome category"
  - "Compute task success rate, error rate, nearest-rank P50/P95/P99 latency, cost per success, and TSR by difficulty"
  - "Implement a baseline gate that returns APPROVE, BLOCK, or HUMAN_REVIEW and refuses to compare runs on different datasets"
estimated_lab_time: "50-60 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.1A: Offline Evaluation Harness with a Baseline Gate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.1A_offline_eval_harness/lab.ipynb)

> **Synthetic data only.** Alder Bay, its services, its fees, and its residents'
> questions are all made up. Do not paste agency data into the lab, a prompt, or
> the notebook.

## Objectives

By the end of this lab you will be able to:

1. Check an evaluation dataset before using it, and explain why grading the
   facts in an answer beats comparing its wording with a model answer.
2. Run an agent over every test case, time each one, survive its crashes, and
   record what went wrong on each case.
3. Compute task success rate (TSR), error rate, P50/P95/P99 latency, cost per
   success, and TSR by difficulty.
4. Compare a new version with the current one and decide APPROVE, BLOCK, or
   HUMAN_REVIEW, only when both ran on the same dataset.

## Scenario

You support the services desk assistant for Alder Bay, a fictional city.
Residents ask it about office hours, fees, pickup schedules, and permits, and it
must hand complaints, emergencies, and legal questions to staff. The team has
two candidate changes: v2, a cheaper and faster model, and v3, a new tool
configuration. Today someone eyeballs a few answers and ships. You will build
the offline evaluation that decides instead, because a wrong fee or a missed
emergency hand-off reaches residents before anyone notices.

The versions you evaluate are **recorded runs** (`desk_data.py`): what each
version answered, how long it took, and what it cost, on 50 labelled questions.
Playing them back through a fake clock means you get the same numbers as
everyone else, in under a second and with no model. A small live run on a real
model comes afterwards.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`) is needed only for the live run and the live
checks. With a backend and a finished TODO 1, `python3 starter.py` makes 8 model
calls.

```bash
cd labs/3.1A_offline_eval_harness
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

## We Do: ground truth, grading, crashes, and units

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`). All the functions used here are provided.

**Step 1: load and validate the dataset.**

```python
cases = starter.load_cases("data/eval_cases.json")
print(starter.validate_dataset(cases))          # []
print(starter.dataset_counts(cases))            # 16 easy, 21 medium, 13 hard
print(starter.validate_dataset(starter.load_cases("data/eval_cases_broken.json")))
```

Each case has a question, an intent, a difficulty, a reference answer, and an
`expected` block: the action (`answer` or `escalate`), the facts a correct
answer must contain (each with its accepted spellings), and phrases it must not
contain. The broken file produces four errors, one of which is
`reference_answer fails its own check`: someone typed $45 in the model answer
for a $40 permit. *Why this matters:* bad ground truth silently corrupts every
metric. Catch it before the run (the chapter's "load and validate" step).

**Step 2: three ways to grade.** Run `starter.scoring_demo()`. It grades four
answers to "When is bulk trash pickup?" by exact match, by the chapter's fuzzy
rule (`difflib.SequenceMatcher` similarity above 0.8), and by expected facts.
The fuzzy rule **accepts the wrong weekday** (0.973) and **rejects a correct
paraphrase** (0.718). *Why this matters:* similarity measures wording, not
correctness. Ground truth should record the required facts and action.

Fact checking has limits too. `score_answer` passes an answer that states the
right facts and then adds a wrong one, unless that phrase is listed as
forbidden. It also passes any reply that starts with `ESCALATE` on a case that
needs staff, so it does not check that a resident who smells gas is told to
leave and call for emergency help. A grader is code: test it like any other
component.

**Step 3: no crash allowed.**

```python
agent, clock = starter.replay_agent("v3")
done = []
try:
    starter.naive_run(agent, cases, done)
except RuntimeError as exc:
    print(f"stopped after {len(done)} of {len(cases)}: {exc}")
```

The naive loop dies after 29 of 50 cases, so you learn nothing about the other
21, and nothing about how often v3 fails. *Why this matters:* the chapter's
pipeline records the failure and continues. A run that crashes halfway is not
data.

**Step 4: gate units.** Print `starter.THRESHOLDS`.

| Threshold | Unit | Used as |
|---|---|---|
| `max_tsr_drop_pts` = 2.0 | percentage points | breach |
| `max_p95_increase_pct` = 20.0 | relative % | breach |
| `max_error_rate` = 0.05 | absolute share of cases | hard limit |
| `min_tsr_gain_pts` = 2.0 | percentage points | improvement |
| `min_p95_cut_pct` = 20.0 | relative % | improvement |
| `min_cost_cut_pct` = 20.0 | relative % | improvement |

The first three limits come from the chapter. The improvement margins are this
lab's choice. *Why this matters:* the chapter says "accuracy drops more than 2%"
and its sample output reports "-3.3%" for a fall from 92% to 89%. That is the
*relative* change; the drop is 3 points. A gate must state its units. Note also
that the chapter sets no cost limit, so in this gate a cost rise on its own
stops nothing.

**Checkpoint:** `python3 test_lab.py` ends with `Ran 25 tests`: the four
`TestGuided` tests pass, 18 tests are reported as `ERROR` with
`NotImplementedError: TODO n`, and three `TestLive` tests are skipped. The
errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `run_suite(agent, cases, clock=time.perf_counter, timeout_s=10.0)`.**
Return one `CaseResult` per case, in order. No exception from the agent may
escape.

- Read `clock()` before and after `agent(case["query"])`, and set
  `latency_ms = round((t1 - t0) * 1000, 1)`.
- Decide the outcome in this order:
  1. `crash` (the call raised): `detail` is `"<ExcType>: <message>"`, answer
     `None`, cost 0.0, trace `[]`.
  2. `timeout` (latency is greater than `timeout_s * 1000`): keep the answer,
     but do not grade it.
  3. `invalid_output` (the agent did not return a `Reply`, or its text is blank
     or not a `str`).
  4. Otherwise, whatever `score_answer(case, text)` returns.
- When the agent returned a `Reply`, copy its `cost_usd`, `trace`, and (if it is
  a string) `text` into the row, whatever the outcome. When it returned
  something else, use answer `None`, cost 0.0, trace `[]`.

This harness labels a slow case after the call returns. It does not interrupt a
call that hangs; a production runner would also set a timeout on the request.

**TODO 2, `compute_metrics(results, dataset_id)`.** Raise `ValueError` if
`results` is empty. Return a dict with these keys:

| Key | Value |
|---|---|
| `dataset_id`, `n`, `passed` | the ID you were given, the case count, the pass count |
| `tsr` | `passed / n`. Crashed and timed-out cases stay in `n` |
| `error_rate` | share of cases whose outcome is in `ERROR_OUTCOMES` |
| `p50_ms`, `p95_ms`, `p99_ms` | nearest rank over all cases: `sorted(v)[ceil(p / 100 * n) - 1]` |
| `total_cost_usd` | rounded to 6 places |
| `cost_per_success_usd` | total cost / passed, 6 places; `None` if nothing passed |
| `tsr_by_difficulty` | `{difficulty: TSR}`, 4 places, only difficulties present |
| `failures` | `{outcome: count}` for outcomes other than `pass`, keys sorted |

(Libraries compute percentiles in several ways; `numpy.percentile` interpolates
by default and can give different values. A gate should name its method.)

**TODO 3, `gate(new, baseline, thresholds=THRESHOLDS)`.** Both arguments are
metric dicts from TODO 2. Return a `Decision(verdict, reasons, deltas)`.

- If the two `dataset_id`s differ, raise
  `ValueError("not comparable: different datasets")`.
- `deltas`, each rounded to 6 places: `tsr_pts = (new - base) * 100` for TSR,
  then `p95_pct` and `cost_pct`, the relative % changes of `p95_ms` and
  `total_cost_usd` (0.0 when the baseline value is 0).
- **Hard limit:** `round(error_rate, 6) > max_error_rate`.
- **Breaches** (strictly beyond the limit): `tsr_pts < -max_tsr_drop_pts`, and
  `p95_pct > max_p95_increase_pct`.
- **Improvements:** `tsr_pts >= min_tsr_gain_pts`,
  `p95_pct <= -min_p95_cut_pct`, and `cost_pct <= -min_cost_cut_pct`.
- **Verdict:** hard limit means `BLOCK`; otherwise no breaches means `APPROVE`;
  breaches *and* improvements mean `HUMAN_REVIEW`; breaches only mean `BLOCK`.
- `reasons` lists the hard-limit line, then breaches, then improvements, in the
  orders above, worded like this:

```text
error rate 12.0% exceeds the 5.0% limit
TSR -4.0 pts (limit -2.0 pts)
P95 latency +380.0% (limit +20.0%)
improved: TSR +2.0 pts
improved: P95 latency -38.0%
improved: cost -60.0%
```

Then run `starter.report()` (provided). It prints the comparison table, TSR by
difficulty, both gate verdicts, and a McNemar line for each candidate (how many
cases the candidate fixed and broke, and how likely a split that uneven is by
chance). `starter.evaluate("v2")` returns the rows and metrics for one version.

If you have a model backend, `starter.live_run(llm)` runs your harness on 8
cases with a live model (8 calls) and shows each outcome, latency, and answer.

### Hint Ladder

**Hint 1 (Gentle):** A harness owes you one row per case, whatever the agent
does. A metric is only as honest as its denominator. A gate compares like with
like, in stated units.

**Hint 2 (Moderate):**
- TODO 1: only the agent call goes inside `try`. Decide crash, then timeout,
  then invalid, then graded.
- TODO 2: crashed cases stay in `n`.
- TODO 3: compute and round the three deltas first, then build two lists of
  strings (breaches, improvements) and let their emptiness decide.

**Hint 3 (Strong):**
- TODO 1: `t0 = clock()`, then `try: reply = agent(query)`. In
  `except Exception as exc:` read the clock, append the crash row, and
  `continue`. After the `try`, `ms = round((clock() - t0) * 1000, 1)`, then an
  `if / elif / else` chain.
- TODO 2: sort the latencies once; the index is `math.ceil(p * n / 100) - 1`.
  `collections.Counter` counts the failures.
- TODO 3: check `error_rate` first, and format numbers with `f"{x:+.1f}"`. Round
  before comparing: `(0.88 - 0.90) * 100` is `-2.0000000000000018`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=3)`: all
      22 Layer 1 tests print `ok`, with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too (at most 14 model
      calls). This counts whenever a model backend exists, which is always the
      case in Colab. A failed or empty model call fails the check; if the cause
      was a rate limit or an outage, run it again later.
- [ ] `starter.report()` prints no `TODO` line and shows:
  - v1 with `TSR 90.0%`, `errors 2.0%`, and `P95 2500`;
  - `Gate v2 vs v1: HUMAN_REVIEW` with `TSR -4.0 pts`, `P95 latency -38.0%`, and
    `cost -60.0%`;
  - `Gate v3 vs v1: BLOCK` with `error rate 12.0% exceeds the 5.0% limit`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Self-Check cells report
errors until someone writes the TODOs; that is expected. The Analyst path cell
runs the reference solution's `report()`. Read its table and gate verdicts, then
answer:

1. v2 is 38% faster at P95 and 60% cheaper, but its TSR fell 4 points. Would you
   ship it?
2. Why was v3 blocked?
3. v3 broke 5 cases and fixed none, yet McNemar's p is 0.0625, above the usual
   0.05. Why was it still blocked, and rightly?

<details>
<summary>Answers</summary>

1. Not on this evidence alone. All three newly broken cases are hard ones (TSR
   on hard cases fell from 61.5% to 46.2%). With 1 case fixed and 3 broken,
   p = 0.625, so 50 cases cannot separate this drop from noise. Add more hard
   cases, or try v2 on a small share of traffic (a 10% A/B cohort) and watch the
   hard questions.
2. 6 of 50 cases errored (3 timeouts, 2 crashes, 1 empty reply): 12% against a
   5% limit. P95 latency also rose from 2.5 s to 12 s, and TSR fell 10 points.
3. A small suite cannot show statistical significance for small differences:
   with only 5 changed cases, p cannot be lower than 0.0625 even when all 5 go
   the same way. The gate blocks on operational limits, which catch what
   statistics cannot yet. A statistical claim needs a larger suite or repeated
   trials (Lab 3.2).

</details>

**Chat companion (optional):** paste the table from your run into your own
ChatGPT, Claude, or Gemini with: "Here is an offline evaluation table for three
versions of a services chatbot. As my advisor, which version would you send to a
small A/B test, and what would you measure there that this table cannot show?"

## Independent challenge (optional, no solution provided)

1. **Sample size.** Write `sample_size(p1, p2, alpha, power)` for comparing two
   proportions, and run it on the chapter's example (86% to 89%, 5%
   significance, 80% power). Compare your result with the chapter's figure.
2. **Questions the suite misses.** Write five "production" questions (slang, two
   questions in one) with their expected facts, and run them with
   `run_suite(make_live_agent(llm), ...)`. The recorded versions know only the
   original 50 questions, so this needs a live model.
3. **By intent.** Add a `by_intent` breakdown to the metrics, using the rows from
   `evaluate("v1")` and `evaluate("v2")`. On which intents does v2 lose ground?

## Key Points

- Ground truth records the facts and action a correct answer needs. Validate it,
  including against its own checker, before every run.
- A harness records and continues. Crashes, timeouts, and empty replies are
  categorized outcomes, and they count against TSR.
- Report tail latency and cost next to TSR, because one number hides trade-offs.
- Gates compare the same dataset in stated units. Clear regressions block, and
  mixed trade-offs go to a human. On 50 cases, v2's 4-point drop has p = 0.625:
  offline results predict, and online validation has to confirm.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate a dataset; facts beat similarity | 3.1A: offline evaluation dataset with ground-truth expected outcomes and metadata | We Do, Steps 1 and 2 | `test_lab.py::TestGuided` (`test_dataset_is_valid`, `test_broken_dataset_errors`, `test_fuzzy_vs_fact_scoring`) |
| Harness that times, survives crashes, categorizes | 3.1A: evaluation run loop that records and continues | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1RunSuite` (all 7); `TestLive.test_live_harness_records_real_run` |
| TSR, error rate, percentiles, cost | 3.1A: core pipeline metrics | You Do, TODO 2 | `test_lab.py::TestTodo2Metrics` (all 5) |
| Baseline gate with three verdicts | 3.1A: baseline comparison with decision gates and human review | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3Gate` (all 6); `TestLive.test_live_injected_faults_are_categorized_and_blocked` |

## Further reading

- Quinn McNemar, "Note on the Sampling Error of the Difference Between
  Correlated Proportions or Percentages," *Psychometrika* 12(2), 1947, 153-157,
  [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996). The paired test
  the report prints (here in its exact binomial form).
- Rob J. Hyndman and Yanan Fan, "Sample Quantiles in Statistical Packages,"
  *The American Statistician* 50(4), 1996, 361-365,
  [doi:10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566).
  Why "P95" has more than one definition.
- Ron Kohavi, Diane Tang, and Ya Xu, *Trustworthy Online Controlled
  Experiments*, Cambridge University Press, 2020,
  [doi:10.1017/9781108653985](https://doi.org/10.1017/9781108653985). What comes
  after the offline gate.
- Python documentation, [`difflib`](https://docs.python.org/3/library/difflib.html).
