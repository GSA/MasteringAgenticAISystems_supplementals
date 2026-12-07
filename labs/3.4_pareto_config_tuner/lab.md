---
title: "Build a Pareto Configuration Tuner That Meets an Agent's SLA Without Overfitting"
chapter: "3.4"
knowledge_items:
  - "3.4: one-at-a-time configuration experiments from a baseline, and the elbow point where iteration-budget or retrieval-depth (context) gains saturate"
  - "3.4: Pareto frontier identification across accuracy, P95 latency, and cost per query, removing dominated configurations"
  - "3.4: constraint-based selection against hard SLA limits followed by preference-based ranking (accuracy-first versus cost-first)"
  - "3.4: overfitting and information leakage in parameter tuning, detected by holdout validation on data the selection never saw (gap above 5 points)"
prerequisites:
  - "Chapter 3.4 read first; Lab 3.2 (repeated trials) helps but is not required"
  - "Comfortable reading Python functions, dicts, lists, and sorting with a key"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part (the optional temperature sweep needs a free Gemini key or Ollama)"
learning_objectives:
  - "Find the elbow of an iteration-budget or retrieval-depth curve, the first setting after which the next step gains less than a stated minimum"
  - "Compute the Pareto front of a configuration sweep across accuracy, P95 latency, and cost per query"
  - "Select a configuration that meets hard SLA limits using an explicit preference order, and report when no configuration is feasible"
  - "Validate a tuned configuration on a holdout set that selection never saw, flagging an overfitting gap and any SLA limit the holdout misses"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; optional live sweep and Layer 2 only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.4: Pareto Configuration Tuner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.4_pareto_config_tuner/lab.ipynb)

> **Synthetic data only.** The agency, the assistant, the questions, and every
> number in this lab are made up. Do not paste agency data into the lab, a
> prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Find the elbow of an iteration-budget or retrieval-depth curve: the first
   setting after which the next step gains less than a minimum you state.
2. Compute the Pareto front of a configuration sweep across accuracy, P95
   latency (95% of answers arrive within this time), and cost per question.
3. Choose a configuration that meets hard service-level limits using a written
   preference order, and say so when no configuration qualifies.
4. Check your choice on holdout questions that played no part in choosing it,
   and flag an overfitting gap or a limit the holdout misses.

## Scenario

You support the help desk of the fictional Lakeshore State Workforce Agency,
where an assistant called ClaimHelp answers questions about unemployment
insurance rules. Before peak season, leadership set a service level: 95% of
answers within 4.5 seconds, at most $0.0015 of model spend per question, and at
least 80% of answers correct. Last week the team swept 72 ClaimHelp
configurations (model tier, temperature, retrieval depth, iteration budget) over
120 test questions and recorded every run. You must pick the configuration to
ship. If your pick only looked good on the questions you tuned it on, callers
will get wrong answers in January.

The sweep is simulated by `sweep_data.py`, shaped after Chapter 3.4, so
everyone gets the same numbers. They are not findings about any real model.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. On
plain Colab it prints a `SKIP` line saying no backend offers `temperature`. That
is expected: nothing graded uses a model. The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install. Keep the lab folder inside the
repository, because `test_lab.py` imports a small helper from `labs/_kit`.

```bash
cd labs/3.4_pareto_config_tuner
python3 starter.py     # describes the sweep; unfinished parts say "not done"
python3 test_lab.py    # run the self-check now, before changing anything
```

> **Optional: the live temperature sweep.** It needs a model that really uses the
> temperature setting. Check this, because not every current model does:
>
> - **Ollama** (local, no key) supports `temperature`. See `labs/_kit/README.md`.
> - **A free Gemini key** (`GEMINI_API_KEY` in Colab Secrets) works only with
>   some models. Google's documentation, read in December 2026, says Gemini 3.6
>   and later accept `temperature` and ignore it. `labkit` picks the newest
>   Flash model by default, so the lab detects this and skips the temperature
>   part. To run it, name an older Gemini model that your key still offers: add a
>   cell above the setup cell with
>   `import os; os.environ["LABKIT_MODEL"] = "model-name"`, then choose
>   **Runtime → Run all**.
> - **A paid key** is also picked up if you have one set. The sweep spends 18
>   short calls, and some current models answer a `temperature` setting with an
>   error.
>
> Locally, any of these also needs `pip install -r ../_kit/requirements.txt`. A
> free tier may rate-limit 18 quick calls; if that happens, wait a minute and run
> the cell again.

## We Do: from the obvious pick to a fair one

Run these in the notebook, or in a Python shell started in the lab folder
(`import starter, sweep_data`). The functions they use are provided.

**Step 1: load the sweep.**

```python
sweep = sweep_data.generate()
starter.show_sweep(sweep)
```

```text
8,640 records (1,752 iteration timeouts), 72 configurations
tuning  Q001-Q040: 23 simple, 10 moderate, 7 complex
holdout Q041-Q120: 45 simple, 21 moderate, 14 complex
```

*Why this matters:* a recorded table makes tuning free and repeatable. The 80
holdout questions are set aside now, before anyone looks at a result.

**Step 2: take the most accurate configuration.**

```python
tune = starter.summarize(sweep.records, sweep.tune_ids)
starter.naive_best(tune)
```

You get `large-t0.3-k5-i10`: accuracy 0.950, P95 6.81 s, $0.0193 per question.
That is 2.3 seconds over the latency limit and about 13 times the cost limit
(together with the accuracy floor, these limits are the SLA).
*Why this matters:* optimizing one number picks a configuration you cannot ship.
Names read as model, `t` temperature, `k` documents retrieved, `i` iteration
budget.

**Step 3: change one parameter at a time** from the baseline
`small-t0.0-k5-i6`.

```python
for name in ("max_iterations", "retrieval_k"):
    for setting, row in starter.one_at_a_time(tune, "small-t0.0-k5-i6", name):
        print(name, setting, row["accuracy"], row["p95_s"], round(row["cost_usd"], 5))
```

| Parameter changed | Setting | Accuracy | P95 (s) | Cost per question |
|---|---|---|---|---|
| Iteration budget | 3 | 0.550 | 1.49 | $0.00074 |
| Iteration budget | 6 | 0.775 | 2.51 | $0.00102 |
| Iteration budget | 10 | 0.850 | 3.79 | $0.00130 |
| Documents retrieved | 2 | 0.725 | 2.55 | $0.00063 |
| Documents retrieved | 5 | 0.775 | 2.51 | $0.00102 |
| Documents retrieved | 10 | 0.725 | 2.98 | $0.00173 |

*Why this matters:* this is the chapter's elbow method, which TODO 1 automates.
Iterations keep paying here up to 10, later than the chapter's typical 5 to 8,
because complex questions in this data need 7 to 9 steps. Going from 5 to 10
documents costs 70% more and buys nothing: no question here needs more than four
documents, so the drop to 0.725 is noise.

**Step 4: compare temperatures.**

```python
_ = starter.temperature_slice(sweep, "small", k=5, iters=10)
```

```text
small, k=5, 10 iterations
temperature  tuning  std. error  holdout
        0.0  0.850   +/-0.056    0.838
        0.2  0.750   +/-0.068    0.875
        0.3  0.875   +/-0.052    0.863
        0.7  0.725   +/-0.071    0.750
One standard error at n = 40 is about +/-0.05 to +/-0.07; a gap between two rows is noisier still.
```

*Why this matters:* in the simulator, the true gap between 0.2 and 0.3 is half a
point. The 40 tuning questions show 0.3 ahead by 12.5 points, and the 80 holdout
questions put 0.2 ahead. We look at the holdout here only to show the noise. If
you now chose 0.2 because of it, those questions would stop being a holdout.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided*` tests passing,
20 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py` and keep their
signatures. A *row* is a dict with at least `config_id`, `accuracy`, `p95_s`,
and `cost_usd`. Accuracy differences carry floating-point noise
(`0.85 - 0.80` is `0.04999...`), so round a difference to 9 decimals before you
compare it with a threshold.

- **TODO 1, `elbow(curve, min_gain)`.** `curve` is a list of
  `(setting, accuracy)` pairs. Return the first setting whose next step gains
  less than `min_gain`, otherwise the last setting. Raise `ValueError` for fewer
  than two points, or settings that are not strictly increasing.
- **TODO 2, `pareto_front(rows, senses=SENSES)`.** `SENSES` says accuracy is
  better when higher, latency and cost when lower. Return the rows that no other
  row dominates, in input order. A dominates B if it is at least as good on every
  metric and strictly better on one, so two identical rows are both kept. Raise
  `ValueError` for a sense other than `"max"` or `"min"`.
- **TODO 3, `choose(rows, constraints, priority)`.** Keep the rows that meet
  every limit present in `constraints` (`max_p95_s`, `max_cost_usd`,
  `min_accuracy`; each inclusive; a missing key means no limit). Order them by
  `priority`, a list of `(metric, "max" or "min")`, then by `config_id`
  ascending, and return the first. If none qualifies, raise `NoFeasibleConfig`
  (provided) with `0 of <len(rows)>` in the message. Do not change the input.
- **TODO 4, `tune_then_validate(records, tune_ids, holdout_ids, constraints, priority, max_gap=0.05)`.**
  If the two ID sets overlap, raise `ValueError("tuning and holdout overlap")`.
  Choose using the **tuning IDs only** (`summarize`, then `pareto_front`, then
  `choose`), and only then summarize the chosen configuration on the holdout.
  Return a `TuneResult` (provided). `reasons` holds `"OVERFIT"` if tuning minus
  holdout accuracy is above `max_gap`, then `"SLA:accuracy"`, `"SLA:p95_s"`,
  `"SLA:cost_usd"` for each limit the holdout breaks. `verdict` is `"PASS"` when
  `reasons` is empty, otherwise `"FAIL"`. `gap` is tuning minus holdout
  accuracy, and `front_size` is the number of rows on the tuning front.

Then run `starter.report(sweep)` (or `python3 starter.py`).

### Hint Ladder

**Hint 1 (Gentle):** "Better" points different ways: accuracy up, latency and
cost down. Settle once how to compare. For TODO 4, ask which data the choice was
allowed to see.

**Hint 2 (Moderate):**
- TODO 1: walk `zip(curve, curve[1:])`.
- TODO 2: write `dominates(a, b, senses)`, and keep the rows that no *other* row
  dominates.
- TODO 3: filter, then `sorted` with a key that negates the `"max"` metrics.
- TODO 4: `summarize` (tuning), `pareto_front`, `choose`, then `summarize`
  (holdout).

**Hint 3 (Strong):**
- TODO 1: for each neighboring pair, if `round(next_acc - acc, 9) < min_gain`,
  return the earlier setting. After the loop, return the last setting.
- TODO 2: in `dominates`, start with `better = False`. For each metric, flip the
  sign if the sense is `"max"`. If `a` is worse, return `False`; if strictly
  better, set `better = True`. Return `better`. The front is
  `[r for r in rows if not any(dominates(o, r, senses) for o in rows if o is not r)]`.
- TODO 3: the sort key is
  `tuple(-r[m] if s == "max" else r[m] for m, s in priority) + (r["config_id"],)`.
- TODO 4: `gap = tune["accuracy"] - hold["accuracy"]`; it is `"OVERFIT"` when
  `round(gap, 9) > max_gap`. Then check the limits in the order accuracy, P95,
  cost.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 30 tests` and `OK (skipped=4)`: all 26 Layer 1
      tests print `ok`, with no edits to `test_lab.py`.
- [ ] `python3 starter.py` prints the report with no `not done` lines. Its lines
      match `python3 solution.py`, including:

```text
front 11 of 72
SLA accuracy-first: small-t0.3-k5-i10 tune 0.875 holdout 0.863 gap +0.012 PASS
SLA cost-first: small-t0.2-k5-i6 tune 0.800 holdout 0.688 gap +0.113 FAIL OVERFIT SLA:accuracy
```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

**Optional, not graded.** The notebook's live cell asks a real model three
made-up policy questions with 1 or 4 policy excerpts in the prompt, at
temperatures 0.0, 0.7, and 1.0 (18 calls), prints a table, and runs your
`pareto_front` on it. On plain Colab it sweeps retrieval depth only (6 calls),
because the built-in model has no temperature setting. `%run test_lab.py --live`
(locally `python3 test_lab.py --live`, at most 18 calls) passes or prints
`SKIP`. Three questions per row show the shape of a trade-off, not a
measurement.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell
prints the reference solution's report. Answer from the printed numbers.

1. Why not ship the most accurate configuration?
2. On tuning questions, temperature 0.3 beats 0.2 by 12.5 points (see We Do,
   Step 4). Should the team standardize on 0.3 for that reason?
3. Both SLA picks met every limit in tuning. Which one do you sign off?

<details>
<summary>Answers</summary>

1. It is right 95% of the time, but its P95 is 6.81 s against a 4.5 s limit and
   it costs $0.01927 per question against a $0.0015 limit. A configuration that
   breaks a hard limit is not a candidate, however accurate it is.
2. No. On the holdout, 0.2 is ahead (0.875 against 0.863), and 40 questions
   carry about 5 to 7 points of noise in each number.
3. Accuracy-first, `small-t0.3-k5-i10`. It holds up on the holdout (0.863, P95
   4.13 s, $0.00124). Cost-first scores 0.688 there, below the 0.80 floor. Its
   saving would be about $229 per million questions on the tuning numbers ($156
   on the holdout numbers). Once you use the holdout to decide between
   candidates, it has influenced the choice, so test the next change on fresh
   questions.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the three preset lines from your report: "We tuned an
assistant over 72 configurations. Here is the printed comparison. As my advisor,
which configuration should we approve, what would you check in an A/B test
before full rollout, and what is the biggest risk if we later add a router that
sends hard questions to the large model?"

## Independent challenge (optional, no solution provided)

1. **K-fold.** Split the 120 questions into 5 seeded folds. Tune on four and
   validate on the fifth, five times. Is the pick stable? Is the spread between
   folds above the chapter's 8 to 10 point warning sign, and how much spread
   would 24 questions per fold show by chance alone?
2. **Router.** Send each question to the small or the large model by its `type`,
   and compute the blended accuracy, P95, and cost. Then use a classifier that is
   right 85% of the time (seed 11). What does misrouting cost?
3. **Shifted traffic.** Use
   `sweep_data.generate(query_seed=3402, mix=(0.3, 0.3, 0.4))` as an
   out-of-distribution holdout. Does the pick you signed off still meet 4.5 s?
   What about the other two limits?
4. **Impact calculus.** Recompute the chapter's impact scores, the error counts
   behind them, and the arithmetic of its "Complete Improvement Cycle". Which
   numbers do not reconcile?

## Key Points

- The most accurate configuration broke both limits. Apply hard constraints
  first, and compare only configurations on the Pareto front.
- Iteration budget and retrieval depth saturate. Stop at the elbow.
- Write the preference order before you look at results. Accuracy-first and
  cost-first picked different configurations from the same table.
- A pick that barely clears a threshold on a small tuning set is probably lucky:
  0.800 in tuning became 0.688 on the holdout.
- The holdout must never influence selection. Configurations on the tuning front
  overstated their holdout accuracy by 4.0 points on average; across all 72 the
  average gap was -0.1 points.
- Small temperature differences on 40 questions are noise. Low temperature is the
  usual choice for factual tasks, but check the vendor's current guidance: newer
  models may ask for the default, ignore the setting, or reject it. Top-p limits
  sampling to a set of likely tokens, and some APIs refuse it together with
  temperature.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Find the elbow of a saturation curve | 3.4: one-at-a-time experiments and elbow point | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Elbow` (all) |
| Compute the Pareto front | 3.4: Pareto frontier identification | You Do, TODO 2 | `test_lab.py::TestTodo2ParetoFront` (`test_todo2_toy_front`, `test_todo2_sweep_front_ids`) |
| Select under SLA limits with a preference order | 3.4: constraint-based selection and preference-based ranking | You Do, TODO 3; the report presets | `test_lab.py::TestTodo3Choose` (`test_todo3_accuracy_first_sla`, `test_todo3_cost_first_sla`, `test_todo3_infeasible_raises`) |
| Validate on a holdout set | 3.4: overfitting, information leakage, holdout validation | We Do, Step 4; You Do, TODO 4 | `test_lab.py::TestTodo4TuneThenValidate` (`test_todo4_cost_first_overfits`, `test_todo4_selection_ignores_holdout`) |

## Further reading

- Berk Atil et al., "Non-Determinism of 'Deterministic' LLM Settings,"
  <https://arxiv.org/abs/2408.04667>. Outputs can vary even at settings expected
  to be deterministic, such as temperature 0.
- Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi, "The Curious
  Case of Neural Text Degeneration," <https://arxiv.org/abs/1904.09751>.
  Introduces nucleus (top-p) sampling.
- Google, "What's new in Gemini 3.6 Flash and 3.5 Flash-Lite,"
  <https://aistudio.google.com/docs/whats-new-gemini-3.6> (read December 2026).
  Says `temperature`, `top_p`, and `top_k` are deprecated and ignored.
