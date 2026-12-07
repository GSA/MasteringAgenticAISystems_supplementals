---
title: "Score Agent Configurations by Cost per Successful Task, Category by Category"
chapter: "3.10"
knowledge_items:
  - "3.10: input and output tokens measured separately and priced asymmetrically, plus per-call API fees (cost per interaction)"
  - "3.10: execution efficiency (contributing steps / total steps) and trajectory waste from redundant and dead-end steps"
  - "3.10: cost and tokens per successful task (inverse token efficiency ratio), compared within task categories and normalized to a task mix"
  - "3.10: step and token reduction tracked with accuracy to separate true from harmful over-optimization, including router-first model selection"
prerequisites:
  - "Chapter 3.10 (efficiency half) read first; Lab 3.4 (Pareto tuner) helps but is not required"
  - "Comfortable reading Python dicts, lists, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md for the live cell"
learning_objectives:
  - "Price a recorded agent run from its per-step input and output tokens and tool calls, separating token cost from API fees"
  - "Measure a run's execution efficiency and attribute wasted tokens to redundant and dead-end steps"
  - "Build a per-category scorecard of cost and tokens per successful task across agent configurations"
  - "Judge a candidate configuration against a baseline per category and at a production task mix, rejecting step or token cuts that lose accuracy"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.10: Cost-per-Success Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.10_cost_per_success_scorecard/lab.ipynb)

> **Synthetic data only.** The county, its help desk, every task, run, and price
> in this lab are made up. Do not paste agency data into the lab, a prompt, or
> the notebook.

## Objectives

By the end of this lab you will be able to:

1. Price one recorded agent run from the input and output tokens of each step
   and its tool calls, and say how much is tokens and how much is per-call fees.
2. Measure a run's execution efficiency, and count the tokens spent on repeated
   or dead-end steps.
3. Build a scorecard of cost and tokens per *successful* task, one row per task
   category and agent configuration.
4. Judge a candidate configuration against a baseline, per category and at the
   real task mix, and reject cuts in steps or tokens that lose accuracy.

## Scenario

You evaluate agents for the fictional Riverbend County Benefits Help Desk. Its
assistant answers FAQs, runs eligibility checks that pull household and wage
records (billed per request), and summarizes uploaded documents. The team
recorded four configurations on one 36-task benchmark. One vendor says its
pruned setup "cuts tokens 83%", and another says the small model "is 20 times
cheaper". Before the county budgets for 1.2 million tasks a year, you must say
which configuration buys the most *successful* work per dollar.

`runlog_data.py` generates the logs from fixed rules, and **the rate card is
fictional**: it is not any provider's price list.

| Configuration | What it is |
|---|---|
| `baseline` | Large model, long instructions and tool descriptions |
| `lean` | Large model, shorter instructions, no unneeded steps |
| `pruned` | Like `lean`, but skips the rules lookup, keeps only the last step in history, and truncates documents |
| `small` | A model with one twentieth the token price |
| `router` | Built in We Do 4: a small model sends each task to `small` or `lean` |

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. Everything graded works offline. Only the
live comparison and Layer 2 need a model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`).

```bash
cd labs/3.10_cost_per_success_scorecard
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then names the next TODO
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other files are provided: `runlog_data.py` (the
data) and `runlog_helpers.py` (display, router, live comparison, and report).

## We Do: read the runs before you score them

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `runs = load_runs()`).

**Step 1: read one trajectory.** Run `show_run(runs, "baseline-E01")`. Input
grows from 1,870 to 3,530 tokens. The `uses` column lists the earlier steps each
step relied on: nothing relies on step 3 (`check_appeals`) or on step 5, which
repeats step 2's `get_income` call. *Why this matters:* efficiency lives in the
trajectory, and history that grows with every step is context bloat.

**Step 2: look at the naive table.** Run `naive_table(runs)`. Tokens per task
are 11,837.8 for `baseline`, 3,035.6 for `lean`, 2,031.7 for `pruned`, and
4,723.9 for `small`. *Why this matters:* this is the "count tokens and rank"
habit the chapter warns against. It has no prices, no success, and no
categories.

**Step 3: read the rate card.** Run `show_prices()`. The large model
(`frontier`) costs $2.00 per million input tokens and $8.00 per million output
tokens, the small one $0.10 and $0.40. Each `get_household` or `get_income` call
costs $0.003, and each `check_appeals` call $0.001. *Why this matters:* in this
card output costs four times input, and per-call fees can outweigh tokens.

**Step 4: compose the router.** Run `router = compose_router(runs)`, then
`show_run(router, "router-E11")`. For each task, a small routing call is placed
in front of the recorded run of whichever configuration the router chose:
lookups go to `small`, the rest to `lean`. The router took eligibility task E11
for a lookup, so it got `small`'s run, retry and failure included. *Why this
matters:* router-first design, evaluated from recordings, is only as good as its
classifier. This shortcut is valid only because every configuration ran the same
tasks and a run does not change with how it was chosen.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
21 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly.

- A **run** is a dict: `run_id`, `config`, `task_id`, `category`, `success`,
  `token_source`, `steps`.
- A **step** is a dict: `i`, `kind` (`tool`, `answer`, or `route`), `model`,
  `in_tokens`, `out_tokens`, `tool` (or `None`), `args`, `obs_tokens`, `uses`.
- Every step is one model call.

**TODO 1, `run_cost(run, prices=PRICES)`.** Return a dict:

- `in_tokens`, `out_tokens`, `total_tokens`, `llm_calls`, `tool_calls`;
- `token_usd`: for each step, `in_tokens × in_per_m / 1e6` plus
  `out_tokens × out_per_m / 1e6`, at that step's own model's rates;
- `fee_usd`: the sum of `prices["tool_fees"].get(tool, 0.0)` over tool calls;
- `usd`: `token_usd + fee_usd`;
- `token_source`: the run's value, or `"reported"` if it has none.

Raise `ValueError` for an unknown model (name it in the message) or a negative
token count.

**TODO 2, `waste_profile(run)`.**

- Skip `route` steps: they count only in cost.
- *Useful* steps are the last `answer` step plus everything reachable from it
  through `uses`.
- A tool step that is not useful and whose tool and args appeared in an earlier
  step is **redundant**. Compare args regardless of key order. Every other step
  that is not useful is **dead_end**.
- Return `total_steps`, `useful`, `redundant`, `dead_end`,
  `exec_eff` (useful ÷ total), and `wasted_tokens` (input plus output tokens of
  the steps that are not useful).
- Raise `ValueError` if the run has no `answer` step.

**TODO 3, `scorecard(runs, prices=PRICES)`.** Return a list with one row (dict)
per `(config, category)` pair that has runs: configurations in the order they
first appear, then `CATEGORIES` order. Do not change the input. Raise
`ValueError` for an unknown category.

| Row key | Value |
|---|---|
| `config`, `category`, `n`, `successes` | the group and its counts |
| `success_rate` | successes ÷ n |
| `tokens_per_task`, `cost_per_task` | totals ÷ n |
| `out_share` | output tokens ÷ all tokens |
| `llm_calls_per_task`, `tool_calls_per_task`, `steps_per_task` | totals ÷ n (`steps` as TODO 2 counts them) |
| `exec_eff` | pooled: all useful steps ÷ all steps |
| `fee_share` | fees ÷ total cost |
| `cost_per_success`, `tokens_per_success` | total ÷ successes, or `None` with no successes |
| `estimated` | `True` if any run in the group has estimated tokens |

**TODO 4, `judge(card, baseline, candidate, mix, max_drop=0.10)`.** `card` is a
scorecard and `mix` gives each category's share of real traffic. Raise
`ValueError` unless the mix keys are exactly `CATEGORIES` and the weights sum
to 1 (within 1e-9), or if either configuration lacks a category.

Return `{"rows": [...], "decision": ...}` with four rows, one per category in
order and then `MIX`. Each row has:

- `category`;
- `step_reduction`: `1 − candidate steps ÷ baseline steps`, and
  `token_reduction` the same way for tokens (both per task);
- `success_delta`: candidate success rate minus baseline success rate;
- `baseline_cps` and `candidate_cps` (cost per success);
- `cps_change`: `candidate_cps ÷ baseline_cps − 1`, or `None` if either is
  `None`;
- `verdict`: `HARMFUL` if `success_delta < -max_drop`, otherwise `GAIN` if
  `cps_change < 0`, otherwise `NO_GAIN`.

The `MIX` row uses mix-weighted per-task values. Its cost per success is
weighted cost per task ÷ weighted success rate, a ratio of sums, **not** a
weighted average of the three categories' cost per success. The decision is
`REJECT` if any category row is `HARMFUL`, else `ADOPT` if the `MIX` row is a
`GAIN`, else `HOLD`.

The default `max_drop` of 0.10 tolerates one extra failure in 12 tasks (8.3
points) and rejects two.

Then run `report(runs)`. It composes the router itself and prints the scorecard,
the share of wasted tokens per configuration, one decision per candidate, the
Pareto front, and annual figures.

### Hint Ladder

**Hint 1 (Gentle):** A cost means something only next to what it bought. For
every ratio, ask what its denominator is. For every run, ask which steps bought
the answer.

**Hint 2 (Moderate):**
- TODO 1: one loop over the steps, with two price lookups (model and tool).
- TODO 2: walk backward from the final answer through `uses`, then scan forward
  with a `seen` set of `(tool, json.dumps(args, sort_keys=True))`.
- TODO 3: group the runs by `(config, category)` and reuse TODOs 1 and 2.
- TODO 4: index the card by `(config, category)`, then form weighted sums.

**Hint 3 (Strong):**
- TODO 2, finding the useful steps:

  ```python
  todo = [final["i"]]
  while todo:
      i = todo.pop()
      if i not in useful:
          useful.add(i)
          todo += by_i[i]["uses"]
  ```

- TODO 2, classifying: add *every* tool step's key to `seen`, but classify only
  the steps that are not useful. A first attempt that was thrown away is waste.
- TODO 3: add up costs per group first, divide once at the end.
- TODO 4: `cpt = sum(mix[c] * row[c]["cost_per_task"] for c in mix)`, the same
  for `success_rate`, then `cps = cpt / sr if sr else None`. A category row is
  the same calculation with all the weight on one category.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 29 tests` and `OK (skipped=3)`: all
      26 Layer 1 tests print `ok` (5 guided, 5 each for TODOs 1 to 3, 6 for
      TODO 4), with no edits to `test_lab.py`.
- [ ] `python3 starter.py` prints the report with no "not done" message,
      including exactly:

  ```text
  DECISION lean: ADOPT | harmful: none | mix cost/success -71.7% | mix success +0.0 pts
  DECISION pruned: REJECT | harmful: eligibility, summary | mix cost/success -76.0% | mix success -8.3 pts
  DECISION small: REJECT | harmful: eligibility, summary | mix cost/success -87.2% | mix success -7.5 pts
  DECISION router: ADOPT | harmful: none | mix cost/success -83.3% | mix success -1.7 pts
  PARETO (production mix): lean, small, router
  PICK (success >= 0.95): router at $0.004596 per success
  ```

- [ ] With a model backend: the live cell (locally, `python3 starter.py --live`)
      prints two rows, labeled `est.` on Colab, and Layer 2 passes 3 of 3.
      Without a backend both print `SKIP`, and Layer 1 alone completes the lab.

**About the live part.** A tiny help-desk agent answers four questions in two
styles, `verbose` and `concise`. The prompts differ only in the style line, so
the difference shows up mostly in output tokens. The live cell makes 8 model
calls and Layer 2 makes 8 more.

- Colab's model reports no token usage, so `labkit` estimates tokens as
  characters ÷ 4 and the rows say `est.`. Backends that report usage show
  `reported`.
- An estimate sees only the text you can see. Tokens a model spends "thinking"
  without showing them are not in it, and where a backend does report them, a
  short reply may not mean few output tokens.
- The dollars come from the fictional rate card, even on a free backend.
  **Compare styles; do not forecast a bill.**
- Success is a simple check: the last `ANSWER:` line contains the expected text.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell near
the end runs the reference solution's report on the recorded runs. Read it and
answer:

1. Which configuration used the fewest tokens, and should the county buy it?
2. Why does the small model lose to `lean` on eligibility, measured per
   success?
3. At 1.2 million tasks a year, compare `lean` and `router`. What would make you
   choose `lean`?

<details>
<summary>Answers</summary>

1. `pruned`, at 2,031.7 tokens per task averaged over the 36 benchmark tasks
   (83% fewer than `baseline`). No: it is `REJECT`ed, because eligibility
   success fell from 11 to 7 of 12, and summary success from 11 to 9.
2. Retries and repeated wage-record pulls. Per-call fees are 91.9% of its
   eligibility cost, so a cheap model barely helps. It is cheaper per task
   ($0.0147 against $0.0168) but dearer per success ($0.0220 against $0.0183).
3. Annual spend is $9,077 for `lean` and $5,285 for `router`, but `router`
   completes 20,000 fewer tasks, because E11 was misrouted. If one failed task
   costs staff more than about $0.19, `lean` is cheaper overall. That figure
   rests on a single task in 12, so measure the router's error rate on far more
   tasks before relying on it.

The mix matters too. If the three categories were equally common, cost per
success would be $0.009184 for `pruned` and $0.009202 for `router`, so `pruned`
would look slightly cheaper. At the county's real mix (70% lookups) `router` is
clearly cheaper, and `pruned` is rejected either way for losing successes.

</details>

**Chat companion (optional):** paste the `DECISION` and `ANNUAL` lines into your
own ChatGPT, Claude, or Gemini with: "Here are cost-per-success results for four
agent configurations. Which would you fund, and what would you measure in month
one?"

## Independent challenge (optional, no solution provided)

1. **Caching.** Pretend `small` cached its tool results: zero out the tokens and
   fees of its redundant steps, then judge it again. Does the verdict change?
2. **Fabrication beside cost.** Label eligibility answers as correct,
   unsupported, or fabricated (use made-up labels), and report the fabricated
   rate next to cost per success (chapter §Measurement Metrics).
3. **Drift.** Grow each step's history by 200 tokens per week, and flag the
   first week in which tokens per task exceed the starting value by 50% (chapter
   §Common Misconceptions, on baselines that go stale).

## Key Points

- Price input and output separately and add per-call fees. Fees are 92% of
  `small`'s eligibility cost.
- Execution efficiency exposes hidden waste: 35.5% of the baseline's tokens went
  to redundant or dead-end steps.
- Rank by cost per *successful* task within each category. On eligibility,
  `small` is cheaper per task than `lean` but costlier per success.
- A cut is an optimization only if accuracy holds. `pruned` cut eligibility
  steps by 50% and lost 4 of 11 successes.
- Report at the real task mix and check every category: an overall average can
  show a gain while one category is badly harmed.
- Live Colab tokens are estimates (characters ÷ 4) on a free backend.
- With 12 tasks per category, these verdicts are screens, not proofs (Lab 3.2
  shows how repeated trials change that).
- Outside this lab, prompt caching, tiered memory, trimmed tool descriptions,
  quantization, and batching also change the bill. Measure each change the same
  way: cost per success, by category.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Price a run, tokens apart from fees | 3.10: asymmetric token pricing plus per-call API fees | We Do, Step 3; You Do, TODO 1; live comparison | `test_lab.py::TestTodo1RunCost` (all 5); `TestLive.test_live_records_price_and_label` |
| Execution efficiency and wasted tokens | 3.10: execution efficiency and trajectory waste | We Do, Step 1; You Do, TODO 2 | `test_lab.py::TestTodo2WasteProfile` (all 5) |
| Per-category cost and tokens per success | 3.10: cost per successful task, within categories | We Do, Step 2; You Do, TODO 3 | `test_lab.py::TestTodo3Scorecard` (all 5); the report's scorecard |
| Judge a candidate against the baseline | 3.10: reduction tracked with accuracy, router-first selection | We Do, Step 4; You Do, TODO 4 | `test_lab.py::TestTodo4Judge` (all 6); the `DECISION` and `PICK` lines |

## Further reading

- Yuan-An Xiao, Pengfei Gao, Chao Peng, and Yingfei Xiong, "Reducing Cost of LLM
  Agents with Trajectory Reduction" (the AgentDiet paper the chapter cites),
  FSE 2026, <https://arxiv.org/abs/2509.23586>.
- Zhexuan Wang et al., "AgentDropout: Dynamic Agent Elimination for
  Token-Efficient and High-Performance LLM-Based Multi-Agent Collaboration,"
  ACL 2025, <https://aclanthology.org/2025.acl-long.1170/>.
