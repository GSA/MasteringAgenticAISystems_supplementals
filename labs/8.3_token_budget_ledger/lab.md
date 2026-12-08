---
title: "Build a Token Cost Ledger That Prices Prompt Caching and Caps Each Tenant's Budget"
chapter: "8.3"
knowledge_items:
  - "8.3: asymmetric input/output token pricing and the production paradox where repeated static context makes input the larger cost"
  - "8.3: prompt caching economics: stable prefixes, cached-read discounts, cache-write premiums, TTL, and hit rate driven by conversation depth"
  - "8.3: three-tier token monitoring (request, feature, organization) with middleware metering and drill-down from a cost anomaly to its root cause"
  - "8.3: budget versus actual at the organization level: burn rate, month-end forecast, threshold and forecast alerts, and hard caps per tenant"
prerequisites:
  - "Chapter 8.3 read first; Lab 3.10 (cost per successful task) helps but is not required"
  - "Comfortable reading Python functions, dicts, and a small class"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Price a model call from its input, cached-read, cache-write, and output tokens on a rate card, and reject inconsistent usage records"
  - "Simulate a prompt-prefix cache with a TTL and decide from hit rate and break-even whether caching saves or costs money for a traffic pattern"
  - "Implement a per-tenant budget guard that computes burn rate and month-end forecast, fires threshold and forecast alerts once, and blocks calls that would breach the cap"
  - "Trace a cost spike from organization to feature to request level, and meter live calls with an honest estimated-or-reported token source"
estimated_lab_time: "45-60 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 8.3: Token Cost Ledger

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/8.3_token_budget_ledger/lab.ipynb)

> **Synthetic data only.** The county, its offices, the traffic, and every price
> in this lab are made up. Do not paste agency data into the lab, a prompt, or
> the notebook.

## Objectives

By the end of this lab you will be able to:

1. Price one model call from its four kinds of token (uncached input, cached
   read, cache write, output), and refuse a usage record that cannot be right.
2. Simulate a provider's prompt-prefix cache, and decide from the hit rate and
   the break-even point whether caching saves money or costs money.
3. Build a budget guard for each office that tracks burn rate and month-end
   forecast, raises each alert once, and stops a call that would not fit.
4. Trace a cost spike from the whole organization down to single requests, and
   meter real calls while saying honestly whether each token count was reported
   or estimated.

## Scenario

You run the shared AI assistant platform for Harborview County, a fictional
county. Three program offices share it: permits (FAQ chat), benefits (case
summaries), and records (letter drafting). Finance wants each office's model
spending priced correctly, forecast before month-end, and capped. Last month the
benefits office's daily bill nearly tripled after a prompt change, and nobody
noticed until a threshold alert fired days later.

All prices in this lab come from a fictional rate card, so you learn the
arithmetic without anchoring on a vendor's price that will change.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. The graded work runs offline. The live cells
and Layer 2 also need one model backend (a free `GEMINI_API_KEY`, or Ollama; see
`labs/_kit/README.md`).

```bash
cd labs/8.3_token_budget_ledger
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then shows open TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**The rate card, FRC-26** (fictional; dollars per 1,000,000 tokens):

| Model | Input | Cache read | Cache write | Output |
|---|---|---|---|---|
| `fict-large` | 2.40 | 0.24 | 3.00 | 12.00 |
| `fict-small` | 0.20 | 0.02 | 0.25 | 0.80 |

Monthly budgets: permits $1.00, benefits $6.00, records $2.50.

**Two conventions the whole lab uses:**

- **What the counts mean.** `input_tokens` counts **all** prompt tokens,
  including cache reads and writes. `output_tokens` includes billed hidden
  reasoning tokens. Providers report this differently (one counts cached tokens
  inside the prompt count, another separately); normalizing them is the meter's
  job.
- **Money is never a float.** Every amount is a Python `Decimal`. A whole number
  of tokens times a two-decimal price per million is exact, so nothing is rounded
  while pricing or adding. Only printing rounds (half up, six decimal places
  unless the output shows more or fewer). Burn rate and forecast divide, so they
  use Decimal's 28-digit precision.

The dollars are what this traffic would cost at FRC-26 rates, not a bill.

## We Do (Guided)

The code for these steps is provided in `ledger_tools.py`, and the data is in
`econ_data.py`. Run each step in the notebook, or in a Python shell started in
the lab folder (`from starter import *`).

**Step 1: asymmetry, paradox, compounding.** Run `print_asymmetry()`. A short
question with a long answer costs $0.0033648, and 95.2% of that is output:
cutting output by 20% saves 18.90%, cutting input by 20% saves 0.93%. Now give
the request a heavy static prompt (12,180 tokens in, 420 out) and 85.3% of the
cost is input. On a $10,000 input and $2,000 output month, a 30% cut is worth
$3,000 on input and $600 on output. Four cuts of 20%, 15%, 10% and 5% make
41.86%, not 50%.

*Why this matters:* an output token costs more because the model generates the
answer one token at a time. That fixes the price per token, not which side of
your bill is larger. The traffic decides that.

**Step 2: is `len/4` a token count?** Run `print_estimate_table(load_counts())`.
It compares `ceil(characters / 4)` with the counts of a real tokenizer for six
kinds of text. The two prose samples (English and Spanish) come out below the
estimate; JSON, numbers, code, and ID strings come out above it, the ID strings
at about twice the estimate. The recording was made with OpenAI's open
`tiktoken` tokenizer, not with the model you are connected to, and the first two
lines of the table say so. Then run `again = recount(llm)`: on a backend that
reports usage it measures the six texts on your model (7 calls), and
`print_estimate_table(again)` shows them; on plain Colab it stops after one probe
call with a `SKIP` line and returns `None`.

*Why this matters:* a meter that stores a number must also store which kind of
number it is.

**Step 3: three-tier drill-down.** Run
`print_drill_down(drill_down(LOG, quick_cost))`. The log holds 812 requests over
14 days, and `quick_cost` is the chapter's Tier 1 formula.

- Tier 3 (organization): day 9 jumps from $0.216849 to $0.461649.
- Tier 2 (feature): `case_summary` goes from $0.131837 to $0.376637.
- Tier 1 (request): the costliest requests all use prompt `v2-fullcatalog`, and
  the average input went from 3,570.17 to 11,370.17 tokens.

*Why this matters:* each tier narrows the next question. Without the request
level you would know that costs rose, but not that a prompt change did it.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
24 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the parts marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. Helpers you may use are provided:
`rate_for` and `token_count` (they raise `ValueError` for a missing price or a
bad count), `money` (the same for amounts), and `PER_MILLION`.

**TODO 1, `price_usage(usage, model, rates=RATE_CARD)`.** Return a dict with
`input_usd`, `cache_read_usd`, `cache_write_usd`, `output_usd`, and
`total_usd`, as unrounded `Decimal` amounts.

- Uncached input is `input_tokens - cache_read_tokens - cache_write_tokens`. The
  two cache keys are optional and default to 0; `input_tokens` and
  `output_tokens` are required.
- Raise `ValueError` for an unknown model, a count that is missing, negative or
  not a whole number, or cache reads plus writes above `input_tokens`. Nothing
  unpriceable may come out as free.

**TODO 2a, `simulate_prefix_cache(requests, ttl_s, min_prefix_tokens=1024)`.**
Each request has `t` (seconds), `prefix_key`, and `prefix_tokens`, sorted by
`t`. Return one status per request:

- `"none"` if `prefix_tokens < min_prefix_tokens`;
- `"hit"` if the same key was last used at most `ttl_s` seconds ago;
- `"write"` otherwise (every cacheable miss writes).

Both hits and writes set the key's last use to `t`: use restarts the TTL.

**TODO 2b, `break_even_hit_rate(model, rates=RATE_CARD)`.** Return, as a float,
the hit rate `h` at which caching costs the same as not caching:
`h * read + (1 - h) * write = input`. Return `0.0` when a write costs no more
than ordinary input. Otherwise raise `ValueError` if a cached read is not
cheaper than ordinary input, because then no hit rate pays for the writes.

**TODO 3, `BudgetGuard`.** The constructor is provided (`budgets`, `clock`,
`days_in_month=30`, `alert_levels=(0.5, 0.8, 1.0)`). `clock()` is the number of
days elapsed in the month.

- `record(tenant, usd)`: add the spend and return the alerts that fire now, each
  once per tenant. Thresholds come first, lowest first (`"threshold:50"` when
  spend reaches half the budget, then 80 and 100), then `"forecast"` when the
  forecast is above the budget. Raise `ValueError` for an unknown tenant or a
  bad amount, and add nothing.
- `burn_rate(tenant)`: spend divided by the elapsed days, never by less than
  one day. The floor stops day-0 panics.
- `forecast(tenant)`: burn rate times the days in the month.
- `allow(tenant, est_usd)`: `True` if spend plus the estimate is at most the
  budget. Raise `ValueError` for an unknown tenant or a bad estimate.

**Then run what you built:** `show_cache_reports()`, `show_replay()`, and
`demo_live(llm)`.

`demo_live` puts your guard in front of the real model with the provided
`MeteredLLM`. Before each call the meter prices an estimate (`ceil(characters /
4)` input tokens plus 150 output tokens) and asks `allow`. If the answer is no,
it raises `BudgetBlocked` and the model is never called. After the call it books
the provider's counts, tagged `reported`, or its own estimate, tagged `est.`
Plain Colab reports no counts, so every row there says `est.` A call that fails
is still booked at its estimate, because a provider may bill a call whose reply
never reached you.

Read the two limits in the `MeteredBase` docstring before you call this a hard
cap in your own system:

1. The check runs on an **estimate**. The last call it admits can overshoot the
   budget by the difference between the real cost and the estimate.
2. `allow` and `record` are **two separate steps**. One meter in one thread is
   safe; concurrent callers could all pass the check before any of them records.

A reasoning model may also bill hidden thinking tokens that a backend does not
include in the counts it passes on. In that case even a `reported` row can be
too low; reconcile your ledger against the provider's invoice.

### Hint Ladder

**Hint 1 (Gentle):** Every dollar figure is tokens times a rate, but which tokens
get which rate? For the cache, what does the provider remember, and for how long?
For the guard, what does "on track" mean on day 10 of 30?

**Hint 2 (Moderate):**
- TODO 1: validate first, then subtract both cache counts from `input_tokens`
  before you price the rest.
- TODO 2a: one dict, `last_used`, keyed by prefix. Compare `t - last_used[key]`
  with `ttl_s`.
- TODO 2b: write the cost of a cacheable token with caching, set it equal to the
  cost without, and solve for `h`.
- TODO 3: `self.fired[tenant]` is a set, and `forecast` reuses `burn_rate`.

**Hint 3 (Strong):**
- TODO 1: `card = rate_for(model, rates)`; read each count with `token_count`,
  giving a default of 0 only to the two cache keys; each part is
  `tokens * card[kind] / PER_MILLION`; add the parts with
  `sum(parts.values(), Decimal(0))`.
- TODO 2a: `if tokens < minimum: "none"`; `elif key in last_used and t -
  last_used[key] <= ttl_s: "hit"`; else `"write"`. Set `last_used[key] = t` after
  a hit or a write only.
- TODO 2b: `h = (write - input) / (write - read)`, after the two edge cases.
- TODO 3, `record`: check the tenant; `self.spent[tenant] += money(usd)`; start
  an empty list; for each level build `tag = f"threshold:{round(level * 100)}"`
  and, if spend has reached `level * budget` and the tag is not in `fired`, add
  it to both. After the loop do the same for `"forecast"` with
  `self.forecast(tenant) > budget`.
- TODO 3, the rest: call `check_tenant` first, and use `self.elapsed_days()` with
  `max(..., Decimal(1))`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 30 tests` and `OK (skipped=2)`: all
      28 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 6 for TODO 2, 8 for
      the TODO 3 guard, and 5 that try to overspend), with no edits to
      `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass too: two metered calls carry the
      right `reported` or `estimated` tag, and a small sandbox budget blocks a
      call within 8 prompts. They make at most 10 model calls. This counts
      whenever a model backend exists, which is always the case in Colab.
      Without a backend they skip, and Layer 1 alone counts.
- [ ] `show_cache_reports()` prints: steady traffic 43 hits and 9 writes, hit
      rate 82.69%, savings 35.35%; sparse and volatile traffic 0 hits, savings
      -12.61%; break-even hit rate 21.74%.
- [ ] `show_replay()` prints exactly two alerts:
      `day 12 benefits forecast (cas-12-06)` and
      `day 14 benefits threshold:50 (cas-14-02)`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The cost checks for TODO 2, and the TODO 3 tests that use the log or the
meter, also need your TODO 1.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution's `report()`, which prints four sections: price
levers, the drill-down, caching on three traffic patterns, and the alert
timeline. It makes no model calls. Read it and answer:

1. Input costs $10,000 a month and output $2,000. You can fund one 30% cut. Which?
2. Steady session traffic hits the cache 82.69% of the time and saves 35.35%.
   Sparse traffic, with 7 minutes between turns and a 5-minute TTL, costs 12.61%
   *more* than no caching. Should the county turn caching on everywhere?
3. The prompt changed on day 9. When did each alert fire, and what would you add?

<details>
<summary>Answers</summary>

1. The input cut: it saves $3,000 a month against $600 for the output cut. Price
   per token says output; your own token mix says input.
2. No. Turn it on where the expected hit rate is above 21.74%. Otherwise keep the
   prefix stable (no timestamp at the top of the prompt) or use a longer TTL, and
   check what the longer TTL costs to write.
3. The forecast alert fired on day 12, three days after the change. The 50%
   threshold alert fired only on day 14. The forecast averages the whole month so
   far, so eight cheap days hide the jump. Add a forecast over a short trailing
   window, and a per-feature day-over-day check (Tier 2).

</details>

**Chat companion (optional):** paste the alert timeline and the caching table
your run printed into your own ChatGPT, Claude, or Gemini and ask: "These come
from a test platform with made-up prices. Which two controls should we adopt
first, and what should trigger a hard cap?"

## Independent challenge (optional, no solution provided)

1. **Faster forecast.** Add a trailing 3-day burn-rate forecast and find the day
   it first fires for `benefits`.
2. **Downgrade before blocking.** At 90% of a budget, send simple requests to
   `fict-small` with a keyword router, and report the dollars saved on the replay
   (chapter §Optimization 4).
3. **Context trimming.** Re-price days 9 to 14 with `case_summary` input cut to
   its day-8 level plus 1,200 retrieved tokens (chapter §Optimization 2).
4. **Audit a case study.** Rebuild the chapter's four-step optimization sequence
   from its per-request token counts, on FRC-26, and check that each monthly
   figure follows from the one before.
5. **Concurrent callers.** Add `reserve` and `settle` steps under a
   `threading.Lock`, so that 50 threads cannot jointly pass a budget meant for
   10 calls.

## Key Points

- Price tokens by kind: uncached input, cached read, cache write, and output.
  Output costs more per token, yet repeated static context can still make input
  the larger bill.
- Caching pays only above the break-even hit rate, and the hit rate comes from
  traffic (session depth, gaps against the TTL) and from prefix stability. A
  timestamp at the top of the prompt, or a TTL shorter than the gap between
  turns, makes caching a surcharge.
- Alerts on spend-to-date fire late. A forecast alert fires earlier, and a cap
  must act *before* the call, using an estimate, with a known overshoot.
- Record where each token count came from (`reported` or `estimated`).
  `len/4` drifts by content type and cannot see hidden reasoning tokens.
- A budget guard fails closed: an unknown price, a missing count, or a failed
  call never turns into free spend.
- Output levers (length and format guidance) shrink what the model writes; input
  levers (caching, retrieval, pruning) shrink or discount what you resend. A
  `max_tokens` limit alone truncates an answer; it does not make it concise.
- Cuts compound: the total is one minus the product of (one minus each cut). A
  one-point quality dip that is within run-to-run noise is not by itself a reason
  to roll back; measure again (Lab 3.2).

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Price a call with cache reads and writes | 8.3: asymmetric pricing and the production paradox | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1PriceUsage` (all 5) |
| Simulate a prefix cache and judge break-even | 8.3: prompt caching economics | You Do, TODO 2; `show_cache_reports` | `test_lab.py::TestTodo2PrefixCache` (all 6) |
| Budget guard with burn rate, forecast, alerts, and cap | 8.3: budget versus actual, forecasts, alerts, caps | You Do, TODO 3; `show_replay`; `demo_live` | `test_lab.py::TestTodo3BudgetGuard` (all 8); `TestTodo3Overspend` (all 5); `TestLive.test_live_hard_cap_blocks_before_call` |
| Drill down a spike and meter live calls honestly | 8.3: three-tier monitoring with middleware metering | We Do, Steps 2 and 3; `demo_live` | `test_lab.py::TestGuided.test_drilldown_finds_spike`; `TestGuided.test_estimate_table_math`; `TestLive.test_live_meter_records_honest_source` |

## Further reading

Real caching rules and prices differ from FRC-26 and change often. These pages
were checked on 2026-12-07; treat what they say as of that date.

- OpenAI, "Prompt caching,"
  <https://developers.openai.com/api/docs/guides/prompt-caching>. Cached tokens
  are reported inside the input token count.
- Anthropic, "Prompt caching,"
  <https://platform.claude.com/docs/en/build-with-claude/prompt-caching>. The
  `input_tokens` field leaves out cache reads and writes.
- Google, "OpenAI compatibility" (Gemini API),
  <https://ai.google.dev/gemini-api/docs/openai>. The endpoint labkit's `gemini`
  backend uses.
- OpenAI, `tiktoken`, <https://github.com/openai/tiktoken>. The tokenizer behind
  the recorded counts in `fixtures/recorded_counts.json`.
