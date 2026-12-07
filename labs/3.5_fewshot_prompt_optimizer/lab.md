---
title: "Build a Few-Shot Prompt Optimizer for a Benefits Message Router, with a Curated Demo Pool and a Held-Out Test"
chapter: "3.5"
knowledge_items:
  - "3.5: systematic prompt optimization as an evaluation-driven selection loop over prompt variants with strict dev/test separation, token-cost tie-breaks (multi-objective), and a check for dev-set optimism"
  - "3.5: few-shot demonstration selection: similarity-based retrieval versus fixed examples, label balance, and order with the most representative example last (recency bias)"
  - "3.5: demonstration and training-data quality: rejection-style filtering of logged interactions by objective outcome rather than explicit ratings, removing mislabeled, unresolved, duplicate, and test-leaking records"
  - "3.5: one targeted clarifying instruction versus zero-shot, and few-shot versus fine-tuning (curated records exported as SFT data; under about 1,000 trajectories favors few-shot)"
prerequisites:
  - "Chapter 3.5 read first (3.1A helpful, not required)"
  - "Comfortable reading Python functions, dataclasses, and dicts"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Curate a demonstration pool from logged router decisions using objective outcomes, record a reason for every rejected record, and export the pool as SFT training records"
  - "Implement similarity-based demonstration selection with a per-label cap and most-similar-last ordering"
  - "Implement a prompt-configuration search that selects on the dev split only, breaks ties on prompt tokens, evaluates the test split once, and flags dev-set optimism"
  - "Compare zero-shot, a one-sentence clarification, fixed few-shot, and similarity-selected few-shot on a live model, and decide what to ship and whether fine-tuning is warranted"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.5: Few-Shot Prompt Optimizer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.5_fewshot_prompt_optimizer/lab.ipynb)

> **Synthetic data only.** The office, the residents, the messages, and the logs
> in this lab are made up. Do not paste agency data into the lab, a prompt, or
> the notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn logged routing decisions into a pool of examples you can trust, using
   what actually happened rather than ratings, with a stated reason for every
   record you drop, and export the pool as fine-tuning data.
2. Pick examples that resemble each new message, with no queue taking more than
   its share and the closest match placed last.
3. Compare prompt configurations on a development (dev) set, break ties on prompt
   size, look at the test set once, and warn when the dev score was too good to
   be true.
4. Compare no examples, one added sentence, fixed examples, and similar examples
   on a real model, and decide what to ship and whether fine-tuning is worth it.

## Scenario

You maintain the message router for the Harbor County Benefits Contact Center, a
fictional office. An agent reads each resident message and hands it to one of
four specialist queues. Senior staff follow two unwritten routing rules that the
router keeps missing. Misrouted login problems bounce between teams, and a missed
hearing date can cost a family its coverage. Leadership wants a better prompt by
Friday, and someone has already said "just fine-tune it." You will build the
optimizer that decides with evidence and does not fool itself on a six-item dev
set.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/3.5_fewshot_prompt_optimizer
pip install -r requirements.txt
python3 starter.py     # shows the data and the simulation, lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other modules are provided: `router_data.py`
(messages and logs), `router_tools.py` (prompt layout, label parser, BM25
scoring, simulation) and `router_reports.py` (the printed tables).

**Model calls.** One pass through the notebook makes about 55 calls: 12 in We
Do, about 29 in the study (replies already seen are reused from a local cache),
and 14 in Layer 2. The notebook cells are limited so that one pass cannot exceed
60. Locally, `python3 starter.py` with a backend makes the 12 We Do calls, or
none if they are already cached.

## We Do: from one sentence to a few examples

Run these in the notebook, or in a Python shell started in the lab folder
(first `import starter`, then
`import labkit; llm = labkit.connect(call_budget=60, required=False)`).

**Step 1: meet the data.**

```python
starter.show_data()
```

You see four queues, six dev messages, six test messages, and a summary of 33
logged decisions. The gold labels follow two house rules that the queue
descriptions never mention:

- **R1:** hearings, terminations, and deadlines within 7 days go to ESCALATE.
- **R2:** login and verification-code problems go to ACCOUNT, even when there is
  an error code.

*Why this matters:* dev chooses, test confirms once, and the logs supply the
demonstrations (the examples placed in the prompt).

**Step 2: one sentence versus none.**

```python
starter.compare_zero_shot(llm)     # 12 model calls, cached
```

`zero_shot` sends only the instruction. `zero_shot_rule` adds one sentence that
states R2. Each dev message gets PASS or FAIL under both. *Why this matters:* a
targeted clarification is the cheapest fix there is. Expect it to help the login
messages (D3, D4) and to do nothing for the hearing and deadline messages, because
it does not name that confusion. Your model may differ. Without a model this
prints a `SKIP` line.

**Step 3: the winner's curse.**

```python
starter.winners_curse_demo()       # a seeded simulation, no model calls
```

```text
20 prompt variants, every one with the same true accuracy (70%).
Pick the best on dev, then measure it on 200 test items. V01 = baseline.
Dev items  Winner      Dev    Test        Gap   V01 dev  V01 test  Mean dev
6          V17      100.0%   69.5%   30.5 pts     33.3%     73.0%     67.5%
60         V10       80.0%   71.5%    8.5 pts     63.3%     73.5%     69.5%
```

*Why this matters:* the best of many noisy scores is inflated. Here a "100%"
prompt tests worse than the baseline it was supposed to beat.

**Step 4: read a few-shot prompt.**

```python
starter.preview_prompt()           # the fixed_4 layout for D3
```

The `fixed_4` configuration shows the same four examples to every message: the
first verified record of each queue. *Why this matters:* the model copies the
format and the labels it sees. All four of these are easy cases, so they show
neither house rule.

**Checkpoint:** `python3 test_lab.py` ends with
`Ran 25 tests` and `FAILED (errors=16, skipped=3)`: the six `TestGuided` tests
pass, the 16 TODO tests report `ERROR` with `NotImplementedError: TODO n`, and
the three `TestLive` tests are skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `normalize(text)` is provided for
comparing messages: it lowercases, turns punctuation into spaces, and collapses
the spacing.

- **TODO 1, `curate_pool(logs: list[dict], held_out: list[dict]) -> Curation`.**
  Each log record has the fields in `FIELDS`: `id`, `text`, `label` (the queue
  the router chose), `resolved`, `reassigned_to`, and `thumbs`.
  - Check each record before judging it. A missing field raises
    `ValueError("<id>: missing field '<f>'")`. A label outside `LABELS` raises
    `ValueError("<id>: unknown label '<x>'")`.
  - Reject it under the **first** reason that applies:
    1. `leak`: its normalized text equals a held-out item's normalized text.
    2. `reassigned`: `reassigned_to is not None`.
    3. `unresolved`: `resolved` is false.
    4. `duplicate`: same normalized text as a record you already kept.
  - Keep everything else as `Demo(id, text, label)`.
  - **Never use `thumbs`.** Ratings are self-selected, and a reassignment is
    objective proof that the label was wrong.
  - Return `Curation(pool, rejected, label_counts)`. `pool` keeps log order.
    `rejected` maps all four reasons (in `REASONS` order) to ids in log order.
    `label_counts` follows `LABELS` order. Do not change the input.
- **TODO 2,
  `select_demos(query, pool, k=4, max_per_label=2, scorer=None) -> list[Demo]`.**
  - `scorer(query, pool)` returns `(id, score)` pairs in any order. When it is
    `None`, use `bm25_scorer` (BM25 is a word-overlap score that gives rare words
    more weight).
  - Raise `ValueError` if `k < 1` or `max_per_label < 1`.
  - Walk the demos by highest score, then id. Skip a score of 0 or less, a demo
    whose normalized text equals the normalized query, and a label that already
    has `max_per_label` picks. Stop at `k`.
  - Return the picks **reversed**, so the most similar is last. Return fewer than
    `k` if fewer qualify, and `[]` for an empty pool.
- **TODO 3,
  `optimize(candidates, dev, test, evaluate, baseline="zero_shot", max_gap=0.20) -> SearchReport`.**
  `evaluate(config, items)` returns an `EvalResult`.
  - Before any evaluation: if a dev item shares an `id` or normalized text with a
    test item, raise `ValueError("dev/test overlap: D1, D2")`, listing those dev
    ids in sorted order. If `baseline` is not a candidate name, raise
    `ValueError("baseline '<b>' not among candidates")`.
  - Call `evaluate(config, dev)` for every candidate, in order.
  - The winner has the highest `accuracy`, then the lowest
    `mean_prompt_tokens`, then comes first in `candidates`.
  - Only then call `evaluate(config, test)`: for the baseline, then for the winner
    (once if they are the same). Nothing else sees the test set.
  - Return
    `SearchReport(dev, test, winner, gain, optimism_gap, overfit_warning)`, where
    `dev` and `test` are `{name: EvalResult}`:
    - `gain` is the winner's test accuracy minus the baseline's, rounded to 6
      places.
    - `optimism_gap` is the winner's dev accuracy minus its test accuracy,
      rounded to 6 places.
    - `overfit_warning` is `optimism_gap > max_gap`.

Then run your work. In the notebook these are two cells; reload `starter` first.

```python
starter.curation_report()          # also writes sft_router.jsonl
starter.show_selection("D6")       # BM25 scores and the chosen examples
starter.run_study(llm)             # five configurations on dev, at most two on test
```

`curation_report()` prints:

```text
kept 20 of 33
leak 2, reassigned 6, unresolved 3, duplicate 2
BILLING 5, TECH 5, ACCOUNT 5, ESCALATE 5
Wrong routes with a thumbs up: 3 of 6
Wrote 20 SFT records to sft_router.jsonl
```

`show_selection("D6")` shows the examples chosen for the greyed-out upload button:
L10, L05, L16, then L20 (the closest, last). L12 is also an ESCALATE record, but
that queue already has its two.

`run_study(llm)` prints, for each configuration, its dev accuracy, prompt tokens,
and unreadable replies; then the winner, the test accuracies with the messages
missed, the gain, and the dev-minus-test gap marked `OK` or `OVERFIT WARNING`.
With six messages per split, one message is worth 16.7 points, so the warning
means the winner lost at least two messages between dev and test.

### Hint Ladder

**Hint 1 (Gentle):** For each record and each score, ask what evidence makes it
true, and whether the test set has already seen it.

**Hint 2 (Moderate):**
- TODO 1: one pass, a `seen` set of normalized texts, and `if/elif` checks in
  reason order.
- TODO 2: `sorted(scores, key=lambda p: (-p[1], p[0]))` and a label `Counter`.
- TODO 3: compute every dev result first, then take
  `min(range(n), key=lambda i: (-acc[i], tok[i], i))`.

**Hint 3 (Strong):**
- TODO 1: `held = {normalize(x["text"]) for x in held_out}` and
  `rejected = {r: [] for r in REASONS}`.
- TODO 2: `return picks[::-1]`.
- TODO 3: check both ids and texts. Add the winner to the test results only if it
  is not the baseline. Round before comparing: `0.8 - 0.6` is
  `0.20000000000000007`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=3)`: all 22
      Layer 1 tests print `ok` (6 guided, 5 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too. On the test set,
      `similar_curated` gets at least 5 of 6 and strictly more than `zero_shot`;
      `zero_shot_rule` sends T3 and T4 to ACCOUNT; and all 14 replies name a
      queue. This counts whenever a model backend exists, which is always the
      case in Colab. These are single-run checks on a real model: if one fails
      while Layer 1 passes, read the printed predictions and note the model name.
- [ ] `curation_report()` prints `kept 20 of 33`,
      `leak 2, reassigned 6, unresolved 3, duplicate 2`, and 5 records per queue,
      and `sft_router.jsonl` has 20 lines.
- [ ] `run_study(llm)` shows 5 dev rows, at most 2 test rows, and a gap line, with
      no `TODO` message.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution's `curation_report()`, `winners_curse_demo()`, and
`run_study(llm)`. Read the tables and answer:

1. Which configuration would you ship?
2. In the simulation, was V17, the variant with 100% on six dev items, really
   better?
3. Should the office fine-tune a model on the curated records?

<details>
<summary>Answers</summary>

1. The printed winner, if it beats `zero_shot` on test and the gap line says
   `OK`. Otherwise keep the current prompt and collect more labeled messages.
   If `zero_shot_rule` ties the best few-shot prompt on dev, it wins because it
   is cheaper, but check T5 and T6 in the misses column: its sentence says
   nothing about hearings or deadlines.
2. No. It scored 69.5% on test, below the baseline V01's 73.0%. All 20 variants
   were equally good, so the six-item dev set rewarded luck. With 60 dev items
   the gap fell from 30.5 to 8.5 points.
3. No. You have 20 verified records, and the chapter puts the break-even near
   1,000 trajectories, so keep few-shot and keep logging. Do not train on the raw
   logs either: 3 of the 6 wrong routes had a thumbs up.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, filling in the table your run printed: "Here is a dev/test table for five
prompt configurations of a message router: (paste table). As my advisor, which
would you ship, what is the risk in trusting the dev numbers, and how much labeled
data would justify fine-tuning?"

## Independent challenge (optional, no solution provided)

1. **Preference pairs.** Write `to_preference_pairs(logs)` to turn each reassigned
   record into a DPO-style pair:
   `{"prompt": text, "chosen": reassigned_to, "rejected": label}`. Then write six
   pairs of routing explanations, pick the better one in each, and count how often
   the longer one won (length bias).
2. **Padding is not clarifying.** Add `zero_shot_verbose`, which pads the
   instruction with five generic sentences, and compare it with `zero_shot_rule`.
3. **Order.** Put the most similar demo first instead of last, and compare.
4. **Mutation.** Have the model write three rewrites of the instruction
   (Prochemy-style), add them as candidates, and watch `optimism_gap`.

## Key Points

- Demonstrations are data. Curate them by objective outcome, not ratings, and
  keep test items out of the pool.
- Similar, balanced demos placed closest-last can carry rules nobody wrote down.
  One targeted sentence fixes only the confusion it names.
- Choose on dev, confirm once on test, and prefer the cheaper prompt on ties.
- Twenty verified records justify few-shot, not fine-tuning.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Curate by objective outcome; export SFT records | 3.5: demonstration and training-data quality | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1CuratePool` (all 5); `TestGuided.test_sft_records_format` |
| Similarity selection, label cap, most similar last | 3.5: few-shot demonstration selection | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2SelectDemos` (all 5); `TestLive.test_live_similar_beats_zero_shot` |
| Search on dev, test once, flag optimism | 3.5: systematic prompt optimization | We Do, Step 3; You Do, TODO 3 | `test_lab.py::TestTodo3Optimize` (all 6); `TestGuided.test_winners_curse_table` |
| Compare live; few-shot or fine-tune | 3.5: one targeted clarifying instruction; few-shot versus fine-tuning | We Do, Step 2; `run_study(llm)` | `test_lab.py::TestLive` (all 3); the `run_study` table |

## Further reading

- Jiachang Liu et al., "What Makes Good In-Context Examples for GPT-3?",
  [arXiv:2101.06804](https://arxiv.org/abs/2101.06804). Retrieving examples that
  resemble the input beat random choice on their benchmarks.
- Yao Lu et al., "Fantastically Ordered Prompts and Where to Find Them," ACL 2022,
  [arXiv:2104.08786](https://arxiv.org/abs/2104.08786). Example order can swing
  accuracy widely, and a good order for one model need not suit another, so treat
  "closest last" as a default to test.
- Tony Z. Zhao et al., "Calibrate Before Use," ICML 2021,
  [arXiv:2102.09690](https://arxiv.org/abs/2102.09690). Models lean toward some
  answers, including those near the end of the prompt.
- Sewon Min et al., "Rethinking the Role of Demonstrations," EMNLP 2022,
  [arXiv:2202.12837](https://arxiv.org/abs/2202.12837). On many classification
  tasks, even random example labels barely hurt. This lab differs because only
  the labels carry the house rules; compare `similar_raw` with `similar_curated`
  to see whether wrong labels hurt your model.
- Sixiang Ye et al., "Prompt Alchemy: Automatic Prompt Refinement for Enhancing
  Code Generation" (Prochemy),
  [arXiv:2503.11085](https://arxiv.org/abs/2503.11085). A mutate, evaluate, and
  select loop for instructions; the abstract reports gains over zero-shot on
  HumanEval of 5.0% for GPT-3.5-Turbo and 1.9% for GPT-4o.
- Jiarui Jin et al., "Large Language Models are Demonstration Pre-Selectors for
  Themselves" (FEEDER), ICML 2025,
  [arXiv:2506.06033](https://arxiv.org/abs/2506.06033). Shrinks a large pool to a
  representative subset that other selectors then search.
