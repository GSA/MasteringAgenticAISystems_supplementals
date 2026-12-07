---
title: "Build a Token-Budgeted Working-Memory Manager for a 40-Turn Help-Desk Session"
chapter: "5.9"
knowledge_items:
  - "5.9: token accounting for working memory - window = system + task + history + output, with output and a 15-25% safety reserve set aside before history is filled"
  - "5.9: multi-turn history strategies - truncation, summarization, hierarchical compression with an external store and on-demand retrieval, importance-weighted retention - and the truncation-bias failure"
  - "5.9: hierarchical summarization tiers (recent turns verbatim, intermediate summaries, distant critical facts) with critical facts placed at the context boundary"
  - "5.9: compression with validation - coverage and unsupported-claim checks on summaries, with regeneration or fallback to less aggressive compression"
prerequisites:
  - "Chapter 5.9 read first (1.6 and 1.7B helpful, not required)"
  - "Comfortable reading Python functions, lists, dicts, and dataclasses"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Compute a working-memory budget that reserves output and a safety margin before splitting history into tiers"
  - "Assemble each turn's context from pinned facts, validated summaries, archive recall, and recent turns within tier caps, recording every eviction"
  - "Validate a summary for dropped and invented identifiers and excess length, and route failures to regeneration or a verbatim fallback"
  - "Measure facts retained and invented identifiers at the handoff turn for four strategies, and choose one"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.9: Working-Memory Manager

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.9_working_memory_manager/lab.ipynb)

> **Synthetic data only.** The county, the people, the tablet, and every code in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Work out a working-memory budget that sets aside the answer's space and a
   safety margin before it splits the rest of the history space into tiers.
2. Build each turn's context from pinned facts, checked summaries, turns recalled
   from an archive, and recent turns, and record everything you leave out.
3. Check a summary for dropped identifiers, invented identifiers, and excess
   length, and decide what to store when it fails.
4. Measure which facts four strategies still hold at the handoff turn, and which
   identifiers they made up, then choose one.

## Scenario

You maintain the service-desk copilot for the fictional Larch County
building-inspections office. Inspectors' field tablets hold unsynced forms, and
troubleshooting sessions run 40 turns. The copilot has room for about 1,100
tokens of history. Version one kept only the newest turns and forgot the asset
tag. Version two summarized as it went, and its handoff reported an error code
nobody ever saw. Build the memory manager that stays inside the budget and still
hands off every fact that matters.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model steps and Layer 2 still works.

```bash
cd labs/5.9_working_memory_manager
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**Two things this lab simplifies.** A "token" here is a word:
`count_tokens(text)` is `len(text.split())`, so you can check every eviction by
hand. Real tokenizers differ from model to model and usually give more (about 1.3
to 1.5 tokens per English word as a rule of thumb, and more for codes; Google's
[Gemini token guide](https://ai.google.dev/gemini-api/docs/tokens), checked
December 2026, gives 100 tokens as about 60 to 80 words), so use your provider's
token counter for real budgets. Also, a 2,000-token window stands in for a window
of 100,000 or more, so that pressure shows up within 40 turns. The token figures
that `labkit.report()` marks with `~` are its own estimates and will not match
word-tokens.

| File | What it holds |
|---|---|
| `starter.py` | Your work: three TODO functions |
| `solution.py` | Reference implementation |
| `test_lab.py` | The self-check |
| `wm_env.py` | Provided: the one module to import from, with the printers |
| `wm_session.py` | Provided: archive search, summarizers, validate-and-route, session driver, baselines |
| `wm_data.py` | Provided: types, the 40-turn session, token and identifier rules |
| `fixtures/` | Hand-written placeholder summaries, not model output, so the offline results never change |

## We Do

Run these in the notebook, or in a Python shell started in the lab folder
(`import starter, wm_env`). `python3 starter.py` prints all five in order.

**Step 1: the session and the budget.** Run `wm_env.show_session()`. Turns 1 to
39 cost 60 word-tokens each and turn 40 costs 15, 2,355 in all. The 2,000-token
window is 150 system + 50 task + 400 output + 300 safety reserve + 1,100 history,
and history is split into 110 pinned, 110 summaries, 110 recall, and 770 recent.
*Why this matters:* history is paid for again on every call, and the output
shares the same window, so you budget it first. Run out, and the answer is what
gets cut.

**Step 2: truncation forgets.** Run
`wm_env.show_trace("truncation", turns=range(17, 24))`. Turn 1 is dropped at
turn 19, turn 2 (the asset tag) at turn 20, turn 3 at turn 21, and turn 5 at
turn 23. *Why this matters:* this is the chapter's truncation bias. The oldest
turns are often where the person said who they are and what must not happen.

**Step 3: what matters.** Run `wm_env.show_pins()`. A marker count scores each
sentence, and a score of 3 or more pins it: turns 2, 3, 5, and 16 score 4, 3, 5,
and 4. The error code (turn 7) and the gateway (turn 21) score only 1. *Why this
matters:* importance-weighted retention keeps pinned sentences at any age, but a
fact stated plainly is not marked as important. You need another way to get it
back.

**Step 4: three baselines.** Run `wm_env.compare(starter)`. Rows 1 to 3 are
truncation, importance-weighted, and running summary; row 4 says TODO. *Why this
matters:* the running summary uses the fewest tokens, yet it loses `TAB-40917`,
`SYNC-E214`, and `GW-3`, and one of its summaries **invents** `SYNC-E215`. Those
errors were written into the placeholder summaries on purpose.

**Step 5: one real summary.** Run `wm_env.live_summary_demo(llm, "B2")` (one
model call, cached). Block B2 is turns 6 to 10. Read the summary and see whether
`SYNC-E214` survived. *Why this matters:* what a model drops can change from run
to run and from model to model, so code has to check every summary.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1,
`plan_budget(window, system_tokens, task_tokens, output_reserve, reserve_pct=15, split=TIER_SPLIT)`.**
Return a `Budget`.

- `safety` is `reserve_pct` percent of `window`, rounded **up**, using integers
  only.
- `history` is `window` minus system, task, output, and safety.
- The `ledger`, `summaries`, and `page_in` tiers each take their percent of
  `history` from `split`, rounded down. `recent` gets what remains.
- Raise `ValueError` for any of: a negative count or percent; `reserve_pct`
  outside 0 to 50; `split` keys other than exactly `ledger`, `summaries`, and
  `page_in`; split percents adding up to 100 or more; or no history left
  (`history <= 0`).

**TODO 2, `assemble_hierarchical(mem, budget, search=search_archive)`.** Return
the `Context` for the current turn, which is `mem.recent[-1]`. The query is that
turn's `user` text. Do not change `mem`.

- **Pinned:** take `mem.ledger` entries (`turn`, `text`, `score`) by highest
  score, then oldest turn. Add each one that still fits `budget.ledger`. Skip one
  that does not, record `ledger:Tnn`, and carry on. List them in turn order.
- **Summaries:** take `mem.summaries` (`block_id`, `text`) newest first while
  they fit `budget.summaries`, and stop at the first one that does not. Record
  that one and all older ones as `summary:Bn`. List them oldest first.
- **Recall:** only when `wants_recall(query)` is true. `search(mem.archive,
  query)` returns turn numbers, best first. Ignore turns already in
  `mem.recent`. Add each hit that still fits `budget.page_in`, otherwise record
  `recall:Tnn`. List them in turn order. Recalled turns are used for this turn
  only.
- **Recent:** take `mem.recent` turns (`t`, `text`) newest first while they fit
  `budget.recent`, stop at the first misfit, and record the rest as
  `recent:Tnn`. If the current turn alone does not fit, raise `BudgetError`.
- Return `Context(sections, tokens, evicted)`. `sections` is a dict with the keys
  `pinned`, `summaries`, `recalled`, `recent`, in that order, so the current turn
  comes last. Each value is a list of `(key, text)` pairs, where the key is
  `T02` for a turn and `B3` for a summary. `tokens` is the sum of
  `count_tokens(text)` over all pairs, and `evicted` is the list you recorded.

**TODO 3, `validate_summary(source, summary, max_ratio=0.35)`.** Return
`SummaryCheck(coverage, missing, unsupported, ratio, ok)`. Raise `ValueError` if
`source` is blank.

- `missing`: the `critical_terms(source)` that do not appear in `summary`, exact
  match, in source order.
- `coverage`: the share of source terms that are not missing, rounded to three
  places, or `1.0` when the source has no terms.
- `unsupported`: the `critical_terms(summary)` that are not among the source's
  terms.
- `ratio`: summary word-tokens divided by source word-tokens, rounded to three
  places.
- `ok`: nothing missing, nothing unsupported, and `ratio <= max_ratio`.

The provided `compact()` in `wm_session.py` uses your validator to decide what is
stored: **accepted**; **regenerated** (one retry with the problems listed, when
the summarizer can retry); **patched** (the missing sentences are appended); or
**replaced** (an invented term or an over-long summary is thrown away and the
original sentences are kept).

Then run `wm_env.compare(starter)`, `wm_env.compare(starter, live=llm)`, and
`wm_env.handoff_demo(llm, starter)`. A live row can differ from the fixture row:
facts F5, F7, and F8 survive only through summaries, and long summaries crowd
each other out of the 110-token tier.

### Hint Ladder

**Hint 1 (Gentle):** Each tier answers one question: must it never be lost, can
it be gist, can it wait in the archive, or is it needed verbatim now? A validator
asks what disappeared and what appeared from nowhere.

**Hint 2 (Moderate):** TODO 1 is integer arithmetic; `//` floors. TODO 2 needs
one "newest first, stop at the first misfit" helper (summaries, recent) and one
"skip and continue" loop (pinned, recall). TODO 3 is list comprehensions over
`critical_terms()`.

**Hint 3 (Strong):**

```python
def take_newest(items, cap):          # items: (key, text), oldest first
    kept, used = [], 0
    for item in reversed(items):
        size = count_tokens(item[1])
        if used + size > cap:
            break
        kept.insert(0, item)
        used += size
    return kept
```

The evicted items are `items[:len(items) - len(kept)]`. Use `sorted()`, which
leaves `mem.ledger` as it was. For recall, filter first:
`hits = [h for h in search(mem.archive, query) if h not in recent_turns]`. In
TODO 1, round up with `-(-window * reserve_pct // 100)`, and check
`history <= 0` after taking the reserve.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=3)`: all 21
      Layer 1 tests print `ok` (5 guided, 4 for TODO 1, 6 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `wm_env.compare(starter)` prints these four rows:

| Strategy | Tokens at T40 | Facts kept (of 8) | Lost | Invented IDs | Recalled | Summaries acc/regen/patch/repl | Result |
|---|---|---|---|---|---|---|---|
| truncation | 1,095 | 1 | F1–F7 | 0 | - | - | FAIL |
| importance-weighted | 1,095 | 5 | F4, F5, F7 | 0 | - | - | FAIL |
| running summary | 685 | 5 | F1, F4, F7 | 1 (SYNC-E215) | - | 6 raw | FAIL |
| hierarchical (yours) | 749 | 8 | none | 0 | T07 | 2/0/3/1 | PASS |

- [ ] With `--live`, the three `TestLive` tests pass: every stored summary keeps
      its block's identifiers and adds none, at least four of the six first tries
      are short enough, the hierarchical context keeps at least six facts, and
      the handoff names `SYNC-E214` in at least two of three runs. This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] After one pass through the notebook, the calls on the `labkit.report()`
      lines add up to 40 or fewer.

A row is `PASS` when it holds all 8 facts, invents no identifier, and stays within
the 1,100-token history budget. Failing tests are named after their TODO:
`test_todo1_*` checks TODO 1, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution: the strategy table (its last row still says
"yours"), the budget for three window sizes, and one handoff note per strategy.
Read them and answer:

1. Which strategy would you approve, and what does it cost?
2. What is worse than a lost fact in the running-summary row?
3. With 1,000 system, 500 task, and 20,000 output tokens and a 15% reserve,
   history gets 63,500 tokens in a 100,000 window and 148,500 in a 200,000
   window. Does doubling the window retire this memory manager?

<details>
<summary>Answers</summary>

1. Hierarchical: 8 of 8 facts in 749 word-tokens, 68.1% of the history budget.
   Truncation keeps 1 fact and fills 99.5%. The cost is extra model calls to
   write summaries (up to six summaries and six retries in this session) and
   more code to maintain.
2. The invented `SYNC-E215`. A wrong code looks as believable as a right one, and
   a handoff written from that memory can repeat it: check the running-summary
   line your run printed. Validation replaced that summary with the original
   sentence.
3. No. History keeps growing with every turn, and so do saturation and position
   bias. A bigger window only delays the day truncation starts.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the table your run printed: "Here is a table comparing four ways an
AI help-desk agent manages memory in a 40-turn session. As my advisor, which
would you deploy, and what one metric should we monitor?"

## Independent challenge (optional, no solution provided)

1. **Recursive summarization.** Instead of evicting the two oldest summaries,
   merge them with one model call (Wang et al., below).
2. **Context-aware compression.** Set the summary word limit to 60, 40, or 20
   words as utilization moves from under 60% to 60-80% to over 80%.
3. **Lost in the middle.** Put the turn 7 sentence at five depths in about 1,500
   tokens of filler, run three trials at each (15 calls), and explain the result,
   including a null one.
4. **Model-checked entailment.** Ask the model to list claims in a summary that
   the turns do not support, and compare its list with your `unsupported`.

## Key Points

- Reserve the output and a safety margin first. History gets what is left (1,100
  of 2,000 here).
- Truncation forgets the oldest facts first, and those are often the important
  ones.
- Summaries drop exact identifiers and can invent them. Validate before storing,
  then patch or replace.
- Tiers split the work (pinned facts first, then gist, recalled detail, and recent
  turns last): 8 of 8 facts in 749 tokens, against truncation's 1 in 1,095.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Budget with output and safety reserve | 5.9: token accounting | We Do, Step 1; TODO 1 | `test_lab.py::TestTodo1PlanBudget` (all 4) |
| Tiered assembly with recall and eviction log | 5.9: hierarchical tiers; multi-turn strategies | We Do, Steps 2 and 3; TODO 2 | `test_lab.py::TestTodo2Assemble` (all 6) |
| Validate and route summaries | 5.9: compression with validation | We Do, Steps 4 and 5; TODO 3 | `test_lab.py::TestTodo3Validate` (all 6); `TestLive.test_live_compaction_guarantees_identifiers` |
| Measure retention and choose | 5.9: multi-turn strategies; truncation bias | We Do, Step 4; `compare` | The compare table; `TestLive.test_live_hierarchical_retains_exact_facts`; `TestLive.test_live_handoff_names_original_code` |

## Further reading

- Nelson F. Liu et al., "Lost in the Middle: How Language Models Use Long
  Contexts," *Transactions of the Association for Computational Linguistics* 12,
  2024, [aclanthology.org/2024.tacl-1.9](https://aclanthology.org/2024.tacl-1.9/)
  ([arXiv:2307.03172](https://arxiv.org/abs/2307.03172)).
- Charles Packer et al., "MemGPT: Towards LLMs as Operating Systems,"
  [arXiv:2310.08560](https://arxiv.org/abs/2310.08560).
- Qingyue Wang et al., "Recursively Summarizing Enables Long-Term Dialogue Memory
  in Large Language Models,"
  [arXiv:2308.15022](https://arxiv.org/abs/2308.15022).
