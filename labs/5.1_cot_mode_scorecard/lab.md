---
title: "Score Direct, Zero-Shot CoT, and Few-Shot CoT Prompts on a Permit Desk Copilot and Pick One per Task Type"
chapter: "5.1"
knowledge_items:
  - "5.1: zero-shot CoT (a reasoning trigger, no examples) versus few-shot CoT (two worked demonstrations that fix a reasoning structure with a verification step) versus direct answering"
  - "5.1: CoT benefit is domain-dependent: multi-step arithmetic gains, while simple lookups do not justify the extra reasoning (When CoT Integration Matters Most)"
  - "5.1: measuring the performance delta of a CoT variant against its cost before adopting it (Worked Example, Practical Implication)"
  - "5.1: CoT text is not guaranteed faithful (silent error correction, fluent but wrong traces), so scoring uses a deterministically extracted final answer, not the narrative"
prerequisites:
  - "Chapter 5.1 read first (1.2 helpful, not required)"
  - "Comfortable reading Python functions, strings, and dicts; basic regular expressions help"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Build direct, zero-shot CoT, and few-shot CoT prompts for the same question, each ending in a structured answer line"
  - "Extract the final answer from a reasoning reply deterministically, without being fooled by intermediate, corrected, or formatted numbers"
  - "Score each prompt mode per task family on accuracy, extraction failures, estimated tokens, and latency"
  - "Choose the cheapest prompt mode within an accuracy tolerance for each task family, and explain why a model that reasons internally shrinks the explicit CoT gain"
estimated_lab_time: "45-60 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 5.1: Chain-of-Thought Mode Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.1_cot_mode_scorecard/lab.ipynb)

> **Synthetic data only.** Harbor Point County, its permit desk, and every fee,
> code, and request in this lab are made up. Do not paste agency data into the
> lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write three prompts for the same question (answer directly, think step by
   step, and follow two worked examples), each asking for a clear answer line.
2. Pull the final answer out of a long reply with code that is not fooled by
   in-between numbers, corrected slips, or formatting.
3. Score each way of prompting, for each kind of question, on accuracy, missing
   answers, estimated tokens, and time.
4. Pick the cheapest way of prompting that is accurate enough for each kind of
   question, and explain why a model that already reasons on its own gains less
   from being asked to.

## Scenario

You support the staff copilot at the fictional Harbor Point County Permit and
Records Desk. Clerks ask it two kinds of questions: quick lookups (which office
code, which queue, what fee) and multi-step calculations (fees with surcharges
and discounts, business-day deadlines, capped overtime). A vendor demo switched
on "show your reasoning" for every question, and the budget office now wants to
know what that costs and where it actually changes answers. Choose wrong and you
either pay several times the tokens and wait for nothing, or you ship wrong
deadlines and fees.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` before
you leave. The install step pins `openai==2.30.0`; Colab's package list on
2026-12-07 showed 2.54.0, so expect pip to replace it with the older version for
this session.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, you can
still write and test all four functions; the model steps print `SKIP`.

```bash
cd labs/5.1_cot_mode_scorecard
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit `starter.py` only. The questions are in `desk_data.py`, and the code
that calls the model and prints tables is in `desk_harness.py`.

> **About the model.** The default Colab model may reason silently before
> answering. This lab measures what that does to the results. As read on
> 2026-12-07, the `google.colab.ai` source named `google/gemini-3.8-flash` as its
> default, and Google's Gemini API documentation listed thinking as on by default
> for that model and said it cannot be turned off for Gemini 3 models. Whether
> Colab's model service behaves the same way was not checked, and defaults
> change: your run prints the model it used.

**Status of this draft:** the offline checks have been run; no part of the lab
has been run against a real model yet, in Colab or elsewhere. The file
`fixtures/recorded_study.json` is a hand-written placeholder, and every table
made from it says so.

## We Do: same question, different prompts

Run these in the notebook, or all at once with `python3 starter.py`.

**Step 1: prompt anatomy.** Run `show_prompt_anatomy()`. It prints the direct
instruction, the zero-shot trigger with the answer-line rule, and one rendered
demonstration (Question, Given, Steps, Check, Answer). *Why this matters:* the
three modes differ only in these lines, so any difference in the results comes
from the mode.

**Step 2: one question, two modes.** Run `wedo_train(llm)`. It asks the
chapter's train problem directly and with zero-shot CoT (2 model calls), then
prints each reply (first 400 characters), its estimated output tokens, the
seconds it took, and the first number in it. *Why this matters:* you see how
much more text step-by-step reasoning produces, and that a reply full of numbers
does not announce which one is the answer.

**Step 3: a fluent trace with a hidden error.** The same cell prints a
hand-written trace that reasons smoothly to 351 minutes. The right answer is 384,
because Train A drives alone for the first hour. The first number in the trace,
790, is not even a time. *Why this matters:* a trace can read well and be wrong,
so the scorecard grades the final answer against a known answer, never the
narrative. After you finish TODO 2 the cell also prints what your extractor takes
from this trace (351.0, marked WRONG).

The chapter's opening example takes the same shortcut. On one clock the trains
do not meet at 1:51 pm; the question here says to use one clock so that time
zones cannot rescue the shortcut.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
19 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The three modes are
`MODES = ("direct", "zero_shot_cot", "few_shot_cot")`.

- **TODO 1, `build_prompt(item, mode, demos=DEMOS)`.** Let `q = item["question"]`.
  - `direct`: `f"{q}\n\n{DIRECT_INSTRUCTION}"`
  - `zero_shot_cot`: `f"{q}\n\n{ZERO_SHOT_TRIGGER} {ANSWER_LINE_RULE}"`
  - `few_shot_cot`: `FEW_SHOT_HEADER`, a blank line, every demo rendered with
    `render_demo` and separated by blank lines, a blank line, then
    `Question: {q}` and a last line `Given:`
  - Raise `ValueError` for an unknown mode, or for `few_shot_cot` with empty
    `demos`.
- **TODO 2, `extract_answer(text, kind, labels=())`.**
  - An *answer line* matches, ignoring case and one line at a time: optional
    `**`, optional `final `, `answer`, optional `**`, then `:` or `=`, optional
    `**`, then the value. Use the **last** answer line.
  - `kind="number"`: take the **first** number in the answer-line value
    (`NUMBER_PATTERN`), remove commas, and return a `float`. With no answer line,
    take the **last** number anywhere in the text.
  - `kind="label"`: take the first word in the value whose upper-cased form is in
    `labels`. With no answer line, take the **last** such word in the text.
    Return it upper-cased.
  - Return `None` if nothing qualifies. Raise `ValueError` for an unknown `kind`,
    or for `kind="label"` with empty `labels`.
- **TODO 3, `summarize(records, items=ITEMS_BY_ID)`.** Group the records by
  `f"{family}/{mode}"`, taking the family from the item (an unknown `item_id`
  raises `KeyError`). Each row holds `n`; `correct` (your TODO 2, judged by
  `is_correct`); `accuracy`; `extract_fail` (how many extractions were `None`);
  `mean_out_tokens` (mean `est_tokens` of the reply); `mean_in_tokens` (mean
  `prompt_tokens`); `mean_total_tokens` (their sum); and `mean_seconds`. No
  records gives `{}`.
- **TODO 4, `recommend(summary, family, tolerance=0.0)`.** Find the family's best
  accuracy and keep the modes with `accuracy >= best - tolerance - 1e-9`. Return
  the one with the lowest `mean_total_tokens`, breaking ties by the order of
  `MODES`. Raise `KeyError` if the family has no rows, and `ValueError` if
  `tolerance` is negative.

Then run your study. These two functions are provided:

```python
records = run_study(llm)    # 8 questions x 3 modes = 24 model calls
compare(records=records)    # the scorecard and the recommendations
```

`run_study` saves each reply to `runs/study.json` as it goes. Running it again
reuses a reply when the model and the prompt are unchanged, so a rate limit only
costs you the missing calls. Changing a prompt in TODO 1 means new calls for it.

**Read the scorecard with care.** There are five multi-step questions and three
lookups, asked once each: one multi-step question moves accuracy by 20 points. A
tolerance of 0.2 therefore means "at most one question worse". The cost that
`recommend` compares counts input and output tokens equally, while real price
lists usually do not.

### Hint Ladder

**Hint 1 (Gentle):** A reasoning reply is full of numbers. Which one did the
model commit to, and how can the prompt make that unambiguous? Then ask what each
mode costs on *every* call, including the words you send.

**Hint 2 (Moderate):**
- TODO 1 is string assembly with the constants and `render_demo`.
- TODO 2 is `re.findall` with `re.I | re.M` for the answer lines, plus the number
  pattern.
- TODO 3 is a dict of lists.
- TODO 4 is a filter, then `min` with a key.

**Hint 3 (Strong):**
- TODO 2, the answer-line pattern:
  `^\s*\**\s*(?:final\s+)?answer\s*\**\s*[:=]\s*\**\s*(.*?)\s*$`. Search the last
  captured value if there is one, else the whole text, and take the first match
  in the first case and the last match in the second.
- TODO 3 calls TODO 2, so finish TODO 2 first.
- TODO 4:
  `rows = {m: summary[f"{family}/{m}"] for m in MODES if f"{family}/{m}" in summary}`,
  then `best = max(...)`, keep the modes that qualify as `ok`, and return
  `min(ok, key=lambda m: (rows[m]["mean_total_tokens"], MODES.index(m)))`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 26 tests` and `OK (skipped=4)`: all 22
      Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 7 for TODO 2, 3 for
      TODO 3, 4 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the four `TestLive` tests pass, using 16 model calls: at
      least 15 of 16 replies yield an answer; the median zero-shot reply is at
      least 3 times the size of the median direct reply; few-shot gets at least 3
      of 4 multi-step questions right; and direct gets both lookups right. A
      skipped test is not a pass.
- [ ] `compare(records=records)` prints six rows, no `TODO` message, and a
      recommendation for each family, and the call counts that `labkit.report()`
      prints add up to 60 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. If Layer 1 passes and a live test fails, read the replies in the failure
message: the model did not behave as the test expects (for example, it explained
itself although told not to). A small local model may miss the accuracy
thresholds.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells show the
reference solution's scorecard for a real run (they make the 24 study calls if you
have not run a study of your own). Check the `Source:` line above the table: if
it says *NOT model output*, no model was available, and the numbers show only the
table's layout. Then answer:

1. How many accuracy points did the better CoT mode add over direct on the
   multi-step questions, and at how many times the visible output tokens?
2. Which mode would you use for lookups?
3. Why can a one-line direct reply still take seconds?

<details>
<summary>Answers</summary>

1. Subtract the `multi / direct` accuracy from the higher of the two CoT rows
   (one question is 20 points). The printed ratio compares zero-shot with direct;
   for few-shot, divide the `out tok` values and look at its `in tok` too. A gain
   of zero or one question means that asking for reasoning bought little in this
   run. One possible reason is that the model already reasons before it answers.
2. Read the `lookup` recommendation. When all three modes answer correctly, it is
   `direct`: the same accuracy with the fewest tokens. Compare the `sec` column
   to see whether it was also the fastest.
3. The time includes the network and any queueing, plus any reasoning the model
   does before it writes. That hidden reasoning does not appear in a token count
   made from the visible text, and a paid API may bill it. Watch latency and the
   provider's usage fields, not only the reply length.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table your run printed: "Here is a scorecard of three
prompting modes on two question types. As my advisor, should we enable
step-by-step reasoning for all questions, some, or none, and what should we
monitor after rollout?"

## Independent challenge (optional, no solution provided)

1. **Yes-Yes and No-No.** Ask 6 pairs of "Is X larger than Y?" and "Is Y larger
   than X?" with zero-shot CoT (12 calls) and count the contradictory pairs
   (chapter §Silent Error Correction and Rationalization).
2. **Option order.** Reverse the order of the labels in L1 and L3. Does any
   answer change? (chapter §Persistent Challenges Despite CoT)
3. **Mini Auto-CoT.** Write 12 synthetic desk questions, group them with
   `labkit.text.TfidfIndex`, generate one zero-shot demonstration per group, and
   use the nearest one as the example (chapter §Auto-CoT).
4. **Another model.** Run the study on a small Ollama model, or on a Gemini
   Flash-Lite model (set `LABKIT_MODEL`; Google's documentation, read
   2026-12-07, listed minimal thinking as the default for Gemini 3.5 and 3.1
   Flash-Lite). Save it separately with
   `run_study(llm, path="runs/study_other.json")` and compare the CoT gain.

Checking the reasoning steps themselves is Lab 3.9, and measuring how much a
result moves between repeated runs is Lab 3.2.

## Key Points

- Zero-shot CoT is a one-line trigger. Few-shot CoT buys a fixed structure with a
  check step, and pays for its demonstrations in input tokens on every call.
- Score the extracted final answer. Ask for an answer line, take the last one,
  and never take the first number in a reasoning reply.
- CoT can earn its cost on multi-step problems with traps, not on lookups.
  Measure the gain before paying for it.
- On a model that reasons internally, explicit CoT adds visible tokens and
  latency but may add little accuracy, and the hidden reasoning escapes a
  character-count estimate.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Build the three prompt modes | 5.1: zero-shot CoT versus few-shot CoT versus direct answering | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1BuildPrompt` (all 5) |
| Extract the final answer deterministically | 5.1: CoT text is not guaranteed faithful | We Do, Steps 2 and 3; You Do, TODO 2 | `test_lab.py::TestTodo2ExtractAnswer` (all 7); `TestLive.test_live_answer_lines_extract` |
| Score modes per family | 5.1: measuring the performance delta against cost | You Do, TODO 3; `compare` | `test_lab.py::TestTodo3Summarize` (all 3); `TestLive.test_live_cot_costs_more_visible_tokens` |
| Choose a mode per family | 5.1: CoT benefit is domain-dependent | You Do, TODO 4; Analyst path | `test_lab.py::TestTodo4Recommend` (all 4); `TestLive.test_live_few_shot_multi_accuracy`, `TestLive.test_live_direct_enough_for_lookups` |

## Further reading

- Jason Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large
  Language Models," 2022, <https://arxiv.org/abs/2201.11903>.
- Takeshi Kojima et al., "Large Language Models are Zero-Shot Reasoners,"
  NeurIPS 2022, <https://arxiv.org/abs/2205.11916>. The "think step by step"
  trigger.
- Zhuosheng Zhang et al., "Automatic Chain of Thought Prompting in Large Language
  Models," 2022, <https://arxiv.org/abs/2210.03493>.
- Zayne Sprague et al., "To CoT or not to CoT? Chain-of-thought helps mainly on
  math and symbolic reasoning," ICLR 2025, <https://arxiv.org/abs/2409.12183>.
- Lennart Meincke et al., "Prompting Science Report 2: The Decreasing Value of
  Chain of Thought in Prompting," 2025, <https://arxiv.org/abs/2506.07142>. For
  reasoning models, the authors report often only marginal gains, if any, with
  significantly more time and tokens.
- Iván Arcuschin et al., "Chain-of-Thought Reasoning In The Wild Is Not Always
  Faithful," ICML 2026, <https://arxiv.org/abs/2503.08679>.
