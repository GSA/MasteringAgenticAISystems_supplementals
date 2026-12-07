---
title: "Build a Self-Consistency Voter That Knows When to Stop Sampling and When to Escalate"
chapter: "5.3"
knowledge_items:
  - "5.3: selection phase, extracting and normalizing the final answer from each sampled reasoning path so equivalent answers vote together"
  - "5.3: majority voting versus quality-weighted (RASC-style) voting, with the winning vote share as the consensus confidence"
  - "5.3: difficulty-adaptive self-consistency that starts with 3 samples and stops once more samples cannot change the vote"
  - "5.3: confidence-based routing from the vote distribution, and the independence assumption (systematic errors produce confident wrong consensus)"
prerequisites:
  - "Chapter 5.3 read first; Chapter 5.1 (Chain-of-Thought) helpful"
  - "Comfortable reading Python functions, dicts, lists, and simple regular expressions"
  - "A Google account for Colab, or Python 3.10+ locally; no API key for any graded part (true temperature sampling in the optional cells needs a free Gemini key or Ollama)"
learning_objectives:
  - "Extract and normalize the final answer from a sampled reasoning chain, abstaining when the chain gives no answer"
  - "Aggregate sampled answers by majority and quality-weighted vote, reporting the vote share as confidence and flagging ties"
  - "Implement adaptive sampling that stops when the first samples agree or when more samples cannot change the winner, and measure the samples saved"
  - "Route answers by agreement (answer, answer with review, escalate) and identify where high agreement hides a systematic error"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; used by test_lab.py and the optional live cells, not in requirements.txt)"
  - "openai==2.30.0 (optional live cells on a local key or Ollama backend only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 5.3: Self-Consistency Voter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.3_self_consistency_voter/lab.ipynb)

> **Synthetic data only.** Riverbend County, BenefitCalc, and every question and
> amount in this lab are made up. Do not paste agency data into the lab, a
> prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Pull the final answer out of a sampled reasoning chain, write equal answers
   the same way, and abstain when the chain gives no answer.
2. Combine sampled answers by majority vote and by quality-weighted vote, report
   the winner's share as confidence, and flag ties.
3. Stop sampling early, when the first samples agree or when more samples cannot
   change the winner, and measure how many samples that saves.
4. Send each answer to one of three places (answer, answer with review,
   escalate) from how strongly the samples agree, and spot where strong
   agreement hides a shared mistake.

## Scenario

You support *BenefitCalc*, a fictional assistant that answers caseworkers'
calculation questions for the Riverbend County benefits office: countable income,
prorated first-month benefits, and which program cap applies. Before go-live, the
team recorded ten sampled reasoning chains for each of 40 test questions with
known answers. Leadership wants three decisions from you: how many samples to pay
for, whether to weight votes by reasoning quality, and which answers may reach
residents without a caseworker's review. Get it wrong and you either pay ten
times per question for nothing, or you send a confidently wrong benefit amount to
a family.

The sample bank is simulated by `sample_bank.py`, shaped after Chapter 5.3, so
everyone gets the same numbers. No model wrote these chains. Each one also has a
`quality` number that stands in for the score a reasoning-quality scorer would
give, so how much weighting helps here depends on how that stand-in was built.
One chain looks like this:

```text
Step 1: Start from the reported amount of $715.
Step 2: Apply rule 3 of the program manual.
Final answer: $578
```

## Setup

**In Colab (recommended):** click the badge above and run the setup cell. It
copies this lab and looks for a model that can set a temperature. On a fresh free
Colab, `labkit.doctor()` reports that none fits, and the next cell connects to
Colab's built-in model (`google.colab.ai`, free, no key) instead. That is
expected, and no graded part uses a model. The Colab machine is temporary, so
download your `starter.py` when you finish.

> **Optional: true temperature sampling.** Add a free `GEMINI_API_KEY` in Colab
> Secrets (see `labs/_kit/README.md`) before you run the setup cell, or run
> Ollama locally. On a free Gemini tier, Google may use and review what you send,
> which is one more reason to use only the lab's made-up questions.

**Locally:** you need Python 3.10+ and nothing to install. Keep the lab folder
inside the repository, because `test_lab.py` imports a small helper from
`labs/_kit`.

```bash
cd labs/5.3_self_consistency_voter
python3 starter.py     # prints We Do 1 to 3, then your report (TODOs are listed)
python3 test_lab.py    # run the self-check now, before changing anything
```

For the optional live cells on a local key or Ollama, also run
`pip install -r ../_kit/requirements.txt`.

**Files:** you edit `starter.py`. The rest is provided: `sample_bank.py` (the
data), `voter_tools.py` (result types, helpers, and the report), `live_sc.py`
(optional live sampling), `test_lab.py`, and `solution.py`.

## We Do: what a vote is made of

Run these in the notebook, or in a Python shell started in the lab folder:

```python
import sample_bank, starter
bank = sample_bank.generate()
```

`python3 starter.py` also prints steps 1 to 3.

**Step 1: read ten chains.** Run `starter.show_question(bank, "Q10")`. It prints
each chain's answer line, then tallies the unnormalized values
(`raw_answer`):

```text
raw_answer tally: '$1,567.00' x4, '1567' x3, '$1,567' x2, '1,567 dollars' x1
```

*Why this matters:* all ten chains gave the same amount. Without normalization,
that one answer splits into four voting blocs, and a smaller wrong bloc could
beat each of them.

**Step 2: try the shortcut "take the last number".** Run
`failures, total = starter.last_number_failures(bank)`:

```text
last-number shortcut: wrong on 40 of 287 number chains
Q02 sample 0 ends "Check: 2426 / 2 = 1213." -> 1213
```

*Why this matters:* the last number in a chain is often a side check, not the
answer. Extraction has to anchor on the final answer line.

**Step 3: what k costs.** Using the chapter's example (750 input tokens, 130
output tokens per chain, $0.003 and $0.015 per thousand):

```python
starter.sc_cost(1)                    # 0.0042
starter.sc_cost(5)                    # 0.0120, +186%: the chapter's figure
starter.sc_cost(5, input_once=False)  # 0.0210
```

*Why this matters:* the chapter's $0.0120 pays for the prompt once, as when one
request returns five samples. Five separate calls pay for the prompt five times,
which is $0.0210.

**Step 4 (optional, 10 model calls): sample a real model.** Run the "We Do 4"
cell in the notebook. It asks two fictional questions five times each and never
caches a reply. The first line says which technique you are looking at:

- `MODE: temperature sampling (t=1.0), one fixed prompt: self-consistency`
- `MODE: prompt ensembling (5 instruction variants, default sampling): NOT
  temperature sampling`

Plain Colab cannot set a temperature, so it gets the second mode: five different
instructions in place of five samples of one prompt. That is a different
technique, with its own shared mistakes. Read the opening of each reply, the
answers, and how many distinct ones there are. If a model gives the same text
five times, voting has nothing to correct, and the report says so. Until TODO 1
is done, it shows raw answer lines. This step is not graded.

*Why this matters:* the vote is only as good as the variety behind it.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided*` tests passing,
22 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` and the report call them. Your functions get text,
answers, and weights. They never read `Sample.label` or `Sample.value`, which are
the answer key.

- **TODO 1, `extract_answer(text: str, kind: str) -> str | None`.**
  - `kind` is `"number"` or `"choice"`. Any other kind raises `ValueError`.
  - The answer line is the **last** line that matches
    `^\s*(final\s+)?answer\s*:` (ignoring case) after `*` and `_` are removed.
    The value is the stripped text after the colon. The provided
    `raw_answer(text)` returns exactly this, or `None`.
  - Return `None` (abstain) if there is no answer line, or the value is empty or
    cannot be read.
  - `"number"`: take the first match of `-?\d[\d,]*(\.\d+)?` and drop the commas.
    If there is a decimal point, strip trailing zeros and then the point
    (`1,832.00` gives `1832`, and `244.80` gives `244.8`).
  - `"choice"`: uppercase the value, replace `OPTION` with a space, and return
    the first standalone letter `A` to `D`.
- **TODO 2, `vote(answers, weights=None) -> VoteResult`.**
  - `answers` is a list of strings and `None`s. `None` entries abstain.
  - The tally maps each answer to its count, or to the sum of its weights when
    `weights` is given.
  - The highest tally wins. A tie (tallies within `1e-9`) goes to the answer that
    appeared first and sets `tie=True`.
  - `share` is the winner's tally divided by the total tally, or `0.0` when the
    total is 0.
  - If every entry is `None`, return `answer=None` and `share=0.0`.
  - Raise `ValueError` if the lengths differ or a weight is negative. Do not
    change the inputs.
  - Build `VoteResult(answer, share, tie, n_valid, n_abstain, tally)`, where
    `n_valid` and `n_abstain` count entries.
- **TODO 3,
  `adaptive_vote(draw, k_min=3, k_max=10, unanimous_stop=True) -> AdaptiveResult`.**
  - `draw()` returns the next sampled answer (a string, or `None`). Votes here
    are unweighted.
  - Draw `k_min` samples. Then, before each further draw, check in this order:
    1. `unanimous_stop` is set, exactly `k_min` samples are drawn, and all are
       valid and identical: stop with reason `"unanimous_start"`.
    2. The leader's count minus the runner-up's count is greater than
       `k_max - drawn`: stop with reason `"decided"`.
    3. `drawn == k_max`: stop with reason `"budget"`.
  - Never call `draw` more than `k_max` times. Raise `ValueError` unless
    `1 <= k_min <= k_max`.
  - Return `AdaptiveResult(answer, used, reason, result)`, where `used` is the
    number of draws and `result` is the `VoteResult` of the samples drawn.
- **TODO 4, `route(result, auto_at=0.8, review_at=0.6, min_valid=3) -> str`.**
  - Raise `ValueError` unless `0 < review_at <= auto_at <= 1`.
  - Return `"ESCALATE"` if the answer is `None`, the vote is tied, or
    `n_valid < min_valid`.
  - Otherwise return `"ANSWER"` if `share >= auto_at`, `"ANSWER_WITH_REVIEW"` if
    `share >= review_at`, and `"ESCALATE"` if not.

These thresholds are this lab's defaults. The chapter's customer-support example
is stricter: it answers directly only when all five samples agree. Once your
code works, try `auto_at=1.0` and see what moves.

Then run the report: `starter.report(bank)`, or `python3 starter.py`.

### Hint Ladder

**Hint 1 (Gentle):** A vote counts answers, not sentences. When are two strings
the same answer? For TODO 3: when can the remaining samples no longer change the
winner?

**Hint 2 (Moderate):**
- TODO 1: `raw_answer` already finds the line (or loop over `text.splitlines()`
  and keep the last match). Then one `re.search` per kind.
- TODO 2: one dict for the tally. A Python dict remembers the order in which
  keys were first added.
- TODO 3: call your `vote` after each draw.
- TODO 4: check the escalation conditions before the thresholds.

**Hint 3 (Strong):**
- TODO 1: strip zeros only when a `.` is present, so `"1560"` stays `"1560"`.
  Match a choice with `\b[A-D]\b`.
- TODO 2: `top = max(tally.values())`, then
  `leaders = [a for a in tally if top - tally[a] <= 1e-9]`. The winner is
  `leaders[0]`, and the vote is tied when there is more than one leader. Sorting
  by the tally alone would let rounding error pick between equal weights.
- TODO 3: `counts = sorted(r.tally.values(), reverse=True)`, and
  `lead = counts[0] - (counts[1] if len(counts) > 1 else 0)`, or 0 when `counts`
  is empty. Stop if `lead > k_max - len(drawn)`. An abstention uses up a draw but
  adds no vote.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline (this is your grade)
python3 test_lab.py --live   # optional, real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 32 tests` and `OK (skipped=4)`: all 28
      Layer 1 tests print `ok`, with no edits to `test_lab.py`.
- [ ] `python3 starter.py` prints the report with no `TODO` line, and its tables
      match these:

```text
== Policies on 40 questions ==
policy                      correct  mean samples  total samples
single sample (k=1)         19/40    1.00          40
majority k=3                21/40    3.00          120
majority k=5                24/40    5.00          200
majority k=10               29/40    10.00         400
weighted k=3                22/40    3.00          120
weighted k=5                29/40    5.00          200
weighted k=10               34/40    10.00         400
adaptive 3-10 (lossless)    29/40    8.38          335
adaptive 3-10 (+unanimous)  29/40    7.28          291
raw strings, majority k=10  25/40    10.00         400

== Correct answers by question type ==
type     n   single  maj5    maj10   w5      w10     adaptive mean samples
easy     12  10      11      12      12      12      4.58
medium   12  6       8       10      10      11      8.83
hard     10  1       3       6       5       9       9.80
trap     6   2       2       1       2       2       5.33

== Routing the majority k=10 vote (answer at 0.80, review at 0.60) ==
decision             questions  correct
ANSWER               10         8
ANSWER_WITH_REVIEW   9          8
ESCALATE             21         13
Wrong answers that were not escalated:
  Q36 (trap) share 0.90 -> ANSWER
  Q39 (trap) share 0.80 -> ANSWER
  Q40 (trap) share 0.67 -> ANSWER_WITH_REVIEW
Tied votes (always escalated): Q13, Q17, Q25, Q28, Q32, Q35

== Same routing on the early-stopped votes (adaptive +unanimous) ==
decision             questions  correct
ANSWER               14         11
ANSWER_WITH_REVIEW   4          4
ESCALATE             22         14
```

- [ ] Optional, not graded: with `--live`, the four `TestLive` tests pass, or the
      run says it skipped them because there is no model.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

**What the optional live check does.** It samples fictional questions five times
each (at most 20 model calls, never cached). With a temperature backend it uses
one fixed prompt for four questions. Without one it uses five instruction
variants. If a model refuses the temperature setting, it switches to the variants
for three questions. It passes if every call returns text, at least 80% of
replies contain a readable answer, the majority is right on all questions but
one, and your lossless early stop agrees with the full vote. A failed or empty
call fails the check. A weak local model may fail it for being wrong, which is a
result about the model, not about your code.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell
prints the report from the reference solution. Answer from the printed numbers.

1. For 1,000 questions a day, would you fund majority voting with k=10 or
   weighted voting with k=5?
2. What happened on the six trap questions, and what does that mean for the
   `ANSWER` row?
3. Adaptive sampling saved 27% of the samples (400 to 291). The chapter reports
   a 63% saving. Why the difference?

<details>
<summary>Answers</summary>

1. Weighted k=5: it also gets 29 of 40, with half the samples. At We Do 3's
   prices, with the input paid once, that is about $12 a day instead of about
   $22, before the cost of scoring (the chapter puts it at about 5% extra
   tokens). The two are not right on the same questions, and the quality scores
   here are simulated, so pilot your real scorer first.
2. One sample got 2 of the 6 right, and the majority of ten got only 1: when most
   samples share a mistake, voting makes it worse. Both wrong automatic answers,
   Q36 at 0.90 and Q39 at 0.80, are traps. The last table shows a second
   problem: routing the early-stopped votes raises `ANSWER` from 10 to 14, with
   3 wrong instead of 2, because three agreeing samples count as a share of 1.00.
   Add a rule check on the calculation or spot-check automatic answers, and do
   not treat three agreeing samples like ten.
3. The 22 medium and hard questions rarely settle early and use about 9 to 10
   samples each. Most of the savings come from the easy questions and from the
   trap questions, which stop early because they agree, often on the wrong
   answer. The chapter assumes 40% easy questions and a ceiling of 40 samples,
   so stopping at 3 of 40 saves far more there than stopping at 3 of 10.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini: "Synthetic test of an assistant on 40 calculation questions with ten
samples each: majority vote 29/40, quality-weighted vote on five samples 29/40,
adaptive sampling 29/40 at 7.28 samples. Of 10 answers released automatically on
agreement, 2 were wrong, both cases where most samples made the same mistake.
What release rule and what extra check would you recommend for benefit amounts?"

## Independent challenge (optional, no solution provided)

1. **Universal Self-Consistency.** Free-form answers cannot be counted. Ask a
   model for three summaries of a fictional notice, then ask it which one is most
   consistent with the others (at most 4 calls).
2. **Same prompt or different prompts?** On plain `colab_ai`, send question L3
   five times unchanged (pass `cache=False`), and compare the answers and
   openings with the prompt ensemble.
3. **A window stop.** Stop as soon as the last `w` answers match. Sweep `w` over
   2, 3 and 4 on the bank, and compare correct answers and samples used with your
   two stopping rules.
4. **Cost per correct answer.** Compute it for each policy in the report with
   `input_once=True` and `False`. Does the ranking change?

## Key Points

- Self-consistency selects an answer; it does not reason. Writing equal answers
  the same way moved the result from 25 to 29 correct out of 40.
- Voting moved the result from 19 of 40 (one sample) to 29. A quality weight that
  carries information reached 29 with five samples.
- The "decided" stop never changes the answer you would get from all `k_max`
  samples. Stopping when the first three agree is a heuristic: it changed no
  answer here (400 samples down to 291).
- Vote share measures agreement, not truth. Both wrong automatic answers were
  questions with a shared, systematic mistake.
- The stopping rule preserves the winner, not the share. Check your routing on
  the votes you will actually have.
- Samples must really differ. Varying the prompt is a different technique from
  sampling one prompt, and it brings its own correlated errors.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Extract and normalize answers | 5.3: selection phase, extraction and normalization | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1ExtractAnswer` (all 6, including `test_todo1_whole_bank_matches_recorded`) |
| Majority and weighted voting with confidence | 5.3: majority versus quality-weighted voting, vote share | You Do, TODO 2; the report | `test_lab.py::TestTodo2Vote` (`test_todo2_chapter_fraction_example`, `test_todo2_chapter_medical_weighted`, `test_todo2_weights_break_tie`) |
| Adaptive sampling and the samples it saves | 5.3: difficulty-adaptive self-consistency | We Do, Step 3; You Do, TODO 3 | `test_lab.py::TestTodo3AdaptiveVote` (`test_todo3_lossless_rule_matches_full_vote_on_bank`, `test_todo3_never_overdraws`) |
| Route by agreement and spot systematic errors | 5.3: confidence-based routing; independence assumption | You Do, TODO 4; the report's routing tables | `test_lab.py::TestTodo4Route` (`test_todo4_bank_routing_counts`); Analyst path question 2 |

## Further reading

- Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language
  Models," ICLR 2023, <https://arxiv.org/abs/2203.11171>. The original method.
- Aggarwal, Madaan, Yang and Mausam, "Let's Sample Step by Step:
  Adaptive-Consistency for Efficient Reasoning and Coding with LLMs," EMNLP 2023,
  <https://arxiv.org/abs/2305.11860>. Stopping by agreement.
- Li et al., "Escape Sky-high Cost: Early-stopping Self-Consistency for
  Multi-step Reasoning," ICLR 2024, <https://arxiv.org/abs/2401.10480>. The
  window stop in challenge 3.
- Wan, Wu, Chen and Li, "Reasoning Aware Self-Consistency: Leveraging Reasoning
  Paths for Efficient LLM Sampling," NAACL 2025,
  <https://arxiv.org/abs/2408.17017>. Quality-weighted voting with early
  stopping.
- Chen et al., "Universal Self-Consistency for Large Language Model Generation,"
  2023, <https://arxiv.org/abs/2311.17311>. The model picks among free-form
  answers.
