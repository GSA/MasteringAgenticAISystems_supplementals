---
title: "Decide Where Speculative Decoding Pays: Verify Drafts, Price the Speedup, Measure Acceptance on Your Own Traffic"
chapter: "7.1A"
knowledge_items:
  - "7.1A: speculative decoding verification by modified rejection sampling (accept with probability min(1, p/q), resample from the residual max(0, p - q)) preserves the target distribution for any draft"
  - "7.1A: acceptance rate tracks draft-target distribution alignment (alpha = 1 - total variation distance), not the draft model's benchmark accuracy"
  - "7.1A: expected tokens per verification (1 - alpha^(K+1))/(1 - alpha), speedup with draft cost c, and diminishing returns in draft length K"
  - "7.1A: net throughput equals per-token speedup times the batch-size ratio when draft memory shrinks the batch, so speculation can lose throughput"
  - "7.1A: measure acceptance on the actual serving distribution; enable, reduce K, or disable by measured alpha"
prerequisites:
  - "Chapter 7.1A read first (the speculative decoding sections); 4.6 helpful, not required"
  - "Comfortable reading Python functions, dicts, and a short formula"
  - "A Google account for Colab (no API key or GPU needed), or Python 3.10+ locally; an optional free NVIDIA API key for one ungraded cell"
learning_objectives:
  - "Implement the speculative decoding verification step and show by simulation that its output follows the target distribution even for a poorly aligned draft"
  - "Compute expected tokens per verification, per-token speedup, net throughput after batch reduction, and a draft length K within 5% of the best"
  - "Measure acceptance rate and tokens per verification step of a prompt-lookup draft on real model outputs for a document-grounded and an open-ended workload"
  - "Recommend enable, reduce K, or disable for each draft option and workload from net throughput and measured acceptance, not benchmark scores"
estimated_lab_time: "70-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 7.1A: Decide Where Speculative Decoding Pays

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.1A_spec_decode_advisor/lab.ipynb)

> **Synthetic data only.** The county, the notice, the drafts, and every number
> about them are made up. Prompts you send reach the model provider, so do not
> paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write the step that verifies drafted tokens, and show by simulation that the
   output still follows the large model's probabilities even when the draft is
   poor.
2. Compute how many tokens one verification yields, the speedup, the throughput
   left after the batch shrinks, and a sensible draft length.
3. Measure how much of a real model answer a free "prompt lookup" draft
   predicts, for answers copied from a document and for freely written text.
4. Recommend enable, reduce the draft length, or disable for each option, from
   throughput and measured acceptance rather than benchmark scores.

## Scenario

You are on the platform team for *CivicAssist*, a fictional county services
assistant served from a self-hosted large model. Finance asks whether
speculative decoding will cut serving costs. Two vendors pitch draft models: a 3B
model distilled from your target and a 7B general model with a higher benchmark
score. A third option, prompt lookup, needs no draft model at all. Your assistant
handles two kinds of traffic: answers grounded in county notices and freshly
written outreach messages. Recommend the wrong option and you pay for extra GPU
memory that makes the service slower.

In speculative decoding, a cheap **draft** proposes the next few tokens and the
large **target** model checks them all in one verification step. The more tokens
the target accepts per step, the fewer steps an answer takes.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend (see `labs/_kit/README.md`)
is needed only for live model outputs and Layer 2.

```bash
cd labs/7.1A_spec_decode_advisor
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

> **Without a model,** the lab reads `fixtures/targets.json`. That text was
> written by hand for this lab and was not produced by any model. It lets the
> code run offline; the prompt-lookup numbers it yields say nothing about how a
> real model behaves.

## We Do: where the gain comes from

`spec_env.py` holds the provided parts (read it, do not edit it). `starter.py`
imports them, so run each step in the notebook, or in a Python shell started in
the lab folder (`from starter import *`).

**Step 1: alignment beats benchmark accuracy.** Run `show_drafts()`. Each draft
has a made-up benchmark score (60% and 72%) and, for four contexts, an
*overlap* with the target: the sum over tokens of `min(p, q)`, where `p` is the
target's probability and `q` the draft's. The mean overlap is α: **0.80** for
the 3B distilled draft and **0.65** for the 7B general draft. *Why this matters:*
the chance that a drafted token is accepted depends only on probability
agreement (α = 1 − total variation distance). A higher benchmark score does not
enter into it.

**Step 2: longer drafts stop paying.** Run `k_table(0.8, 0.1)` for draft lengths
K = 1 to 8, with acceptance 0.8 and each drafted token costing `c = 0.1` of a
verification step. The chance that all K tokens survive falls from 0.41 at K = 4
to 0.17 at K = 8. The speedup peaks at K = 6 (2.4696) and drops to 2.4050 at
K = 8. *Why this matters:* every drafted token costs `c`, but the later ones are
rarely reached.

If you compare with the chapter: its formula gives 2.40× at α = 0.8, K = 4,
c = 0.1, not the "2.8–3.0×" stated next to it. This lab uses the formula; 2.80×
needs `c = 0.05`, which is the 3B draft's cost here.

**Step 3: collect your own traffic.** Run:

```python
import labkit
llm = labkit.connect(needs={"text"}, call_budget=12, required=False)
targets = generate_targets(llm)
show_proposals(targets["G1"])
```

`targets` holds answers to four prompts: G1 and G2 answer from a county notice
(*grounded*), O1 and O2 write something new (*open*). The prompts are in
`spec_env.PROMPTS`. This step makes 4 model calls, and re-running it uses the
cache. `show_proposals` then shows **prompt lookup** at one hit and one miss: it
finds where the last few words appeared before, in the prompt or the answer, and
proposes what followed. *Why this matters:* this draft is a text search, so it
needs no second model, and its value depends on how much the answer copies its
context.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
19 tests reported as `ERROR` with `NotImplementedError: TODO n`, and the
`TestLive` test skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `verify_draft(draft_tokens, q_dists, p_dists, p_bonus, rng) -> list[str]`.**
Return the tokens one verification step emits. Each distribution is a dict
(token to probability); `q_dists[i]` is the draft's and `p_dists[i]` the
target's at position `i`; `p_bonus` is the target's distribution after the last
drafted token.

- Raise `ValueError` unless the three lists have equal length.
- Raise `ValueError` if any draft token has probability 0 (or is missing) in its
  own `q`. The draft could not have proposed it, so something is broken: stop
  rather than let a rule such as `0 >= 0` accept it.
- For each position, with drafted token `x`: if `p[x] >= q[x]`, accept it
  **without drawing a random number**. Otherwise draw `u = rng.random()` and
  accept if `u < p[x] / q[x]`.
- On the first rejection: take `max(0, p[t] - q[t])` over all tokens, drop the
  zeros, normalize, append one `sample(...)` from that *residual*, and return.
- If every token is accepted, append `sample(p_bonus, rng)`. With no draft
  tokens at all, the result is that one bonus token.

Use only the provided `sample` to draw tokens.

**TODO 2, the payoff math.** Do no rounding inside the first three functions.
Raise `ValueError` if α is outside 0 to 1, `k < 1`, `c < 0`, or a batch size is
0 or less.

- `expected_tokens(alpha, k)`: τ = (1 − α^(k+1)) / (1 − α), and exactly `k + 1`
  when α is 1.
- `speedup(alpha, k, c)`: τ / (k·c + 1).
- `net_throughput(alpha, k, c, batch_base, batch_spec)`: speedup ×
  batch_spec / batch_base.
- `best_k(alpha, c, k_max=8, tolerance=0.05)`: the smallest `k` from 1 to
  `k_max` whose speedup is at least `(1 - tolerance)` times the largest speedup
  in that range. Compare values rounded to 6 decimals.

The formula assumes each drafted token is accepted with the same probability α,
given that the ones before it were.

**TODO 3, `replay_prompt_lookup(prompt_tokens, output_tokens, k=4, max_ngram=3) -> SpecStats`.**
The model gives you text, not probabilities, so treat that text as what a greedy
target would write and replay it.

- Raise `ValueError` if `k < 1` or `max_ngram < 1`.
- Start at `i = 0`. While `i < len(output_tokens)`, do one step:
  - `draft = ngram_draft(prompt_tokens + output_tokens[:i], k, max_ngram)`;
  - `rem = len(output_tokens) - i`;
  - `a` = how many leading draft tokens equal `output_tokens[i:i + rem]`;
  - this step emits `min(a + 1, rem)` tokens: the accepted ones plus the target's
    own next token, never past the end;
  - count one step, add `len(draft)` to `proposed` and `a` to `accepted`, record
    the emitted count, and advance `i` by it.
- `alpha = accepted / proposed` and `tokens_per_step = tokens / steps`, each
  rounded to 4 decimals and 0.0 when the denominator is 0.
- Return `SpecStats(steps, proposed, accepted, tokens, alpha, tokens_per_step,
  emitted)`, where `tokens` is the output length and `emitted` is the list of
  per-step counts.

Example: with prompt `a b c d e f` and output `c d e f g c d`, the second step
drafts `d e f c`, accepts `d e f`, and emits 4 tokens (those three plus `g`).

Then run `advise(targets)` (provided). It prints one row for each vendor draft
and one for prompt lookup on each workload. A workload whose model answer is
empty or very short gets `DISABLE (no usable output)`.

**Reading the table.** For prompt lookup, `alpha` is `accepted / proposed`. That
is not quite the α in the formula: tokens drafted after the first miss count as
proposed but never get a chance, so this ratio tends to be lower. The lab applies
the chapter's thresholds (disable below 0.3, reduce K below 0.5) to it. Its
`per-token` value is tokens per step, which assumes a verification step costs the
same as one decoding step. The chapter puts verification at 1.2 to 1.5 decoding
steps, so treat the gain as an upper estimate (challenge 5). Words and
punctuation marks stand in for model tokens.

### Hint Ladder

**Hint 1 (Gentle):** The draft only proposes. The target decides, and it must
never emit a token more often than it would on its own. What happens to the
probability mass the draft over-weighted?

**Hint 2 (Moderate):**

- TODO 1: check the inputs first. Then use `min(1, p/q)` acceptance, and sample
  from the normalized positive part of `p - q`.
- TODO 2: three one-line formulas plus a scan over `k`.
- TODO 3: one `while` loop. The target's own token means every step emits at
  least one token.

**Hint 3 (Strong):**

TODO 1, after the two `ValueError` checks:

```python
out = []
for x, q, p in zip(draft_tokens, q_dists, p_dists):
    if p.get(x, 0) >= q[x]:
        out.append(x)
        continue
    if rng.random() < p.get(x, 0) / q[x]:
        out.append(x)
        continue
    resid = {t: max(0.0, p[t] - q.get(t, 0)) for t in p}
    z = sum(resid.values())
    out.append(sample({t: v / z for t, v in resid.items() if v > 0}, rng))
    return out
out.append(sample(p_bonus, rng))
return out
```

TODO 3, inside the loop:

```python
a = 0
while a < min(len(draft), rem) and draft[a] == output_tokens[i + a]:
    a += 1
```

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=1)`: all 24
      Layer 1 tests print `ok` (5 guided, 7 for TODO 1, 5 for TODO 2, 7 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, `TestLive` passes too: in at least 2 of 3 paired runs, the
      G1 answer yields 1.4 or more tokens per step and more than the O1 answer.
      An empty or very short answer counts as a failed run. This takes at most 6
      calls and counts whenever a model backend exists, which is always the case
      in Colab.
- [ ] `advise(targets)` prints no `not finished` line and shows 3B distilled at
      2.8013 per token, 2.1010 net, `ENABLE`; 7B general at 1.8040, 0.9020,
      `DISABLE`; and grounded prompt lookup above open prompt lookup in the
      `per-token` column. The call counts that `labkit.report()` prints add up
      to 12 or fewer for one run of the notebook.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The cell headed "Analyst
path" runs the reference solution's `advise` on the same model answers. Read the
table and answer:

1. Which vendor draft would you fund?
2. Why does 2.80× per token become 2.10× net?
3. Which workload should get prompt lookup first?

<details>
<summary>Answers</summary>

1. The 3B distilled draft, at 2.10× net. The 7B draft has the higher benchmark
   score but nets 0.90×: slower than no speculation at all.
2. The draft model's memory cuts the batch from 16 requests to 12, so
   2.80 × 12/16 = 2.10.
3. The one with the higher number in the `per-token` column (tokens per step).
   The grounded notices are expected to win because those answers copy their
   source; if your run shows otherwise, trust your run. Prompt lookup loads no
   second model, so the batch stays at 16. If the table ends with a `WARNING`
   about placeholder text, no model ran and this question cannot be answered.

</details>

**Chat companion (optional):** paste the printed table into your own ChatGPT,
Claude, or Gemini after this request: "Here is a decision table for speculative
decoding options on two workloads. As my advisor, which option should we pilot
first, and what metric should we watch weekly to know when to turn it off?"

## Independent challenge (optional, no solution provided)

1. **Adaptive K.** Over a window of 100 verification steps, raise K when
   acceptance is above 0.8 and lower it below 0.5 (chapter §Dynamic Draft Length
   Adjustment). Replay it on your model answers.
2. **Static versus continuous batching.** Four slots, output lengths 10, 25, 50
   and 100, plus a queue of further requests. Compare slot utilization.
3. **Triton batching.** Write a `dynamic_batching` block for a P99 latency under
   50 ms and justify it against a high-throughput block. Check where each field
   belongs in NVIDIA's Triton documentation.
4. **Interconnect cost.** Compare dual-SXM and quad-PCIe cost using the chapter's
   hourly rates (§Cost-benefit analysis). Check its multiplication as you go.
5. **Dearer verification.** Change `advise` so that a verification step costs 1.2
   to 1.5 decoding steps (chapter §Speculative Decoding Architecture). Which
   decisions flip?

## Key Points

- Verification by rejection sampling keeps the target's output distribution
  exactly; draft quality changes only speed.
- α is distribution overlap. A "smarter" draft that disagrees with the target is
  slower.
- Speedup saturates in K because the chance of accepting all K decays as α^K;
  choose K near the knee, not the maximum.
- Net throughput is per-token speedup × batch ratio. A draft that halves the
  batch can make serving slower.
- Acceptance is a property of your traffic: answers that copy their context give
  a free n-gram draft the most to work with.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Implement verification; show the target distribution is preserved | 7.1A: modified rejection sampling preserves the target distribution | You Do, TODO 1 | `test_lab.py::TestTodo1VerifyDraft` (all 7, including `test_todo1_preserves_target_distribution`) |
| Compute τ, speedup, net throughput, and K | 7.1A: expected tokens, speedup with c, diminishing returns in K; net throughput times batch ratio | We Do, Steps 1 and 2; You Do, TODO 2 | `test_lab.py::TestTodo2Payoff` (all 5) |
| Measure acceptance on real outputs | 7.1A: measure acceptance on the serving distribution | We Do, Step 3; You Do, TODO 3 | `test_lab.py::TestTodo3Replay` (all 7); `TestLive.test_live_grounded_beats_open` |
| Recommend per option and workload | 7.1A: alpha tracks alignment, not benchmark accuracy; net throughput; enable, reduce, or disable | `advise()` | `TestTodo2Payoff.test_todo2_net_throughput`; the `advise` Self-Check line; Analyst questions 1 to 3 |

## Further reading

- Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via
  Speculative Decoding," <https://arxiv.org/abs/2211.17192>.
- C. Chen et al., "Accelerating Large Language Model Decoding with Speculative
  Sampling," <https://arxiv.org/abs/2302.01318>.
- T. Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with
  Multiple Decoding Heads," <https://arxiv.org/abs/2401.10774>.
- Y. Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature
  Uncertainty," <https://arxiv.org/abs/2401.15077>.
- A. Saxena, prompt lookup decoding,
  <https://github.com/apoorvumang/prompt-lookup-decoding>.
- NVIDIA TensorRT-LLM, "Speculative Decoding,"
  <https://nvidia.github.io/TensorRT-LLM/latest/features/speculative-decoding.html>.
  As checked on 2026-12-07, the page marks its n-gram mode as deprecated, to be
  removed in January 2027, and recommends its suffix-automaton mode instead.
