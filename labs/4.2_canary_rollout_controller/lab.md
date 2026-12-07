---
title: "Build a Canary Rollout Controller That Catches a Bad Agent Prompt Before Most Users See It"
chapter: "4.2"
knowledge_items:
  - "4.2: canary deployment with progressive traffic stages (5% to 25% to 50% to 100%), blast radius, and automated rollback to the stable version"
  - "4.2: canary rollback criteria comparing canary with stable: success-rate drop, p95 latency increase, and sampled LLM-as-judge quality drop"
  - "4.2: minimum-sample and statistical-significance gates before canary decisions (at least 20 evaluated conversations per version)"
  - "4.2: agent-specific quality monitoring in production, because a release can return fast, successful responses with wrong content"
prerequisites:
  - "Chapter 4.2 read first (canary deployment sections and the canary worked example); Lab 3.2 helps but is not required"
  - "Comfortable reading Python functions, dataclasses, lists, and loops"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Summarize a stream of conversation records into sample size, success rate, nearest-rank p95 latency, and mean judged quality"
  - "Decide ROLLBACK, WAIT, or PASS for a canary against the stable version using latency, success, and quality thresholds, a minimum-sample rule, and a significance test"
  - "Drive a staged 5%, 25%, 50% canary rollout on a simulated clock that rolls back, pauses for a human, or promotes, and report its blast radius"
  - "Compare naive, operations-only, and gated rollout policies on three releases and choose one using decision time, exposure, and false-rollback rate"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; optional live cell and Layer 2 only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 4.2: Canary Rollout Controller

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.2_canary_rollout_controller/lab.ipynb)

> **Synthetic data only.** The parks, visitors, prompts, and traffic in this lab
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Boil a stream of conversation records down to four numbers: how many, how
   many succeeded, how slow the slow ones were (p95), and how good the judged
   answers were.
2. Decide whether a new version should be rolled back, given more time, or
   passed, without being fooled by a handful of conversations.
3. Run a staged 5%, 25%, 50% rollout that rolls back, pauses for a person, or
   promotes, and say how many conversations saw the new version first.
4. Compare three rollout policies on three releases and choose one, using
   decision time, exposure, and how often each rolls back a good release.

## Scenario

You run releases for *ParkPass Help*, a fictional state-parks reservation
assistant that handles about 48,000 conversations a day in summer booking
season. Three prompt releases are queued: a concise rewrite, a "call the booking
tool first" rewrite, and a shortcut that answers without checking the fee table.
Each goes out as a canary beside the stable v2.3 prompt. You will build the
controller that decides, every 30 minutes, whether a canary rolls back, waits for
more evidence, or moves to the next stage. Too eager, and you roll back good work
on noise. Too trusting, and thousands of visitors get confident, wrong refund
rules.

Traffic is simulated by `rollout_env.py` with a fixed seed, so everyone gets the
same numbers.

A **canary release** sends a small share of live traffic to the new version while
the rest stays on the stable one, then raises the share in stages: 5%, 25%, 50%,
100%. The chapter rolls the canary back if, compared with stable, its success
rate is 3% lower, its p95 latency is more than 2 seconds higher, or its judged
quality is more than 0.1 lower. Here "success" means the conversation was
resolved without escalation, and "quality" is a 0 to 1 score that a judge model
gives to a 10% sample (the simulator supplies the scores). The **blast radius**
is the number of conversations that reached the new version before you decided.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model, which only the optional
live cell and Layer 2 use. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install.

```bash
cd labs/4.2_canary_rollout_controller
python3 starter.py     # the We Do output, then the unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

For the optional live parts only, also run
`pip install -r ../_kit/requirements.txt` and set up one model backend (see
`labs/_kit/README.md`).

| File | What it is |
|---|---|
| `starter.py` | Your file: the dataclasses and the three TODOs |
| `rollout_env.py` | The traffic simulator and the policies (read, do not edit) |
| `rollout_views.py` | The printed tables and the optional live sample (read, do not edit) |
| `solution.py`, `test_lab.py` | Reference solution and self-check |
| `fixtures/paired_rows.json` | Eight hand-written replies that test the scoring code |

**Choices this lab makes, and their limits.**

- "3% lower" is read as 3 percentage points.
- The quality limit is the chapter's 0.1 absolute drop, not the 3% relative
  drop used in its worked example.
- Waiting for 100 conversations per version is this lab's choice. With only 54,
  window 0 of `v2.4-concise` shows a p95 of 6.28 s against 4.45 s, although that
  release is built to be faster: 1.83 s of noise against a 2.00 s limit.
- Only the success rate gets a significance test. Latency and quality rely on
  the minimum sample alone. The test is repeated every window with no
  correction for repeated looks, so read its 1.645 cut-off as a noise filter,
  not as a guaranteed 5% error rate.
- Evidence is cumulative. Once the first stage has enough of it, each later
  stage gets a single window, so a fault that appears only at higher load would
  be diluted by earlier data.

## We Do: why one window is not enough

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`).

**Step 1: meet the traffic.** Run `starter.show_traffic()`. Each 30-minute
window holds 1,000 conversations. In window 0, a 5%, 25%, or 50% split sends
**54**, **236**, or **470** of them to the canary. The stickiness check prints
`True`. *Why this matters:* a canary is a sticky traffic split. Each
conversation ID hashes to a fixed bucket, so nobody switches prompts in the
middle of a dialogue, and raising the share only adds conversations.

**Step 2: plan the evidence.** Run `starter.plan_stages()`. To collect 100
canary conversations and 20 judged ones, a system with 5,000 conversations a day
(the chapter's support desk) needs **1,170 / 240 / 120** minutes at 5%, 25%, and
50%. ParkPass, at 48,000 a day, needs **120 / 30 / 30**. *Why this matters:* the
chapter's 30-minute stages are starved at low volume. Safety comes from
conversations counted, not minutes waited. These are expected values; with seed
42 the simulated 5% stage happens to reach 20 judged one window early.

**Step 3: try the rule as written.** Run:

```python
for name in starter.RELEASES:
    print(name, starter.naive_window_check(name))
```

All three releases come out `ROLLBACK`, including the good one. *Why this
matters:* after 54 conversations, a good release and a bad one look alike. TODO 2
adds the gates that tell them apart.

**Step 4 (optional, live, 8 model calls).** The notebook has this cell ready.
Locally, from the lab folder:

```python
import sys; sys.path.insert(0, "../_kit")
import labkit
llm = labkit.connect(needs={"text"}, call_budget=24, required=False)
if llm:
    rows = starter.paired_sample(llm)
    starter.print_paired(rows)
```

The thorough v2.3 prompt and the concise v2.4 prompt answer the same four
questions. For each, you see the word counts, a *length proxy* (v2.4 words
divided by v2.3 words), and *fact coverage* (the share of the policy's facts that
appear in the reply). *Why this matters:* concise is not the same as incomplete.
In the chapter's worked example, a judge read brevity as missing content and
caused a rollback. Look for a low length proxy next to high coverage. The
coverage check only looks for phrases, so read the replies too. With no model
backend this step is skipped, and nothing graded depends on it.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing
and 18 tests reported as `ERROR` with `NotImplementedError: TODO n`, ending in
`FAILED (errors=18, skipped=1)`. The errors are your worklist.

## You Do: three functions

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The dataclasses, the simulator's
`serve_window`, and `two_proportion_z` are provided.

**TODO 1, `p95(values)` and `summarize(records)`.**

- `p95` is the nearest-rank percentile, `sorted(values)[ceil(0.95 * n) - 1]`,
  and `None` for an empty list.
- `summarize` returns
  `WindowStats(n, successes, success_rate, p95_latency_s, n_judged, mean_quality)`.
- `success_rate` is `0.0` when `n == 0`.
- Only records with `judged=True` count toward quality. `mean_quality` is `None`
  when none were judged.

**TODO 2, `canary_verdict(stable, canary, policy)`.** Check success, then
latency, then quality. Round each difference with `round(x, 6)` before comparing.
A breach is *strictly greater* than the limit.

- *Success:* wait while `min(stable.n, canary.n) < policy.min_requests`.
  Otherwise it is a breach if the drop exceeds `max_success_drop` **and** either
  `z_crit` is `None` or `two_proportion_z(...) >= z_crit`.
- *Latency:* wait under the same sample rule. It is a breach if the p95 increase
  exceeds `max_p95_increase_s`.
- *Quality:* skip it if `max_quality_drop` is `None`. Wait while
  `min(stable.n_judged, canary.n_judged) < policy.min_judged`. It is a breach if
  the drop in mean quality exceeds the limit.
- *Result:* `Verdict("ROLLBACK", breach messages)` if anything breached; else
  `Verdict("WAIT", waiting messages)` if anything is waiting; else
  `Verdict("PASS", [])`.

Use these messages exactly, in the order success, latency, quality. In waiting
messages, `n` and `judged` are the smaller of the two arms. A success breach
prints `z` even when `z_crit` is `None`.

| Kind | Python f-string |
|---|---|
| Success breach | `f"success_rate -{drop*100:.1f} pp (limit {max_success_drop*100:.1f} pp, z={z:.2f})"` |
| Latency breach | `f"p95_latency +{inc:.2f} s (limit {max_p95_increase_s:.2f} s)"` |
| Quality breach | `f"quality -{drop:.3f} (limit {max_quality_drop:.3f})"` |
| Success waiting | `f"success_rate: waiting n={n}/{min_requests}"` |
| Latency waiting | `f"p95_latency: waiting n={n}/{min_requests}"` |
| Quality waiting | `f"quality: waiting judged={judged}/{min_judged}"` |

**TODO 3, `run_rollout(release, policy, seed=SEED)`.**

- Raise `ValueError` if `policy.stages` is empty, not strictly increasing, or has
  a value outside 1 to 99.
- For window `w = 0, 1, ...`, add `serve_window(w, pct, release, seed)` to
  running lists of stable and canary records. **Never reset them** when the stage
  changes.
- Take the verdict on the two summaries and append
  `TimelineRow(window, end_minute, pct, action, canary_n, canary_judged, reasons)`,
  where `end_minute = (w + 1) * WINDOW_MIN`.
- `ROLLBACK` ends with status `"ROLLED_BACK"`.
- `PASS` at the last stage ends with `"PROMOTED"` and `final_pct=100`; at an
  earlier stage, move to the next one.
- `WAIT` after `max_windows_per_stage` windows in a stage ends with `"PAUSED"`,
  so a person decides. Argo Rollouts pauses an inconclusive analysis the same
  way.
- `canary_exposure` is the number of canary records served, and `reasons` are
  those of the last verdict. For `"ROLLED_BACK"` and `"PAUSED"`, `final_pct` is
  the stage where it stopped.

Then run `starter.compare_releases()`.

### Hint Ladder

**Hint 1 (Gentle):** Each check must answer two questions before it may raise an
alarm: "is the gap too big?" and "do I have enough evidence to believe it?" When
the second answer is no, what should the controller do instead of guessing?

**Hint 2 (Moderate):** TODO 1: one pass over the records plus `math.ceil`. TODO 2:
collect `breaches` and `waiting` in two lists and decide at the end. TODO 3: a
`while True` loop with a stage index and a windows-in-stage counter. The
statistics are cumulative since the rollout began.

**Hint 3 (Strong):**

```text
stage = in_stage = w = 0
loop forever:
    pct = stages[stage]
    extend the two lists with serve_window(w, pct, ...)
    in_stage += 1
    v = canary_verdict(...); timeline.append(...)
    if ROLLBACK: return ROLLED_BACK
    if PASS:
        if this is the last stage: return PROMOTED
        stage += 1; in_stage = 0
    elif in_stage >= max_windows_per_stage: return PAUSED
    w += 1
```

Round differences before comparing: `0.78 - 0.75` is `0.030000000000000027`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline, graded
python3 test_lab.py --live   # Layer 2: real model, optional (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 23 tests` and `OK (skipped=1)`: all 23
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`. The one skip is Layer 2.
- [ ] `python3 starter.py` ends with the comparison table below, row for row,
      with no `TODO` line.
- [ ] Optional, not graded: the live cell prints its table, and
      `--live` passes (`Ran 25 tests`, 8 model calls, 16 at most) or prints SKIP.

```text
policy    release         status       min stage exposure  reasons
gated     v2.4-concise    PROMOTED     150  100%      889  -
gated     v2.4-toolfirst  ROLLED_BACK   60    5%      109  success_rate -12.9 pp (limit 3.0 pp, z=3.13); p95_latency +3.09 s (limit 2.00 s)
gated     v2.4-shortcut   ROLLED_BACK   90    5%      162  quality -0.164 (limit 0.100)
ops-only  v2.4-concise    PROMOTED     120  100%      845  -
ops-only  v2.4-toolfirst  ROLLED_BACK   60    5%      109  success_rate -12.9 pp (limit 3.0 pp, z=3.13); p95_latency +3.09 s (limit 2.00 s)
ops-only  v2.4-shortcut   PROMOTED     120  100%      845  -
naive     v2.4-concise    ROLLED_BACK   30    5%       54  success_rate -5.8 pp (limit 3.0 pp, z=0.98)
naive     v2.4-toolfirst  ROLLED_BACK   30    5%       54  success_rate -15.1 pp (limit 3.0 pp, z=2.51); p95_latency +3.62 s (limit 2.00 s)
naive     v2.4-shortcut   ROLLED_BACK   30    5%       54  p95_latency +2.03 s (limit 2.00 s); quality -0.122 (limit 0.100)
```

The three policies differ only in their gates: **gated** uses every check;
**ops-only** has no quality check; **naive** has the quality check but no minimum
sample worth the name and no significance test.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell runs the
reference solution's `report(sweep=True)`, which prints the comparison table, what
each canary looked like when the gated controller decided, the stage plan, and
the outcomes over 50 seeds. Read them and answer:

1. Which release did operations-only promote that gated rolled back, and why?
2. Why did naive roll back the good `v2.4-concise`?
3. At 5,000 conversations a day, how long does the 5% stage need to reach 20
   judged conversations? What would you change?

<details>
<summary>Answers</summary>

1. `v2.4-shortcut`. When gated decided (minute 90), its success rate was no worse
   than stable (79.0% against 78.3%) and its p95 about level (4.47 s against
   4.44 s), but judged quality was 0.687 against 0.851. Gated rolled it back with
   162 canary conversations served. Operations-only promoted it, and did so in 48
   of 50 seeds; gated promoted it in none (48 rollbacks, 2 pauses). The price of
   the quality check on the good release is 30 minutes (150 against 120).
2. It judged on one window: 54 canary conversations, a 5.8-point drop with
   z = 0.98, which is noise. Naive made this false rollback in 16 of 50 seeds;
   gated made it in 2.
3. 1,170 minutes, about 19.5 hours. Judge more of the canary traffic, start at a
   larger share, or advance early on operations evidence with a rule that quality
   evidence is required before 50%.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the tables your run printed: "Here is a table of three rollout
policies applied to three agent prompt releases. As my release advisor, which
policy should we adopt, and what one number should block a promotion?"

## Independent challenge (optional, no solution provided)

1. **Microservices or serverless?** The chapter's example handles 50,000
   sessions a day, 70% of them in a 4-hour peak, at 5 seconds each: 0.2 s at
   1,024 MB, 1.2 s at 2,048 MB, and 3.4 s at 3,008 MB. Peak concurrency is
   2.43/s × 5 s ≈ 12.2 against its 12 slots. How many 4-thread instances keep
   utilization at or below 70%? Recompute the monthly Lambda GB-seconds with
   MB ÷ 1,024 at the chapter's $0.0000166667 per GB-second. Does the choice
   change?
2. **Judge more.** Judge 50% of conversations (in a fresh Python shell, set
   `rollout_env.JUDGE_RATE = 0.5`, which affects both arms). How do
   `v2.4-shortcut`'s decision minute and exposure change?
3. **Blue-green.** Switch 100% at once. How many conversations does
   `v2.4-shortcut` reach before rollback, and how fast? `run_rollout` rejects
   100 on purpose: with no stable traffic left there is nothing to compare
   against, so write a short loop that compares with a baseline taken before the
   switch. Does a canary limit the *number* exposed or the *rate* of exposure?
4. **A better latency test.** Replace the p95 difference with a rank-based test,
   and count false rollbacks of `v2.4-concise` over 50 seeds.

## Key Points

- Four numbers per version (sample size, success rate, p95 latency, judged
  quality) are what the controller compares, always canary against stable over
  the same period.
- Thresholds without gates roll back good releases on noise (`v2.4-concise`:
  minute 30, z = 0.98), and a minimum sample alone can too (minute 60, z = 1.58).
- Missing evidence means wait, then pause for a person; never promote on silence.
- Blast radius is the number of canary conversations served before the decision:
  109 for tool-first, 162 for the shortcut.
- Fast, error-free answers can be wrong: without a quality check,
  `v2.4-shortcut` reached 100%.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Summarize records into size, success, p95, quality | 4.2: canary rollback criteria | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Summarize` (all 5) |
| Decide ROLLBACK, WAIT, or PASS with gates | 4.2: minimum-sample and statistical-significance gates | You Do, TODO 2 | `test_lab.py::TestTodo2Verdict` (all 7) |
| Drive a staged rollout and report blast radius | 4.2: canary stages, blast radius, automated rollback | We Do, Step 1; You Do, TODO 3 | `test_lab.py::TestTodo3Rollout`: `test_todo3_good_release_promoted`, `test_todo3_ops_regression_rolled_back`, `test_todo3_paused_when_evidence_never_arrives`, `test_todo3_cumulative_evidence` |
| Compare policies and choose one | 4.2: agent-specific quality monitoring in production | We Do, Steps 2 to 4; `compare_releases()` | `test_lab.py::TestTodo3Rollout`: `test_todo3_quality_regression_needs_quality_gate`, `test_todo3_significance_prevents_false_rollback`; the comparison table |

## Further reading

- Google, *The Site Reliability Workbook*, "Canarying Releases",
  <https://sre.google/workbook/canarying-releases/>.
- Argo Rollouts, "Analysis & Progressive Delivery",
  <https://argo-rollouts.readthedocs.io/en/stable/features/analysis/>.
