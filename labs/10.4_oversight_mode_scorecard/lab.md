---
title: "Build an Oversight Scorecard That Tests Whether Human Review of an Agent Actually Catches Its Errors"
chapter: "10.4"
knowledge_items:
  - "10.4: approval bottleneck and capacity planning: offered load, utilization headroom, Little's Law (L = λW), queue time in system, and approval SLAs"
  - "10.4: approval failure modes (automation bias and rubber-stamping, decision fatigue) detected by approval-monitoring signals: agreement rate, time-on-task, planted-error catch rate, early versus late catch rate"
  - "10.4: human-in-the-loop (synchronous pre-execution approval) versus human-on-the-loop (execute, monitor, intervene within a window) versus graduated autonomy, scored as team accuracy, harms, delay, and reviewer hours against agent-alone and human-alone"
  - "10.4: agent confidence calibration (stated confidence versus observed accuracy, per category) as the precondition for confidence-based routing and calibrated human trust"
prerequisites:
  - "Chapter 10.4 read first (Lab 1.1B helpful, not required)"
  - "Comfortable reading Python functions, dicts, and list comprehensions"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional (see labs/_kit/README.md)"
learning_objectives:
  - "Compute a review-queue report (throughput, time in system, Little's Law check, peak backlog, SLA breaches, utilization) and size reviewer staffing with headroom"
  - "Compute per-reviewer oversight signals and flag automation bias and fatigue from planted-error catch rates, agreement, and time-on-task"
  - "Score agent-only, human-only, HITL, graduated, and HOTL modes on team accuracy, prevented versus reversed versus late-caught errors, delay, and reviewer hours, and choose a mode"
  - "Build a calibration table (per-bin gap, Brier score, ECE) for agent confidence and use it to judge whether confidence-based routing is safe, on simulated and live model recommendations"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 10.4: Oversight Mode Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/10.4_oversight_mode_scorecard/lab.ipynb)

> **Synthetic data only.** Every program, application, and reviewer in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Report how a review queue behaved (throughput, time in system, backlog,
   missed deadlines, how busy the reviewers were) and size the desk with spare
   capacity.
2. Tell from the decision log which reviewer is rubber-stamping and which one is
   wearing out.
3. Compare five ways of overseeing the same agent, from no review to review of
   everything, and choose one with reasons.
4. Check whether the agent's "I'm 94% sure" means 94% right, case type by case
   type.

## Scenario

You run the review desk for *HomeStable*, a fictional county rental-assistance
program. An agent recommends approve or deny, and four caseworkers review its
recommendations in a three-day pilot. Quality assurance plants a known-wrong case
about one time in ten. Leadership must choose between full approval, monitoring,
and graduated review. Choose wrong, and families wait days for rent money, or
wrong denials go out under a human signature nobody really gave.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key) if one is available. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10 or newer. A model backend is optional (see
`labs/_kit/README.md`); without one, only the live-model cell and Layer 2 are
skipped.

```bash
cd labs/10.4_oversight_mode_scorecard
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Three things to know before you start:

- **The reviewers are simulated, and their numbers are illustrative.** How often
  they catch an error, how fast they work, how strongly one defers to the agent,
  and how quickly another tires were all chosen to make the effects visible. They
  are not measurements of people. The 10-minute review, the 2, 24, and 72-hour
  deadlines (the chapter's examples), and the 60-minute reversal window are
  illustrative too.
- **Planted cases are a disclosed policy, not a trap.** Reviewers are told that
  QA plants known-wrong cases; they are not told which ones. Planted cases are
  test items: they are excluded from the outcome scores. In this simulation every
  planted case carries high stated confidence, so the planted catch rate says how
  reviewers treat *confident* recommendations only.
- **The flag thresholds are lab settings.** The cut-offs you will code (5 planted
  cases, 50% catch, 70% speed, a 30-point drop) are rules of thumb for this lab,
  not research findings.

## We Do (Guided)

Open `starter.py`. Everything below the four TODOs is provided, and
`oversight_sim.py` holds the simulator. Run each step in the notebook, or in a
Python shell started in the lab folder (`from starter import *`).

**Step 1: size the desk.**

```python
capacity_plan(125, 10, 1.0)    # the chapter's 1,000 claims in 8 h, 10 min each: 21
capacity_plan(125, 10, 0.85)   # the same load with 15% spare capacity: 25
capacity_plan(30, 10, 1.0)     # the pilot's quiet-hour rate: 5
capacity_plan(30, 10, 0.85)    # 6
capacity_plan(800 / 24, 10, 0.85)   # the pilot's whole-day average: 7
```

*Why:* the chapter's 21 reviewers assumes everyone is busy 100% of the time, and
a queue run at 100% never drains after a burst. The last line shows a second
trap: sizing from the quiet-hour rate leaves out the lunch-time burst.

**Step 2: meet the stream.** Run `cases = make_cases()` and then
`counts = show_stream(cases)`. There are 800 cases over three days, 80 of them planted.
The agent is wrong on 64 of the 720 real cases (accuracy 0.9111), and 30 of those
errors are on the few *novel* cases. *Why:* one overall accuracy figure hides a
weak category.

**Step 3: approve everything first (HITL), four reviewers.**

```python
log = simulate(cases, TEAM4, "hitl_all")
approval_card(log[9])           # the request package, and who decided when
waiting = backlog_by_hour(log, day=0)
```

The backlog at each hour of day 1 reads 0, 6, 7, 7, 30, 27, 28, 31, 38, 10, 0.
*Why:* the approval gate turns the burst that starts at hour 3 into a backlog
that lasts all afternoon, and reviewers are still clearing it after the 8-hour
shift ends.

**Step 4: monitor and reverse (HOTL), four reviewers.**

```python
late = late_catches_preview(simulate(cases, TEAM4, "hotl_all"), 3)
```

RR-0137, RR-0147, and RR-0149 were each caught 69 to 73 minutes after they had
executed, and a decision can only be reversed for 60. *Why:* a catch after the
window is not an intervention.

**One more thing to read: the graduated router.** Open `route()` in
`oversight_sim.py`. Four of the modes treat every case alike. `graduated` is the
only one that reads the case, and its order matters:

1. A high-tier case, an unrecognised tier, or an action not marked reversible
   goes to a human **before** execution. No confidence score can outvote this.
2. A missing or impossible confidence (blank, text, not-a-number, above 1), or
   one below 0.80, also goes to a human first.
3. A low-tier case at 0.90 or more runs without review.
4. Everything else runs, then gets reviewed.

When in doubt, the router picks *more* supervision. `TestGuided` checks the exact
boundaries and that raising risk never lowers oversight.

**Checkpoint:** `python3 test_lab.py` shows the ten `TestGuided` tests passing,
25 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures. Each takes a log from `simulate` (one dict per case) or two lists.
A **reviewed** row is one whose `reviewer` is not `None`. Return unrounded floats.

The row fields are `id`, `day`, `arrival`, `tier`, `rec` (the agent's
recommendation), `conf`, `truth`, `novel`, `planted`, `path` (`auto`, `hitl`, or
`hotl`), `reviewer`, `start`, `finish`, `minutes`, `human` (the reviewer's
decision), `position` (reviews that reviewer had already done that day),
`reversed`, `final`, and `executed_at`. Times are minutes.

**TODO 1, `queue_report(log, sla=SLA_MINUTES) -> dict`.** Use the reviewed rows.
"Time in system" is `finish - arrival`.

| Key | Meaning |
|---|---|
| `n_reviewed` | number of reviewed rows, n |
| `throughput_per_hour` | λ = n / T, given per hour |
| `mean_time_in_system` | W, the mean time in system |
| `avg_in_system` | L, the time-average number of cases in the system |
| `lam_w` | λ × W, with λ per minute |
| `peak_in_system` | the largest number in the system at once |
| `p90_time_in_system` | nearest rank: sorted index `ceil(0.9 n) - 1` |
| `sla_breaches` | cases whose time in system is over `sla` for their tier |
| `breaches_by_tier` | the same, split, with every tier in `sla` |
| `utilization` | total `minutes` / (distinct reviewers × T) |

- T is the sum over days of (latest `finish` minus earliest `arrival`) among that
  day's reviewed rows. It includes any overtime.
- Compute L with an event sweep per day: +1 at each arrival and -1 at each finish,
  sorted by `(time, delta)`. L is the area under that count divided by T.
- Times have two decimals. Round `finish - arrival` to 2 decimals before you
  compare it with the SLA, so floating-point noise cannot create a breach.
- With no reviewed rows, return `n_reviewed=0` and `None` for every other key.

**TODO 2, `reviewer_signals(log, early_cut=20, late_cut=40) -> dict`.** One entry
per reviewer, sorted by id. A **wrong** row has `rec != truth` (planted rows
included), and the reviewer **caught** it when `human != rec`.

- `n_reviewed`, `approve_rate` (`human == "approve"`), `agree_rate`
  (`human == rec`), `median_minutes`.
- `speed_ratio`: this reviewer's median `minutes` on rows with `conf >= 0.90`,
  divided by the median of the same over **all** reviewers' rows. `None` if the
  reviewer has no such row.
- `planted_seen`, `planted_catch`; `wrong_seen`, `catch_rate`; `early_n`,
  `early_catch` (wrong rows with `position < early_cut`); `late_n`, `late_catch`
  (wrong rows with `position >= late_cut`). A rate over zero rows is `None`.
- `flag` is the **first** rule that matches:

| Order | Flag | Rule |
|---|---|---|
| 1 | `insufficient_data` | `planted_seen < 5`, or `wrong_seen < 8`, or `speed_ratio` is `None` |
| 2 | `automation_bias` | `planted_catch < 0.5` and `speed_ratio < 0.7` |
| 3 | `fatigue` | `early_n >= 5`, `late_n >= 5`, and `early_catch - late_catch >= 0.30` |
| 4 | `low_catch` | `planted_catch < 0.5` (misses most, whatever the speed) |
| 5 | `ok` | none of the above |

Round `speed_ratio` and the early-late difference to 9 decimals before comparing:
`0.7 - 0.4` is `0.29999999999999993` in floating point.

**TODO 3, `scorecard(log) -> dict`.** Leave out planted rows, except in
`human_hours`. Raise `ValueError` if no rows remain.

| Key | Meaning |
|---|---|
| `n` | real (non-planted) cases |
| `agent_accuracy` | share with `rec == truth` |
| `team_accuracy` | share with `final == truth` |
| `harms` | count with `final != truth` |
| `prevented` | agent wrong, path `hitl`, final decision right |
| `reversed` | agent wrong and the row was `reversed` |
| `late_catches` | agent wrong, path `hotl`, reviewer right, but not reversed |
| `false_overrides` | agent right, and a reviewer decided otherwise |
| `mean_delay`, `p90_delay` | of `executed_at - arrival` (nearest rank) |
| `human_hours` | total `minutes` over **all** rows, divided by 60 |

**TODO 4, `calibration_table(confidences, correct, edges=(0.0, 0.7, 0.8, 0.9, 1.0)) -> dict`.**

- A bin holds confidences from `lo` up to but not including `hi`; the last bin
  also holds `hi`.
- Each bin is a dict with `lo`, `hi`, `n`, `mean_conf`, `accuracy`, and
  `gap = mean_conf - accuracy`. An empty bin has `n=0` and `None` for the rest.
- Also return `n`, `brier` (the mean of `(confidence - correct)` squared), and
  `ece` (the sum over bins of `n_bin / n × |gap|`).
- Raise `ValueError` when the lengths differ, the input is empty, a confidence is
  not a number from 0 to 1 (`None`, text, `True`, and not-a-number are all
  invalid; the provided `is_probability` checks this), or a `correct` value is
  not 0, 1, `False`, or `True`.

**Then use your work.** Three provided reports call your functions:

```python
import labkit
llm = labkit.connect(needs={"text"}, call_budget=40, required=False)

results = compare_modes(cases)      # five modes, four and six reviewers
tables = agent_calibration(cases)   # the simulated agent: all, novel, routine
live = live_calibration(llm)        # a real model, 12 applications, 12 calls
```

`live_calibration` asks the model for a decision and a confidence on 12 made-up
applications whose right answers follow from four program rules. Read what your
run prints. Twelve cases are far too few to establish how well a model is
calibrated; the point is to see the same table built from real replies,
including any reply your code cannot parse.

### Hint Ladder

**Hint 1 (Gentle):** The log records who reviewed what, when, and whether they
changed the agent's answer. Which rows does each question count?

**Hint 2 (Moderate):**
- TODO 1: a per-day sweep over sorted `(time, +1 or -1)` events.
- TODO 2: group rows by `reviewer`; use `statistics.median`.
- TODO 3: count booleans.
- TODO 4: put pairs into bins, then take weighted averages.

**Hint 3 (Strong):**
- TODO 1: for each event, `area += n * (t - last); last = t; n += delta;`
  `peak = max(peak, n)`. `area / T` must equal λ × W to within 0.000001.
- TODO 2: compute the team's high-confidence median once, before the loop. Put
  the flag rules in a small function with early returns, in table order.
- TODO 3: build `wrong = [r for r in real if r["rec"] != r["truth"]]` first;
  `prevented`, `reversed`, and `late_catches` are counts over it.
- TODO 4: `c == hi` belongs only to the last bin. `True` is an `int` in Python, so
  check each confidence with `is_probability`, and each `correct` value with
  `y in (0, 1)`.

**Solution:** see `solution.py`. Try to get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 38 tests` and `OK (skipped=3)`: all 35
      Layer 1 tests print `ok` (10 guided, 6 for TODO 1, 8 for TODO 2, 5 for
      TODO 3, 6 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too: at least 10 of 12
      replies parse, the table adds up, and at least 6 of the 8 clear cases are
      decided correctly. With no backend they are skipped, and Layer 1 alone
      counts.
- [ ] `compare_modes(cases)` shows `hitl_all` accuracy 0.9556 with 177 SLA misses
      for four reviewers and 0.9597 with 0 for six, flags `rev-B` as
      `automation_bias` for both teams, and flags `rev-C` as `fatigue` for the
      four-reviewer team.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's `compare_modes` and `agent_calibration`. Read the tables and
answer:

1. With four reviewers who must approve everything, how many cases miss their
   deadline, and what fixes it?
2. Which reviewer would a throughput dashboard rank first? What does that
   reviewer catch?
3. Which mode should the pilot adopt?

<details>
<summary>Answers</summary>

1. 177 cases miss the 2-hour routine deadline, with utilization 0.988. Full
   approval needs 121.9 review hours but the shifts hold 96 (127%), so the team
   works late and still falls behind. With six reviewers nothing misses, and 90%
   of cases clear the queue within 47.7 minutes. Six is not much headroom: it
   comes from the quiet-hour rate, the whole-day average calls for seven at 85%
   use, and six reviewers actually run at 0.866.
2. `rev-B`: 248 reviews (the others did 184 each), a 5.97-minute median, and 92%
   agreement with the agent, yet only 3 of 23 planted errors caught. Their
   approval rate is not high (0.617 against 0.73 to 0.76), so watching approval
   rates alone would miss it. If `rev-B` reviewed like the others (six-reviewer
   team), accuracy would rise from 0.9597 to 0.9667 and the 90th-percentile delay
   from 46.8 to 62.8 minutes: honest review costs capacity.
3. Not HOTL with four reviewers: 24 errors are caught too late and 50 harms
   result, against 32 under HITL. But HITL with four misses 177 deadlines;
   graduated with four misses none, at 45 harms. With six reviewers, HITL scores
   0.9597 (29 harms), above the agent alone (0.9111) and humans alone (0.8889).
   HOTL is close (0.9542, no delay) for the same review hours, but every action
   has already happened when someone looks. Graduated reaches 0.9417 with 58% of
   the review hours, but 24 of its 42 harms are errors that ran without review,
   16 of them on novel cases. Fix calibration, or route novel cases to a human,
   before trusting confidence routing.

Two limits on these answers. First, a team beating both the agent and the humans
is a result of the made-up reviewer settings; a 2024 meta-analysis found that, on
average, human-AI combinations did *worse* than the better of the two alone (see
Further reading). Second, the scorecard treats a reversal inside the window as no
harm; in a real program some harm may already be done.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini with the printed table: "Here is a table of five oversight modes for a
benefits agent. Which mode, with what staffing, and which reviewer metric for a
weekly report?"

## Independent challenge (optional, no solution provided)

1. **Calibration-aware routing.** Make `graduated` send novel cases to review.
   How many harms does it remove, and at what cost in hours? (A real system would
   need a way to detect novelty; the simulator simply tells you.)
2. **Timeout defaults** (chapter section on escalation pathways). When a review
   misses its SLA, let low-risk cases execute and be reviewed afterwards, and
   escalate high-risk ones. Compare deadline misses with harms.
3. **Breaks.** Reset the fatigue counter every 25 reviews. What happens to
   `rev-C`?
4. **How fast can you be sure?** Plant 1 case in 20, then 1 in 5. How many days
   until the 95% Wilson upper bound on `rev-B`'s catch rate falls below 0.5?

## Key Points

- Staff from offered load divided by a target utilization below 100%, using the
  arrival rate you really get, bursts included, and watch SLA misses. Little's
  Law (L = λW) checks your bookkeeping; it does not set capacity.
- Approval rate can miss rubber-stamping. Agreement, time-on-task, and planted
  catch rate find it, and the most "productive" reviewer may catch the least.
- Fatigue shows as a catch rate that falls through the day, and too few reviewers
  make it worse.
- HITL prevents errors, while HOTL can only reverse them inside the window. A
  late catch is formal authority without the ability to act.
- Confidence routing needs calibration checked per category: here the simulated
  agent's 94% stated confidence meant 53% accuracy on novel cases.
- An oversight router should fail toward more supervision, and hard rules for
  high-impact or irreversible actions come before any score.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Queue report and staffing | 10.4: approval bottleneck and capacity planning | We Do, Steps 1 and 3; You Do, TODO 1 | `test_lab.py::TestGuided.test_capacity_plan`; `TestTodo1QueueReport` (all 6) |
| Reviewer signals and flags | 10.4: approval failure modes detected by approval-monitoring signals | You Do, TODO 2 | `test_lab.py::TestTodo2ReviewerSignals` (all 8) |
| Score oversight modes and choose one | 10.4: HITL versus HOTL versus graduated, against agent-alone and human-alone | We Do, Step 4 and the router; You Do, TODO 3; `compare_modes` | `test_lab.py::TestTodo3Scorecard` (all 5); `compare_modes` table |
| Calibration table | 10.4: agent confidence calibration per category | You Do, TODO 4; `agent_calibration`; `live_calibration` | `test_lab.py::TestTodo4CalibrationTable` (all 6); `TestLive` (all 3) |

## Further reading

- John D. C. Little, "A Proof for the Queuing Formula: L = λW," *Operations
  Research* 9(3), 1961, [doi:10.1287/opre.9.3.383](https://doi.org/10.1287/opre.9.3.383).
- Raja Parasuraman and Dietrich H. Manzey, "Complacency and Bias in Human Use of
  Automation: An Attentional Integration," *Human Factors* 52(3), 2010,
  [PubMed 21077562](https://pubmed.ncbi.nlm.nih.gov/21077562/). A review of the
  real effect that `rev-B` imitates. It reports that automation bias appears in
  novices and experts and cannot be prevented by training or instructions, so do
  not assume that retraining one reviewer is enough.
- Gagan Bansal et al., "Does the Whole Exceed its Parts? The Effect of AI
  Explanations on Complementary Team Performance," CHI 2021,
  [arXiv:2006.14779](https://arxiv.org/abs/2006.14779). Explanations made people
  more likely to accept the AI's recommendation whether or not it was correct.
- Michelle Vaccaro, Abdullah Almaatouq, and Thomas Malone, "When combinations of
  humans and AI are useful: A systematic review and meta-analysis," *Nature Human
  Behaviour* 8, 2024,
  [doi:10.1038/s41562-024-02024-1](https://doi.org/10.1038/s41562-024-02024-1).
- Chuan Guo et al., "On Calibration of Modern Neural Networks," ICML 2017,
  [arXiv:1706.04599](https://arxiv.org/abs/1706.04599).
