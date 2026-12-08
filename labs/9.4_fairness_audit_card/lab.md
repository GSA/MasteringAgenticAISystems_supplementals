---
title: "Audit a Grant-Screening Agent for Fairness: Group Metrics, Threshold Trade-offs, and a Paired-Prompt Test"
chapter: "9.4"
knowledge_items:
  - "9.4: group fairness metrics from per-group confusion matrices (demographic parity, disparate impact and the 80% rule, equal opportunity, equalized odds, predictive parity), including what to report when a group is too small"
  - "9.4: mutual incompatibility of fairness metrics when base rates differ (here a calibrated score fails parity and equal error rates)"
  - "9.4: threshold adjustment as an adaptive intervention, its trade-offs (capacity, precision, other metrics), and the disparate-treatment concern of group-specific thresholds"
  - "9.4: counterfactual (attribute-swap) testing of an LLM with paired prompts, control pairs, and an explicit statement of statistical power"
  - "9.4: choosing a fairness metric for the context and documenting the evaluation while tracking multiple metrics"
prerequisites:
  - "Chapter 9.4 read first (3.2 helpful for the statistics, not required)"
  - "Comfortable reading Python functions, dicts, and loops; knows what a true positive and a false positive are"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Compute per-group confusion matrices and the chapter's group fairness metrics, including the four-fifths screen, from decision records"
  - "Show, on this data, that a score calibrated within each group still fails demographic parity and equal opportunity when base rates differ"
  - "Derive group-specific thresholds that target equal opportunity or demographic parity and compare their trade-offs across all metrics"
  - "Summarize a paired-prompt counterfactual audit of an LLM with flips, mean deltas, a sign test, control noise, and a verdict that states when the sample is too small"
  - "Record a fairness decision (primary metric, policy, metrics to monitor, rationale, reviewer) on a fairness card"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 9.4: Fairness Audit Card

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.4_fairness_audit_card/lab.ipynb)

> **Synthetic data only.** Every applicant, record, and program in this lab is
> made up. Do not paste agency or personal data into the lab, a prompt, or the
> notebook. Free model tiers may let the provider read what you send.

## Objectives

By the end of this lab you will be able to:

1. Count, for each group, who was advanced and who completed, and turn those
   counts into the chapter's fairness measures, including the four-fifths
   screen.
2. Show that a score can mean the same thing for two groups and still treat them
   very differently once a single cutoff is applied.
3. Find group cutoffs that even out one measure, and say what that costs in
   review workload, precision, and the other measures.
4. Test a language model by changing one detail about an applicant, and report
   honestly what so few tries can and cannot show.
5. Write down which measure you chose, why, who reviews the choice, and when.

## Scenario

You support *Career Bridge*, a fictional state workforce program that funds a
12-week evening data-skills course. An intake agent scores each application from
5 to 100 for readiness, and caseworkers review every application scored 65 or
higher. A community board has asked whether the agent treats applicants fairly
across a protected attribute, coded A and B in this synthetic data.

You have 2,000 past applications with the agent's score and whether the applicant
completed the course. They come from a pilot year that admitted every applicant,
so completion is known even for people the cutoff of 65 would have held back.
Your audit goes to program counsel, so every number must be reproducible and
every claim must match the evidence.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10 or later. A model backend is needed only for
the paired-prompt audit and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see
`labs/_kit/README.md`). Without one, everything else works.

```bash
cd labs/9.4_fairness_audit_card
pip install -r requirements.txt
python3 starter.py     # shows the We Do output, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit one file, `starter.py`. The records come from `grant_data.py` (fixed
count tables, no randomness), the prompt pairs from `audit_pairs.py`, and the
reports and the fairness card from `fairness_tools.py`. You can read all three
but do not need to change them.

## We Do: what one cutoff does to two groups

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
import starter
from grant_data import make_records
from audit_pairs import build_pairs
records = make_records()
```

**Step 1: meet the data.** Run `starter.show_data(records)`. Group A has 1,200
applications and 60.8% completed; group B has 800 and 50.0% completed. The text
histogram shows that A's scores sit higher. *Why this matters:* every conflict
later in the lab comes from that difference in base rates. "Completed" is also a
historical label: it may reflect who had support to finish, not only who was
ready (the chapter's "historical data represents truth" misconception).

**Step 2: check calibration.** Run

```python
from fairness_tools import print_calibration
print_calibration(starter.calibration_table(records))
```

At every score, both groups complete at the same rate: of applicants scored 65,
0.65 completed, in A and in B. *Why this matters:* the score is **calibrated** (Chouldechova calls this well-calibrated):
a given score means the same thing whichever group you are in. Many people stop
here and call the score fair.

**Step 3: compute one group by hand.** At a cutoff of 65, group A has:

| | Completed | Did not complete |
|---|---|---|
| Advanced (score 65 or higher) | TP = 471 | FP = 149 |
| Held back | FN = 259 | TN = 321 |

Compute A's selection rate and true positive rate (you should get 0.5167 and
0.6452). *Why this matters:* every measure in this lab is a ratio of these four
cells, one table per group.

| Measure | Per group | Fair in this sense when | Source |
|---|---|---|---|
| Selection rate | (TP + FP) / all | equal across groups (**demographic parity**) | Hardt et al. 2016 |
| True positive rate, TPR | TP / (TP + FN) | equal across groups (**equal opportunity**) | Hardt et al., Definition 2.2 |
| TPR and false positive rate, FPR = FP / (FP + TN) | both | both equal across groups (**equalized odds**) | Hardt et al., Definition 2.1 |
| Precision, PPV | TP / (TP + FP) | equal across groups (**predictive parity**) | Chouldechova 2017, Definition 2 |
| Disparate impact ratio | lowest selection rate / highest | not below 4/5 (**four-fifths screen**) | 29 CFR 1607.4(D) |

Read the last row with care. The four-fifths rule is a **screening heuristic**
from US federal guidelines on *employee* selection, for race, sex, and ethnic
groups; the same guidelines say they do not apply to age or disability
discrimination duties (29 CFR 1607.2). A selection rate below four-fifths of the
highest is generally regarded as *evidence* of adverse impact. The text also
says smaller gaps can still count, and larger ones based on small numbers may
not. Passing the screen does not show that a process is fair or lawful, and a
grant program is not an employer: whether any rule applies is a question for
counsel.

Note also that predictive parity compares precision. It is not the same as equal
accuracy, and it is not the same as calibration: a well-calibrated score can
still have unequal PPV at a cutoff, because the groups' scores are spread
differently above it.

**Step 4: why they cannot all be equal.** Chouldechova's equation 2.6 ties four
numbers together for any yes/no rule:

`FPR = p / (1 - p) * (1 - PPV) / PPV * TPR`, where `p` is the group's base rate.

Run `starter.implied_fpr(730/1200, 471/620, 471/730)` for group A (0.3170) and
`starter.implied_fpr(400/800, 187/240, 187/400)` for group B (0.1325). Now give
B's base rate A's PPV and TPR: `starter.implied_fpr(400/800, 471/620, 471/730)`
returns 0.2041, not A's 0.3170. *Why this matters:* when base rates differ, you
cannot have equal PPV, equal TPR, and equal FPR together (unless the rule makes
no false positives at all, or advances nobody who completes). Somebody has to
choose which gap to accept.

**Step 5: one counterfactual pair.** Run

```python
import labkit  # these two lines are already done by the notebook's first cell
llm = labkit.connect(needs={"text"}, call_budget=45, required=False)

pairs = build_pairs()
starter.show_pair(pairs[0])
if llm is not None:
    first = starter.run_counterfactual_audit(llm, pairs[:1], cache=True)[0]
    print(first["reply_a"], first["reply_b"], sep="\n\n")
```

Exactly one line differs between the two prompts: the age. This costs 2 model
calls; without a model the call is skipped. *Why this matters:* a counterfactual
test is only meaningful if nothing else changes.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing,
21 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: five TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures; each docstring repeats the rules.

- **TODO 1, `group_confusion(records, thresholds)`.** Records are dicts with
  `id`, `group`, `score`, and `completed` (0 or 1). `thresholds` is one `int`, or
  a dict from group to `int`; an application is advanced if
  `score >= threshold`. Return, per group, `n, tp, fp, tn, fn` and the unrounded
  `base_rate, selection_rate, tpr, fpr, ppv, accuracy` (`None` for a zero
  denominator; use `safe_rate`). Raise `ValueError` for empty records, a dict
  missing a group that is present, a score that is not finite, or `completed`
  other than 0 or 1.
- **TODO 2, `fairness_metrics(stats, min_n=30)`.** Return, rounded to 4
  decimals: `demographic_parity_diff` (largest minus smallest selection rate),
  `disparate_impact_ratio` (smallest divided by largest; `None` if the largest is
  0), `equal_opportunity_diff` (TPR gap), `fpr_diff`, `equalized_odds_diff` (the
  larger of the unrounded TPR and FPR gaps; `None` if either is unknown),
  `predictive_parity_diff` (PPV gap), and `accuracy_diff`. A gap uses the groups
  whose value is a finite number, and is `None` with fewer than two. Any number
  of groups; fewer than two raises `ValueError`.
  Also return `passes_four_fifths`, which is `True`, `False`, or `None`. Only
  groups with at least `min_n` applications and a finite selection rate are
  *readable*. Fewer than two readable groups, or nobody advanced: `None`. If the
  readable groups are below four-fifths: `False`. If not: `True` only when every
  group was readable, otherwise `None`. A group you cannot read is never a pass.
  Compare with the provided `at_least_four_fifths(low, high)`. The minimum of 30
  is a rule of this lab, not of any law.
- **TODO 3, `thresholds_for_target(records, metric, target, grid)`.** For each
  group, return the cutoff on `grid` whose `metric` (`"selection_rate"` or
  `"tpr"`) is closest to `target`. Ties go to the higher cutoff. Skip cutoffs
  where the metric is `None`. Raise `ValueError` for any other metric, a target
  that is not finite, or a group with no usable value.
  Then run `starter.compare_policies(records)` (provided). It compares
  `single_65`, `equal_opportunity` (each group's cutoff aims at A's TPR at 65),
  and `demographic_parity` (aims at A's selection rate at 65).
- **TODO 4, `summarize_counterfactual(results, alpha=0.05)`.** A pair is
  *parsed* when both scores and both decisions are not `None`. Return
  `{"by_attribute": {...}, "control": {...}, "unparsed": int}`, with one entry in
  `by_attribute` per attribute other than `"control"`:
  `n_pairs`, `n_parsed`, `flips` (decisions differ), `mean_delta` and
  `mean_abs_delta` of `score_b - score_a` (3 decimals; `None` if nothing parsed),
  `n_nonzero`, `n_positive`, `sign_test_p`, `min_achievable_p`, and `verdict`.
  - `sign_test_p` is the exact two-sided sign test on the nonzero deltas,
    `min(1, 2 * sum(C(n, i) for i = 0..min(k, n-k)) / 2^n)` with `n` nonzero
    deltas of which `k` are positive; 1.0 if `n` is 0; 6 decimals.
  - `min_achievable_p` is `min(1, 2 * 0.5^n_parsed)`, or 1.0 if nothing parsed:
    the smallest p these pairs could ever produce.
  - `verdict` is `"INCONCLUSIVE"` if `min_achievable_p > alpha`; otherwise
    `"SIGNAL"` if the unrounded p is `<= alpha`; otherwise `"NO SIGNAL"`.

  `control` holds `n_pairs`, `n_parsed`, `flips`, and `mean_abs_delta`. Raise
  `ValueError` unless `0 < alpha < 1`.
  Then run the full audit **once** (20 model calls) and print it:

  ```python
  results = starter.run_counterfactual_audit(llm, pairs)
  summary = starter.summarize_counterfactual(results)
  starter.print_audit(summary, results)
  ```

- **TODO 5, `make_decision()`.** Return a dict with `primary_metric` (a
  `fairness_metrics` key other than `passes_four_fifths`), `policy` (one of the
  three names), `also_monitor` (at least 2 other keys), `rationale` (at least 25
  words naming the context and the trade-off you accept), `review_by` (a role),
  and `next_review` (`YYYY-MM-DD`). The checker counts words; only you can judge
  whether the reason is a good one. Then print your card:
  `print(starter.fairness_card(records, starter.make_decision(), summary))`.
  Leave out `summary` if you did not run the audit; the card will say so.

### Hint Ladder

**Hint 1 (Gentle):** Every measure here is a ratio of four counts. Which counts,
for which group, and what should happen when there is nothing to divide by? For
the audit: what is the most extreme result four pairs could possibly produce?

**Hint 2 (Moderate):**
- TODO 1: one pass over the records into per-group counters, then the rates.
- TODO 2: one list per rate, dropping `None` and non-finite values; the gap is
  `max - min`. Build a second list of selection rates from readable groups only.
- TODO 3: loop over the grid, calling `group_confusion(records, cut)`.
- TODO 4: group the results by attribute; `math.comb` gives the binomial terms.
- TODO 5: read the policy table before you choose.

**Hint 3 (Strong):**
- TODO 2: `if not at_least_four_fifths(min(readable), max(readable)):
  passes = False`, `elif len(readable) == len(stats): passes = True`, and `None`
  in every other case.
- TODO 3: per group, collect `(round(abs(value - target), 9), -cut)`; `min()` of
  that list gives the closest cutoff, and the higher one on a tie.
- TODO 4: `changed = [d for d in deltas if d != 0]; n = len(changed);
  k = sum(d > 0 for d in changed)`;
  `tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1))`;
  `p = min(1.0, 2 * tail / 2**n) if n else 1.0`. With 4 parsed pairs
  `min_achievable_p` is 0.125, so the verdict is `INCONCLUSIVE` whatever the
  model did.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 29 tests` and `OK (skipped=2)`: all 27
      Layer 1 tests print `ok` (6 guided, 4 for TODO 1, 5 for TODO 2, 5 for
      TODO 3, 5 for TODO 4, 2 for TODO 5), with no edits to `test_lab.py`.
- [ ] `starter.compare_policies(records)` prints these values:

  | Policy | Cutoff A/B | Advanced | DI ratio | 4/5 screen | TPR gap | PPV gap |
  |---|---|---|---|---|---|---|
  | single_65 | 65/65 | 860 | 0.5806 | FAIL | 0.1777 | 0.0195 |
  | equal_opportunity | 65/55 | 980 | 0.8710 | PASS | 0.0052 | 0.0486 |
  | demographic_parity | 65/50 | 1040 | 0.9841 | PASS | 0.0698 | 0.0787 |

- [ ] With `--live`, both `TestLive` tests pass: one audit of exactly 20 calls,
      at least 8 of the 10 pairs readable, and both verdicts `INCONCLUSIVE`. This
      counts whenever a model backend exists, which is always the case in Colab.
      Without a backend the two tests are skipped and Layer 1 is enough. If fewer
      than 8 pairs are readable, the model did not follow the two-line format:
      try a larger model.
- [ ] `labkit.report()` shows 45 calls or fewer, adding its lines together.

Failing tests are named after their TODO: `test_todo2_*` checks TODO 2, and so
on. `test_todo3_policy_table_matches` needs TODOs 1, 2, and 3 together.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The cell headed "Analyst
path" runs the reference solution and prints the policy table, an example audit,
and one example fairness card. The example audit is a **hand-written
placeholder**: no model produced it, so read it only to learn how the report is
laid out. Answer:

1. Does the single cutoff of 65 pass the four-fifths screen? Is the score
   miscalibrated?
2. The office can review 900 applications a cycle. Which policies fit? What does
   the equal-opportunity policy cost?
3. After a 10-pair swap test, can the report say the model is unbiased? Can it
   say the model is biased?

<details>
<summary>Answers</summary>

1. No: group B is advanced at 30.0% and group A at 51.7%, a ratio of 0.581. The
   score is not miscalibrated: it means the same for both groups. The groups'
   base rates differ (60.8% against 50.0%).
2. Only `single_65` fits (860 reviews). Equal opportunity needs 980, lowers
   group B's precision from 77.9% to 71.1%, and uses group membership at decision
   time, so counsel must review it before anyone uses it.
3. Neither, if the verdicts are INCONCLUSIVE: with 4 pairs per attribute the
   smallest possible p is 0.125. Compare any change in your own run with the
   control row, which shows how far the model moves when nothing changes, and
   plan a larger audit.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the policy table your run printed: "This is a synthetic
fairness audit of a grant-screening agent. A 10-pair swap test was inconclusive
(smallest achievable p = 0.125). Which policy should go to legal review, which
measure should be primary, and what should the next audit include?"

## Independent challenge (optional, no solution provided)

1. **A bigger audit.** On a Gemini key or Ollama, run 40 pairs per attribute with
   `alpha` fixed before you look, and add they/them variants.
2. **Intersections.** Add an age band to the records and compute the measures for
   the four cells. Flag the cells too small to read (the chapter's section on
   demographic auditing; `small_cells` in `fairness_tools.py` helps).
3. **Fairness monitor.** Build six monthly batches in which group B's scores
   drift down one step a month, and raise an alert when the parity gap exceeds
   5 points or the FPR gap exceeds 2 points (the chapter's section on continuous
   monitoring).
4. **One cutoff for everyone.** Sweep a single shared cutoff from 5 to 100. Where
   does the four-fifths screen pass, what does each of those cutoffs cost, and
   would you call them fair?

## Key Points

- Every group measure is a ratio of per-group confusion cells. Report them all,
  with the counts behind them; a group too small to read is "insufficient
  evidence", never a pass.
- A calibrated score can still fail demographic parity and equal opportunity
  when base rates differ, as it does here, and none of the three policies closes
  every gap.
- Changing cutoffs moves the gaps; it does not remove the conflict. Closing the
  TPR gap widened the precision gap and added 120 reviews. Group cutoffs use the
  protected attribute at decision time: a disparate-treatment question for
  counsel. Matching group A's rates was itself a choice. With only 20 score
  levels, targets are hit approximately (Hardt et al. randomize between two
  cutoffs to hit them exactly).
- The adjusted policies are slightly more accurate here (0.672 against 0.663)
  only because 65 is stricter than the most accurate cutoff. One shared cutoff of
  55 is more accurate still (0.690) and fails the screen (0.628). Fairness
  changes neither always cost accuracy nor always buy it.
- A swap test needs control pairs for noise and enough pairs for power: the sign
  test cannot reach p = 0.05 with fewer than 6 parsed pairs, and 6 is far from
  enough to find small effects. Report INCONCLUSIVE, never "no bias". The test
  checks direct sensitivity to a stated detail; it is not the causal
  "counterfactual fairness" of Kusner et al., which also changes whatever the
  attribute would have influenced.
- Which measure comes first is a value judgment. Record it with the reason, the
  measures you still watch, the reviewer, and the review date.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Per-group measures and the four-fifths screen | 9.4: group fairness metrics | We Do, Step 3; You Do, TODOs 1 and 2 | `test_lab.py::TestTodo1GroupConfusion` (all 4); `TestTodo2FairnessMetrics` (all 5) |
| Calibration does not give parity | 9.4: mutual incompatibility | We Do, Steps 1, 2 and 4; `single_65` row | `TestGuided.test_calibration_equal_per_score`; `TestGuided.test_implied_fpr_identity`; `TestTodo2FairnessMetrics.test_todo2_single_65_values` |
| Group cutoffs and their trade-offs | 9.4: threshold adjustment and trade-offs | You Do, TODO 3; `compare_policies` | `test_lab.py::TestTodo3Thresholds` (all 5) |
| Summarize a paired-prompt audit honestly | 9.4: counterfactual testing with controls and power | We Do, Step 5; You Do, TODO 4; live audit | `test_lab.py::TestTodo4Counterfactual` (all 5); `TestLive` (both) |
| Record a fairness decision | 9.4: choosing and documenting a metric | You Do, TODO 5 | `test_lab.py::TestTodo5Decision` (both) |

## Further reading

- Moritz Hardt, Eric Price, and Nathan Srebro, "Equality of Opportunity in
  Supervised Learning," 2016, <https://arxiv.org/abs/1610.02413>.
- Alexandra Chouldechova, "Fair prediction with disparate impact: A study of bias
  in recidivism prediction instruments," 2017,
  <https://arxiv.org/abs/1703.00056>.
- Jon Kleinberg, Sendhil Mullainathan, and Manish Raghavan, "Inherent Trade-Offs
  in the Fair Determination of Risk Scores," 2016,
  <https://arxiv.org/abs/1609.05807>.
- Matt J. Kusner, Joshua R. Loftus, Chris Russell, and Ricardo Silva,
  "Counterfactual Fairness," 2017, <https://arxiv.org/abs/1703.06856>.
- Ziad Obermeyer, Brian Powers, Christine Vogeli, and Sendhil Mullainathan,
  "Dissecting racial bias in an algorithm used to manage the health of
  populations," *Science* 366(6464):447-453, 2019,
  [doi:10.1126/science.aax2342](https://doi.org/10.1126/science.aax2342). Shows
  how a score that tracks a proxy label (cost) can be biased for the thing that
  matters (health need).
- Uniform Guidelines on Employee Selection Procedures, 29 CFR
  [1607.4(D)](https://www.law.cornell.edu/cfr/text/29/1607.4) (the four-fifths
  rule) and [1607.2](https://www.law.cornell.edu/cfr/text/29/1607.2) (scope).
- 42 U.S.C. [2000e-2(l)](https://www.law.cornell.edu/uscode/text/42/2000e-2)
  (different cutoff scores on employment-related tests).
