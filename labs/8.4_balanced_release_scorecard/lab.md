---
title: "Build a Balanced Release Scorecard That Catches a Gamed Completion Rate and a Misleading Aggregate"
chapter: "8.4"
knowledge_items:
  - "8.4: CSAT top-2-box, NPS (percent promoters 9-10 minus percent detractors 0-6), and CES (lower is better) computed from survey responses and read together"
  - "8.4: balanced scorecard of acceptable ranges (completion >=90, CSAT >=80, NPS >=+30, CES <=3.0, deflection 85-95%) instead of maximizing one metric"
  - "8.4: pathological-optimization detection by metric divergence (high completion + low satisfaction = premature closure; high deflection + low satisfaction = suppressed escalation; low cost + high effort)"
  - "8.4: task completion depends on task complexity, so releases are compared within segments before the aggregate is read"
prerequisites:
  - "Chapter 8.4 read first (3.10 helpful, not required)"
  - "Comfortable reading Python functions, dicts, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally"
learning_objectives:
  - "Compute CSAT (top-2-box), NPS, and CES from raw survey responses, skipping non-responses and rejecting out-of-scale values"
  - "Evaluate a release against a balanced scorecard of acceptable ranges and raise divergence flags for pathological optimization"
  - "Compare two releases' completion within task segments, re-weight to the baseline traffic mix, and detect when the mix reverses the aggregate"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; optional live cell and Layer 2 only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 8.4: Balanced Release Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/8.4_balanced_release_scorecard/lab.ipynb)

> **Synthetic data only.** Every conversation, release, and system in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn raw survey answers into CSAT, NPS, and CES, leaving out people who did
   not answer and refusing answers that are not on the scale.
2. Judge a release against ranges that were fixed in advance, and spot the
   patterns that show one number was improved at the user's expense.
3. Compare two releases within each kind of task, and tell a release that got
   worse from one that simply received harder questions.

## Scenario

You support the program office for *AnswerDesk*, the fictional virtual assistant
on a state benefits help line. The vendor's v2 release lifted the dashboard's
task completion from 92% to 98% in two weeks, and the vendor wants it rolled out
statewide. Meanwhile, the in-house v3 build, piloted during November's renewal
season, shows completion falling to 78.2%, and someone has proposed cancelling
it. Leadership wants a one-page answer on which release ships. Read only the
headline number and you will ship the release that hurts residents and cancel
the one that helps them.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and checks for a model. Nothing graded needs one. The Colab
machine is temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10 or later and nothing else.

```bash
cd labs/8.4_balanced_release_scorecard
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit one file, `starter.py`. The logs come from `helpline_logs.py` (3,000
conversations, 1,000 per release, built from fixed count tables with no
randomness). The rules, the report, and the ship verdict are in
`scorecard_tools.py`, which you can read but do not need to change.

## We Do: look past the headline

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`).

**Step 1: the vendor's view.** Run `starter.show_dashboard()`. It prints the
period, the number of conversations, and completion for each release: 92, 98,
and 78.2%. Write down which release you would ship from this alone. *Why this
matters:* this is the single number the decision would otherwise rest on.

**Step 2: open the number.** Run `starter.operational_table()`. Completion has
three outcomes (success, partial, failed). Now look at the line "escalated after
success": 4.35% for v1 against 16.33% for v2. *Why this matters:* a conversation
marked done whose user then demanded a human is the chapter's premature closure.
The dashboard counted it as a success.

**Step 3: rules first.** Run `starter.print_rules()`. It prints the acceptable
ranges and the three divergence patterns, each with its chapter section. *Why
this matters:* ranges are fixed before anyone sees the survey results, so nobody
can move a threshold to suit the release they already prefer.

**Step 4: who called.** Run `starter.segment_counts()`. v1 and v2 saw 70% simple
lookups, 25% service requests, and 5% multi-step cases; v3 saw 40%, 30%, and
30%. *Why this matters:* achievable completion depends on how hard the task is,
and renewal season brought six times the share of multi-step cases.

**Checkpoint:** `python3 test_lab.py` shows the nine `TestGuided` tests passing,
22 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLiveSummary` test skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. Then run `starter.report()`.

**TODO 1, `satisfaction(records: list[dict]) -> dict`.** Return
`{"csat", "nps", "ces", "n_csat", "n_nps", "n_ces"}`.

- Each metric skips `None` (no response). A valid answer is a whole number on
  that question's scale (`SURVEY_SCALES`): `csat` 1 to 5, `nps` 0 to 10, `ces`
  1 to 7. Anything else (including `True` and `4.0`) raises `ValueError` naming
  the field and the record `id`.
- Round to 2 decimals: `csat` is the percentage of answers that are 4 or 5;
  `nps` is the percentage of 9s and 10s minus the percentage of 0 to 6; `ces`
  is the mean (1 = least effort, so lower is better).
- No answers means the value is `None` and its `n` is 0. Never 0 or 100.

**TODO 2, `scorecard(metrics, targets=SCORECARD, patterns=PATTERNS) -> Card`.**

- Return `Card(rows, flags)`, with one `Row(metric, value, low, high, status)`
  per item of `targets`, in order.
- `status` is `"NO DATA"` when `usable(metric, value)` is false (the value is
  missing, not a number, infinite, or impossible for that metric);
  `"PASS"` when `low <= value <= high` (inclusive; a `None` bound is open);
  otherwise `"FAIL"`.
- `flags` lists, in `patterns` order, the name of each pattern whose every
  `(metric, op, threshold)` condition holds. A pattern with a metric that is not
  usable does not fire.
- An operator other than `<`, `<=`, `>`, `>=` raises `ValueError`, even when the
  metric it refers to is missing.

**TODO 3, `segment_readout(base: list[dict], cand: list[dict]) -> dict`.**
Compare completion (`status == "success"`) by segment. Return:

- `segments`: a list, in `SEGMENTS` order, of
  `{"segment", "base_n", "base_rate", "cand_n", "cand_rate", "delta"}`;
- `base_rate`, `cand_rate`, `delta`: the same over all traffic;
- `adjusted_cand_rate`: the candidate's segment rates weighted by the baseline's
  segment counts, that is
  `100 * sum(base_n[s] * cand_successes[s] / cand_n[s]) / base_total`;
- `adjusted_delta`: `adjusted_cand_rate - base_rate`;
- `reversal`: `True` when every segment delta is above 0 and the overall delta
  is below 0, or every segment delta is below 0 and the overall delta is above 0.

Rates are `round(100 * successes / n, 2)`, and deltas are rounded differences of
the rounded rates. Raise `ValueError` for an empty input, for a segment that is
not in `SEGMENTS`, and for a segment found in only one input (name it in the
message).

**How the provided verdict uses your work.** `verdict(card, readout)` applies
these rules in order:

1. Any flag, or two or more rows that do not pass: `DO NOT SHIP`.
2. Every row passes: `SHIP`.
3. The only failure is completion, the readout shows a reversal in which the
   candidate did better in every segment, and its completion at the baseline's
   mix reaches the floor: `SHIP (completion miss explained by traffic mix ...)`.
4. Anything else: `HOLD`.

Missing evidence never ships a release: a `NO DATA` row, a scorecard metric with
no row, or a readout that describes a different candidate cannot satisfy these
rules. A strong score on one line never offsets a failed line. Rule 3 is not an
offset: it re-reads the *same* metric at a fixed traffic mix.

### Hint Ladder

**Hint 1 (Gentle):** Each survey metric has its own scale, its own "good"
direction, and its own non-responders. Before comparing two averages, ask whether
both groups were doing the same kind of work.

**Hint 2 (Moderate):**

- TODO 1: for each question, filter out `None`, check type and range, then count.
- TODO 2: one loop over `targets.items()` and one over `patterns`, with a dict
  mapping operator strings to functions from the `operator` module.
  `usable(metric, value)` answers "is this a number I can score?".
- TODO 3: group each side into `{segment: (conversations, successes)}`, then
  re-weight the candidate's per-segment rates by the baseline's counts.

**Hint 3 (Strong):**

- TODO 1: `values = [r[f] for r in records if r[f] is not None]`. Check
  `isinstance(v, int) and not isinstance(v, bool)` *before* `lo <= v <= hi`.
  Then, for example,
  `csat = round(100 * sum(v >= 4 for v in values) / len(values), 2) if values else None`.
- TODO 2: test `not usable(name, value)` first, then
  `(low is None or value >= low) and (high is None or value <= high)`. Check
  every operator before evaluating any pattern, then
  `fires = all(usable(m, metrics.get(m)) and OPS[op](metrics[m], t) for m, op, t in p["when"])`.
- TODO 3: compare `set(B)` with `set(C)` and raise on any difference.
  `adjusted = round(100 * math.fsum(B[s][0] * C[s][1] / C[s][0] for s in B) / len(base), 2)`.
  With `deltas = [row["delta"] for row in rows]`,
  `reversal = (all(d > 0 for d in deltas) and delta < 0) or (all(d < 0 for d in deltas) and delta > 0)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # offline; this is what counts
python3 starter.py           # We Do steps, then your release report
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 32 tests` and `OK (skipped=1)`: all
      31 offline tests print `ok` (9 guided, 6 for TODO 1, 8 for TODO 2, 8 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `python3 starter.py` (or the report cell) ends with this report and no
      `TODO` message:

```text
SCORECARD
metric      target    v1        v2        v3
completion  >= 90     92 PASS   98 PASS   78.2 FAIL
csat        >= 80     85 PASS   68 FAIL   84 PASS
nps         >= +30    +30 PASS  +5 FAIL   +30 PASS
ces         <= 3.0    2.8 PASS  4.5 FAIL  2.9 PASS
deflection  85 to 95  88 PASS   82 FAIL   87 PASS
in range              5 of 5    1 of 5    4 of 5

CONTEXT (not scored)
metric                     v1    v2     v3
partial %                  5     1.5    13.8
failed %                   3     0.5    8
escalated after success %  4.35  16.33  2.94
handle time s              207   110.5  312
tokens per conversation    1870  1105   2780
csat survey answers        1000  1000   1000
nps survey answers         1000  1000   1000
ces survey answers         1000  1000   1000

FLAGS v1: none
FLAGS v2: premature_closure, effort_shifted_to_user
FLAGS v3: none

SEGMENTS v1->v2 (completion)
segment      v1 n  v1 %  v2 n  v2 %  delta
lookup       700   97    700   99    +2
service      250   90    250   97.2  +7.2
multistep    50    32    50    88    +56
all traffic  1000  92    1000  98    +6
at v1 mix                      98    +6
REVERSAL: no

SEGMENTS v1->v3 (completion)
segment      v1 n  v1 %  v3 n  v3 %  delta
lookup       700   97    400   98    +1
service      250   90    300   92    +2
multistep    50    32    300   38    +6
all traffic  1000  92    1000  78.2  -13.8
at v1 mix                      93.5  +1.5
REVERSAL: yes

VERDICT v1: SHIP (baseline)
VERDICT v2: DO NOT SHIP (flags: premature_closure, effort_shifted_to_user)
VERDICT v3: SHIP (completion miss explained by traffic mix: adjusted 93.5 >= 90)
```

**Optional (not required): check an AI-written summary.** With a model backend,
the notebook asks the model to draft a short summary from the report's numbers
and lists any number it wrote that is not in the report. `python3 test_lab.py
--live` (in Colab, `%run test_lab.py --live`) passes when at least 2 of at most 3
drafts mention v2 and v3, quote at least two figures, and invent none. The check
is narrow: it does not catch a real number attached to the wrong release, a lost
minus sign, a number written in words, an invented whole number from 1 to 10, or
a recommendation that contradicts the verdict. The verdict comes from your code,
never from the model.

**What this card does not check.** It has no minimum sample size or response
rate: a release where one person answered "5" and everyone else stayed silent
reads as CSAT 100. Read the survey answer counts in the report before you trust
a survey row. The logs also carry no latency or hallucination labels, so the
chapter's "fast but wrong" pattern cannot be tested here.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell
prints the reference solution's release report. Read it and answer:

1. v2 raised completion from 92% to 98%. Would you ship it?
2. v3's completion is 78.2%, under the 90% floor. Would you cancel it?
3. What would you change in the scorecard before the next release?

<details>
<summary>Answers</summary>

1. No. Only 1 of 5 metrics is in range. CSAT fell from 85 to 68, NPS from +30 to
   +5, effort rose from 2.8 to 4.5, and deflection fell from 88 to 82. Of its
   "successful" conversations, 16.33% were later escalated (v1: 4.35%), and two
   divergence flags fire.
2. No. Multi-step traffic rose from 5% to 30%. v3 beat v1 in every segment (+1,
   +2, +6 points) and scores 93.5% at v1's mix, with satisfaction in range. Note
   how close it is: v3's NPS is exactly +30, on the floor. If one promoter had
   answered 8 instead of 9, NPS would be 29.9, two lines would fail, and the
   verdict would be `DO NOT SHIP`. Leadership should hear that.
3. Set completion targets per segment or on mix-adjusted completion, add
   "escalated after success" as a guardrail, and require a minimum number of
   survey answers. v3's 2,780 tokens per conversation also reflects its harder
   mix: per segment it uses the same tokens as v1.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the printed SCORECARD and SEGMENTS blocks: "Here is a
scorecard comparing three releases of a help-line assistant. As my advisor,
which release should we ship, and what one metric would you add to our
dashboard?"

## Independent challenge (optional, no solution provided)

1. **Per-segment ranges.** Give each segment its own completion range from the
   chapter's complexity bands (simple retrieval 80 to 95%, customer service 70
   to 85%, complex multi-step 20 to 40%) and rerun the verdicts. Decide whether a
   result *above* a band is a pass or a reason to investigate.
2. **Sample size.** Use the two-proportion z test (see Further reading) to ask
   whether a 5-point CSAT gap, 85% against 80%, can be told apart from chance.
   How many answers per release does it take before that observed gap gives
   `|z| >= 1.96`? Which of this lab's CSAT gaps would still clear that bar with
   200 answers per release? (This is not a power calculation: a study planned to
   *find* such a gap needs more.) Then add a minimum number of answers below
   which a survey row reads `NO DATA`.
3. **Non-response bias.** Set 40% of v2's CSAT answers of 1 or 2 to `None`,
   recompute, and relate the result to the chapter's "generic responses masking
   incomprehension".
4. **Agent B.** Build 1,000 records with 97% deflection and 52% CSAT and confirm
   that `suppressed_escalation` fires.

`helpline_logs.write_csv()` saves the logs as a spreadsheet file if you would
rather explore them there. For repeated trials and uncertainty on offline
benchmarks, see Labs 3.1A and 3.2.

## Further reading

- Frederick F. Reichheld, "The One Number You Need to Grow," *Harvard Business
  Review*, December 2003,
  <https://hbr.org/2003/12/the-one-number-you-need-to-grow>. The origin of NPS.
- Matthew Dixon, Karen Freeman, and Nick Toman, "Stop Trying to Delight Your
  Customers," *Harvard Business Review*, July–August 2010,
  <https://hbr.org/2010/07/stop-trying-to-delight-your-customers>. The origin of
  the Customer Effort Score. Check the scale before you compare CES values:
  [Great Brook's account](https://greatbrook.com/effortless-experience-questionnaire-design-survey-administration-issues/)
  gives the 2010 question a 1-to-5 effort scale and the later version a 1-to-7
  *agreement* scale, unlike this lab's 1-to-7 effort scale.
- Robert S. Kaplan and David P. Norton, "The Balanced Scorecard: Measures That
  Drive Performance," *Harvard Business Review*, January–February 1992,
  <https://hbr.org/1992/01/the-balanced-scorecard-measures-that-drive-performance-2>.
- David Manheim and Scott Garrabrant, "Categorizing Variants of Goodhart's Law,"
  <https://arxiv.org/abs/1803.04585>. Why a metric that becomes a target stops
  measuring what it did.
- P. J. Bickel, E. A. Hammel, and J. W. O'Connell, "Sex Bias in Graduate
  Admissions: Data from Berkeley," *Science* 187(4175):398–404, 1975,
  [doi:10.1126/science.187.4175.398](https://doi.org/10.1126/science.187.4175.398).
  The classic case of a total that points the opposite way from its parts.
- NIST/SEMATECH *e-Handbook of Statistical Methods*, section 7.3.3, "How can we
  determine whether two processes produce the same proportion of defectives?",
  <https://www.itl.nist.gov/div898/handbook/prc/section3/prc33.htm>.

## Key Points

- CSAT, NPS, and CES differ in scale and direction: compute them from raw
  answers, and read them together.
- Ranges fixed in advance turn "98% completion" into "1 of 5 metrics in range".
- Investigate the metric that excels first. Multi-step completion jumping from
  32% to 88% in two weeks, while satisfaction collapses, is more likely a change
  in what counts as "done" than a gain in capability.
- Compare within segments, and at the baseline's mix, before calling a release
  worse.
- Missing or impossible data is not a passing score.
- Speed bought with hallucinations is the chapter's fourth divergence pattern.
  These logs cannot show it, but your dashboards should.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Compute CSAT, NPS, and CES from raw answers | 8.4: CSAT top-2-box, NPS, and CES read together | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1Satisfaction` (all 6) |
| Score against ranges and raise divergence flags | 8.4: balanced scorecard of acceptable ranges; 8.4: pathological-optimization detection | We Do, Step 3; You Do, TODO 2 | `test_lab.py::TestTodo2Scorecard` (all 8); `VERDICT v2` line |
| Compare by segment and detect a reversal | 8.4: completion depends on task complexity | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3SegmentReadout` (all 8); `VERDICT v3` line |
