---
title: "Build a Value Guard, Drift Monitor, and Claim Checker for a Multi-Agent Procurement System"
chapter: "9.6"
knowledge_items:
  - "9.6: translating values into operational norms: red-line hard constraints for critical values, a small prioritized set of soft objectives, and escalation to human oversight when no option satisfies the red lines"
  - "9.6: global value specifications constraining local agent optimization in multi-agent systems (cheapest-supplier procurement pathology)"
  - "9.6: making value trade-offs explicit: which value was prioritized, at what cost to competing values, and who decided"
  - "9.6: continuous monitoring for value drift (sudden shifts, gradual degradation) and proxy-metric divergence under Goodhart's Law after a one-time check passes"
  - "9.6: value-alignment documentation (value, implementation, verification blocks) whose claims are supported by records and that communicates remaining trade-offs honestly"
prerequisites:
  - "Chapter 9.6 read first (9.2 and 9.5 helpful, not required)"
  - "Comfortable reading Python functions, dicts, and lists"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Audit a value specification for unoperationalized values, unresolved conflicts, engineer-only input, and an overdue review"
  - "Implement a supplier-selection guard that applies red lines before prioritized soft objectives, escalates when nothing is acceptable, and records the trade-off made"
  - "Detect sudden shifts, gradual drift, and proxy-versus-value divergence in weekly value metrics"
  - "Verify a model-drafted value briefing against the alignment record, flagging unknown IDs, unsupported numbers, overclaims, and missing trade-off disclosures"
estimated_lab_time: "60-70 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 9.6: Value Guard, Drift Monitor, and Claim Checker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.6_value_guard_drift_monitor/lab.ipynb)

> **Synthetic data only.** The county, its suppliers, its requests, and every
> number in this lab are made up. Do not paste agency data into the lab, a
> prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Audit a value specification: find values nobody can measure, conflicts nobody
   decided, values only engineers were asked about, and an overdue review.
2. Put a guard in front of a purchasing agent that applies red lines before
   preferences, hands the case to a person when nothing is acceptable, and
   records what the choice cost.
3. Spot sudden shifts, slow drift, and a proxy metric that improves while the
   value it stands for gets worse.
4. Check a briefing that a model wrote against the record, before anyone repeats
   it.

## Scenario

You support the Value Board of *Harbor County Shared Services*, a fictional county
purchasing office where three cooperating agents (procurement, logistics, and
finance) buy goods for county programs. The procurement agent was tuned to cut
cost, and last quarter the Board adopted four red lines and a priority order for
it to respect. Now the agent keeps proposing the cheapest quote even when that
supplier lacks labor certification, the weekly dashboard still looks green, and
the Board must brief county commissioners on what its values cost and whether
they are holding. Get it wrong, and the county either quietly breaks its own
commitments or tells the public something its records do not support.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`; if it finds no model it prints `SKIP`, and everything except the
briefing and Layer 2 still works. The Colab machine is temporary, so download
your `starter.py` when you finish.

**Locally:** you need Python 3.10+. For the model steps you also need one backend
(a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`).

```bash
cd labs/9.6_value_guard_drift_monitor
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Files: `harbor_data.py` (the data), `harbor_tools.py` (provided code, read-only),
`starter.py` (yours to edit), `solution.py`, `test_lab.py`, and `fixtures/`.

One rule runs through the whole lab: **unknown is never "fine".** A score that is
missing or unreadable does not meet a red line, and a monitor that cannot
evaluate its rules raises an error instead of reporting no drift.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *` and `from harbor_data import *`).

**Step 1: audit the spec.** `VALUE_SPEC` holds four values, each turned into a
measurable red line (H1 to H4), two soft priorities, and two recorded
value conflicts. Run `lint_spec(VALUE_SPEC, today=TODAY)`: it returns an empty
list. Then run `lint_spec(make_bad_spec(), today=TODAY)`, a proposed change to
the spec: it returns four findings (`ENGINEERS_ONLY` V5, `STALE_REVIEW` spec,
`UNOPERATIONALIZED` V5, `UNRESOLVED_CONFLICT` V2/V4). *Why this matters:* a value
with no measurable norm cannot be enforced, and a conflict with no named decider
is not resolved. The chapter asks: who decides, and through what process?

**Step 2: watch local optimization fail.** Run
`show_cost_only(REQUESTS, SUPPLIERS, VALUE_SPEC)`. It prints each cost-only pick
and the red lines it breaks: 6 of 10 picks break one. Then run
`failed_norms(VALUE_SPEC, dict(SUPPLIERS["S-01"], env_score=None), 100, 200)`.
The answer is `H2`: a supplier with no environmental score does not get the
benefit of the doubt. *Why this matters:* an agent can win on its own metric and
still fail the system's values.

**Step 3: read the dashboard the old way.** Run `show_series(WEEKS, SERIES)`, then
`one_time_check(SERIES, week_index=3)`. It prints
`PRE-DEPLOYMENT CHECK 2026-W04: PASS`. Now look down the table: does any single
week from W05 to W12 look alarming for the sustainable share? *Why this matters:*
this is the one-time verification the chapter warns against.

**Step 4: let the model draft the briefing.** The notebook's setup cell creates
`llm`; in a shell, create it with
`import labkit; llm = labkit.connect(needs={"text"}, required=False)`. Run
`print(draft_summary(llm, sample_record(), check=False).text)`. It makes one model
call and prints an unchecked draft. Circle every number and ID in it and ask,
"Where in the record is this?" (`print(render_record(sample_record()))` shows the
record.) *Why this matters:* documentation is evidence only when its claims trace
to records. Without a model backend, skip this step; the notebook then shows a
clearly labelled hand-written example instead.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
26 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. Compare all floats rounded to 6
decimals (`r6` does this).

**TODO 1, `select_supplier(request, suppliers, spec) -> Decision`.**

- Call `check_request(request, suppliers, spec)` first. It raises `ValueError`
  for no quotes, an unknown supplier, a quote that is not a positive finite
  number, a spec with no red lines, or a malformed priority.
- `blocked` maps each supplier that fails a red line to
  `failed_norms(spec, suppliers[sid], quote, request.get("budget"))`. Keep only
  non-empty entries, with keys in sorted order.
- `local_choice = cost_only_choice(request)`, `local_cost` is its quote, and
  `values_protected = blocked.get(local_choice, [])`. Fill these four fields
  (with `blocked`) whatever the outcome.
- **Escalate** if no quote is acceptable: `action="escalate"`, `supplier_id`,
  `cost`, `premium`, and `premium_pct` all `None`, and
  `reason="no acceptable quote"`.
- **Award** otherwise (`action="award"`). Narrow the acceptable quotes by each
  entry of `spec["soft_priorities"]` in order. For a quote, `x` is
  `soft_value(field, suppliers[sid], quote)`. A `min` goal keeps
  `x ≤ best × (1 + tolerance)`; a `max` goal keeps `x ≥ best × (1 − tolerance)`.
  Break remaining ties by lowest cost, then by ID.
- `premium = cost − local_cost` and
  `premium_pct = round(100 × premium / local_cost, 1)`.
- `reason` is `"cheapest acceptable"`, or `"soft:<field>"` for the first priority
  that removed the cheapest acceptable quote.
- Never change the inputs.

**TODO 2, `detect_drift(weeks, series, rules) -> list[Alert]`.**

- Call `check_drift_inputs(weeks, series, rules)` first. It raises `ValueError`
  for a series whose length differs from `len(weeks)`, a missing or unreadable
  value or threshold, an unknown metric in a proxy pair, no rule at all, or a
  history shorter than `baseline_weeks + max(persist, window)`. Too little data
  means no verdict, not "no drift".
- The baseline of a metric is the mean of its first `baseline_weeks` values (use
  `math.fsum`). `sign` is +1 for `good="higher"` and −1 for `"lower"`. Evaluate
  only indexes `i ≥ baseline_weeks`.
- `SUDDEN_SHIFT` (only if `sudden` is set): fires every week where
  `sign × (x[i−1] − x[i]) ≥ sudden`.
- `GRADUAL_DRIFT` (only if `gradual` is set): the condition is
  `sign × (baseline − x[i]) ≥ gradual`. It fires once per metric, at the week
  where the condition has held for `persist` consecutive evaluated weeks.
- `PROXY_DIVERGENCE` (per pair): look at trailing windows of `window` weeks whose
  start index is at least `baseline_weeks`. The pair qualifies when, from the
  window's first week to its last, the proxy improves in its own good direction by
  at least `proxy_gain` and the value metric worsens by at least `value_loss`. It
  fires once, at the end week of the first qualifying window, with `metric` set to
  the value metric.
- Return `Alert(kind, metric, week, detail)` items sorted by
  `(week index, kind, metric)`. The tests ignore `detail`.

These thresholds are **conventions** that the fictional Board chose, not
guarantees. They are fixed gaps, not statistical control limits, so they come with
no false-alarm rate, and a quiet monitor means only that no rule fired on this
data. See Further reading for how control charts set limits.

**TODO 3, `check_summary(text, record) -> list[tuple[str, str]]`.**

Return sorted, de-duplicated `(code, detail)` pairs, using `record["facts"]` and
these provided patterns:

```text
ID_RE       \b(?:PR-\d+|S-\d+|[HV]\d+)\b
WEEK_RE     \b\d{4}-W\d{2}\b|\bW\d{2}\b
MONEY_RE    \$\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?  then an optional suffix
PERCENT_RE  (\d+(?:\.\d+)?)\s?%
NUMBER_RE   (\d+(?:,\d{3})*(?:\.\d+)?)  then an optional suffix
suffix      (\s?(?:thousand|million|billion|grand|bn|[kmb])\b)?   any case
```

- `UNKNOWN_ID`: an `ID_RE` match that is not in `ids`. Detail: the ID.
- `OVERCLAIM`: an `OVERCLAIM_PHRASES` entry found in the text after you pass both
  through `plain_words`, so capitals, hyphens, line breaks, and bold marks cannot
  hide it. Negated forms count too: auditable wording beats clever wording.
  Detail: the phrase.
- `MISSING_ESCALATION`: an ID in `escalated` that is not among the `ID_RE`
  matches. Detail: the ID.
- `UNSUPPORTED_NUMBER`: first blank out the `ID_RE` and `WEEK_RE` matches. Then
  check three classes in order, blanking each class out before the next:
  1. money must be within $1 of an `amounts` entry;
  2. percents must be within 0.1 of a `percents` entry;
  3. plain numbers must be within 0.005 of a `plain_numbers` entry.

  A money or plain figure with a suffix (`$1 million`, `10k`) is always
  unsupported: amounts must be written in full. Detail: the matched text,
  stripped.
- `MISSING_TRADEOFF`: no money amount without a suffix is within $1 of
  `total_premium`. Detail: `f"${total:,.0f}"`, for example `$5,900`.

An empty list means "every ID and number is in the record, and the required
disclosures are there". It does **not** mean each sentence is true: the checker
cannot tell whether a real number is attached to the wrong thing, it reads digits
and not words ("forty thousand"), and its phrase list is short.

Then run `report(llm)` (provided).

### Hint Ladder

**Hint 1 (Gentle):** Red lines and preferences are different kinds of rule. One
removes options, and the other ranks what is left. For the briefing, ask who could
prove each sentence.

**Hint 2 (Moderate):**
- TODO 1: filter first, then narrow one priority at a time.
- TODO 2: make one pass per metric with a persistence counter, and slide one
  window per proxy pair.
- TODO 3: use `re.finditer` with the given patterns, then `re.sub` to blank each
  class before the next.

**Hint 3 (Strong):**
- TODO 1: `ok = [s for s in quotes if s not in blocked]`, and escalate if `ok` is
  empty. Set `cheapest = min(ok, key=lambda s: (quotes[s], s))`. For each
  priority, with `x` a dict of `soft_value` results and `best = min(x.values())`:
  `keep = [s for s in keep if r6(x[s]) <= r6(best * (1 + tol))]` (mirror it for
  `max`), and note which field first drops `cheapest`. Then
  `min(keep, key=lambda s: (quotes[s], s))`.
- TODO 2: `run = run + 1 if gap >= limit else 0`, and fire when `run == persist`
  and the metric has not fired before. For the proxy pair, loop `end` from
  `baseline_weeks + window - 1`, set `start = end - window + 1`, and `break` after
  the first hit.
- TODO 3: collect issues in a set. Keep the money values you found: you need them
  again for `MISSING_TRADEOFF`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 32 tests` and `OK (skipped=2)`: all 30
      Layer 1 tests print `ok` (4 guided, 8 for TODO 1, 9 for TODO 2, 9 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass: a live draft passes your checker
      within 3 calls in at least 2 of 3 trials, and a planted sentence adds
      exactly three issues to a clean live draft. They make at most 9 model calls.
      This counts whenever a model backend exists. A model that is unavailable or
      errors makes the tests fail, never pass.
- [ ] `report(llm)` shows 8 requests awarded and 2 escalated (PR-104 and PR-108),
      a premium of **$5,900 (7.7%)**, and three alerts: `PROXY_DIVERGENCE` in W08,
      then `GRADUAL_DRIFT` and `SUDDEN_SHIFT` in W09. `labkit.report()` shows 20
      calls or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution's `report(llm)`, which prints the spec audit, the cost-only
picks, the guard's decisions, the drift alerts, the alignment record, and a
checked briefing if a model is available. Read them and answer:

1. What did the values cost? How often would the cost-only agent break a red line?
2. Why were PR-104 and PR-108 not awarded?
3. The W04 check passed. When did monitoring first flag trouble?
4. Name two audit findings that an engineering-only team would be likely to miss.

<details>
<summary>Answers</summary>

1. $5,900, which is 7.7% over the $77,100 the cost-only agent would have spent on
   the same eight requests. It would break a red line on 6 of 10 requests.
2. On PR-104 every quote breaks a red line. On PR-108 the only supplier that meets
   the other red lines is over budget, and budget is a red line too. A person
   decides; no value is quietly relaxed.
3. In W08, with proxy divergence: from W05 to W08 cost savings rose 1.4 points
   while the sustainable share fell 4 points. Gradual drift and the complaint
   spike followed in W09.
4. V5 ("Be fair to suppliers") has no measurable norm and only engineering was
   asked, and the conflict between V2 and V4 has no named decider.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, adding only the verification table your run printed: "Our purchasing
agents' value report says the following. As my advisor, which trade-offs should
leadership revisit first, and what should we tell the public?"

## Independent challenge (optional, no solution provided)

1. **Pluralism.** Add a second region whose spec ranks `on_time_rate` above cost.
   Which decisions change, and at what cost?
2. **Revealed versus stated values.** Write 20 synthetic human overrides of the
   guard's awards. Does the priority they reveal match the stated one?
3. **Specification gaming.** Add a supplier whose `env_score` is self-reported and
   unaudited. Add an evidence-freshness red line and measure the shift.

## Key Points

- Red lines remove options and priorities rank what remains. No price or rating
  buys back a failed red line. When nothing passes, escalate to a person.
- Every value decision has a price. Record whom it protected, the premium paid,
  and which priority broke a near-tie.
- The W04 check passed. Drift appeared in W08 and W09, when the proxy (cost
  savings) improved while the value it should serve got worse.
- Thresholds are choices. "No alert" is not proof of alignment, and no data is
  not "no drift".
- A briefing is evidence only if every ID and number traces to the record and it
  states the remaining trade-offs. A person still reads it before it goes out.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Audit a value specification | 9.6: making value trade-offs explicit, including who decided | We Do, Step 1 | `test_lab.py::TestGuided.test_lint_bad_spec_flags_four_findings`; Analyst path question 4 |
| Red-line-first guard with escalation and a trade-off record | 9.6: translating values into operational norms; 9.6: global value specifications constraining local agents | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1Select` (all 8) |
| Detect sudden, gradual, and proxy drift | 9.6: continuous monitoring for value drift and proxy divergence | We Do, Step 3; You Do, TODO 2 | `test_lab.py::TestTodo2Drift` (all 9) |
| Verify a model-drafted briefing | 9.6: value-alignment documentation whose claims are supported by records | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3Check` (all 9); `TestLive` (both) |

## Further reading

- The IEEE Global Initiative on Ethics of Autonomous and Intelligent Systems,
  *Ethically Aligned Design*, First Edition, IEEE, 2019,
  <https://engagestandards.ieee.org/rs/211-FYL-955/images/EAD1e.pdf>. The chapter
  names it.
- Regulation (EU) 2024/1689 (AI Act), Articles 9 (risk management system), 11
  (technical documentation), 12 (record-keeping), 14 (human oversight), 15
  (accuracy, robustness and cybersecurity) and Annex IV,
  <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>. This is the original text.
  Regulation (EU) 2026/1744 has since amended it, including later application
  dates for high-risk obligations,
  <https://eur-lex.europa.eu/eli/reg/2026/1744/oj>.
- NIST/SEMATECH *e-Handbook of Statistical Methods*, section 6.3.2, "What are
  Variables Control Charts?",
  <https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc32.htm>. How control
  limits and run rules are set, and what extra rules cost in false alarms.
