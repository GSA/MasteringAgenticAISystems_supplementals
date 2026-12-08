---
title: "Build a Quality Gate for a Benefits Help-Desk Knowledge Base and Prove It Changes the Agent's Answers"
chapter: "6.4"
knowledge_items:
  - "6.4: five data quality dimensions (completeness, accuracy, consistency, timeliness, validity) as executable rules: required fields, document length, regex format, range, cross-field, and freshness/expiry checks"
  - "6.4: validation framework with ERROR/WARNING severities, collect-all-errors evaluation, and validation logic separated from enforcement policy (reject, quarantine, auto-fix, accept with flag)"
  - "6.4: multi-level deduplication (SHA-256 exact, normalized Levenshtein fuzzy at threshold 0.90) with canonical-version selection, and cross-source conflict detection after format normalization"
  - "6.4: SLA-driven quality (98% completeness, 99.9% schema conformance, <0.5% duplicates, timeliness, 99% golden-set accuracy) and the RAG amplification effect, measured with a post-loading retrieval smoke test"
prerequisites:
  - "Chapter 6.4 read first; Chapter 6.3A helpful, not required"
  - "Comfortable reading Python dicts, regular expressions, and sorting"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend from labs/_kit/README.md is optional"
learning_objectives:
  - "Implement a rule evaluator that applies a declarative suite to a document and reports every finding with its dimension, severity, and fixability"
  - "Detect exact and fuzzy duplicates, keep one canonical version, and flag fact conflicts across sources without flagging mere format variants"
  - "Turn findings into reject, quarantine, fix, or accept decisions with an explicit policy, and read the resulting SLA scorecard"
  - "Show with a retrieval smoke test and a real model that gating changes the answers an agent gives, and name the coverage cost"
estimated_lab_time: "70-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 6.4: Knowledge-Base Quality Gate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.4_kb_quality_gate/lab.ipynb)

> **Synthetic data only.** Every office, document, address, and phone number in
> this lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a rule evaluator that checks a document against a list of rules and
   reports everything wrong with it: which quality dimension, how severe, and
   whether a program may fix it.
2. Find exact and near copies, keep the most trustworthy one, and flag documents
   that disagree on a fact, without flagging two spellings of the same value.
3. Turn those findings into accept, fix, quarantine, or reject decisions with a
   written policy, and read the scorecard that results.
4. Show with a retrieval smoke test and a real model that the gate changes what
   the agent answers, and say what it costs in coverage.

## Scenario

You maintain the knowledge base behind the help-desk assistant of *Lakeshore
County Benefits*, a fictional county office. Tonight's snapshot merges the
policy site, a staff FAQ wiki, and an export from a retired system. In testing,
the assistant quoted a $45 late filing fee (policy says $60), a 60-day appeal
window, and holiday hours that ended last week. Before indexing, build the gate
that decides which documents go in, which wait for review, and which go back to
their owners, and show with numbers that the answers improve.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend is optional (see
`labs/_kit/README.md`). Without one, the model steps print `SKIP`, the two live
tests are skipped, and everything else works.

```bash
cd labs/6.4_kb_quality_gate
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Three files matter. `starter.py` is yours to edit. `kb_snapshot.py` holds the 20
documents, the rule suite, the policy, and the service-level targets.
`gate_helpers.py` holds the provided code: normalizing values, hashing,
retrieval, the smoke test, the scorecard, and the gate pipeline that calls your
three functions.

The lab runs on a fixed clock, `NOW = 2026-12-01`, so "stale" means the same
thing every time you run it. Every function that cares about dates accepts `now`.

## We Do: measure the raw snapshot

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `from kb_snapshot import DOCS, SUITE`).

**Step 1: why 5% is not small.** Run `p_at_least_one(0.05, 10)`: 0.401263, the
chapter's "approaches 40%". Then `p_at_least_one(0.55, 3)`: 0.908875, because 11
of these 20 documents have at least one error and the assistant reads the top 3.
*Why this matters:* every retrieved passage is another draw from the pool of
defective documents. (Both figures assume the draws are independent, which real
retrieval is not; Step 3 measures what actually happens.)

**Step 2: profile first.** Run `show_profile(DOCS)`. `late_fee` has 3 spellings
but 2 values: a real disagreement hiding among format differences.
`contact_phone` has 2 spellings but 1 value: a format difference only. *Why this
matters:* profiling tells you which rules are worth writing, and comparing raw
strings would have raised a false alarm on the phone number.

**Step 3: smoke-test the raw index.** Run `show_smoke(DOCS)`. Only G4 passes
(25%). For G1, "What is the late filing fee?", all of the top 3 passages are
copies of the $45 article, and the current $60 page ranks fourth. *Why this
matters:* this is the chapter's post-loading check, and it shows duplicates
crowding out the current document.

**Step 4: ask the model** (1 call). Run
`show_answer(answer(llm, "G1", DOCS))`, where
`llm = labkit.connect(needs={"text"}, call_budget=15, required=False)` (the
notebook has already done this). All three passages it receives say $45, so
expect an answer such as the following (a hand-written illustration, not a
recorded reply):

```text
The late filing fee is $45 [KB-02].
```

*Why this matters:* in the chapter's words, "This isn't hallucination". The
model faithfully reports what you handed it, citation and all.

**Step 5: rules are data.** Run `show_suite()`, then
`check_required(DOCS[11], SUITE[0])`. The suite lists what to check and the
policy lists what to do about each dimension. KB-12 gets one finding:
completeness, ERROR, field `updated`. *Why this matters:* keeping the checks
apart from the enforcement lets you change what happens to a bad document
without rewriting how you detect it.

Your target is to turn this raw scorecard into a clean one:

| metric | target | raw snapshot (20 documents) |
|---|---|---|
| completeness_pct | >= 98.0 | 95.0 FAIL |
| validity_pct | >= 99.9 | 85.0 FAIL |
| duplicate_rate_pct | <= 0.5 | 10.0 FAIL |
| timeliness_pct | >= 95.0 | 90.0 FAIL |
| open_conflicts | <= 0 | 3 FAIL |
| smoke_accuracy_pct | >= 99.0 | 25.0 FAIL |
| topic_coverage | >= 7 | 7 PASS |

The first four targets follow the chapter's example service levels, and so does
the 99% accuracy target. The conflict and coverage targets are this lab's own.
Two simplifications: a real golden set has 1,000 or more question-answer pairs,
not 4, and the chapter's timeliness promise is about update lag (changes live
within 24 hours), for which the lab substitutes age and expiry limits.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures. `Finding` (provided, frozen) has the fields `doc_id`, `rule_id`,
`dimension`, `severity` (`"ERROR"` or `"WARNING"`), `field`, `message`, and
`fixable` (default `False`).

One rule applies everywhere: **a gate fails closed.** Something that cannot be
read or understood has not passed.

**TODO 1, `check_doc(doc, suite, now)`.** Apply every rule in `suite` and return
all the findings, sorted by `(rule_id, field, message)`. Copy the rule's `id`,
`dimension`, and `severity` into each finding, with
`fixable=rule.get("fixable", False)`. Read values with `get_value(doc, field)`:
it returns `None` for a missing or blank value, and a normalized number for a
`fact:` field. Every kind except `required` ignores `None`. Raise `ValueError`
for an empty suite or an unknown kind.

| kind | A finding when | Message to use |
|---|---|---|
| `required` | call the provided `check_required(doc, rule)` | provided |
| `min_words` | `len(value.split())` is below `rule["min"]` | `{n} words < {min}` |
| `pattern` | `re.fullmatch(rule["regex"], value)` fails | your own |
| `range` | the value is outside `rule["min"]` to `rule["max"]`, both allowed | your own |
| `after` | both dates are ISO and `field` is earlier than `other` | your own |
| `freshness` | see below; both findings may fire | see below |

- **`range`:** first, if `is_unreadable_fact(doc, rule["field"])` is true (the
  document states a fee such as "to be decided"), that is a finding. For date
  bounds, read `"$now"` as `now.isoformat()` and skip a value that is not
  `ISO`-shaped (the `pattern` rules report those).
- **`freshness`, field `updated`:** when `updated` is `ISO`-shaped, a finding if
  it is not a real date (`parse_iso` returns `None`, as for `2026-02-30`), or if
  its age `(now - updated).days` is above
  `rule["max_age_days"][sensitivity]`; exactly 180 days passes a 180-day limit.
  Give an unknown sensitivity the strictest limit. Message:
  `age {days} days > {limit}`.
- **`freshness`, field `expires`:** when present, a finding if it cannot be read
  with `parse_iso`, or if it is earlier than `now`. Message for the second case:
  `expired on {date}`.

**TODO 2, `cross_doc_findings(docs, threshold=0.90)`.**

1. Walk `canonical_order(docs)` (most trusted source first, then newest
   `updated`, then ID) and build a `kept` list. A document is a duplicate of the
   first kept document that has an equal `content_hash`, or that has the same
   `topic` and `similarity(body, body) >= threshold`. Emit rule `U1`, dimension
   `uniqueness`, `ERROR`, field `body`, message
   `{exact|fuzzy} duplicate of {id} (similarity {x.xxx})`. Otherwise keep it.
2. Then, for each fact key, look at the kept documents that state it. The first
   one wins. Compare values after `normalize_value(key, raw)`. Each holder that
   differs gets rule `K1`, dimension `consistency`, `ERROR`, field `fact:{key}`,
   message `conflicts with {winner} on {key}: {its value} vs {winning value}`,
   printing both values as `normalize_value` returns them (`60.0`, not
   `60 days`). If anyone differs, the winner also gets a `K1` `WARNING`, message
   `won conflict on {key} against {ids, comma-separated}; confirm`.
3. Sort by `(doc_id, rule_id, field)`.

**TODO 3, `decide_actions(findings, doc_ids, policy=POLICY)`.** Return one
action for every ID:

- no ERROR: `accept_flagged` if there is a WARNING, otherwise `accept`;
- every ERROR is fixable: `fix`;
- otherwise the strongest `policy[dimension]` among the ERRORs that are not
  fixable (`reject` beats `quarantine`).

Raise `ValueError` for a finding with an unknown `doc_id`, dimension, or
severity, and for a policy action other than `reject` or `quarantine`: a typo
must never turn an error into an accept.

Then run the gate and read the results (the notebook does this for you):

```python
r = run_gate()
show_decisions(r)
compare_scorecards()
show_smoke(r["indexed"])
show_answer(answer(llm, "G1", r["indexed"]))   # 1 model call
```

Say in one sentence whether you would index this snapshot, and why.

### Hint Ladder

**Hint 1 (Gentle):** A gate has two jobs: saying what is wrong, and deciding
what to do about it. When two documents disagree, which should you trust, and
why not both?

**Hint 2 (Moderate):**
- TODO 1: an `if`/`elif` chain on `rule["kind"]`, with `parse_iso` for ages.
- TODO 2: duplicates first, then conflicts over the documents you kept.
- TODO 3: group findings by document, look only at the ERRORs, and rank
  `quarantine` below `reject`.

**Hint 3 (Strong):**
- TODO 1: for `range`, test `is_unreadable_fact` before you skip a `None` value.
  For `freshness`: `u = get_value(doc, "updated")`, then
  `if u and ISO.fullmatch(u): day = parse_iso(u)`, and
  `limits.get(doc.get("sensitivity"), min(limits.values()))`. ISO date strings
  compare correctly as text.
- TODO 2:
  `match = next((k for k in kept if content_hash(k) == content_hash(d) or (k["topic"] == d["topic"] and similarity(k["body"], d["body"]) >= threshold)), None)`,
  then `holders = [d for d in kept if key in d["facts"]]`, where `holders[0]`
  wins.
- TODO 3: `errors = [f for f in by_doc[i] if f.severity == "ERROR"]`, then
  `max(choices, key={"quarantine": 1, "reject": 2}.get)` after you have checked
  that every choice is one of the two.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=2)`: all
      23 Layer 1 tests print `ok` (5 guided, 6 for each TODO), with no edits to
      `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass: over G1 to G3, raw context makes
      the model state a stale value at least 2 times, and gated context gives the
      current value with no stale one at least 2 times. This counts whenever a
      model backend exists, which is always the case in Colab; without one, a
      skip with its printed reason counts.
- [ ] `compare_scorecards()` shows every gated row `PASS` except
      `topic_coverage` (`6 FAIL`), and `show_smoke(r["indexed"])` ends with
      `smoke test: 4/4 pass`.

The two live tests share 6 model calls; a full run of the notebook uses 8. If a
live test fails, read the printed replies. The raw test measures how your model
treats conflicting passages, so a failure there says nothing about your gate.
The gated test depends on what your gate let through.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the
end runs the reference solution and prints the scorecard, the decision for each
document, and the smoke test before and after. Read them and answer:

1. Would you index the raw snapshot?
2. The gate held back 10 of 20 documents. Which loss needs an owner this week?
3. Why did the freshness rule miss the $45 fee?

<details>
<summary>Answers</summary>

1. No. It fails 6 of 7 service-level rows, and its smoke test scores 25%,
   against 100% after the gate.
2. Renewals: coverage drops to 6 of 7. KB-15's "-25 dollars" is quarantined,
   and until its owner fixes it the index has no source for the renewal fee. The
   assistant should answer `NOT FOUND`, which beats quoting a negative fee. Look
   further than the coverage number, too: eligibility still counts as covered
   although 4 of its 5 documents were held back.
3. The migration re-stamped `updated`, so the copies look recent. Age checks
   cannot see wrong content; the conflict with the policy page caught it.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the scorecard your run printed: "Here is a knowledge-base
quality scorecard before and after a quality gate. As my advisor, should we
launch the gated index, who should own each quarantined item, and which service
level should we watch weekly?"

## Independent challenge (optional, no solution provided)

1. **PII at ingestion** (chapter Example 3). Add a `forbid` rule kind with
   regular expressions for Social Security numbers, phone numbers, and email
   addresses, plus a context rule for "Case number:", in a new dimension
   `privacy` (add it to `POLICY`). Make it fixable by replacing each match with a
   tag such as `REDACTED-SSN`. Seed two case notes using obviously fake values
   only: Social Security numbers that start with 000 or 9, phone numbers from
   555-0100 to 555-0199, and `example.com` addresses. What slips past patterns
   alone?
2. **Lag service level.** Add `source_changed_at` and `indexed_at` to the
   documents and measure the share indexed within 24 hours.
3. **Threshold sweep.** Create 30 single-word edits of KB-02 (random seed 64) and
   count catches and false merges at thresholds from 0.80 to 0.99.
4. **Dates in the prompt.** Add each passage's `updated` date and today's date to
   the prompt. Predict whether G1 improves on the raw index before you try it:
   check which passages reach the model, and how old they claim to be.

## Key Points

- A small defect share is not a small risk: here 3 of 4 golden questions
  retrieved a wrong top passage.
- Rules report findings; a separate policy decides reject, quarantine, fix, or
  accept.
- Timestamps lie. The migrated $45 copies looked fresh, and only the conflict
  with the policy page exposed them.
- Normalize before comparing: `(555) 010-4471` and `555-010-4471` are one value.
- A gate fails closed: an unreadable fee, an unreadable date, or a metric that
  cannot be measured is not a pass.
- A gate has a coverage cost: quarantining the only renewals article leaves a gap
  someone must fill. Cheap checks run first, so the expensive comparisons see
  fewer documents.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Rule evaluator with severities | 6.4: five data quality dimensions as executable rules | We Do, Step 5; You Do, TODO 1 | `test_lab.py::TestTodo1CheckDoc` (all 6) |
| Duplicates, canonical choice, conflicts | 6.4: multi-level deduplication and cross-source conflict detection | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2CrossDoc` (all 6) |
| Policy decisions and scorecard | 6.4: validation framework and enforcement policy; SLA-driven quality | You Do, TODO 3; `compare_scorecards()` | `test_lab.py::TestTodo3Decide` (all 6, including `test_todo3_pinned_gate_and_scorecards`) |
| Show the gate changes answers | 6.4: SLA-driven quality and the RAG amplification effect | We Do, Steps 1, 3 and 4; You Do, final step | `TestGuided.test_amplification`, `TestGuided.test_raw_smoke_test`; `TestLive` (both) |

## Further reading

- ITU-T Recommendation E.164, "The international public telecommunication
  numbering plan," <https://www.itu.int/rec/T-REC-E.164>. The chapter's canonical
  phone format; the lab uses a simpler digits-only form.
- G. Klyne and C. Newman, RFC 3339, "Date and Time on the Internet: Timestamps,"
  2002, <https://www.rfc-editor.org/rfc/rfc3339>. A profile of ISO 8601, the date
  format the chapter standardizes on.
- NIST FIPS 180-4, "Secure Hash Standard" (defines SHA-256),
  [doi:10.6028/NIST.FIPS.180-4](https://doi.org/10.6028/NIST.FIPS.180-4).
- V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions,
  and reversals," *Soviet Physics Doklady* 10(8):707-710, 1966. The citation is
  recorded in NIST's Dictionary of Algorithms and Data Structures,
  <https://www.nist.gov/dads/HTML/Levenshtein.html>.
