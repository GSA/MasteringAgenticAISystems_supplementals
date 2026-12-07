---
title: "Build a Versioned Fact Store That Merges, Supersedes, and Disputes Extracted Policy Facts"
chapter: "5.8"
knowledge_items:
  - "5.8: vector similarity cannot distinguish contradictory or outdated facts; facts need temporal validity metadata"
  - "5.8: deduplication and consolidation of repeated facts, and source-reputation ranking of conflicting claims"
  - "5.8: temporal versioning with validity periods for point-in-time ('what was true then') queries"
  - "5.8: LLM entity and relation extraction into typed triples, with entity linking that refuses ambiguous mentions"
  - "5.8: knowledge staleness detection that triggers review"
prerequisites:
  - "Chapter 5.8 read first (Chapter 5.7 and the 1.7A lab helpful, not required)"
  - "Comfortable reading Python functions, dataclasses, and dates"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Merge each extracted fact into a store as inserted, corroborated, superseded, rejected, or disputed, keeping provenance and validity intervals"
  - "Answer point-in-time questions from validity intervals, including facts that are published but not yet in force"
  - "Flag current facts whose newest source is older than a review threshold"
  - "Compare passage-grounded and fact-grounded answers and explain from printed results why similarity alone returns contradictory or outdated facts"
estimated_lab_time: "40-45 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "sentence-transformers==6.3.0 (optional challenge only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 5.8: DeskFacts, a Versioned Fact Store

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.8_versioned_fact_store/lab.ipynb)

> **Synthetic data only.** Cedar Ridge County, DeskFacts, and every document in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Merge each extracted fact into a store as inserted, corroborated, superseded,
   rejected, or disputed, keeping where it came from and when it was valid.
2. Answer "what was the rule on this day?", including for a rule that has been
   announced but is not yet in force.
3. Flag current facts that no recent document confirms.
4. Compare answers grounded in passages with answers grounded in facts, and
   explain from printed results why similarity alone returns contradictory or
   outdated facts.

## Scenario

You maintain *DeskFacts*, the knowledge store behind the IT service-desk
assistant of fictional Cedar Ridge County. Seven documents describe the same
handful of rules: two policies, an FAQ, an update posted before it took effect,
two office notices that disagree, and a chat recap that is simply wrong. Search
finds all of them, and they contradict each other. If the assistant repeats
whatever it read last, staff get blocked with the wrong VPN client or told the
wrong password rule, and nobody can say which document the answer came from.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one,
everything except the model steps and Layer 2 still works.

```bash
cd labs/5.8_versioned_fact_store
pip install -r requirements.txt
python3 starter.py     # offline walkthrough, then one model call if you have a backend
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it holds |
|---|---|
| `starter.py` | Your three TODOs, plus the code that builds the store and answers questions |
| `desk_data.py` | The seven documents, the name registry, prompts, and questions (read only) |
| `desk_tools.py` | The store types, normalizers, extraction, search, and printing (read only) |
| `fixtures/extractions.json` | The expected extraction for each document, written by hand, not recorded from a model |

Search in this lab is `labkit.text.TfidfIndex`, which matches words, not
meaning, and stands in for a vector database. A small embedding model
(`all-MiniLM-L6-v2`, tried while building this lab) also puts the four password
passages on top, and it does find a lockout bulletin that word matching misses.
Neither kind of score can say which claim is in force.

The lab's clock is fixed: "today" is 2026-06-01.

## We Do: why search is not enough

Run each step in the notebook, or in a Python shell started in the lab folder:
`import starter`, then call `starter.show_similarity(...)` and so on. For
Step 2 in a shell, also run `import labkit` and `llm = labkit.connect()`, and
get the recorded extraction with `from desk_data import load_fixtures`.

**Step 1: similarity is not truth.** Run
`starter.show_similarity("What is the minimum password length?")`. It prints the
four documents that mention a password length:

| Rank | Source | Kind | Published | Claims |
|---|---|---|---|---|
| 1 | S2 | FAQ | 2024-04-02 | 12 |
| 2 | S4 | chat recap | 2025-08-20 | 16 |
| 3 | S3 | policy | 2025-06-16 | 14 |
| 4 | S1 | policy | 2024-01-15 | 12 |

*Why this matters:* the FAQ and the chat rumor score higher than both policies.
Retrieval returns contradictory and outdated claims side by side, and the score
says nothing about which one to believe.

**Step 2: extract facts with the model.** Run
`starter.extract_facts(llm, "S5")` (one model call), then pass the result to
`starter.to_facts("S5", ...)`. The fact should have `valid_from` 2026-03-02,
although S5 was published on 2026-02-02. Then run `to_facts` on the recorded
extraction of S2 and read the problem line:
`S2: unresolved subject 'laptops'`.

*Why this matters:* a published rule is not yet a rule in force, so the
extractor must report the effective date. And the resolver refuses to guess
whether "laptops" means standard or developer laptops. This is the chapter's
"Paris" problem: a wrong link pollutes everything built on it.

**Step 3: the naive store.** Run `starter.naive_report()`. It appends all 14
facts and answers with the most recently published one. For the password it
says **16**, from the chat recap.

*Why this matters:* "newest wins" ignores who said it and when it takes effect.
Look at the other rows too: it answers 20 for the lockout without noticing that
another notice says 30, and it would call VPN 5.0 required in mid-February.

**Checkpoint:** `python3 test_lab.py` runs 25 tests. The six `TestGuided` tests
pass, 17 tests report `ERROR` with `NotImplementedError: TODO n`, and the two
`TestLive` tests are skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. A **key** is one
`(subject, attribute)` pair. The store never deletes a record.

**TODO 1, `upsert(store, fact, sources=SOURCES) -> str`.** An *open* record is
a record for the key with `valid_to is None` and status `"current"` or
`"disputed"` (`store.open_records` returns them). The reputation of a source is
`sources[sid]["reputation"]`. Apply these rules in order and return the outcome
word:

1. Any record for the key (open or not) has the same value and already lists
   `fact.source_id`: return `"duplicate"` and change nothing. Running ingestion
   twice is then harmless.
2. There are no open records: add a `"current"` record, with this source as its
   only source and `valid_to=None`. Return `"inserted"`.
3. An open record has the same value: append the source ID to its `sources`,
   keep its `valid_from`, and return `"corroborated"`.
4. `fact.valid_from` is earlier than the latest `valid_from` among the open
   records: raise `ValueError("out-of-order fact for <subject>.<attribute>")`
   with the real names filled in.
5. The new source's reputation is below the best reputation among the sources of
   all open records: add a `"rejected"` record (kept for audit, never used to
   answer) and return `"rejected"`.
6. An open record has the same `valid_from`: mark every open record
   `"disputed"`, add the new record as `"disputed"`, and return `"disputed"`.
7. Otherwise: set `valid_to = fact.valid_from` on every open record. Those that
   were `"current"` become `"superseded"`; those that were `"disputed"` stay
   `"disputed"`. Add the new record as `"current"` and return `"superseded"`.

`build_store` (provided) calls your function in order of effective date, then
publication date, so rule 4 fires only when a late document is added to an
existing store.

**TODO 2, `as_of(store, subject, attribute, when) -> dict`.** A record *covers*
`when` if it is not `"rejected"`, `valid_from <= when`, and either `valid_to` is
`None` or `when < valid_to` (the end day belongs to the next record). Return a
dict with the keys `status`, `value`, `values`, `sources`, `valid_from`, and
`valid_to`:

- Nothing covers `when`: status `"unknown"`; `value`, `valid_from`, and
  `valid_to` are `None`; `values` and `sources` are empty lists.
- Any covering record is disputed: status `"disputed"`; `value` is `None`;
  `values` is sorted with no repeats; `sources` is the sorted union of their
  sources; `valid_from` is the latest of their start dates; `valid_to` is the
  earliest of their end dates that are not `None`, or `None`.
- Otherwise exactly one record covers `when`: status `"current"` if its
  `valid_to` is `None`, else `"superseded"`; `value` is its value; `values` is a
  list holding that value; `sources` are its sources in record order; and the
  two dates are the record's.

**TODO 3, `stale_facts(store, today, max_age_days=365, sources=SOURCES)`.**
Return a list of `(subject, attribute, age_days)` for `"current"` records only.
The age is the number of days from the newest `published` date among the
record's sources to `today`. Keep a record when `age > max_age_days`, sort by
oldest first, then subject, then attribute, and raise `ValueError` for a
negative `max_age_days`.

**Then run it with the model** (the notebook cells do this):

```python
import starter
import labkit
from desk_data import TODAY

llm = labkit.connect(needs={"text"}, call_budget=40)
store = starter.run_pipeline(llm)          # extracts all 7 documents (7 calls)
starter.print_store(store)
print(starter.stale_facts(store, TODAY))
starter.compare_answers(llm, store)        # 4 questions, 2 groundings (8 calls)
```

`compare_answers` asks each question twice: once with the three most similar
passages, once with a single line built from your `as_of` result. PASS and FAIL
come from a keyword check, not a judge, so read the answers: a correct answer
that also mentions the rejected 16 is marked FAIL. Then look at what each side
was given. For the lockout question, word matching never retrieves S7, so the
passage-grounded prompt does not contain the 20-minute rule at all.

### Hint Ladder

**Hint 1 (Gentle):** Before you change anything, ask two questions about the new
claim. Have we heard exactly this before? If not, does this source have the
authority and the timing to change what we believe?

**Hint 2 (Moderate):** TODO 1 is an ordered rule list; compare reputation with
the *best* source on any open record. TODO 2 filters `store.history()` with a
half-open interval. TODO 3 is a status filter plus date subtraction.

**Hint 3 (Strong):** Start with `open_ = store.open_records(s, a)`, and for
rule 5 use `best = max(sources[x]["reputation"] for r in open_ for x in r.sources)`.
Check out-of-order *after* corroboration, so an old document confirming the
current value still counts. In TODO 2, `when == valid_to` belongs to the next
record.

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
      23 Layer 1 tests print `ok` (6 guided, 8 for TODO 1, 6 for TODO 2, 3 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass: in at least 2 of 3 runs, the
      model's extraction of S3, S4, and S5 gives a store that answers password
      14, VPN 4.2 on 2026-02-15, and VPN 5.0 today, with no open record holding
      16; and in at least 2 of 3 runs the fact-grounded answers to the VPN and
      lockout questions pass. This counts whenever a model backend exists, which
      is always the case in Colab.
- [ ] `print_store` ends with the lines below, and `stale_facts(store, TODAY)`
      lists `standard_laptop.refresh_years` at 868 days:

  ```text
  inserted 5 · corroborated 2 · superseded 4 · rejected 2 · disputed 1 · problems 1
    problem: S2: unresolved subject 'laptops'
  diff vs recorded extraction: 0 differences
  ```

The offline notebook cell (recorded extraction) always gives exactly these
lines once your TODOs are right. A live run gives them when the model extracts
what the documents say. If the diff line is not 0, it names the documents to
inspect: that is a difference in the model's extraction, not in your merge
logic, which Layer 1 checks against fixed data.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. If you have not coded the
TODOs, the earlier cells say so and the self-check cells report errors; that is
expected. The analyst cell near the end runs the reference solution's
`report(llm)`: the store table, the list of sources, the stale facts, and the
two sets of answers. Read them and answer:

1. Four documents give a password length. Which value is in force, and why is
   it not the most recently posted one?
2. On 2026-02-15, was VPN client 4.5 compliant?
3. What should the assistant say about lockout duration, and who acts next?

<details>
<summary>Answers (for the recorded extraction)</summary>

1. 14, from ITP-2025-06 (S3), effective 2025-07-01. The 16 came from a chat
   recap (S4, reputation 0.3) and was rejected. "Newest wins" would have
   answered 16.
2. Yes. Version 5.0 was published on 2026-02-02 but took effect on 2026-03-02,
   so the requirement on 2026-02-15 was still 4.2 or later.
3. It is disputed: 20 versus 30 minutes, from two notices with reputation 0.9
   and the same effective date. The assistant says so and routes the question to
   review, and the two offices reconcile their notices.

If your diff line is not 0, answer from the table your run printed and note
which document the model read differently.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the store table your run printed: "Our IT assistant's
knowledge store printed this table. As my advisor, which facts should it state
as current, which should it escalate, and what review cadence would you set?"

## Independent challenge (optional, no solution provided)

1. **Retraction ("forgetting").** Write `retract(store, source_id)`: drop the
   source from provenance, remove records that only it supports, and reopen what
   they superseded. Try it on S3.
2. **Incremental refresh.** Hash the document texts, revise S1, and re-extract
   only the documents that changed (chapter §Indexing and Refresh Strategies).
   Decide what your pipeline does when `upsert` raises the out-of-order error.
3. **Confidence-weighted facts.** Ask the extractor for a confidence score and
   keep low-confidence facts as `"tentative"` (chapter §Knowledge Graph
   Scalability and Entity Resolution Challenges).
4. **Dense embeddings.** In a new notebook cell, run
   `%pip show sentence-transformers`; if it is missing, run
   `%pip install -q sentence-transformers==6.3.0`. Score the seven document
   texts against each question with `all-MiniLM-L6-v2` and compare the ranking
   with `show_similarity`. Installing may change other packages in Colab, so do
   this last.

## Key Points

- A semantic store records claims with provenance and validity intervals.
  Similarity finds claims; it does not decide which one is true.
- Repetition is corroboration recorded in one place, not extra weight.
- A newer claim replaces an older one only if its source has at least equal
  authority. If such a claim takes effect on the same date, it is a dispute for
  a person to settle.
- Published is not the same as in force: point-in-time answers come from the
  intervals.
- A current fact that no recent document confirms goes to review.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Merge facts with provenance | 5.8: deduplication and consolidation; source-reputation ranking | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Upsert` (all 8) |
| Point-in-time answers | 5.8: temporal versioning with validity periods | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2AsOf` (all 6); `TestLive.test_live_extraction_builds_correct_store` |
| Flag stale facts | 5.8: knowledge staleness detection | You Do, TODO 3 | `test_lab.py::TestTodo3Stale` (all 3) |
| Compare passage-grounded and fact-grounded answers | 5.8: similarity cannot distinguish contradictory facts; LLM extraction with entity linking | We Do, Steps 1 and 2; `compare_answers` | `TestGuided.test_similarity_returns_contradictions`; `TestLive.test_live_fact_answers` |

## Further reading

- Preston Rasmussen et al., "Zep: A Temporal Knowledge Graph Architecture for
  Agent Memory," [arXiv:2501.13956](https://arxiv.org/abs/2501.13956).
- Prateek Chhikara et al., "Mem0: Building Production-Ready AI Agents with
  Scalable Long-Term Memory,"
  [arXiv:2504.19413](https://arxiv.org/abs/2504.19413).
- W3C, "PROV-O: The PROV Ontology," <https://www.w3.org/TR/prov-o/>. A standard
  vocabulary for recording where data came from.
- Wikidata, "Help:Ranking," <https://www.wikidata.org/wiki/Help:Ranking>. How a
  large knowledge base marks preferred and deprecated statements.
