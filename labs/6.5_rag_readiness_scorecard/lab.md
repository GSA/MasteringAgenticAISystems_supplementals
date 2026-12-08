---
title: "Score a Grant Help-Desk RAG Service on Four Production Dimensions and Trace Each Failure to Its Layer"
chapter: "6.5"
knowledge_items:
  - "6.5: production readiness requires all four dimensions at once: performance (P50/P95/P99 latency), quality, cost per query, and reliability (error rate)"
  - "6.5: RAG quality metrics: retrieval recall and precision, answer accuracy by automated grading, and citation accuracy (every factual claim attributed to a retrieved source)"
  - "6.5: observability layer: structured per-query logs with retrieved chunks, scores, citations, and stage latency, used to diagnose silent quality degradation from a stale index"
  - "6.5: query and response caching: cache-key design, hit rate as an observability metric, cost per query, and event-based invalidation after knowledge-base updates"
prerequisites:
  - "Chapter 6.5 read first; lab 6.1A helpful, not required"
  - "Comfortable reading Python functions, dicts, and lists"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Check every factual claim in a RAG answer for a citation to a retrieved chunk that contains its numbers and form codes"
  - "Attribute each failed query in a log to the retrieval layer or the generation layer"
  - "Compute a four-dimension readiness scorecard from query logs and gate a release on the chapter's SLOs"
  - "Measure how cache-key design changes hit rate and cost per query, and show where an LLM judge must back up deterministic citation checks"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 6.5: RAG Readiness Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.5_rag_readiness_scorecard/lab.ipynb)

> **Synthetic data only.** The grant program, its handbook, forms, help line,
> applicants and every log line in this lab are made up. Do not paste agency
> data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Check every factual claim in an answer for a citation to a retrieved section
   that really contains its numbers and form codes.
2. Read a query log and say, for each failed query, whether retrieval or
   generation let the applicant down.
3. Turn a query log into a scorecard with four dimensions (performance, quality,
   cost and reliability) and decide whether the next release may ship.
4. Show how the choice of cache key changes cost per query, and where a model
   must act as a judge because an exact check cannot.

## Scenario

You run *GrantDesk*, the question-answering assistant for the fictional Harbor
State Small Business Resilience Grant. It answers applicants from a 10-section
handbook and cites each section as [GH-xx]. In week 5, dashboards show green on
latency, cost, and errors, yet help-line complaints doubled: applicants were told
the old $25,000 cap and the old form for the 2027 cycle. Before the program
office approves the next release, you must show which production dimension failed
and which layer to fix. Get it wrong, and the team tunes the model while a stale
index keeps misleading applicants.

You have two exported logs of 20 queries each (`fixtures/traces_week1.jsonl` and
`fixtures/traces_week5.jsonl`), the handbook, and a "golden set" that says which
sections and figures each question needs (`rag_env.py`). Three sections for the
2027 cycle (GH-11 to GH-13) were published but never added to the search index.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model steps and Layer 2 still works.

```bash
cd labs/6.5_rag_readiness_scorecard
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The limits the release must meet are in `SLO` (`rag_env.py`), and each one is
inclusive. They follow the chapter, with one exception: the cost limit of
$0.0020 per query is a choice made for this lab, inside the chapter's $0.001 to
$0.01 range, so that you can see the cache key decide whether the limit is met.

| Dimension | Limits |
|---|---|
| Performance | P50 at most 1,000 ms, P95 at most 2,000 ms, P99 at most 5,000 ms |
| Quality | context recall at least 0.90, context precision at least 0.80, citation accuracy at least 0.90, answer accuracy at least 0.85 |
| Cost | at most $0.0020 per query |
| Reliability | error rate at most 0.001 |

## We Do: follow one query, then one week

The provided code is in `rag_env.py` (data) and `rag_pipeline.py` (retrieval,
answering, caching, printing). `starter.py` imports both. Run each step in the
notebook, or run all four with `python3 starter.py`.

**Step 1: run the pipeline live.** Run
`show_trace(run_query(llm, "Q03"))`, then the same for `"Q10"` and `"Q12"`.
Each record shows the retrieved sections with their scores, the cited answer, the
time spent in each stage, and the token counts. Q12 asks about loans, which the
handbook does not cover: no section scores high enough, so the service says it
can't find the answer without calling the model. *Why this matters:* this is the
per-query log the chapter's observability layer collects. With a real model,
`generate` takes most of the time. (If you run a cell again, the reply comes from
labkit's saved replies and `generate` shows about 0 ms.)

**Step 2: read the log.** Run `show_traces("week5", 5)`. W5-01 asks for the 2027
cap and is told "$25,000 [GH-04]"; W5-04 serves the same wrong answer again from
the cache. *Why this matters:* the answer is faithful to the section it cites and
still wrong, because the 2027 sections were never indexed. W5-05 is a second
kind of failure: the handbook does not cover home repairs, yet the service
answered anyway.

**Step 3: compare cache keys.** Run `cache_demo()`. It replays 40 queries three
times:

| Cache key | Hit rate | Cost per query | Against $0.0020 |
|---|---|---|---|
| request ID | 0% | $0.002340 | FAIL |
| exact string | 10% | $0.002106 | FAIL |
| normalized (case, punctuation, spacing) | 35% | $0.001521 | PASS |

It then revises GH-03 and calls `invalidate_doc("GH-03")`, which drops 5 of the
26 cached answers. *Why this matters:* a key that is unique per request never
hits. Normalizing catches typing differences, while the 14 reworded questions
still miss (that is what semantic caching is for). Event-based invalidation is
how a handbook update reaches the cache before its entries expire.

**Step 4: claims with no numbers.** Take the two claims J3 and J4:

```python
from rag_env import JUDGE_SET

for item in JUDGE_SET[2:4]:
    print(item["id"], item["claim"], fact_tokens(item["claim"]))
    print("  judge says supported:", judge_claim(llm, item["claim"], KB[item["chunk_id"]]))
```

`fact_tokens` returns `[]` for both, so there is nothing to compare exactly,
although both claims are false. A model used as a judge should answer `False`
for both. `judge_claim` also returns `False` when the judge's reply cannot be
read; `judge_verdict` tells the two apart by returning `None`. *Why this
matters:* exact checks cover figures cheaply and repeatably; a sampled judge
covers claims that only meaning can settle.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing,
17 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `check_citations(answer, retrieved_ids, kb)`.** Grade each sentence
from `split_sentences` that has at least one `fact_tokens` entry (a number or a
form code). `cited` is the list of unique `CITE_RE` ids in the sentence, in
order. The status is the first that applies:

1. `"uncited"`: the sentence cites nothing.
2. `"invalid_citation"`: a cited id is not in `retrieved_ids`. Never raise
   `KeyError` for an id the model made up.
3. `"unsupported"`: a fact token is missing from the union of
   `fact_tokens(kb[id])` over the cited ids.
4. `"supported"`: otherwise.

Return one `ClaimCheck(sentence, cited, facts, status)` per graded sentence, in
order.

**TODO 2, `attribute_failure(trace, gold, kb)`.** Return the first label that
applies. Recall is the share of `gold["relevant"]` sections that were retrieved.

1. `"error"` if `trace["status"] == "error"`.
2. Out of scope (`gold["relevant"]` is empty): `"ok"` if the service abstained,
   else `"ungrounded_answer"`.
3. Abstained: `"false_abstain"` if recall is 1, else `"retrieval_miss"`.
4. `"retrieval_miss"` if recall is below 1.
5. `"unfaithful"` if any `check_citations` status is not `"supported"`.
6. `"incomplete"` if the answer is blank, or any `gold["answer_facts"]` token is
   missing from `fact_tokens(answer)`.
7. `"ok"`.

**TODO 3, `readiness_scorecard(traces, golds, kb, slo=SLO)`.** Raise
`ValueError` for an empty list, or a `question_id` that is not in `golds`: an
empty evaluation must never pass. *Served* means `status != "error"`; *in scope*
means served and the golden set lists relevant sections.

- `metrics`, with exactly these keys:
  - `p50_ms`, `p95_ms`, `p99_ms`: `percentile` of `total_ms(t)` over served
    records.
  - `context_recall`, `context_precision`: means over in-scope records
    (precision is 0.0 for a record that retrieved nothing).
  - `citation_accuracy`: supported claims divided by graded claims, over served
    records.
  - `answer_accuracy`: records labeled `"ok"` divided by served records.
  - `cost_per_query` (mean `query_cost`), `error_rate`, `cache_hit_rate`: over
    all records.
- A metric with nothing to measure is `math.nan`, never 1.0 (`mean_or_nan` does
  this for an empty list).
- A metric passes only if its value is finite **and** within the limit.
- `dims`: for each name in `DIMENSIONS`, `True` only if `slo` has at least one
  limit for it (see `DIMENSION_OF`) and all of those metrics pass.
- `ready` is true only if every dimension passes. `failing` lists the failing
  metric names in `slo` order. `attribution` counts the labels over all records.

Return a `Scorecard(metrics, dims, ready, failing, attribution)`.

Then run `weekly_review(llm)` (provided). It prints the week 1 and week 5
scorecards side by side with PASS or FAIL against each limit, counts the failure
labels, and, if a model is connected, scores six live queries (five model calls)
with a table of where the time went.

Read the live scorecard with care. Six queries are far too few to judge a
service (one miss drops answer accuracy to 0.83), and the latency you see is a
free model's round trip, not a production system's. It often says `NOT READY`;
find out which row caused it.

### Hint Ladder

**Hint 1 (Gentle):** A citation proves only where a claim says it came from. What
would you compare to decide it is true there? And what if the right section was
never retrieved?

**Hint 2 (Moderate):**
- TODO 1 compares two sets of `fact_tokens`.
- TODO 2 is an ordered chain of `if` statements. Ask the retrieval questions
  before the generation questions: a faithful answer to the wrong context is a
  retrieval failure.
- TODO 3 computes the metrics first, then compares each one with its limit.
  `percentile`, `total_ms`, `query_cost` and `mean_or_nan` are provided.

**Hint 3 (Strong):**
- TODO 1: after the membership check,
  `support = set().union(*(fact_tokens(kb.get(c, "")) for c in cited))`.
- TODO 2: `ids = [doc for doc, _ in trace["retrieved"]]`, then
  `recall = len(set(gold["relevant"]) & set(ids)) / len(gold["relevant"])`
  (only after you have handled the empty case).
- TODO 3: for each `key, limit` in `slo.items()`, the metric name is `key[:-4]`.
  A `_max` key is within the limit when `value <= limit`, a `_min` key when
  `value >= limit`; add `math.isfinite(value)` to both.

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
      23 Layer 1 tests print `ok` (6 guided, 5 for TODO 1, 6 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the two `TestLive` tests pass too (at most 17 model calls).
      At least 4 of the live answers to Q01, Q02, Q03, Q07 and Q08 are labeled
      `"ok"` by your `attribute_failure`, with `generate` the longest stage; and
      the judge agrees with at least 5 of the 6 hand-labeled claims. This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] `weekly_review(llm)` shows week 1 `READY` and week 5 `NOT READY`, failing
      `context_recall`, `context_precision` and `answer_accuracy`. The calls in
      the `labkit.report()` lines add up to 40 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs
the reference solution's `weekly_review()` and `cache_demo()` on the two logs (no
model calls). The cells for your own code report unfinished TODOs; you can skip
past them. Read the two tables and answer:

1. Is week 5 ready, and which dimension failed?
2. Citation accuracy stayed at about 0.94. Why didn't it catch the problem, and
   what would you fix first?
3. Which cache key would you fund?

<details>
<summary>Answers</summary>

1. No. Quality failed: context recall and precision are 0.78 against limits of
   0.90 and 0.80, and answer accuracy is 0.70 against 0.85. Performance (P95
   1,732 ms), cost ($0.00159) and reliability (no errors) all pass.
2. The stale answers cite the stale sections they were built from, so they check
   out. Four of the six failures are `retrieval_miss` on 2027 questions: index
   GH-11 to GH-13 and invalidate the cached answers built on GH-02, GH-03 and
   GH-04. A new model would not help. Reindexing alone is not the whole fix,
   though. With all 13 sections indexed as they are, "Which form do I file to
   apply?" retrieves only the 2027 section, GH-13, and other questions retrieve
   old and new figures together. Sections need a cycle or effective-date label,
   and the golden set must be updated and re-run after the change.
3. The normalized key: the hit rate goes from 10% to 35% and cost per query from
   $0.00211 to $0.00152, under the limit. Reworded questions still miss, so
   semantic caching would be the next step, with a check for wrong matches.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the two scorecards your run printed: "Here are two weekly
readiness scorecards for a RAG help desk. As my advisor, what most likely caused
the week-5 drop, and what one alert would have caught it earlier?"

## Independent challenge (optional, no solution provided)

1. **Semantic cache.** Treat queries as equal when their `TfidfIndex` similarity
   is at least a threshold. For thresholds 0.6, 0.8 and 0.95, report the hits on
   `QUERY_LOG` and how many returned the answer to a different question.
2. **Document-level access control.** Tag sections `public` or `staff`, filter
   retrieval by the reader, and show that no public record or cached answer
   holds a staff section (the cache key must include the audience).
3. **Graceful degradation.** When retrieval raises, fall back to a plain keyword
   match, mark the record `degraded`, and report a degraded rate.
4. **Judge every claim.** Score each week 5 sentence with `judge_verdict` (20
   calls or fewer) and compare the result with citation accuracy.

## Key Points

- Readiness is an "and", not an average: week 5 passes three dimensions and is
  still not ready.
- Citation accuracy measures faithfulness to what was retrieved, not truth. A
  stale index produces well-cited wrong answers.
- Only the golden set exposed the stale index. Keep labeled questions and update
  them when the knowledge base changes.
- Attribute before you fix: retrieval misses call for indexing work and cache
  invalidation, unfaithful answers for work on generation.
- The cache key decides the hit rate: normalizing moved it from 10% to 35% and
  brought cost under the limit.
- Exact checks grade numbers and codes (that they appear, not that the sentence
  means the right thing); a small judge sample covers the rest.
- A gate must fail closed: no data, a missing measurement or an unreadable
  verdict is never a pass.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Check claims for supported citations | 6.5: RAG quality metrics, citation accuracy | You Do, TODO 1; We Do, Step 2 | `test_lab.py::TestTodo1CheckCitations` (all 5) |
| Attribute failures to a layer | 6.5: observability layer, stale index | You Do, TODO 2; We Do, Steps 1 and 2 | `test_lab.py::TestTodo2AttributeFailure` (all 6); `TestLive.test_live_grounded_answers` |
| Four-dimension readiness gate | 6.5: production readiness requires all four dimensions | You Do, TODO 3; `weekly_review` | `test_lab.py::TestTodo3Scorecard` (all 6); the `weekly_review` output |
| Cache keys, and the judge's role | 6.5: query and response caching; quality metrics (automated grading) | We Do, Steps 3 and 4 | `TestGuided.test_cache_key_hit_rates`; `TestGuided.test_judge_claim_parses_verdict`; `TestLive.test_live_judge_agrees_with_labels` |

## Further reading

- Shahul Es, Jithin James, Luis Espinosa-Anke and Steven Schockaert, "Ragas:
  Automated Evaluation of Retrieval Augmented Generation," 2023,
  <https://arxiv.org/abs/2309.15217>.
- Patrick Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive
  NLP Tasks," NeurIPS 2020, <https://arxiv.org/abs/2005.11401>.
