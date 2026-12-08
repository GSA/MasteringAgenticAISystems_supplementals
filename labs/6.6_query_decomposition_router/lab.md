---
title: "Build a Query Decomposer and an Adaptive Retrieval Router for a GPU Help Desk, and Weigh Coverage Against Latency"
chapter: "6.6"
knowledge_items:
  - "6.6: semantic blending in single-query retrieval of multi-part questions; LLM-powered decomposition into focused sub-queries with robust list parsing"
  - "6.6: parallel sub-query retrieval and synthesis context with one section per sub-query, hierarchical references, observability counts, and fallback when sub-queries retrieve nothing"
  - "6.6: adaptive retrieval with a confidence threshold, always-retrieve pattern overrides, and fallback to the parametric answer"
  - "6.6: over-decomposition and decomposition cost (latency, LLM calls) versus answer coverage; auditing miscalibrated self-confidence"
prerequisites:
  - "Chapter 6.6 read first; the 6.1 lab (hybrid retrieval) is helpful, not required"
  - "Comfortable reading Python lists, dicts, and regular expressions"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Explain from printed rankings why a blended multi-part query misses information needs, and why a naive list parser loses sub-queries"
  - "Implement decomposed evidence gathering that merges per-sub-query results under hierarchical references, flags empty sub-queries, and falls back to the original question"
  - "Implement an adaptive retrieval router that decomposes multi-part questions, forces retrieval on pattern matches, and otherwise applies a confidence threshold"
  - "Compare standard, always-decompose, and adaptive strategies by need coverage, estimated latency, and LLM calls, and choose a fix for a miscalibrated confidence"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 6.6: Query Decomposition and Adaptive Retrieval

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.6_query_decomposition_router/lab.ipynb)

> **Synthetic data only.** The program, its prices, and its GPU instance types are
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Explain, from printed rankings, why one search for a multi-part question
   misses some of what it needs, and why a simple list parser loses sub-queries.
2. Gather evidence for several sub-queries under references such as `[2.1]`,
   flag the sub-queries that found nothing, and fall back to the original
   question when all of them do.
3. Build a router that decomposes compound questions, always retrieves for
   certain topics, and otherwise trusts the model only above a confidence
   threshold.
4. Compare three strategies by coverage, estimated latency, and model calls, and
   choose a fix for a confidence rating that was confidently wrong.

## Scenario

You support the help-desk assistant for *Commonwealth Compute Exchange*, a
fictional state program that rents GPU time to agency research teams. Teams ask
compound questions ("What's the difference between Kestrel K8 and Osprey O4
pricing, and which offers better value for fine-tuning?") alongside simple ones
("What is RAG?"). Today the assistant runs one search per question and quotes
only half the facts a compound question needs. A proposal to decompose every
question would add 600 ms to every answer. Build the decomposer and a router, and
show with numbers which questions deserve which strategy.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/6.6_query_decomposition_router
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then says which TODOs are done
python3 test_lab.py    # run the self-check now, before changing anything
```

Two things differ from the chapter's code:

- Colab's model has no temperature setting (the chapter uses 0.2 for
  decomposition), so your model's sub-queries can differ from run to run.
- Latencies come from a **cost model**, not from measurement: retrieval 200 ms,
  answer 600 ms, confidence call 500 ms, decomposition 400 ms, synthesis 800 ms.

| File | What it is |
|---|---|
| `starter.py` | The two functions you write |
| `desk_tools.py` | Provided code: search, parsing, prompts, checks, demos (read it, don't edit it) |
| `desk_kb.py` | The 12 passages, the 8 workload questions, and the cost model |

## We Do: why one search is not enough

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). The search is a small keyword ranking (BM25) written
for this lab, so every machine gets the same numbers.

**Step 1: the blended query.** Run `show_kb()`, then `explain_blended()`. The top
five passages for the compound question are C05, C06, C07, C03, and C04. They
cover **2 of its 4** information needs. The two hourly prices rank 6th (C01) and
9th (C02), and C02 is last among the 9 passages that score at all. *Why this
matters:* overview passages match many words of the question and crowd out the
prices, so raising `k` is no fix: you would have to send most of the knowledge
base. The chapter describes the same dilution for embedding search, where one
vector blends all the needs.

**Step 2: parse the model's list.** Run `explain_parse()`. It feeds one
hand-written model reply to the chapter's parser (`naive_parse`) and to
`parse_subqueries`. The chapter's parser keeps the preamble as a sub-query, drops
the "performance (fine-tuning)" line because it ends with `)`, and leaves a `- `
prefix on another. Its hit counts are 0, 3, 3, 3. It still covers 4 of 4 needs
here, but only by luck: the last sub-query happens to return the benchmark
passage C03 too. *Why this matters:* a parser can drop an information need
without any error, and the per-sub-query counts are how you notice. A model's
reply is untrusted input, so `parse_subqueries` also keeps at most four items,
ignores over-long lines, and returns nothing for a reply it cannot read.

**Step 3: parallel retrieval, and what it cannot hide.** Run `timing_demo()`.
Four searches with a 0.2 s pause each take about 0.8 s one after another and
about 0.2 s in parallel. The cost model then prints 800 ms for standard
retrieval, 1400 ms for a decomposed answer with parallel retrieval, and 2000 ms
with sequential retrieval. *Why this matters:* parallelism hides only retrieval
time. The extra decomposition call and the longer synthesis remain.

**Step 4: ask a real model (2 calls).** The notebook already has `llm`; in a
shell, create it first with `import labkit; llm = labkit.connect()`. Run
`print(decompose(llm, W1))`, then `result = answer_standard(llm, W1)` and print
`result["answer"]` and `result["facts_found"]`. The standard answer should state
neither 6.40 nor 2.90. *Why this matters:* a grounded model cannot state prices it
never retrieved. Also read the model's sub-queries: this keyword search matches
exact words, so a sub-query such as "Osprey O4 cost" misses the passage that says
"costs". A good decomposition looks like this (hand-written, not a recorded model
reply), and it is also what to read if you have no backend:

```text
1. Kestrel K8 GPU pricing per hour
2. Osprey O4 GPU pricing per hour
3. Kestrel K8 vs Osprey O4 performance (fine-tuning)
4. Cost per fine-tuning job comparison Kestrel K8 Osprey O4
```

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing,
13 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: two TODOs

### Task

Implement the two functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1,**
`gather_evidence(question, subqueries, search_fn=search, k_per=3, fallback_k=5)`.

- Raise `ValueError` for a blank question, `k_per < 1`, or `fallback_k < 1`.
- Clean the sub-queries: strip them, drop empty strings, and drop
  case-insensitive duplicates (keep the first form).
- Search them with the provided `retrieve_all(clean, search_fn, k_per)`: one
  search per sub-query, in parallel, results in order. `search_fn(query, k)`
  returns a list of `(chunk_id, score)` pairs.
- If the cleaned list is empty, or every sub-query returned nothing, make exactly
  one `search_fn(question, fallback_k)` call and use the original question as the
  only sub-query.
- Return a dict with these keys:

| Key | Value |
|---|---|
| `subqueries` | the sub-queries you actually used |
| `refs` | `"i.j"` to chunk id for **every** hit, duplicates included; `i` is the sub-query and `j` the hit, both counted from 1 |
| `chunk_ids` | the distinct chunk ids, in first-seen order |
| `per_subquery` | the number of hits for each sub-query |
| `empty` | the 1-based numbers of sub-queries with no hits (an empty list on fallback) |
| `fallback` | `True` if you fell back to the original question |
| `retrieved` | the total number of hits |

**TODO 2,**
`route(question, confidence=None, threshold=0.7, always_retrieve=ALWAYS_RETRIEVE)`.

First raise `ValueError` if `threshold`, or a `confidence` that is not `None`, is
outside 0 to 1. Then return the first rule that applies:

| Rule | Return |
|---|---|
| 1. `is_multi_part(question)` | `Route("decompose", "multi-part question")` |
| 2. a pattern matches with `re.search(..., re.IGNORECASE)` (use the first) | `Route("retrieve", "forced by pattern <pattern>")` |
| 3. `confidence is None` | `Route("ask", "confidence needed")` |
| 4. `confidence >= threshold` | `Route("parametric", "confidence 0.90 >= 0.70")` |
| 5. otherwise | `Route("retrieve", "confidence 0.60 < 0.70")` |

In rules 4 and 5 both numbers are your values formatted with `:.2f`.

**How your functions are used.** The provided `run_adaptive(llm, question)` calls
`route` once without a confidence:

- `decompose`: ask the model for sub-queries, call `gather_evidence`, synthesize
  (2 calls).
- `retrieve`: one search, then synthesize (1 call; none if nothing is found).
- `ask`: the model answers from memory and rates itself HIGH, MEDIUM, or LOW
  (scored 0.9, 0.6, 0.3; no readable rating scores 0.5). `route` is called again
  with that score. A `parametric` result keeps the memory answer. Otherwise it
  searches and synthesizes (2 calls), or keeps the memory answer if the search
  finds nothing.

When both TODOs pass, run these three:

1. `synthesize(llm, W1, gather_evidence(W1, list(SUBQUERIES_W1)))` (1 call).
   Compare `facts_found` with Step 4.
2. `compare_strategies()`: an offline replay of eight questions with no model
   calls. Its confidence labels and "from memory" answers are hand-written, so
   everyone gets the same table.
3. `run_workload_live(llm)` (at most 12 calls): the actions and labels your model
   really produces.

### Hint Ladder

**Hint 1 (Gentle):** An empty sub-query is information, not an error. What should
happen when every sub-query comes back empty?

**Hint 2 (Moderate):**
- TODO 1: a `seen` set of lowercased strings, nested `enumerate(..., start=1)`,
  and `if not any(results)`.
- TODO 2: validate, then one `return` per rule, in order.

**Hint 3 (Strong):**
- TODO 1: `results = retrieve_all(clean, search_fn, k_per) if clean else []`; on
  fallback, `clean, results = [question], [search_fn(question, fallback_k)]`;
  then `refs[f"{i}.{j}"] = cid`.
- TODO 2: `for p in always_retrieve: if re.search(p, question, re.IGNORECASE):
  return Route("retrieve", f"forced by pattern {p}")`.

**Solution:** see `solution.py`. Try to get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=3)`: all 19
      Layer 1 tests print `ok` (6 guided, 6 for TODO 1, 7 for TODO 2), with no
      edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too, or are reported as
      skipped with a printed reason when no backend exists. They make at most 10
      model calls: decompositions cover at least 3 of 4 needs in 2 of 3 runs; the
      decomposed answer states both prices with valid references and the standard
      answer states neither; and the router saves calls on easy questions.
- [ ] `compare_strategies()` prints `adaptive t=0.70` with coverage 0.875,
      787.5 ms, and 10 calls, and the calls on all `labkit.report()` lines add up
      to 30 or fewer.

Failing tests are named after their TODO. The last TODO 2 test,
`test_todo2_pinned_workload_table`, needs both TODOs.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Step 1 prints what one search
finds for the compound question, and the Analyst cell near the end prints the
reference solution's strategy table (no model calls). Read both and answer:

1. Should the help desk decompose every question?
2. In the replay, W7 ("How long does the program keep job logs?") was answered
   from memory as "30 days" with HIGH confidence, but the program keeps logs for
   400 days. Would you raise the threshold to 0.95, or add an always-retrieve
   pattern for job logs?
3. What should happen when every sub-query returns nothing?

<details>
<summary>Answers</summary>

1. No. Decomposing everything reaches 1.000 coverage, but at 1400 ms and 16 calls,
   against 800 ms and 8 calls for standard retrieval. Only W1 needed it, and the
   adaptive router keeps W1's 4 of 4 needs at an average of 787.5 ms.
2. The pattern. Both reach 1.000 coverage with no unsupported answers, but the
   higher threshold costs 1037.5 ms and 12 calls, and sends passages about latency
   and reservations to answer "What is 15 percent of 240?". The pattern costs
   825 ms and 10 calls. A pattern only fixes the mistake you found, so keep
   auditing memory answers.
3. Fall back to the original question and mark the result `fallback=True`. For the
   compound question that covers 2 of 4 needs (Step 1): better than nothing, not
   good. Log it, then fix the decomposition prompt or the routing.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini with the printed strategy table: "Here is a table comparing retrieval
strategies by coverage, latency, and model calls. As my advisor, which should we
launch, and what should we audit weekly?"

## Independent challenge (optional, no solution provided)

1. **Dependent sub-queries** (compare least-to-most prompting): "What does the
   cheaper-per-job instance cost per GPU hour?" needs one answer before the next
   search. Let the model declare which sub-query depends on which, and before
   running anything reject unknown ids and cycles and cap the number of steps.
   Compare calls and latency with the parallel version.
2. **Decomposition validation:** fall back when the sub-queries drop an important
   word of the question, such as "fine-tuning".
3. **Reranking** (Chapter 6.6A's topic): rescore W1's evidence with at most six
   pointwise model calls, or a CPU
   [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
4. **Type routing:** replace `is_multi_part` with a one-call, five-type model
   classifier, as in the chapter's pattern-based retrieval routing.

## Key Points

- Focused sub-queries covered 4 of 4 needs; the blended query covered 2.
- Decomposition adds a model call and 600 ms that parallel retrieval cannot hide,
  so route only compound questions to it.
- Per-sub-query counts expose a bad decomposition. When every sub-query comes back
  empty, fall back to the original question.
- Self-rated confidence can be confidently wrong about organization-specific
  facts. Patterns and audits fix that more cheaply than a higher global threshold.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Explain blending and parser failure | 6.6: semantic blending; decomposition with robust list parsing | We Do, Steps 1, 2, 4 | `test_lab.py::TestGuided.test_blended_query_misses_prices`, `TestGuided.test_parser_handles_chapter_failure_modes` |
| Gather decomposed evidence with fallback | 6.6: parallel retrieval, sections, references, counts, fallback | You Do, TODO 1; We Do, Step 3 | `test_lab.py::TestTodo1GatherEvidence` (all 6) |
| Implement the adaptive router | 6.6: confidence threshold, pattern overrides, parametric fallback | You Do, TODO 2 | `test_lab.py::TestTodo2Route` (all but the workload table) |
| Compare strategies; fix miscalibration | 6.6: over-decomposition and cost versus coverage; auditing confidence | `compare_strategies()`, `run_workload_live`; Analyst path | `test_lab.py::TestTodo2Route.test_todo2_pinned_workload_table`; `TestLive` (all 3) |

## Further reading

- Denny Zhou et al., "Least-to-Most Prompting Enables Complex Reasoning in Large
  Language Models," ICLR 2023, [arXiv:2205.10625](https://arxiv.org/abs/2205.10625).
- Soyeong Jeong et al., "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large
  Language Models through Question Complexity," NAACL 2024,
  [arXiv:2403.14403](https://arxiv.org/abs/2403.14403).
- Saurav Kadavath et al., "Language Models (Mostly) Know What They Know," 2022,
  [arXiv:2207.05221](https://arxiv.org/abs/2207.05221).
