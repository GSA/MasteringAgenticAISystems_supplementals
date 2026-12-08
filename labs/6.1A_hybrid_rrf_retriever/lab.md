---
title: "Fuse Keyword and Embedding Retrieval with Reciprocal Rank Fusion and Measure Recall@3 and MRR on a Permit Help Desk"
chapter: "6.1A"
knowledge_items:
  - "6.1A: dense embedding blind spots (specialized terminology, exact phrases, rare entity names) versus sparse BM25 strengths, and why they are complementary"
  - "6.1A: Reciprocal Rank Fusion with constant 60 and alpha fusion weight; score accumulation for documents found by both retrievers"
  - "6.1A: tuning the fusion weight alpha with evaluation metrics on representative labeled queries (recall@k, MRR)"
  - "6.1A: embeddings as vectors compared by cosine similarity, enabling semantic matching beyond keywords"
prerequisites:
  - "Chapter 6.1A read first; no earlier lab required"
  - "Comfortable reading Python lists, dicts, and sorting"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Explain from printed rankings why a concept-based (dense) retriever and BM25 each miss a different kind of question"
  - "Implement weighted Reciprocal Rank Fusion with constant 60, deterministic tie-breaking, and input validation"
  - "Implement recall@k and MRR@k over a labeled question set and use them to compare dense, BM25, and hybrid retrieval across alpha values"
  - "Show with a real model that a retrieval miss becomes a NOT FOUND or wrong answer, and check that answers cite only retrieved passages"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "sentence-transformers==5.7.0 (optional cell only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 6.1A: Hybrid Retrieval with Reciprocal Rank Fusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.1A_hybrid_rrf_retriever/lab.ipynb)

> **Synthetic data only.** Riverbend County, its permit office, forms, and fees
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Explain, from printed rankings, why an embedding-style retriever and a
   keyword retriever (BM25) each miss a different kind of question.
2. Combine two rankings with weighted Reciprocal Rank Fusion (constant 60),
   with a fixed rule for ties and checks on bad input.
3. Measure recall@3 and MRR@3 on labeled questions and use them to compare
   dense, keyword, and hybrid retrieval at several fusion weights.
4. Show with a real model that a missed passage turns into a NOT FOUND or wrong
   answer, and check that answers cite only passages the model was given.

## Scenario

You support the help-desk assistant for *Riverbend County Permits*, a fictional
county permit office. Residents ask in their own words ("my permit lapsed, can I
extend it?") or quote a form code ("what does PX-4471 cost?"). The team's
embedding search handles the first kind but keeps confusing PX-4471, PX-4417, and
PX-4711, and a wrong fee quote means a rejected application. Before launch, you
must show with numbers whether adding keyword search through Reciprocal Rank
Fusion fixes this, and which fusion weight to ship.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and, for the model steps, one backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model steps and Layer 2 still works.

```bash
cd labs/6.1A_hybrid_rrf_retriever
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**The "embedding" here is a stand-in.** Colab's built-in model offers no
embeddings, so the graded dense retriever is a hand-built 11-concept vector:
each word in a small lexicon counts toward one concept, and every other word,
including every form code, counts for nothing. Real embedding models learn
hundreds or thousands of dimensions (the chapter's examples start at 384 in
MiniLM), and their misses are fuzzier than this one's. An optional notebook cell
repeats the measurement with a real model.

You edit `starter.py`. Read, but don't change, `retrievers.py` (the two
retrievers and the answer check) and `permit_kb.py` (the passages and questions).

## We Do: two retrievers, two blind spots

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: meet the knowledge base.** Run `show_kb()`. It prints the 15 passages
(ID, document, title, word count) and the 8 labeled questions. Each question has
one *gold* passage that answers it, and a kind: `paraphrase` (the resident's own
words), `exact` (quotes a form code), or `both`. *Why this matters:* every claim
you make later is measured against these labels. The chapter's advice is to
measure performance on representative queries before changing the retriever.

**Step 2: watch each retriever fail.** Run `explain("Q2")`, then
`explain("Q5")`.

- Q2 ("Will the county reimburse me if I cancel?"): dense finds `KB-08#1`
  (0.866025). BM25 finds nothing, because no word overlaps.
- Q5 ("What do I need for TR-0815?"): BM25 finds `KB-06#1` (2.441614). Dense
  finds nothing, because a form code carries no meaning to it.

*Why this matters:* this is the chapter's "rare entity names" blind spot on one
side, and the limit of exact word matching on the other.

**Step 3: look at a vector.** Run
`print(embed("What does form PX-4471 cost?"))`. Two of the 11 numbers are
0.707107 (the FEE and FORM concepts); the rest are 0. PX-4471 adds nothing, so
nothing in the query vector points at the PX-4471 passage rather than the
PX-4417 or PX-4711 one. *Why this matters:* cosine similarity compares the
directions of vectors. Real models do this in learned dimensions, and a code
they have rarely seen is likewise easy to blur.

**Step 4: a miss reaches the answer (2 model calls).** The notebook asks the
model "Which form is PX-4417?" (Q6) twice, with different passages:
`answer_with_context(llm, "Q6", ids)`.

- With the dense top 3, expect NOT FOUND or a wrong form.
- With the BM25 top 3, expect "food truck" with the citation `[KB-03#1]`.

Your model's wording will differ. Read the printed flags: `grounded` means the
answer is NOT FOUND, or cites at least one passage and only passages it was
given; `has_fact` means the expected words appear. *Why this matters:* the facts
are invented, so the model can state them only if the right passage was
retrieved. Note what `grounded` does not check: that the cited passage really
says what the answer claims.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
11 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: fuse, then measure

### Task

Implement the two functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1,
  `rrf_fuse(dense_ids: list[str], sparse_ids: list[str], alpha: float = 0.5, k: int = 3, c: int = 60) -> list[tuple[str, float]]`.**
  - Ranks are 1-based. Rank r in `dense_ids` adds `alpha/(c+r)`; rank r in
    `sparse_ids` adds `(1-alpha)/(c+r)`; an ID in both lists gets both.
  - So `alpha` near 1.0 favors dense, near 0.0 favors keywords, and 0.5 weighs
    them equally.
  - Round scores to 6 decimals, drop zero scores, sort by score (highest first)
    then by ID, and return at most `k` pairs.
  - Raise `ValueError` if `alpha` is outside 0 to 1, `k < 1`, or a list repeats
    an ID. Empty lists are allowed.
- **TODO 2, `evaluate(search_fn, questions, k: int = 3) -> dict`.**
  - `search_fn(text)` returns `[(chunk_id, score), ...]`, best first. Use only
    the first `k` IDs.
  - A question's *rank* is the 1-based position of its `gold` ID within them, or
    0 if it is not there.
  - Return `{"recall@k": hits / n, "mrr": mean of 1/rank (0 for a miss), "ranks": {qid: rank}}`,
    with both numbers rounded to 6 decimals. The key is the text `"recall@k"`
    whatever `k` is.
  - Raise `ValueError` for an empty question list or `k < 1`.

The provided `hybrid_search` takes `2k` candidates from each retriever and fuses
them with your function. Once both TODOs pass, run `compare_table()`. It scores
dense, BM25, and hybrid at `alpha` 0.25, 0.50, and 0.75, plus a TF-IDF row from
the lab kit for reference. Pick an `alpha` and justify it in one sentence.
Finally, answer Q6 with the hybrid top 3 (1 model call).

### Hint Ladder

**Hint 1 (Gentle):** A rank is a vote. What should happen to a passage both
retrievers like, compared with one that only one retriever puts first?

**Hint 2 (Moderate):**
- TODO 1: one score dict, `enumerate(lst, start=1)`, and
  `key=lambda x: (-x[1], x[0])` for the sort.
- TODO 2: `ids = [d for d, _ in search_fn(q["question"])][:k]`, then
  `ids.index(q["gold"]) + 1` when the gold ID is present.

**Hint 3 (Strong):**
- TODO 1: validate first (`len(set(x)) != len(x)` finds repeats). For dense,
  `s[d] = s.get(d, 0) + alpha / (c + r)`; likewise with `1 - alpha` for sparse.
  Then `[(d, round(v, 6)) for d, v in s.items() if round(v, 6) > 0]`, sort, and
  slice `[:k]`.
- TODO 2: `hits += rank > 0`; `rr += 1 / rank if rank else 0`; divide both by
  `len(questions)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 19 tests` and `OK (skipped=3)`: all
      16 Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 5 for TODO 2), with no
      edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass, or skip with a printed
      reason when no model backend exists (Colab always has one). They require:
      at least 3 of 4 hybrid-context answers contain the fact, cite the gold
      passage, and are grounded; neither of 2 dense-context answers contains the
      fact; and at least 5 of the 6 answers are grounded. A failed or empty
      model reply fails the check; if the model is rate-limited, wait and run it
      again.
- [ ] `compare_table()` prints `hybrid a=0.50` with recall@3 `1.000` and MRR@3
      `0.729`, and the `calls` counts printed by `labkit.report()` add up to 20
      or fewer (running every notebook cell once uses 9).

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. `test_todo2_pinned_table` scores the hybrid rows too, so it needs both TODOs.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Cells that need your code
print `TODO n not finished`, and the self-check cells show errors; that is
expected. The analyst cell near the end runs the reference solution's
`compare_table()` and reprints the two Q6 answers from Step 4. Read them and
answer:

1. Should the help desk ship one retriever or both?
2. `alpha` 0.25 has a higher MRR than 0.5. Should you change the default?
3. What did the model say about PX-4417 with the dense passages? If it said NOT
   FOUND or named the wrong form, is that a model problem?

<details>
<summary>Answers</summary>

1. Both. Alone, each scores recall@3 0.625, on different question kinds: dense
   finds 3 of 3 paraphrases and 0 of 3 code lookups, BM25 the reverse. Hybrid at
   `alpha` 0.5 scores 1.000.
2. Not yet. MRR is 0.875 at 0.25 and 0.729 at 0.5, but the whole difference
   comes from two form-code questions (Q4 and Q6), and 3 of the 8 questions are
   code lookups, which favor keywords. Re-test on a larger set that matches the
   real mix of questions first.
3. No. The right passage, `KB-03#1`, was not among the three the model received.
   Fix retrieval first.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table your run printed: "Here is a table comparing
keyword search, a simplified embedding stand-in, and hybrid search on 8 labeled
help-desk questions. As my advisor, which should we launch with, what fusion
weight, and what evidence would make us change it?"

## Independent challenge (optional, no solution provided)

1. **Real embeddings.** Run the optional notebook cell, which downloads
   `all-MiniLM-L6-v2` (about 90 MB) and repeats the measurement. Does the
   PX-4471 / PX-4417 confusion survive?
2. **Matryoshka truncation.** Cut the MiniLM vectors to 128 dimensions,
   renormalize, and measure again. Why doesn't the chapter's claim about
   truncation carry over to a model that was not trained for it?
3. **Chunking (Chapter 6.3A).** Re-chunk each document with a 12-word window and
   4-word overlap (the pattern in
   `code_examples/Part_06_Chapter_6.1C_05_sliding_window_chunking.py`), update
   the gold IDs, and compare recall@3.
4. **Candidate depth.** Write a variant of `hybrid_search` that takes only `k`
   candidates from each retriever instead of `2k`, and pass it to `evaluate`
   (leave `hybrid_search` itself alone). Even on these 15 passages, recall@3 at `alpha`
   0.25 drops from 1.000 to 0.875, while at 0.5 the scores don't move. Explain
   which question is lost, then add 30 distractor passages with a seeded
   generator and compare again.

## Key Points

- Dense and keyword retrieval fail on different questions. Here each finds 5 of
  8, and they miss different ones.
- RRF needs only ranks, not comparable scores. Agreement wins: a passage ranked
  2nd by both (0.016129) beats one ranked 1st by only one (0.008197).
- `alpha` is a tunable bet on your mix of questions. Measure it on labeled
  questions, and distrust a winner picked from only 8.
- A model told to answer only from its passages should say NOT FOUND when
  retrieval misses, so check what was retrieved before blaming the model.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Explain each retriever's blind spot | 6.1A: dense blind spots versus BM25; 6.1A: embeddings and cosine similarity | We Do, Steps 2 and 3 | `TestGuided.test_dense_matches_paraphrase`, `test_bm25_finds_code_dense_misses` |
| Implement weighted RRF | 6.1A: RRF with constant 60 and alpha | You Do, TODO 1 | `TestTodo1RrfFuse` (all 6) |
| Evaluate and tune alpha | 6.1A: tuning alpha with evaluation metrics | You Do, TODO 2; `compare_table()` | `TestTodo2Evaluate` (all 5, including `test_todo2_pinned_table`) |
| Show that retrieval misses reach answers; check citations | 6.1A: dense blind spots versus BM25 | We Do, Step 4; You Do, final step | `TestGuided.test_check_answer_rules`; `TestLive` (all 3) |

## Further reading

- G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal Rank Fusion
  Outperforms Condorcet and Individual Rank Learning Methods," SIGIR 2009,
  [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
  ([author's copy](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)).
  The source of the constant 60, with ranks starting at 1. The paper's formula
  has no `alpha`; the weighting is the chapter's variant. The chapter's code
  example numbers ranks from 0, which changes the scores but not the results
  measured in this lab.
- S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and
  Beyond," *Foundations and Trends in Information Retrieval*, 2009,
  [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019).
- A. Kusupati et al., "Matryoshka Representation Learning,"
  [arXiv:2205.13147](https://arxiv.org/abs/2205.13147).
- N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks," [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
