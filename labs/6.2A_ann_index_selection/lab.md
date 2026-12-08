---
title: "Measure ANN Recall Against Exact Search and Pick Index Settings per Query Class"
chapter: "6.2A"
knowledge_items:
  - "6.2A: exact nearest-neighbor search cost O(N x D) versus approximate (ANN) search, and ANN accuracy measured as Recall@10 against exact search on your own data"
  - "6.2A: HNSW parameters: M (connectivity versus memory and query cost), efConstruction (one-time build quality), and ef (runtime accuracy dial, per query, ef >= k)"
  - "6.2A: cosine, L2, and dot-product metrics; identical rankings on normalized vectors and magnitude bias of dot product on unnormalized vectors"
  - "6.2A: practical decision framework: start from defaults, then choose index settings from measured recall and cost rather than published figures"
prerequisites:
  - "Chapter 6.2A read first (sections on exact search, HNSW, HNSW parameters, and distance metrics)"
  - "Comfortable reading Python lists, dicts, loops, and sorting"
  - "A Google account for Colab, or Python 3.10+ locally; no API key and no vector database install are needed"
learning_objectives:
  - "Implement exact top-k search under cosine, dot-product, and L2 metrics and show when the three rankings agree"
  - "Compute Recall@k of an approximate result against exact search"
  - "Sweep HNSW search depth (ef) for several M values and tabulate recall, distance computations per query, and graph memory"
  - "Choose flat or HNSW, one build-time M, and a per-class runtime ef from measured numbers, under recall targets, a traffic mix, and a memory cap"
estimated_lab_time: "45-55 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 6.2A: Pick Vector Index Settings from Measured Recall

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.2A_ann_index_selection/lab.ipynb)

> **Synthetic data only.** PolicyDesk, its passages, and its queries are made up.
> Do not paste agency data into the lab or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Find the true nearest neighbors by exact search with cosine, dot product and
   L2 distance, and show when the three give the same answer.
2. Measure Recall@10: how many of the true top 10 a faster, approximate search
   actually found.
3. Sweep the HNSW search depth (`ef`) for several values of `M`, and tabulate
   recall, work per query, and memory.
4. Choose between flat search and HNSW, one `M` to build with, and an `ef` for
   each kind of query, from your own measurements.

## Scenario

You are on the search team for *PolicyDesk*, a fictional state agency assistant
that answers staff questions from policy passages. You have a 2,000-passage
sample of the collection, embedded by a service that returns **unnormalized**
vectors. A vendor demo promises "95% accuracy at default settings", and a
colleague wants dot product "because it is 50% faster."

Staff send three kinds of queries: autocomplete (60% of traffic, needs
Recall@10 ≥ 0.85), standard search (35%, ≥ 0.95), and compliance research
(5%, ≥ 0.99). Before the team commits to a configuration, leadership wants the
cheapest settings that meet every target, measured on your own vectors. If you
pick wrong, compliance research misses governing passages, or you pay for an
index you did not need.

**Words you need.**

- A **vector** (embedding) is a list of numbers that stands for a passage. A
  search returns the k passages whose vectors are closest to the query's vector.
- **Exact (flat) search** compares the query with every vector: N comparisons
  of D numbers each.
- **ANN** (approximate nearest neighbor) search looks at only some vectors. It is
  cheaper and sometimes misses. **Recall@10** is the share of the true top 10
  that it found.
- **HNSW** is an ANN index built as a graph in layers. Every vector is on
  layer 0; each higher layer holds far fewer. A search walks from node to closer
  node on the sparse top layers, drops down, and finishes with a wider search on
  layer 0.
- **M** is how many links a node gets, and **efConstruction** is how many
  candidates are considered while linking it. Both are fixed when you build.
  **ef** is how many candidates a search keeps. You set it per query, and it must
  be at least k.
- **Cosine** compares direction only. **Dot product** is also affected by vector
  length. **L2** is straight-line distance. A **normalized** vector has been
  scaled to length 1.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and its helper kit. `labkit.doctor()` may report no model
backend; that is fine, because no cell calls a model. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+ and nothing else (`requirements.txt` holds
only comments).

```bash
cd labs/6.2A_ann_index_selection
python3 starter.py     # the We Do steps, your TODO status, and the report
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: four TODOs |
| `solution.py` | Reference implementation |
| `test_lab.py` | The self-check |
| `vectors_data.py`, `data/truth_top10.json` | The synthetic vectors, and the true top 10 for each of the 50 queries |
| `hnsw_index.py` | A small teaching HNSW index in plain Python |
| `report_tools.py` | The demos and the report |

**Scale note.** 2,000 vectors of 32 numbers stand in for a real collection of,
say, 1,024-dimension embeddings. The method transfers; the numbers do not. The
lab measures cost as **distance computations per query**, which is exactly
repeatable. Real latency also depends on memory, hardware, and the library.
"Graph bytes per vector" counts only the 4-byte neighbor numbers. Here the graph
(about 53 bytes at `M=8`) is large next to a 32-number vector (128 bytes as
32-bit floats); with 1,024 numbers per vector, the vectors dominate.

## We Do: look before you tune

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). All the code in these steps is provided, and the true
top 10 comes from `data/truth_top10.json`.

**Step 1: look at the collection.** Run `show_corpus()`.

```text
PolicyDesk sample: N=2000 passages, D=32 numbers each
Test queries: 50
Raw vector length: min 2.6358, mean 8.053, max 16.2255
```

*Why this matters:* the longest vector is six times the shortest, and in this
sample length is random noise that says nothing about meaning. Which metric will
that hurt?

**Step 2: build one HNSW index.** Run `index = demo_hnsw()`. The vectors are
normalized first.

```text
HNSW M=8, efConstruction=100, on the normalized passages
  nodes on layers 0 to 4: [2000, 234, 34, 2, 2]
  graph memory: 52.7 bytes per vector
  query 0, ef=10: 153 distance computations, found 7 of 10
  query 0, ef=40: 360 distance computations, found 10 of 10
  query 0, flat (exact) search: 2000 distance computations
```

*Why this matters:* this is the chapter's layered picture in numbers. Each layer
holds roughly one node in `M` of the layer below. The same index answered at
`ef=10` and `ef=40`: `ef` turns without a rebuild.

**Step 3: pay more while building.** Run `demo_build_quality()`.

```text
M=8, searched at ef=40, built two ways
efConstruction | build distances | Recall@10 | distances/query
            16 |         566,617 |     0.932 | 338.0
           100 |       1,369,916 |     0.954 | 374.2
```

*Why this matters:* the extra build work is paid once and improves the graph that
every query walks. Read the last column too: at the same `ef`, the better graph
also computes a few more distances per query, so compare graphs at equal cost
before you call the whole gain free. (It does stay ahead: at `ef=60` the first
graph reaches 0.966 with about 448 distances, while at `ef=48` the second reaches
0.974 with about 425.)

**Step 4: break the `ef` rule.** With the index from Step 2:

```python
from vectors_data import normalized_corpus
index.search(normalized_corpus()[1][0], k=10, ef=5)
```

It raises `ValueError: ef (5) must be at least k (10)`. *Why this matters:* the
chapter calls `ef < k` a common mistake. Libraries differ: hnswlib, for example,
does not complain and silently searches with `max(ef, k)`, so check what yours
does.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing
and 17 tests reported as `ERROR` with `NotImplementedError: TODO n`. The errors
are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `dot(a, b)` and `norm(a)` are
already imported for you.

- **TODO 1, `exact_search(vectors, query, k, metric="cosine")`.** Return the
  positions (indices) of the k best vectors, best first.
  - `"cosine"` and `"dot"`: highest score first. `"l2"`: smallest Euclidean
    distance first.
  - Equal scores: the lower index comes first. If k is larger than the number of
    vectors, return all of them.
  - Under cosine, a zero-length vector (or query) scores 0.0.
  - Raise `ValueError` for an unknown metric, `k < 1`, or a vector whose size
    differs from the query's.
- **TODO 2, `recall_at_k(approx_ids, exact_ids, k)`.** Return how many ids the
  first k of `approx_ids` and the first k of `exact_ids` share, divided by k. A
  short approximate list counts the missing places as misses, and a repeated id
  counts once. Raise `ValueError` if `k < 1` or `len(exact_ids) < k`.
- **TODO 3, `sweep(index, queries, truth, k, efs)`.** `truth[i]` is the exact
  answer for `queries[i]`.
  - Before any search, raise `ValueError` if `queries` and `truth` differ in
    length, if there are no queries, or if any `ef` is below k.
  - For each `ef`, in order, call `index.search(query, k, ef)` for every query.
    It returns `(ids, dist_count)`.
  - Return one dictionary per `ef` with the keys `"M"` (`index.M`), `"ef"`,
    `"recall"` (mean, rounded to 3 decimals), `"dists_per_query"` (mean, 1
    decimal), and `"graph_bytes_per_vector"`
    (`index.graph_bytes() / len(index)`, 1 decimal).
- **TODO 4, `plan_index(rows, classes, n_vectors, max_graph_bytes_per_vector=None)`.**
  `rows` are rows from your sweep, possibly for several `M`. `classes` maps a
  name to `{"target": recall needed, "share": share of traffic}`.
  1. Raise `ValueError` if the shares do not sum to 1 (within 1e-9) or a target
     is not above 0 and at most 1.
  2. Group the rows by `M`. Skip an `M` whose graph bytes per vector are over the
     cap, when there is a cap.
  3. For each class, among that `M`'s rows with `recall >= target`, pick the one
     with the fewest `dists_per_query` (tie: the smaller `ef`). If any class has
     no such row, that `M` is not feasible.
  4. The weighted cost of an `M` is the sum of `share * dists_per_query` over the
     classes, rounded to 1 decimal. The lowest cost wins (tie: fewer graph bytes,
     then the smaller `M`).
  5. Return `{"index": "hnsw", "M": ..., "ef": {class name: ef},
     "weighted_dists_per_query": ..., "graph_bytes_per_vector": ...,
     "reason": ...}`.
  6. If no `M` is feasible, or the winning cost is not below `n_vectors` (flat
     search costs exactly that), return `{"index": "flat", "M": None, "ef": {},
     "weighted_dists_per_query": float(n_vectors), "graph_bytes_per_vector": 0.0,
     "reason": ...}`. The reason must contain `no feasible M` in the first case
     and `flat is cheaper` in the second.

Then run `selection_report()`. It builds five indexes, so give it up to a
minute. It prints: (a) how often the three metrics agree, (b) a sweep of 15 settings plus flat
search, (c) your plan without a memory cap and with a 40-byte cap, and (d) how
the cost grows with the collection.

### Hint Ladder

**Hint 1 (Gentle):** "Approximate" only means something next to an exact answer.
Which function must you trust before any other number? Which settings are fixed
at build time, and which can change per query?

**Hint 2 (Moderate):**
- TODO 1: sort by `(-score, index)`, or by `(distance, index)` for L2.
- TODO 2: set intersection.
- TODO 3: validate first, then keep two running totals per `ef`.
- TODO 4: collect the rows into `{m: [rows]}`, then for each class use
  `min(ok, key=lambda r: (r["dists_per_query"], r["ef"]))`.

**Hint 3 (Strong):**
- TODO 1: cosine is `dot(a, b) / (norm(a) * norm(b))`; guard the zero length.
- TODO 4:

```text
check shares and targets
best = none
for m in sorted(groups):
    g = graph bytes of this group; skip if there is a cap and g > cap
    efs = {}; cost = 0
    for name, c in classes.items():
        ok = [r for r in groups[m] if r["recall"] >= c["target"]]
        if not ok: this m is not feasible
        r = min(ok, key=...)
        efs[name] = r["ef"]; cost += c["share"] * r["dists_per_query"]
    key = (round(cost, 1), g, m); keep the smallest key
then compare the best cost with n_vectors
```

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] It ends with `Ran 21 tests` and `OK`: 4 guided, 5 for TODO 1, 3 for TODO 2,
      4 for TODO 3 and 5 for TODO 4, with no edits to `test_lab.py`.
- [ ] `selection_report()` (the last part of `python3 starter.py`) prints no
      `TODO`, and shows:
  - on raw vectors, dot product agrees with cosine on **0.376** of the top 10 and
    L2 on **0.314**; on normalized vectors both are **1.000**;
  - the sweep below;
  - without a cap:
    `HNSW M=8 | ef autocomplete=20, standard=40, compliance=80 | 304.4 distance computations/query (flat: 2000) | 52.7 graph bytes/vector`;
  - with the 40-byte cap: `FLAT (no feasible M)`.
- [ ] `python3 test_lab.py --live` prints
      `No Layer 2 in this lab: every objective is verified offline.` and ends
      with `OK`. This lab never calls a model.

The sweep (Recall@10, then distance computations per query):

| M (graph bytes/vector) | ef 10 | ef 20 | ef 40 | ef 80 | ef 160 |
|---|---|---|---|---|---|
| 4 (30.5) | 0.516, 100.4 | 0.658, 142.2 | 0.822, 220.1 | 0.930, 363.4 | 0.982, 617.1 |
| 8 (52.7) | 0.724, 160.7 | 0.854, 238.5 | 0.954, 374.2 | 0.992, 606.3 | 1.000, 966.8 |
| 16 (91.4) | 0.868, 243.7 | 0.948, 371.0 | 0.996, 585.9 | 1.000, 911.8 | 1.000, 1334.5 |

Flat search: recall 1.000, 2000.0 distance computations, no graph memory.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. TODO 3 builds on TODO 2, so finish them in order.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution's `selection_report()`. (Cells above it will say which
TODOs are unfinished, and the self-check cell will show errors; that is
expected.) Read the report and answer:

1. What does the plan pick, and what does it cost per query?
2. Should the team switch to dot product for speed?
3. When is no ANN index the right answer?

<details>
<summary>Answers</summary>

1. HNSW with `M=8`, searching with `ef` 20 for autocomplete, 40 for standard
   search and 80 for compliance research. That is 304.4 distance computations per
   query on average against flat search's 2,000 (about 6.6 times fewer), for
   52.7 bytes of graph per vector.
2. Only after normalizing at ingest. On the raw vectors, dot product's top 10
   matched cosine's only 37.6% of the time, because it preferred long vectors
   (mean length 12.4 against 8.2). Normalized, all three metrics agree 100%.
3. When flat search is cheaper, or the memory cap rules out every `M` that meets
   the targets. Flat cost grows in step with the collection (500 to 2,000 here)
   while HNSW grew only from 280.4 to 374.2. For a small collection, flat search
   (for example a pgvector table with no vector index) is the simplest choice: it
   never misses and needs no graph. The lab counts distances, so HNSW "wins" even
   at 2,000 vectors, where a real exact scan is already fast. Compare managed and
   self-hosted ANN databases once your scale needs an ANN index.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with tables (b) and (c) from your run: "Here are measured recall and cost
figures for vector index settings on our test collection. As my advisor, what
should we ask a vector database vendor before accepting their published recall
figures, and what must we re-measure when the collection grows 500 times?"

## Independent challenge (optional, no solution provided)

1. **Filtered search.** Give passage `i` the category `i % 50`. For a 1-in-50
   filter, compare post-filtering (HNSW search, then drop the non-matches) with
   pre-filtering (exact search over the matching passages) across several `ef`.
   Find where recall falls off a cliff (chapter §Qdrant).
2. **IVF.** Use passages 0 to 19 as centroids, assign every passage to its
   closest one, and search only the `nprobe` closest groups for `nprobe` in
   1, 2, 4, 8. Compare with HNSW `M=8` at equal distance computations.
3. **Memory at scale.** Estimate graph plus 32-bit-float memory for 1 million
   vectors of 1,024 numbers at the chapter's `M=24`. (Lab 6.2B builds a full
   sizing calculator.)
4. **A real library.** `%pip install faiss-cpu` or `hnswlib`, rebuild with
   `M=8`, compare the recall curve, and check what happens when `ef < k`.
5. **The chapter's defaults.** Build `M=16`, `efConstruction=200` and search with
   `ef=100`. Do they meet every target, and what do they cost compared with your
   plan?

## Key Points

- Exact search is the ground truth. It costs N distance computations per query:
  fine for a small collection, too slow for millions.
- Report ANN accuracy as Recall@10 against exact search on your own vectors.
  Here `M=8` with `ef=40` gave 0.954; your data will differ.
- `M` and `efConstruction` are fixed at build time (in Milvus they sit in
  `index_params`; Weaviate calls `M` `maxConnections`). `ef` is set at query time
  (Milvus `search_params`), so one index can serve each kind of query at its own
  `ef`.
- Normalize at ingest, and cosine, dot product and L2 rank identically. On raw
  vectors, dot product favored long ones and matched cosine on only 37.6% of the
  top 10. (Here length is noise. If your embedding model's vector length carries
  meaning, test before you throw it away.)
- Targets, traffic and memory decide. A tight memory cap, or a small collection,
  can make "flat" the answer.
- A choice is only as good as its measurement. Autocomplete clears its 0.85
  target by 0.004, which is 2 neighbors out of 500, and a fixed setting (`M=8`,
  `ef=40`) lost recall as the collection grew (0.976 at 500 passages, 0.954 at
  2,000). Use more queries (the chapter suggests 200 to 500), keep a margin, and
  re-measure.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Exact search under three metrics | 6.2A: cosine, L2, dot; normalized equivalence; magnitude bias | We Do, Step 1; TODO 1 | `test_lab.py::TestTodo1ExactSearch` (all 5); report table (a) |
| Recall@k against exact search | 6.2A: exact versus ANN, Recall@10 against exact search | We Do, Step 2; TODO 2 | `test_lab.py::TestTodo2Recall` (all 3) |
| Sweep `ef` for several `M` | 6.2A: HNSW `M`, `efConstruction`, `ef` (`ef` at least k) | We Do, Steps 2 to 4; TODO 3 | `test_lab.py::TestTodo3Sweep` (all 4); `TestGuided.test_hnsw_reference_point` |
| Choose flat or HNSW, `M`, and an `ef` per class | 6.2A: decision framework from measured numbers | TODO 4; `selection_report()` | `test_lab.py::TestTodo4PlanIndex` (all 5); report plan line |

## Further reading

- Yu. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest
  neighbor search using Hierarchical Navigable Small World graphs,"
  [arXiv:1603.09320](https://arxiv.org/abs/1603.09320). The algorithm the chapter
  describes.
- hnswlib, [HNSW algorithm parameters](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md):
  how one widely used library explains `M`, `ef_construction` and `ef`.
- [pgvector](https://github.com/pgvector/pgvector): exact search by default,
  optional approximate indexes, and how filtering interacts with them.
