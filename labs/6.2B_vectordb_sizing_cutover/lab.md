---
title: "Size a Vector Database Cluster and Gate an Embedding-Model Cutover Behind an Alias"
chapter: "6.2B"
knowledge_items:
  - "6.2B: memory sizing for a production vector collection (vectors × dimensions × 4 bytes plus HNSW links per maxConnections) checked against container memory limits, reservations, and the memory > 90% alert"
  - "6.2B: replication factor and node count in a clustered deployment and their effect on per-node memory"
  - "6.2B: pre-deployment validation: capture baseline metrics before a new schema version and compare after (golden-set recall, p95 latency against the 200 ms alert, object counts)"
  - "6.2B: idempotent schema creation with pre-computed embeddings, so a vectorizer change requires a new, fully re-embedded collection"
prerequisites:
  - "Chapter 6.2B read first (Chapter 6.2A helps with HNSW terms but is not required)"
  - "Comfortable reading Python functions, dicts, and sets"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed"
learning_objectives:
  - "Estimate per-node memory for an HNSW vector collection from object count, dimensions, maxConnections, replication factor, and node count, and test it against vendor-recorded figures and a container memory limit"
  - "Measure golden-set recall@10 through a stable alias and show that querying with the wrong embedding model fails loudly (dimension mismatch) or silently (same dimensions)"
  - "Rehearse a re-embedding migration into a versioned collection with and without dual writes, and identify missing and resurrected document IDs"
  - "Implement a cutover gate that returns SWAP or HOLD with reasons (model, parity, recall, p95 latency, dual-run memory), then swap and roll back the alias"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 6.2B: Vector Database Sizing and Cutover Gate

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.2B_vectordb_sizing_cutover/lab.ipynb)

> **Synthetic data only.** Every document, person, and system in this lab is made
> up, and so is every measurement. Do not paste agency data into the lab or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Estimate how much memory each node needs for a vector collection, from the
   number of vectors, their dimensions, the HNSW setting `maxConnections`, the
   replication factor and the node count, and compare it with a memory limit.
2. Measure golden-set recall@10 through a stable alias, and show that querying
   with the wrong embedding model fails either loudly or silently.
3. Rehearse a move to a new embedding model, with and without dual writes, and
   name the documents that go missing or come back after being retracted.
4. Write a cutover gate that answers SWAP or HOLD with reasons, then switch the
   alias and switch it back.

## Scenario

You run the knowledge base behind *PermitAssist*, a fictional county permits
help-desk agent. Its 8 million document chunks sit in a three-node, self-hosted
vector database cluster with replication factor 2 and a 32 GiB memory limit per
node, embedded by `embed-v1` (768 dimensions). A newer model, `embed-v2` (1024
dimensions), retrieved better in an offline test, and leadership wants the switch
made this weekend with no downtime. Caseworkers keep adding and retracting
guidance during the migration, and a careless cutover either serves retracted
guidance or runs a node out of memory.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and loads the course's helper kit. No model is called, so it does
not matter whether the cell reports a model backend or prints a `SKIP` line. The
Colab machine is temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10 or later. There is nothing to install.

```bash
cd labs/6.2B_vectordb_sizing_cutover
python3 starter.py     # We Do 1, then which TODOs are unfinished
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit one file, `starter.py`. The rest is provided:

| File | What it holds |
|---|---|
| `kb_env.py` | Seeded synthetic chunks, three toy embedding models, golden queries, a synthetic load test |
| `vstore.py` | An in-memory vector store with collections, aliases and exact search |
| `walkthrough.py` | The We Do demos and the report printing |
| `gate_inputs.py` | The check that every input to your gate can be read |

The toy store uses 24-dimensional and 32-dimensional vectors (1/32 of 768 and
1024) so it runs in about a second. The memory calculator uses the production
numbers. Search in the toy store is exact, so "recall" here means how many of the
relevant chunks come back, not how well an approximate index matches exact search
(that is Lab 6.2A).

## We Do (Guided)

Run each step in the notebook, or locally with
`python3 -c "import starter; starter.show_store()"` (use the function named in the
step).

**Step 1: check the chapter's sizing sentence.** Run
`starter.chapter_sizing_check()`.

```text
10,000,000 vectors x 768 dimensions (here GB = 10^9 bytes)
  Chapter estimate, 1 KB per vector      10.00 GB
  Raw float32 vectors, 4 bytes per dim   30.72 GB
  Weaviate rule of thumb, 2 x raw        61.44 GB
```

*Why this matters:* each float32 dimension takes 4 bytes, so the raw vectors set
the floor, before any index. The chapter's "about 10 GB" is a third of that floor,
and the floor alone is far above the chapter's 16 GB reservation.

**Step 2: meet the store.** Run `starter.show_store()`. It builds `kb_v1` (400
chunks, `embed-v1`) in batches of 100 and points the alias `kb` at it. Creating
`kb_v1` again with the same dimensions and model keeps the existing collection.
Creating it with 32 dimensions from `embed-v2` raises `SchemaConflict`. *Why this
matters:* startup scripts must be safe to run twice, but "skip it if the name
exists" is not enough: it would hide a changed model or dimension.

**Step 3: query with the wrong model.** Run `starter.wrong_model_demo()`. It sends
golden query `q01` to the alias `kb` four ways:

| Query embedded with | Result |
|---|---|
| `embed-v1` (the model that built `kb_v1`) | 10 of 10 hits on the query's topic |
| `embed-v2` | `DimensionMismatch: kb_v1 expects 24 dims, got 32` |
| `embed-v1-patched` (same 24 dimensions, silently updated) | no error, 0 of 10 hits |
| `Retriever`, which reads the model recorded on the collection | 10 of 10 hits |

*Why this matters:* when you compute embeddings yourself, your application is
responsible for using the same model to store and to query. A change of dimension
fails loudly. A change of model with the same dimension fails silently.

**Step 4: rehearse the migration.** Run `starter.rehearse_demo()`. It re-embeds
`kb_v1` into a new collection, `kb_v2`, in 4 batches of 100, while caseworker edits
arrive after batches 1, 2 and 3. It does this twice:

| Run | `kb_v1` | `kb_v2` | Missing from `kb_v2` | Extra in `kb_v2` |
|---|---|---|---|---|
| Without dual writes | 402 | 399 | 6 (`d400` to `d405`) | 3 (`d010`, `d050`, `d123`) |
| With dual writes | 402 | 402 | none | none |

*Why this matters:* a backfill never sees an add or a delete that happens after it
has passed that point. The three extra chunks were retracted by caseworkers and
are back. `d377` was retracted *before* its batch was copied, so the backfill,
which reads the live collection, skipped it.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
17 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one skipped.
The last line is `FAILED (errors=17, skipped=1)`. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1, `estimate_memory(n_vectors, dims, max_connections, *,
  replication_factor=1, nodes=1, bytes_per_dim=4, bytes_per_connection=10)`.**
  Return a dict of whole bytes:
  - `vector_bytes` = `n_vectors × dims × bytes_per_dim`
  - `graph_bytes` = `n_vectors × max_connections × bytes_per_connection`
  - `total_bytes` = `(vector_bytes + graph_bytes) × replication_factor`
  - `per_node_bytes` = `total_bytes ÷ nodes`, rounded **up**, assuming shards are
    spread evenly

  Raise `ValueError` if `n_vectors < 0`, if `dims`, `max_connections`,
  `bytes_per_dim` or `bytes_per_connection` is 0 or less, if
  `replication_factor < 1` or `nodes < 1`, or if `replication_factor > nodes`.
  Zero vectors give four zeros.
- **TODO 2, `golden_recall(search, golden, k=10)`.** `search(qid, latent, k)`
  returns a list of document IDs. `golden` is a list of
  `GoldenQuery(qid, latent, relevant)`, where `relevant` is a frozenset of IDs.
  One query scores the number of distinct relevant IDs in `results[:k]`, divided
  by `min(k, len(relevant))`. Return the mean over all queries, rounded to 4
  decimals. Raise `ValueError` if `golden` is empty, if `k < 1`, or if a query has
  no relevant documents (name its `qid` in the message).
- **TODO 3, `cutover_gate(baseline, candidate, capacity, *, max_recall_drop=0.02,
  max_p95_ms=200.0, max_mem_ratio=0.90)`.** Return `GateResult(decision, reasons)`
  (provided). The decision is `"SWAP"` only when there are no reasons, otherwise
  `"HOLD"`. The inputs are three dicts:

  | Dict | Keys |
  |---|---|
  | `baseline` | `collection`, `recall` |
  | `candidate` | `collection`, `collection_model`, `query_model`, `recall`, `missing_ids`, `extra_ids`, `p95_ms` |
  | `capacity` | `dual_run_node_bytes`, `node_limit_bytes` |

  First, **fail closed**. Call
  `require_readable(baseline, candidate, capacity, max_recall_drop=max_recall_drop,
  max_p95_ms=max_p95_ms)` (provided), which raises `ValueError` naming any key
  that is missing or any value it cannot read. A gate that only asks "is this over
  the limit?" would pass a broken measurement, because `float("nan") > 200.0` is
  `False`. Then raise `ValueError` if `max_mem_ratio` is not in (0, 1].

  Next, add one reason per failed check, in this order:

  | Check | Trips when | Reason string, by example |
  |---|---|---|
  | Model | `collection_model != query_model` | `MODEL_MISMATCH: kb_v2 holds embed-v2 vectors but queries use embed-v1` |
  | Parity | `missing_ids` is not empty | `MISSING_IDS: 6 (d400, d401, d402, ...)` |
  | Parity | `extra_ids` is not empty | `EXTRA_IDS: 3 (d010, d050, d123)` |
  | Recall | `round(baseline recall − candidate recall, 4) > max_recall_drop` | `RECALL_DROP: 0.8550 -> 0.8100 (drop 0.0450 > 0.02)` |
  | Latency | `p95_ms > max_p95_ms` | `P95_MS: 240.0 > 200.0` |
  | Memory | `dual_run_node_bytes > max_mem_ratio × node_limit_bytes` | `MEMORY: 37.99 GiB per node during dual-run > 28.80 GiB (90% of 32.00 GiB)` |

  ID lists show the count, then the first 3 IDs in sorted order, and `...` only
  when there are more than 3. Recalls and the drop have 4 decimals, latencies 1.
  GiB means 2^30 bytes, with 2 decimals; format the percentage with
  `f"{max_mem_ratio * 100:g}%"`. Every comparison is strict, as in the chapter's
  alerts, so a value exactly at a limit passes.

Then run the two provided reports, `starter.capacity_report()` and
`starter.cutover_report()`.

### Hint Ladder

**Hint 1 (Gentle):** Each check compares what you are about to serve with
something trusted: bytes with a limit, IDs with the source of truth, quality with
today's baseline. Which check would still pass if the new collection silently
lacked last night's edits?

**Hint 2 (Moderate):** TODO 1 is two products, a sum, and the integer ceiling
`-(-a // b)`. TODO 2 is one loop using `set(results[:k]) & q.relevant`. For TODO 3,
build `reasons` one check at a time, and format IDs with
`", ".join(sorted(ids)[:3])`.

**Hint 3 (Strong):**
- TODO 1: validate first, then
  `per = -(-((n*dims*bpd + n*m*bpc) * rf) // nodes)`.
- TODO 2: collect one score per query, then `round(sum(scores)/len(scores), 4)`.
- TODO 3: call `require_readable` before you read anything. Compare raw bytes, not
  rounded GiB. Compute `drop = round(b["recall"] - c["recall"], 4)` so that a drop
  of exactly 0.02 passes and a better candidate gives a negative drop.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

This lab calls no model, so there is no second, live layer of tests.

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=1)`: 21
      tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 7 for TODO 3), with
      no edits to `test_lab.py`.
- [ ] `capacity_report()` prints these six rows:

  | Case | GiB per node | % of 32 GiB | At most 90%? |
  |---|---|---|---|
  | 10M × 768, M=16, 1 node | 30.10 | 94.1 | FAIL |
  | 10M × 1536, M=24, 1 node | 59.46 | 185.8 | FAIL |
  | 8M × 768, M=24, replication factor 2, 3 nodes | 16.45 | 51.4 | PASS |
  | 8M × 1024, same cluster | 21.54 | 67.3 | PASS |
  | Dual run (both collections), 3 nodes | 37.99 | 118.7 | FAIL |
  | Dual run, 4 nodes | 28.49 | 89.0 | PASS |

- [ ] `cutover_report()` prints a baseline recall of 0.8550 and three rehearsals:

  | Rehearsal | `kb_v2` recall | Decision | Reasons |
  |---|---|---|---|
  | A: no dual writes, 3 nodes | 0.9525 | HOLD | `MISSING_IDS: 6`, `EXTRA_IDS: 3`, `MEMORY` |
  | B: dual writes, 3 nodes | 0.9550 | HOLD | `MEMORY` |
  | C: dual writes, 4 nodes | 0.9550 | SWAP | none |

  In C the alias `kb` moves from `kb_v1` to `kb_v2`, recall through the alias is
  0.9550, and the rollback points `kb` at `kb_v1` again. The p95 latency, 45.1 ms,
  comes from synthetic samples.

**Before you believe the PASS in rehearsal C**, know what it leaves out:

- The estimate counts vectors and HNSW links only. It is a floor. Weaviate's
  rule of thumb, twice the raw vectors, allows for garbage collection, and it
  would put the four-node dual run at 53.41 GiB per node, far over the limit.
  Measure memory on a loaded node before you approve a real migration.
- It assumes both collections are spread evenly over all four nodes. In Weaviate,
  adding a node does not move existing shards: you have to move `kb_v1`'s replicas
  yourself (replica movement, available from v1.32 and off by default).

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs the
reference solution's two reports. Read them and answer:

1. The chapter budgets about 10 GB for 10 million 768-dimensional vectors. What
   does the calculator say?
2. Recall rose from 0.855 to 0.955, so why is rehearsal B on HOLD, and what is the
   cheapest fix? What would you check before relying on it?
3. Rehearsal A's recall also passed. What would users have seen?

<details>
<summary>Answers</summary>

1. 30.10 GiB (32.32 GB), which is 94.1% of the 32 GiB limit and fails the 90%
   alert, before any runtime headroom.
2. Both collections stay in memory during the migration, which needs 37.99 GiB per
   node against a ceiling of 28.80 GiB. A fourth node for the migration window
   brings the estimate to 28.49 GiB. Check two things first: that `kb_v1`'s
   replicas really will move onto the new node, and what a loaded node actually
   uses, because 0.31 GiB under the ceiling leaves no room for what the estimate
   ignores. After the old collection is dropped, the estimate for three nodes is
   only 21.54 GiB.
3. Six new chunks missing, and three retracted chunks back in the index. One of
   them, `d123`, is already in the top 10 for golden query `q06`.

</details>

Why the dual-write window matters: at the chapter's batch rates (10,000 documents
in 10 to 60 seconds), writing 8 million chunks takes about 2 to 13 hours.

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the three rehearsal results your run printed: "Here is a cutover-gate
report for an embedding-model migration. What would you ask before approving
scenario C, and what should we monitor after the swap?"

## Independent challenge (optional, no solution provided)

1. **Snapshot race.** Backfill from a copy of the contents taken at the start,
   instead of reading the live collection. Which delete now comes back even with
   dual writes, and how does replaying a change log fix it?
2. **Quorum.** Place 6 shards on 3 nodes with replication factor 2, then with 3.
   Fail one node. Which shards still accept writes at consistency level ONE, and
   which at QUORUM (replicas ÷ 2, rounded down, plus 1)?
3. **Blind spot.** Add 200 chunks on a new, 21st topic that no golden query
   covers. What can the golden set not see?

## Key Points

- Estimated memory per node is (count × dimensions × 4 bytes + count ×
  `maxConnections` × about 10 bytes) × replication factor ÷ nodes. "1 KB per
  vector" understates a 768-dimensional collection about 3 times.
- That figure is a floor. The chapter's "memory > 90%" alert applies to measured
  memory, and compression or another database would change the arithmetic.
- A re-embedding migration holds both collections until the old one is dropped.
  Plan for that peak, and for how data reaches any node you add.
- Record the embedding model on the collection and have the query path read it. A
  same-dimension model change fails silently.
- Dual writes keep adds and deletes consistent during a backfill. Recall alone
  cannot show the gap.
- A gate fails closed: a metric it cannot read is never a pass.
- Gate the swap on the chapter's alerts plus no recall regression, and keep the
  old collection, because rollback is one alias update. Keep writing to it until
  you drop it, or the rollback serves stale and retracted chunks.
- Aliases need Weaviate v1.32 or later. The chapter's Compose file pins 1.24.4.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Estimate per-node memory and test it against a limit | 6.2B: memory sizing; 6.2B: replication factor and node count | We Do, Step 1; You Do, TODO 1; `capacity_report()` | `test_lab.py::TestTodo1EstimateMemory` (all 5); the six-row report |
| Measure recall through an alias; wrong-model failure | 6.2B: idempotent schema creation with pre-computed embeddings | We Do, Steps 2 and 3; You Do, TODO 2 | `TestGuided.test_idempotent_create_and_conflict`, `test_wrong_model_loud_or_silent`; `TestTodo2GoldenRecall` (all 5) |
| Rehearse a migration and find missing and resurrected IDs | 6.2B: pre-deployment validation (object counts) | We Do, Step 4; You Do, TODO 3 | `TestGuided.test_migration_parity`; `TestTodo3CutoverGate.test_todo3_parity_reasons` |
| Gate, swap and roll back | 6.2B: pre-deployment validation (recall, p95, memory) | You Do, TODO 3; `cutover_report()` | `TestTodo3CutoverGate` (all 7), including `test_todo3_scenarios_abc`; `TestGuided.test_alias_swap_rollback` |

## Further reading

Vendor pages were read on 2026-12-07; behavior and defaults can change between
versions.

- Weaviate documentation, "Resource planning",
  <https://docs.weaviate.io/weaviate/concepts/resources>. The 2x rule of thumb and
  the bytes per HNSW connection.
- Weaviate documentation, "Switching vectorizers in Weaviate",
  <https://docs.weaviate.io/weaviate/tutorials/vectorizer-migration>.
- Weaviate documentation, "Collection aliases",
  <https://docs.weaviate.io/weaviate/manage-collections/collection-aliases>.
- Weaviate documentation, "Horizontal Scaling",
  <https://docs.weaviate.io/weaviate/concepts/cluster>. What adding a node does and
  does not move.
- Weaviate documentation, "Consistency",
  <https://docs.weaviate.io/weaviate/concepts/replication-architecture/consistency>.
- Yu. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest
  neighbor search using Hierarchical Navigable Small World graphs",
  <https://arxiv.org/abs/1603.09320>.
