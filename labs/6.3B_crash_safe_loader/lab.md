---
title: "Build a Crash-Safe Knowledge-Base Loader That Survives Retries, Updates, Deletes, and a Poison Chunk"
chapter: "6.3B"
knowledge_items:
  - "6.3B: state management for incremental loads: advance the run state only after a successful load, so a failed run retries the same window, which requires an idempotent load"
  - "6.3B: primary key management and batch insertion: auto_id inserts duplicate chunks on a retried window; stable keys with upsert and one consistency point per run do not"
  - "6.3B: error handling and recovery: partial batch retry by subdivision, dead letter queue, exponential backoff (1, 2, 4 s)"
  - "6.3B: data quality at load: dimension (schema) validation and completeness checks that the loaded chunks match the expected chunks"
  - "6.3B: source_id linkage and metadata that trace a retrieved chunk to its parent document"
prerequisites:
  - "Chapter 6.3B read first (6.3A helps but is not required)"
  - "Comfortable reading Python functions, dicts, lists, and exceptions"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Diagnose the duplicates, stale chunks, orphans, and missed documents an insert-only, auto-ID loader leaves behind, using an audit of the index against the source"
  - "Load chunk batches idempotently under stable version-scoped IDs, retrying transient errors and isolating a malformed record into a dead letter list by batch subdivision"
  - "Finalize each document across the metadata store and the vector store in a crash-safe order: commit the version pointer, then remove old vectors; delete tombstoned documents; roll back and quarantine a partial version"
  - "Prove the pipeline idempotent by crashing it at every write point and matching a clean run, then trace a retrieved chunk to its source version and run"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Build a Crash-Safe Knowledge-Base Loader That Survives Retries, Updates, Deletes, and a Poison Chunk

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.3B_crash_safe_loader/lab.ipynb)

> All data in this lab is synthetic. The county, the help desk, the programs, and the
> policies are invented. Do not paste real or sensitive data into the notebook.

## Objectives

By the end of this lab you will be able to:

- Diagnose the duplicates, stale chunks, orphans, and missed documents that an
  insert-only, auto-ID loader leaves behind, by auditing the index against the source.
- Load chunk batches idempotently under stable, version-scoped IDs, retry timeouts,
  and isolate a malformed record into a dead letter list by splitting the batch.
- Make each document visible across two stores in a crash-safe order: commit the
  version pointer, then remove old vectors; delete tombstoned documents; roll back and
  quarantine a partial version.
- Show that the pipeline is idempotent by crashing it at every write and matching a
  clean run, then trace a retrieved chunk to its source version and run.

## Scenario

You maintain the nightly loader for *CountyAssist*, a fictional county benefits help
desk whose agent answers residents from a knowledge base. Last week the loader crashed
halfway, was rerun, and the agent began quoting a 30-day appeal deadline that policy
had already changed to 45 days, alongside a retired heating program. This week a
document arrives with a malformed embedding. Your job is a loader that can crash at any
moment and be rerun with nothing duplicated, stale, orphaned, or missed.

## Setup

**Colab (recommended).** Open the badge above and run the first code cell. Edit
`starter.py` from the file browser (`repo/labs/6.3B_crash_safe_loader/starter.py`), and
download your copy before the virtual machine resets, or your work is lost.

**Local.** Python 3.10 or later and nothing else:

```bash
git clone https://github.com/GSA/MasteringAgenticAISystems_supplementals.git
cd MasteringAgenticAISystems_supplementals/labs/6.3B_crash_safe_loader
python3 starter.py
python3 test_lab.py
```

Nothing graded calls a model. The one optional notebook cell and the optional live test
need a model backend; locally, also run `pip install -r ../_kit/requirements.txt` and
see `labs/_kit/README.md`.

**What stands in for what.** The vector store is a Python dict with Milvus-like
`upsert`, `insert`, and `delete`. The metadata store is `sqlite3`. The two share no
transaction, which is the whole problem. A hashing function stands in for the embedding
model, and a `FaultPlan` makes chosen writes fail.

| File | What it holds | Edit it? |
|---|---|---|
| `starter.py` | your two functions and `run_pipeline` | yes |
| `kb_env.py` | the synthetic feed, both stores, failure injection | read only |
| `kb_tools.py` | retry, search, audit helpers, scenarios | read only |
| `test_lab.py` | the self-check | read only |

## We Do (Guided)

The notebook runs these three steps. Locally, type them into `python3` from the lab
folder.

### 1. Watch the old loader fail

```python
import starter
_ = starter.show_naive()
```

This runs a loader written the common way: it inserts with auto-generated IDs and saves
the end-of-run clock as its watermark (the "load everything newer than this" mark). It
runs three nights, and the first one crashes and is rerun. You get the run log, then:

```text
Index: 20 rows. Audit: DUPLICATE 6 · STALE 4 · ORPHAN 2 · MISSING 1
```

The first hit for "How many days do I have to file an appeal?" says 30 days.

*Why it matters:* each count traces to one decision. Auto IDs on a rerun window make
duplicates. Insert-only updates leave stale chunks. No delete path leaves orphans. A
clock-based watermark skips a document that changed while the run was working. The
poison chunk then fails nights two and three, and the watermark never moves again.

### 2. Backoff without waiting

```python
import kb_env, starter

calls = []

def flaky():
    calls.append(1)
    if len(calls) <= 2:
        raise kb_env.TransientError("vector store busy")
    return "stored"

waits = []
print(starter.retry_transient(flaky, sleep=waits.append), waits)  # stored [1, 2]
```

*Why:* the function that sleeps is passed in, and failures come from a plan, so retry
logic can be tested in milliseconds.

### 3. The commit point

```python
_ = starter.demo_commit_point()
```

The vector store now holds both versions of document KB-101, and the metadata pointer
says version 2. `search_all()` returns the 30-day passage next to the 45-day one.
`search_current()` follows the pointer, and the only appeal-deadline passage it returns
is the 45-day one.

*Why:* readers trust the pointer, so vectors that nothing points at are harmless until
you remove them. That fact decides the order of your writes in TODO 2.

**Checkpoint:** `python3 test_lab.py` shows the 6 `TestGuided` tests `ok`, 26 tests
`ERROR` with `NotImplementedError`, and 1 skipped.

## You Do (Independent)

### Task

Implement two functions in `starter.py`. Keep their names and signatures.

**TODO 1: `load_batches(vstore, rows, *, batch_size=4, sleep=time.sleep)`** returns a
`LoadResult` with `loaded` (a list of chunk IDs) and `dead` (a dict from chunk ID to
reason).

- Raise `ValueError` if `batch_size < 1`. Split `rows`, in order, into batches of
  `batch_size`, and write each with
  `retry_transient(lambda: vstore.upsert(batch), sleep=sleep)`.
- Let `LoadAborted` reach the caller. Do not catch `SimulatedCrash`: a dead process
  does not clean up.
- On `RejectedBatch` (the store rejects the whole batch without naming the bad row), a
  one-row batch goes to `dead[chunk_id] = str(exc)`. A longer batch is split at
  `len(batch) // 2`, and each half is written by the same rules, first half first.
- After a successful write, add its chunk IDs to `loaded`.

**TODO 2: `finalize_document(vstore, meta, doc, rows, dead, *, run_id)`** runs after
the load, once per changed document. `rows` are that document's new chunk rows. It
returns `"deleted"`, `"quarantined"`, or `"current"`.

- **Tombstone** (`doc["deleted"]` is true):
  `meta.commit_document(doc_id, version, "deleted", [], run_id)`, then
  `vstore.delete_source(doc_id)`.
- **Any new chunk ID is in `dead`:** call
  `meta.dead_letter(doc_id, version, chunk_id, reason, run_id)` for each, then remove
  the other new IDs with `vstore.delete(...)` to roll the partial version back. Never
  delete an ID that the committed pointer already lists (`meta.current(doc_id)`): a
  rerun can be loading the very chunks readers are using. Leave the pointer alone, so
  any previous version keeps serving.
- **Otherwise:** `meta.commit_document(doc_id, version, "current", new_ids, run_id)`
  **first**, then `vstore.delete_source(doc_id, keep=new_ids)`.

`run_pipeline()`, already written at the bottom of `starter.py`, calls both. Then run:

```python
import importlib, starter
importlib.reload(starter)
starter.batch_size_table()   # upsert calls for day 1: sizes 1, 4, 8 -> 8, 2, 1
starter.pipeline_report()
```

### Hint Ladder

**Hint 1 (Gentle):** A rerun repeats every write the crashed run already made. Which
writes are safe to repeat, and which one should readers believe?

**Hint 2 (Moderate):** TODO 1 is a small recursive helper: try the batch; on rejection,
halve it. TODO 2 has three branches. In the normal branch, ask what a reader sees if
the process dies between your two writes.

**Hint 3 (Strong):** TODO 1's helper. Create `result = LoadResult()` first, then call
the helper once per batch:

```python
def put(batch):
    try:
        retry_transient(lambda: vstore.upsert(batch), sleep=sleep)
    except RejectedBatch as exc:
        if len(batch) == 1:
            result.dead[batch[0]["chunk_id"]] = str(exc)
            return
        middle = len(batch) // 2
        put(batch[:middle])
        put(batch[middle:])
        return
    result.loaded.extend(row["chunk_id"] for row in batch)
```

TODO 2: build `ids = [row["chunk_id"] for row in rows]` and
`bad = [i for i in ids if i in dead]`. In the normal branch, commit before
`delete_source(doc_id, keep=ids)`. In the rollback branch, subtract both `dead` and the
IDs the pointer lists from what you delete.

**Solution:** see `solution.py`.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 33 tests` and `OK (skipped=1)`. The skipped test is the
      optional live one.
- [ ] `starter.pipeline_report()` shows night R2 with `"status": "ok"`,
      `"extracted": 5`, `"chunks": 7`, `"loaded": 6`, `"dead_lettered": 1`,
      `"quarantined": 1`, `"deleted": 1`, `"upsert_calls": 8`, and `"retries": 2`;
      night R3 with `"no_changes"`; and an audit of all zeros.
- [ ] The same report ends with `32 crash points · 0 diverged` and
      `64 more cases (torn write, crash after the write) · 0 diverged`.
- [ ] Optional, not required: `%run test_lab.py --live` in Colab (or
      `python3 test_lab.py --live`) passes with a model backend. It asks a model to
      answer from your index and checks that every citation is current.

Your write counts may differ if you order writes differently. The crash tests count the
writes of your own clean run and fail each one in turn.

### What the green tests do not prove

- Crashes here are **simulated**: an exception stops the loader at a write boundary.
  Nothing tests power loss or disk failure. The vector store lives in memory, and
  whether SQLite keeps a commit through a power cut depends on its journal and
  `synchronous` settings and on the hardware.
- A real vector database has its own rules for how a batch can partly fail and for when
  a new write becomes visible (Milvus offers several consistency levels; the default is
  bounded staleness). Neither is simulated. Check both before relying on "commit the
  pointer, then readers see it".
- One loader runs at a time, and no reader runs during a write. Two concurrent loaders
  need a lock or a version check.
- The guarantee holds only for readers that go through the pointer, as
  `search_current()` does. A plain similarity search can still see leftovers.
- Chunk IDs are scoped by version, so every change to content or chunking needs a new
  version number. Reusing one would overwrite chunks that are being served.
- Deletes work because the source reports them as tombstones. A source that silently
  drops records needs a separate reconciliation job.
- A live document that produced zero chunks would be committed as empty, and its old
  chunks removed. A real pipeline should treat that as an error.
- The 30-day and 45-day passages score exactly the same (the toy embedder drops numbers
  shorter than three characters), so similarity alone cannot tell versions apart. Only
  the pointer does.

## Analyst path (no coding)

Open the notebook in Colab and choose **Run all**. The analyst cell near the end runs
the reference solution. Cells that need your own code print a "not implemented" note,
and the self-check cell reports errors until the TODOs are done; both are expected.

1. After three nights, what does the old loader leave in the index, and what deadline
   would the help desk quote?
   <details><summary>Answer</summary>6 duplicate chunks, 4 stale chunks, 2 orphans,
   and 1 missed document. Its first hit says 30 days.</details>
2. What happened to the document with the malformed embedding?
   <details><summary>Answer</summary>The old loader failed on nights two and three and
   stopped making progress. The safe loader quarantined KB-108 with 1 dead letter,
   loaded the other changes, and advanced the watermark to
   <code>2026-03-03T02:00:00Z</code>.</details>
3. How many crash points were tested, and how many ended different from a clean run?
   <details><summary>Answer</summary>32 crash points, 0 different (and 64 further cases
   with half-finished or completed writes, also 0).</details>

Chat companion prompt: "Our nightly knowledge-base loader produced this audit before
and after a fix: <paste the two audit lines>. As my advisor, what two operational
controls should we require before the agent may answer residents from this index?"

## Independent challenge (optional, no solution)

1. Turn `run_pipeline` into a four-task DAG (extract, load, finalize, verify) with
   retries per task.
2. Add alert rules over the run log: zero documents three runs in a row, a dead letter
   rate above 50%, or a run longer than twice the average (the log has no duration yet;
   add one).
3. Replay night one's version 1 of KB-101 after night two, as a delayed queue message
   would: call `load_batches` and `finalize_document` directly with that old document
   (`kb_env.SourceFeed(kb_env.SOURCE_DOCS).truth(kb_env.RUNS[0][1])["KB-101"]`).
   Running `run_pipeline` for R1 again changes nothing, because the watermark has moved
   on. Watch the pointer move backward, then add a guard so an older version never
   overwrites a newer one.

## Key Points

- If run state advances only after success, failed windows are retried, so every load
  write must be idempotent: stable keys and upsert, not auto IDs. (With Milvus, an
  upsert on an `auto_id` collection gives the entity a new key, so stable chunk IDs
  need `auto_id` off.)
- The watermark is the upper bound of the extraction window (`as_of`), not the clock at
  the end of the run.
- Commit the new version pointer, then remove old vectors. A tombstone removes a
  document.
- One malformed record costs one dead letter, not the pipeline. Splitting the batch
  finds it in a few extra calls, about two per halving.
- A write order plus a commit point that readers trust keeps two stores consistent
  through a crash, without a shared transaction.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Diagnose the old loader's damage | 6.3B: primary key management and batch insertion; state management | We Do 1 | `TestGuided.test_guided_naive_damage` |
| Idempotent batch load with backoff, splitting, dead letters | 6.3B: error handling and recovery; data quality at load | We Do 2; TODO 1 | `TestTodo1LoadBatches` (6) |
| Crash-safe finalize: commit, clean up, tombstone, roll back | 6.3B: state management; data quality at load | We Do 3; TODO 2 | `TestTodo2Finalize` (8) |
| Prove idempotence; trace lineage | 6.3B: state management; source_id linkage | `pipeline_report()` | `TestTodo2Pipeline` (6), `TestTodo2CrashSafety` (6) |

## Further reading

- Milvus, [Upsert Entities](https://milvus.io/docs/upsert-entities.md)
- Milvus, [Consistency Level](https://milvus.io/docs/consistency.md)
- Zilliz, [Insert Entities](https://docs.zilliz.com/docs/insert-entities): a plain
  insert does not check for duplicate primary keys
- SQLite, [UPSERT](https://www.sqlite.org/lang_upsert.html)
- SQLite, [Atomic Commit](https://www.sqlite.org/atomiccommit.html)
- Python, [os.replace](https://docs.python.org/3/library/os.html#os.replace): the way
  to swap in a new state file if you keep run state outside a database
