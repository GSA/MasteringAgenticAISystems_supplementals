---
title: "Build an Idempotent Extract-and-Transform Stage for a Benefits Help-Desk Knowledge Base"
chapter: "6.3A"
knowledge_items:
  - "6.3A: per-source extraction connectors for structured, semi-structured, and unstructured sources (CSV export, paginated JSON API, Markdown, HTML, PDF text) with per-file error handling and metadata normalized to ISO 8601"
  - "6.3A: text cleaning and normalization (HTML chrome removal, Unicode normalization, control characters, whitespace) that keeps paragraph structure, plus boilerplate removal and a boundary quality check"
  - "6.3A: deduplication with SHA-256 hashing of normalized text and near-duplicate detection with MinHash over word shingles"
  - "6.3A: incremental updates: change detection by content hash versus updated_at timestamps, state committed only after a successful run, idempotent re-runs"
prerequisites:
  - "Chapter 6.3A read first (Chapter 6.1 helpful, not required)"
  - "Comfortable reading Python functions, dicts, sets, and regular expressions"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Clean extracted HTML, Markdown, CSV, JSON, and PDF-text content into normalized text that keeps paragraph breaks"
  - "Remove boilerplate lines that repeat across a source's documents without discarding the documents that carry them"
  - "Remove exact duplicates by hashing normalized text and near duplicates with MinHash, keeping the newest copy"
  - "Plan an idempotent incremental run from content hashes, and explain why updated_at timestamps alone over- and under-report changes"
estimated_lab_time: "45-60 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 6.3A: Idempotent Extract-and-Transform Stage

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/6.3A_incremental_extract_transform/lab.ipynb)

> **Synthetic data only.** The commission, the assistant, and every document in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Clean content pulled from web pages, Markdown memos, a spreadsheet export, a
   JSON API and PDF text into normalized text that still has its paragraphs.
2. Remove the lines that repeat across a source's documents without throwing
   away the documents that carry them.
3. Remove exact duplicates by hashing normalized text, and near duplicates with
   MinHash, keeping the newest copy.
4. Plan a nightly run from content hashes that is safe to repeat, and explain
   why "updated since last run" both over-reports and under-reports changes.

## Scenario

You are the data engineer for *ClaimHelp*, a fictional help assistant run by the
fictional Fairhaven State Workforce Commission. Its knowledge base is fed nightly
from five places: web help pages, policy memos in Markdown, an FAQ spreadsheet
export, a paginated articles API, and text exported from PDF memos. Last month
ClaimHelp told one claimant to make three work search contacts a week and another
to make five, because an old PDF copy of a memo sat beside the current one. Build
the extract-and-transform stage that cleans the text, strips boilerplate, drops
duplicates, and re-runs every night without re-sending unchanged documents to the
embedding step.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model if there is one. No graded
part needs a model, a key, or a network call after that first cell. The Colab
machine is temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install.

```bash
cd labs/6.3A_incremental_extract_transform
python3 starter.py     # prints the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The five connectors read files committed under `data/`; there is no database or
HTTP server here. `data/snapshot_1/` is what the sources held on the first night,
and `data/snapshot_2/` is what they held two days later. Records leave this stage
whole; chunking is Independent challenge 1, and loading is Chapter 6.3B.[^chapter]

[^chapter]: The "chapter-style baseline" you will measure against follows the
    chapter's cleaning and validation code, including four things to avoid in
    your own pipeline. (1) It collapses every run of whitespace to one space,
    which erases the paragraph breaks that boundary-seeking chunking needs.
    (2) Its tag pattern keeps script, style and navigation text, leaves
    `&nbsp;` in place, and glues words across block tags. (3) It rejects a whole
    document for one boilerplate phrase, although the chapter text says the
    detector removes boilerplate. (4) The chapter's metadata example, which the
    baseline does not run, fills a missing `updated_at` with the current time and
    calls `.isoformat()` on dates that arrive from an API as strings. The
    baseline reproduces the first three.

## We Do: look at the input before you transform it

All functions here are provided in `etl_env.py`. Run each step in the notebook,
or in a Python shell started in the lab folder (`from etl_env import *`).
`python3 starter.py` prints all four steps in one go.

**Step 1: extract five source types.** Run `show_sources("data/snapshot_1")`.
You get one row per source: web 5, memo 3, faq 4, api 3 (over 2 pages) and pdf 1,
16 documents in all, plus one line saying `web/legacy-notice.html` was logged and
skipped with a `UnicodeDecodeError`. *Why this matters:* each source category
needs its own connector, and one unreadable file is recorded and skipped, never
fatal to the whole run (chapter §Extract Phase: File System Extraction).

**Step 2: run the chapter-style transform.** Run
`result = baseline_report("data/snapshot_1")`. It reports 15 records out, 1
rejected, 0 duplicates, page chrome in 5 records, the glued words
`payment.Report` and `week.Tell`, and 2 records that state a work search rule.
*Why this matters:* those last two disagree (three contacts or five). `&nbsp;`
survives the tag pattern, so one FAQ answer that copies an API article word for
word slips past the exact-duplicate check, and nothing looks for near
duplicates. You will close these gaps.

**Step 3: prepare by format.** Run `print(prepare(doc("web:appeals")))`, then
`print(prepare(doc("pdf:work-search-memo")))`. The HTML parser skips `head`,
`script`, `style`, `nav` and `footer` and turns block tags into line breaks. The
PDF step drops lines that repeat on several pages (running headers) and
`Page n of m`. *Why this matters:* parse by format first, then clean every format
with the same rules. Look at what is still wrong: the site banner, the
disclaimer, the word split as `eligi-` / `ble`, and the single-character "fi"
ligature in "Office". Those are TODO 1 and TODO 2.

**Step 4: normalize metadata.** Run `show_metadata("data/snapshot_1")`. It
prints each source's own date beside the ISO 8601 UTC value. `pending` becomes
`None` and is rejected later as `bad_date`; the PDF's date comes from its body.
*Why this matters:* one format makes ordering and filters work, and a missing
date stays missing. Filling in "now" would make stale content look fresh and
change the output on every run.

**Checkpoint:** `python3 test_lab.py` runs 25 tests: the four `TestGuided` tests
pass, 20 report `ERROR` with `NotImplementedError: TODO n`, and `TestLive` is
skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the five functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly. The provided
`transform()` chains extract, prepare, your TODO 1, your TODO 2 (once per
source), metadata, a quality check (a title, a valid date, 20 to 5,000 words)
and your TODO 3.

- **TODO 1, `clean_text(text)`.** In this order:
  1. Unicode NFKC normalization (turns the "fi" ligature, U+FB01, into the two
     letters, and no-break spaces into spaces).
  2. `\r\n` and `\r` become `\n`.
  3. Delete characters whose `unicodedata.category` is `Cc` or `Cf`, except `\n`
     and `\t`.
  4. Rejoin words hyphenated across a line break: `(\w)-\n(\w)` becomes `\1\2`.
  5. On each line: tabs become spaces, runs of spaces become one, strip.
  6. Runs of 3 or more newlines become exactly two; strip the result.

  Single newlines stay. The function never raises.
- **TODO 2, `strip_boilerplate(texts, min_share=0.5, min_docs=3)`.** `texts`
  maps `doc_key` to cleaned text for one source.
  - For each distinct non-empty line, count the documents that contain it (once
    per document).
  - A line is boilerplate if `count >= min_docs` and
    `count / len(texts) >= min_share`.
  - Return new texts with those lines removed (then runs of 3+ newlines become
    two, and strip), plus the boilerplate lines, sorted.
  - A group smaller than `min_docs` comes back as an unchanged copy with an empty
    list. Do not change the input dict.
- **TODO 3, `minhash_signature(shingle_set, num_perm=64)` and
  `dedupe(records, threshold=0.8, num_perm=64)`.**
  - Signature: for each `i` in `range(num_perm)`, take the minimum over all
    shingles `s` of
    `int.from_bytes(hashlib.blake2b(f"{i}|{s}".encode("utf-8"), digest_size=8).digest(), "big")`.
    An empty set gives `[2**64 - 1] * num_perm`. Never use the built-in `hash()`.
  - `dedupe` visits records newest first (`updated_at` descending), breaking
    ties by `SOURCE_PRIORITY` ascending, then `doc_key` ascending. For each one:
    - if `content_hash(text)` matches a kept record, drop it and log
      `{"doc_key", "duplicate_of", "kind": "exact", "similarity": 1.0}`;
    - otherwise compute the signature of `shingles(text)`. The first kept record,
      in visit order, whose `estimate_similarity` is at least `threshold` makes
      it a drop with `"kind": "near"` and the similarity rounded to 3 places;
    - otherwise keep it.
  - Return the kept records and the dropped entries, each sorted by `doc_key`.
- **TODO 4, `plan_changes(records, state)`.**
  - Compare each record's `content_hash` with `state["docs"]`, a map from
    `doc_key` to hash.
  - Return `changes`, with sorted lists `added`, `changed`, `deleted` and
    `unchanged`, and
    `new_state = {"version": 1, "committed_at": None, "docs": {doc_key: content_hash}}`
    for the records you were given.
  - Two records with the same `doc_key` raise `ValueError`. Do not change
    `state`.
  - Committing is not your job: the provided `run_pipeline` writes
    `records.jsonl` and `changes.json` first and commits the state last. Read it.

Then run `demo_runs()` (three nightly runs, then timestamps against hashes) and
`compare_pipelines()` (the baseline against your stage), or just
`python3 starter.py`. The nightly runs write their state and output files to a
temporary folder and remove it afterwards.

**Optional, needs a model:** `metadata_agreement(llm)` asks a model for the
title, effective date and issuing office of the three memos and the PDF, applies
a boundary check, and prints `MATCH`, `DIFF` or `ERROR` beside the rule-based
values (at most 12 model calls). A model's answer has to pass the same kind of
check as a rule's, and the rules are free and give the same answer every time.
Read each `DIFF` yourself before deciding which side is wrong.

### Hint Ladder

**Hint 1 (Gentle):** Each step should give the same output for the same input,
tonight or next month. What would make tonight's output differ from last night's
when no source changed?

**Hint 2 (Moderate):** TODO 1 is six short steps with `unicodedata` and `re`.
TODO 2 counts `set(text.split("\n"))` per document. TODO 3: the share of
positions where two MinHash signatures agree approximates the Jaccard similarity
of the two shingle sets. TODO 4 is set algebra over the keys of two dicts.

**Hint 3 (Strong):**
- TODO 3 order:
  `sorted(records, key=lambda r: (-epoch(r["updated_at"]), SOURCE_PRIORITY[r["source"]], r["doc_key"]))`.
  Keep `kept_hashes = {}` plus two parallel lists, `kept` and `sigs`.
- TODO 4: `added = sorted(new.keys() - old.keys())`; split
  `new.keys() & old.keys()` by whether the hashes are equal;
  `deleted = sorted(old.keys() - new.keys())`.
- The built-in `hash()` of a string changes from one Python process to the next
  (`PYTHONHASHSEED`), which is why the signature uses `blake2b`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2, optional: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=1)`: all 24
      Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 4 for TODO 2, 6 for
      TODO 3, 5 for TODO 4), with no edits to `test_lab.py`.
- [ ] `demo_runs()` shows run 1 adding 11 documents; run 2 planning 1 added,
      2 changed, 1 deleted and 8 unchanged; run 3 planning no changes; and
      `records.jsonl after run 3 is byte-identical to run 2: yes`.
- [ ] Optional, not graded: with `--live`, `TestLive` passes (the model gets the
      PDF memo's date and office right in at least 2 of 3 tries, at most 6
      calls). Without a model backend it is skipped.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution's `demo_runs()` and `compare_pipelines()`. Read the
tables and answer:

1. Of the 16 extracted documents, how many reach the knowledge base, and what
   happened to the rest?
2. On night 2 every web page was republished. How many documents would a
   timestamp-only job re-embed, and how many really changed?
3. What happens if the job crashes before saving its state?

<details>
<summary>Answers</summary>

1. 11 reach it. Three are rejected: a "page moved" stub, a five-word answer, and
   an article dated "pending". Two are removed as duplicates: an FAQ answer that
   copies an API article exactly, and the old PDF memo (near duplicate, 0.859).
   Separately, one file failed to decode and was logged.
2. The timestamp rule flags 5 documents, of which only 2 really changed, and it
   misses the FAQ answer edited without a date change (F-03) and the deleted one
   (F-01). Content hashes find exactly the 4 real changes.
3. Nothing is lost: the next run plans the same 4 changes. That also means the
   loader may see a change twice, so it must upsert by `doc_key` (Chapter 6.3B).

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the night 2 table from your run: "Here is a table comparing
timestamp-based and hash-based change detection for a nightly knowledge-base job:
(paste the table). As my advisor, which should drive re-embedding, and what one
number should we alert on?"

## Independent challenge (optional, no solution provided)

1. **Chunk and measure** (chapter §Transform Phase: Semantic Chunking Strategy).
   Chunk the three memo records at 40 and at 80 words with about 10% overlap,
   seeking a paragraph break, then a sentence end, then a word boundary.
   Guarantee forward progress and keep the final piece. Carry `doc_key`, `title`,
   `updated_at`, `chunk_index` and `total_chunks` on each chunk. Write six
   questions and compare recall@3 with `labkit.text.TfidfIndex` (add `labs/_kit`
   to `sys.path`; the notebook already does).
2. **Encoding fallback.** Decode `legacy-notice.html` as cp1252 after UTF-8
   fails, and record which encoding was used.
3. **Scale.** `dedupe` compares each record with every kept one. Replace that with
   LSH banding (16 bands of 4 rows) and count the candidate pairs.
4. **Real PDFs.** Parse a PDF that you write yourself with a PDF library and
   compare the result with `pdf_text/` (a heavier install).

## Limits of this stage

Know these before you copy the design into a real pipeline.

- **Newest wins only if dates are honest.** Had the old PDF memo carried a later
  upload date, "three contacts" would have replaced "five". Here the PDF's date
  is read from its body. Log every drop and review near duplicates.
- **A failure can look like a deletion.** A file that stops decoding, or a record
  that starts failing the quality check, is missing from tonight's records, so it
  is planned as `deleted`. Alert on extraction errors and rejections before a
  loader acts on deletions.
- **The state is committed before anything is loaded.** `run_pipeline` commits
  after writing its two files, and `changes.json` is overwritten every run. In a
  full pipeline, commit only after the loader succeeds.
- **The hash covers the text only.** A changed title or tag does not appear in
  the plan, so a loader should refresh metadata from `records.jsonl`.
- **Boilerplate depends on the group.** With only two memos left, the shared
  mailbox line would no longer count as boilerplate, and both would show as
  `changed` although nobody edited them.
- **The cleaning rules are simple.** Dehyphenation also fuses a real compound
  split at its hyphen ("return-to-" / "work"). `shingles` reads only the letters
  a to z and digits, so documents in another script would produce empty sets that
  falsely match each other.

## Key Points

- Parse by format, then clean, and keep paragraph breaks for later steps.
- Strip boilerplate lines rather than rejecting documents. This also hides a
  site-wide disclaimer rewrite from change detection.
- Hash normalized text. Exact hashing still misses near duplicates: MinHash at
  0.8 caught the old memo (estimate 0.859, true Jaccard 0.841) and left two
  templated FAQ answers apart (0.266).
- Keep the newest near duplicate and log the drop: near duplicates can differ in
  the one fact that matters.
- Timestamps are a cheap first filter at the source; content hashes decide what
  changed. Commit state last, so a crash replays the same plan.
- Thresholds are choices about a corpus (the chapter uses 50 characters and 10
  words; this lab uses 20 words). Chapter 6.4 tunes them.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Clean multi-format content, keeping paragraphs | 6.3A: extraction connectors and ISO 8601 metadata; text cleaning and normalization | We Do, Steps 1 to 4; You Do, TODO 1 | `test_lab.py::TestGuided` (4); `test_lab.py::TestTodo1CleanText` (5) |
| Strip boilerplate shared across documents | 6.3A: cleaning, boilerplate removal and boundary check | You Do, TODO 2 | `test_lab.py::TestTodo2Boilerplate` (4) |
| Remove exact and near duplicates | 6.3A: SHA-256 and MinHash deduplication | We Do, Step 2; You Do, TODO 3 | `test_lab.py::TestTodo3Dedupe` (6); `compare_pipelines()` |
| Plan idempotent incremental runs | 6.3A: hash versus timestamp change detection; commit after success | You Do, TODO 4; `demo_runs()` | `test_lab.py::TestTodo4PlanChanges` (5); Self-Check run table |

## Further reading

- Andrei Z. Broder, "On the resemblance and containment of documents,"
  *Compression and Complexity of SEQUENCES*, 1997,
  [doi:10.1109/SEQUEN.1997.666900](https://doi.org/10.1109/SEQUEN.1997.666900).
  The idea behind MinHash.
- Python documentation:
  [`html.parser`](https://docs.python.org/3/library/html.parser.html),
  [`unicodedata`](https://docs.python.org/3/library/unicodedata.html),
  [`hashlib`](https://docs.python.org/3/library/hashlib.html) (including
  `blake2b`).
- Unicode Standard Annex #15,
  [Unicode Normalization Forms](https://unicode.org/reports/tr15/).
