---
title: "Build a Ground-to-Text Multimodal Index That Routes Charts, Images, and Audio and Cites Every Fact"
chapter: "2.7"
knowledge_items:
  - "2.7: image routing by content type: charts and tables to DePlot extraction, general images to NeVA captioning, via a classification step with layout cues"
  - "2.7: ground-to-text multimodal RAG (Approach 2): one text index whose chunks keep source modality, locator, and the original image reference for visual question answering"
  - "2.7: time-indexed chunking of Whisper segments: duration windows closed at segment boundaries, with timestamps and source for play-from-here citation"
  - "2.7: semantic alignment: text-only RAG misses facts in charts and audio; CLIP's unified space (Approach 1) matches modalities without numerical precision"
prerequisites:
  - "Chapter 2.7 read first (Chapter 1.7B helpful, not required)"
  - "Comfortable reading Python functions, dicts, dataclasses, and regular expressions"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Route each asset to the right processor, parsing a vision classifier's reply without being fooled by negation and falling back to layout cues"
  - "Ground chart, table, image, and text assets into text chunks that keep modality, locator, and a reference to the original file"
  - "Chunk a timestamped transcript into time windows that never split a segment and carry start and end times"
  - "Verify that an answer's citations exist and that every number it states appears in a cited chunk"
  - "Compare text-only, caption-everything, and routed indexes on four questions and decide which content needs which processing"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "torch, transformers, Pillow (optional CLIP cell only, not in requirements.txt; uses the copies Colab already has)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 2.7: Ground-to-Text Multimodal Index

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.7_ground_to_text_index/lab.ipynb)

> **Synthetic data only.** The office, the figures, the memo, and the town hall in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Send each file to the right processor, reading a vision classifier's reply
   without being fooled by "not a chart", and falling back to layout cues when
   the reply is unclear.
2. Turn charts, tables, images, and text into text chunks that remember what
   they were, where they sit, and which original file to go back to.
3. Cut a timestamped transcript into time windows that never split a sentence
   segment and that say when each window starts and ends.
4. Check that an answer's citations exist and that every number it states
   appears in a chunk it cites.
5. Compare three indexes (text only, caption everything, routed) on four
   questions, and decide which content needs which processing.

## Scenario

You support the fictional *Northgate Benefits Office*. Its Q3 FY2026 review
packet holds a three-page memo, a bar chart, a staffing table saved as an image,
a kiosk illustration, an intake architecture diagram, and a 12-minute town hall
recording. Leadership wants an assistant that answers questions about the packet
and cites where each fact came from. Today's text-only search sees only the memo,
which mentions the figures and the town hall but none of their numbers or dates.
Get the grounding wrong and the assistant either answers "not in context" to the
most common questions or states numbers nobody can trace.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model answers and Layer 2 still works.

```bash
cd labs/2.7_ground_to_text_index
pip install -r requirements.txt
python3 starter.py     # shows the packet, the traps, and which TODOs are left
python3 test_lab.py    # run the self-check now, before changing anything
```

> **What stands in for the models.** `colab_ai` reads text only. The files in
> `data/recorded/` stand in for CLIP, NeVA, DePlot, and Whisper; each `producer`
> field says whether a real model wrote it. The audio is not shipped.

Two recordings are real model output: the CLIP scores, and DePlot's table for
the bar chart. DePlot's reply for the staffing table image was wrong (it lost
the Day row), so that table was written by hand; the rejected reply is kept in
`data/recorded/fig4.json`. The classifier replies, captions, summaries, and
transcript are authored.

A full run of the notebook makes about 20 model calls, and never more than 36.

## We Do: where each fact lives

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `import packet`, and, for the model step,
`import labkit; llm = labkit.connect(needs={"text"}, required=False)`).

**Step 1: meet the packet.** Run `show_assets()`. The notebook also displays each
image with its alt text. Here are the four questions the assistant must answer.
Before going on, predict which ones a memo-only index can answer.

| ID | Question |
|---|---|
| Q1 | How many benefit applications were processed in August 2026? |
| Q2 | How many intake staff worked the evening shift in September? |
| Q3 | On what date will the self-service kiosk pilot start, and when in the town hall recording was the date announced? |
| Q4 | Which component receives scanned documents before the Eligibility Engine? |

Text versions of the two images that hold numbers:

| Figure 1 | Jul | Aug | Sep |
|---|---|---|---|
| Applications processed | 3980 | 4310 | 4775 |

| Table 2, staff by shift | Jul | Aug | Sep |
|---|---|---|---|
| Day | 22 | 23 | 23 |
| Evening | 8 | 9 | 11 |
| Weekend | 4 | 4 | 5 |

*Why this matters:* before you design retrieval, find where each fact lives.

**Step 2: the text-only baseline.** Run `ask(llm, "text_only", "Q1")`. Only memo
pages come back, and the model should answer `NOT IN CONTEXT`. The result line
says `TODO 4` until you write the checker. *Why this matters:* the August number
exists only inside a picture, so no amount of tuning on the text finds it.

**Step 3: Approach 1, a shared embedding space.** Run `show_clip_scores()`. It
prints recorded cosine similarities from a real CLIP model: five text queries
against four images. CLIP picks the right picture for every query. But the
"August" and "September" queries score Figure 1 almost the same (0.305 and
0.303), and a path to a PNG gives a text model no 4,310. *Why this matters:*
matching a picture is not reading it. The scores are cosines, not "% match": a
correct hit here is only about 0.3.

**Step 4: two traps.**

```python
for piece in naive_char_chunks(packet.load_transcript(), 400)[:2]:
    print(piece, end="\n---\n")
for asset in packet.load_manifest():
    if asset["kind"] == "image":
        reply = asset["classifier_reply"]
        print(asset["asset_id"], "chart" in reply.lower(), repr(reply))
```

Cutting every 400 characters stops mid-word. The second piece ends in "The
self-service kiosk pilot wi", so the announcement is separated from its date, and
no piece says when it was said. The rule `"chart" in reply.lower()` (the one in
the chapter's routing code) gets two of the four replies wrong: it sends the
kiosk drawing to the chart reader because the reply says "Not a chart", and it
gives the staffing table a plain caption because the reply says "Table".
*Why this matters:* these are the problems TODO 3 and TODO 1 fix.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
23 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The types (`Chunk`, `Route`,
`Verdict`, `GroundingError`) and the constants at the top of the file (`LABELS`,
`NEG`, `LAYOUT_CUES`, `PROCESSOR_FOR`, `ROW_BREAK`, `BRACKETED`, `CHUNK_ID`,
`NUMBER`) are provided. A `Chunk` is
`Chunk(chunk_id, modality, text, source, locator, original_ref, meta)`.

**TODO 1, `route_asset(asset) -> Route(processor, reason)`.**

- By `asset["kind"]`: `text` gives `Route("text_chunker", "kind")`, `audio` gives
  `Route("whisper", "kind")`, and any other kind that is not `image` raises
  `ValueError`.
- For an image, split the classifier reply into words with
  `re.findall(r"[a-z']+", reply.lower())`. The words `chart`, `table`, and
  `general` count as labels, unless one of the two words before them is in `NEG`.
- Exactly one distinct label: use it, with reason `"classifier"`.
- No label, or more than one: reason `"layout_fallback"`. The label is `chart` if
  any of the `layout_hints` `axes`, `legend`, or `grid` is true, else `general`.
- `chart` and `table` go to `deplot`; `general` goes to `caption`.

**TODO 2, `ground_asset(asset, route, recorded) -> list[Chunk]`.**

- `text_chunker`: return `text_page_chunks(asset)`.
- `whisper`: return `time_index_chunks(recorded["segments"], asset_id,
  asset["source_media"])`.
- Any processor other than these, `deplot`, and `caption` raises `ValueError`.
- For an image, a missing `path` raises `GroundingError`. Otherwise return one
  chunk with `chunk_id` `"{asset_id}#0"`, `locator` the asset id, `source` the
  file name of the path, and `original_ref` the path.
- `deplot`: `recorded["deplot"]` holds `table` and `summary`. A missing DePlot
  output or an empty table raises `GroundingError`. Replace each `ROW_BREAK`
  with a newline and strip. Set `modality="chart"`, `text` to the asset title,
  the table, and the summary on separate lines, and
  `meta={"route": "deplot", "table": table}`.
- `caption`: an empty caption raises `GroundingError`. Set `modality="image"`,
  `text` to the title and the caption on separate lines, and
  `meta={"route": "caption"}`.

**TODO 3, `time_index_chunks(segments, asset_id, source, window_s=300.0)`.**

- Raise `ValueError` if `window_s <= 0`, if any segment has `end < start`, or if
  the start times ever decrease. Return `[]` for no segments.
- A chunk starts at its first segment's `start` and takes whole segments. It
  closes as soon as `segment["end"] - start >= window_s`. The next chunk starts
  at the next segment's `start`, and leftover segments form a final chunk.
- Each chunk has `chunk_id` `"{asset_id}#{i}"` (counting from 0),
  `modality="audio"`, `text` made of the stripped segment texts joined with
  single spaces, `source` and `original_ref` both equal to `source`, `locator`
  `"mm:ss-mm:ss"` computed from `int()` seconds, and `meta` with `start_s`,
  `end_s`, `speakers` (sorted, no repeats), and `n_segments`.

**TODO 4, `verify_answer(answer, chunks_by_id) -> Verdict`.**

- `cited`: take the contents of every `[...]` (`BRACKETED`), split them on
  `[,;\s]+`, and keep the tokens that fully match `CHUNK_ID`. No repeats, in
  order of appearance.
- `unknown`: cited ids that are not in `chunks_by_id`.
- Numbers: delete the bracketed spans from the answer, then find `NUMBER`.
  Normalize each one: drop the commas, then write it as an integer if it is
  whole, otherwise as a decimal without trailing zeros (`05` becomes `5`,
  `4,310` becomes `4310`).
- `ungrounded_numbers`: answer numbers that do not appear among the normalized
  numbers of any known cited chunk's `text + " " + locator`.
- `abstained`: the upper-cased answer contains `NOT IN CONTEXT` and nothing is
  cited.
- `ok`: `abstained`, or there is at least one citation and both `unknown` and
  `ungrounded_numbers` are empty.
- `cited_modalities`: the sorted modalities of the known cited chunks.

Then run `compare(llm)` (provided). It asks all four questions against each of
the three indexes and prints one cell per answer:

| Cell | Meaning |
|---|---|
| `PASS` | verified, and states the expected fact |
| `WRONG` | verified, but does not state the expected fact |
| `UNGROUNDED` | verification failed: no citation, an unknown id, or a number the cited chunks do not hold |
| `ABSTAIN` | the model said `NOT IN CONTEXT` |

Each row ends with `retrieved n/4` (the right chunk was among the top four) and
`correct n/4` (the number of `PASS` cells).

### Hint Ladder

**Hint 1 (Gentle):** Each TODO protects something no later step can recover: the
processor, the original file, the time position, and a number's source. What does
each function see that the next will not?

**Hint 2 (Moderate):**
- TODO 1: put the counted labels in a `set` and branch on its size.
- TODO 2: one branch per processor.
- TODO 3: track `start` and `buf`; `start = None` means "take the next segment's
  start."
- TODO 4: write one `norm()` and use it for both the answer and the haystack.

**Hint 3 (Strong):**
- TODO 1: `if t in LABELS and not NEG & set(toks[max(0,i-2):i]): found.add(t)`.
- TODO 3: for each segment, set `start` if it is `None`, then append to `buf`.
  When `s["end"] - start >= window_s`, emit `make(start, s["end"], buf)` and
  reset both. After the loop, flush `buf`.
- TODO 4: `re.sub(r"\[[^\]]*\]", " ", answer)`, then
  `f = float(x.replace(",", ""))`; `str(int(f)) if f.is_integer() else repr(f)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 31 tests` and `OK (skipped=4)`: all
      27 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 7 for
      TODO 3, 6 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the four `TestLive` tests pass too: in at least 2 of 3 runs
      the routed index answers Q1 and Q3 with a `PASS` that cites the right
      chunk, and the caption-everything index does not reach `PASS` on Q1; one
      text-only run abstains or gets Q1 wrong. This counts whenever a model
      backend exists, which is always the case in Colab.
- [ ] `compare(llm)` prints no `TODO`; the `routed` row shows `retrieved 4/4`
      and `PASS` on Q1 and Q2; and the calls that `labkit.report()` lists add up
      to 40 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Near the end, one cell runs
the reference solution's `compare(llm)` and prints the grid. Read it and answer
(a live model words things differently from run to run, so your cells may differ
a little):

1. Which index answered the chart and table questions (Q1, Q2)? Why did
   `caption_everything` fail them even though it retrieved the figure?
2. Four of the files are images. Where should the chart-extraction budget go?
3. Why is `UNGROUNDED` worse than `ABSTAIN`?

<details>
<summary>Answers</summary>

1. `routed`. It should show `PASS` on Q1 and Q2. `caption_everything` finds the
   right figure, but its caption says the bars rise and drops the values, so the
   model can only abstain or guess.
2. Only the two information-dense images (the bar chart and the staffing table)
   need it. A caption handled the architecture diagram (Q4). Budget for checking
   the extracted tables too: when this lab's images were prepared, a real DePlot
   run read the chart correctly and garbled the table.
3. An abstention tells the reader to look elsewhere. An untraceable number
   reaches readers looking like a fact.

</details>

## Independent challenge (optional, no solution provided)

1. **Separate stores (Approach 3).** Build one index per modality, take the top
   two hits from each, merge them with reciprocal rank fusion, and count how many
   candidates M modalities times N hits gives you to rerank.
2. **Alignment is learned.** Make up random 8-number "image vectors" and "query
   vectors", compare them with cosine similarity, and explain why matching
   dimensions alone give no alignment.
3. **Metadata filter.** Call `search(..., modality="audio")` for Q3, see which
   chunks leave the context, and check whether the model's answer changes.

## Key Points

- Route by content: tables for charts, captions for general images. Parse
  classifier replies strictly.
- Ground-to-text works only if every chunk keeps its modality, locator, and
  original file.
- Audio chunks close on segment boundaries and carry their time window.
- Retrieving the right figure is not enough. If grounding dropped the numbers,
  the model abstains or guesses, and only a number check catches the guess.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Route each asset to the right processor | 2.7: image routing by content type | We Do, Step 4; You Do, TODO 1 | `test_lab.py::TestTodo1RouteAsset` (all 5) |
| Ground assets with provenance | 2.7: ground-to-text multimodal RAG (Approach 2) | You Do, TODO 2 | `test_lab.py::TestTodo2GroundAsset` (all 5) |
| Time-indexed chunks | 2.7: time-indexed chunking of Whisper segments | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3TimeIndex` (6 unit tests) |
| Verify citations and numbers | 2.7: ground-to-text multimodal RAG (provenance) | You Do, TODO 4 | `test_lab.py::TestTodo4Verify` (5 unit tests) |
| Compare the three indexes | 2.7: semantic alignment; CLIP's unified space | We Do, Steps 2 and 3; `compare` | `test_todo3_routed_index_retrieves_expected`; `test_todo4_compare_with_scripted_answers`; `test_lab.py::TestLive` (all 4) |

## Further reading

- Alec Radford et al., "Learning Transferable Visual Models From Natural
  Language Supervision" (CLIP), 2021,
  [arXiv:2103.00020](https://arxiv.org/abs/2103.00020).
- Fangyu Liu et al., "DePlot: One-shot visual language reasoning by
  plot-to-table translation," 2022,
  [arXiv:2212.10505](https://arxiv.org/abs/2212.10505).
- Alec Radford et al., "Robust Speech Recognition via Large-Scale Weak
  Supervision" (Whisper), 2022,
  [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- Haotian Liu et al., "Visual Instruction Tuning" (LLaVA), 2023,
  [arXiv:2304.08485](https://arxiv.org/abs/2304.08485), the design NeVA follows.
- NVIDIA, [NeVA-22B model card](https://build.nvidia.com/nvidia/neva-22b/modelcard).
