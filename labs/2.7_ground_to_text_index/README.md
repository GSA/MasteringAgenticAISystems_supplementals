# Lab 2.7: Ground-to-Text Multimodal Index

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/181rA-sklAT4_dqmE3o_AsC6KQyPeBvCB)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/181rA-sklAT4_dqmE3o_AsC6KQyPeBvCB>. Click the badge (or the link) to work through the exercises, run the model steps, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.7_ground_to_text_index` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 75–90 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). The notebook connects to Colab's built-in `google.colab.ai` (free, no key, text only) with `needs={"text"}` and a budget of 40 calls; a full run makes about 20 model calls and never more than 36. The optional CLIP cell (off by default) uses the `torch`, `transformers`, and `Pillow` that Colab already has; they are not in `requirements.txt`. This lab is marked `maturity: draft` in `lab.md`.

**Synthetic data only.** The Northgate Benefits Office, its figures, the memo, and the town hall are made up. Do not paste agency data into the lab, a prompt, or the notebook.

**What stands in for the vision and audio models.** `colab_ai` reads text only. The files in `data/recorded/` stand in for CLIP, NeVA, DePlot, and Whisper; each `producer` field says whether a real model wrote it. Two recordings are real model output (the CLIP scores, and DePlot's table for the bar chart); the staffing table was written by hand after DePlot garbled it (the rejected reply is kept in `data/recorded/fig4.json`). The audio is not shipped.

## What this lab teaches

You support the fictional *Northgate Benefits Office*. Its Q3 FY2026 review packet holds a three-page memo, a bar chart, a staffing table saved as an image, a kiosk illustration, an intake architecture diagram, and a 12-minute town hall recording. Today's text-only search sees only the memo, which mentions the figures and the town hall but none of their numbers or dates. You build one text index whose chunks keep their modality, locator, and original file, and you check every answer's citations and numbers. By the end you will be able to:

1. Route each file to the right processor, reading a vision classifier's reply without being fooled by "not a chart", and falling back to layout cues when the reply is unclear.
2. Turn charts, tables, images, and text into text chunks that remember what they were, where they sit, and which original file to go back to.
3. Cut a timestamped transcript into time windows that never split a segment and that say when each window starts and ends.
4. Check that an answer's citations exist and that every number it states appears in a chunk it cites.
5. Compare three indexes (text only, caption everything, routed) on four questions, and decide which content needs which processing.

The full scenario, TODO rules, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/181rA-sklAT4_dqmE3o_AsC6KQyPeBvCB) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=40, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`), and that is enough for every step, because the images and audio arrive as recorded text. If you prefer another text model, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: meet the packet (`show_assets()` plus each figure and its alt text), the text-only baseline (`ask(llm, "text_only", "Q1")`, one cached call), the recorded CLIP scores (`show_clip_scores()`), and the two traps (400-character transcript cuts and the `"chart" in reply.lower()` rule). Then edit `starter.py` in the Files pane (`repo/labs/2.7_ground_to_text_index/starter.py`) to implement TODO 1 (`route_asset`), TODO 2 (`ground_asset`), TODO 3 (`time_index_chunks`), and TODO 4 (`verify_answer`). An offline cell runs one TODO's tests at a time; then list your routed chunks, try one question against your routed index, and run `compare(llm)` (at most 12 model calls). The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 31 tests` and `OK (skipped=4)`: all 27 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 7 for TODO 3, 6 for TODO 4).
6. Self-check, Layer 2 (real model, at most 10 calls, never cached): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. The four `TestLive` tests must pass: in at least 2 of 3 runs the routed index answers Q1 and Q3 with a `PASS` citing `fig1#0` and `townhall#1`, and the caption-everything index does not reach `PASS` on Q1; one text-only run abstains or gets Q1 wrong. A skipped test is not a pass.
7. Optional: the analyst path (the reference solution's `compare(llm)` grid and three questions), an offline replay of the scripted replies in `fixtures/compare_answers.json` through the reference solution, the CLIP recompute cell (`RUN_CLIP = True`, about 600 MB download), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the independent challenge, and `labkit.report()` for the calls used (40 or fewer).

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.7_ground_to_text_index
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # shows the packet, the traps, and which TODOs are left
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 23 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the four `TestLive` tests are skipped (`Ran 31 tests`, `FAILED (errors=23, skipped=4)`). Success after the TODOs is `Ran 31 tests` and `OK (skipped=4)`.

Without a model, the packet view, the CLIP scores, the traps, your chunks, retrieval, and the offline tests still work; the model answers, the comparison cells, and Layer 2 are skipped. For those and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md): for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODOs, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (27 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/181rA-sklAT4_dqmE3o_AsC6KQyPeBvCB) is the live, more complete walkthrough (46 cells): scenario and file table, a Secrets status cell, expected output for each We Do step, the full TODO rules and hint ladder, a per-TODO offline test cell, cells that skip cleanly without a model, an offline replay of scripted replies for the analyst path, a marked solution section, the independent challenge, and key points |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `route_asset`, TODO 2 `ground_asset`, TODO 3 `time_index_chunks`, TODO 4 `verify_answer` (index, search, answer, grading, `compare`, and `main` are provided) |
| [`packet.py`](packet.py) | Provided: loads the manifest, memo pages, transcript, recordings, alt text, and questions, and checks answers. Read it; do not edit it |
| [`data/`](data/) | The packet: `q3_review_memo.md`, `fig1_applications.png`, `fig2_kiosk.png`, `fig3_intake_architecture.png`, `fig4_staffing_table.png`, `manifest.json`, `questions.json`, `truth.json`, and `recorded/` (`clip_scores.json`, `fig1.json` to `fig4.json`, `townhall_segments.json`) standing in for CLIP, NeVA, DePlot, and Whisper |
| [`fixtures/`](fixtures/) | Scripted model replies (`one_answer.json`, `compare_answers.json`) replayed by the offline tests |
| [`tools/`](tools/) | `make_assets.py` (draws the four PNG figures from fixed numbers; a build step that needs `matplotlib`, not run by learners) and `record_clip.py` (recomputes the CLIP scores; needs `torch`, `transformers`, `Pillow`, otherwise prints SKIP) |
| [`test_lab.py`](test_lab.py) | Self-check: 27 offline Layer 1 tests plus 4 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`) |
