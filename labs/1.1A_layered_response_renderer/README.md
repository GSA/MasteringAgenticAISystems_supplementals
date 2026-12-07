# Lab 1.1A: Layered Response Renderer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1BK7Unt5qQIR6MmfJHWMoRguibXEiTTYW)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1BK7Unt5qQIR6MmfJHWMoRguibXEiTTYW)) to work through the exercises, call a model, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

This lab is part of [Mastering Agentic AI Systems — Supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals). Time: 75–90 minutes.

**Synthetic data only.** Do not paste agency, customer, or personal data into the lab, a prompt, or the notebook.

## What this lab teaches

You will build the layer that decides what a reviewer of the fictional *Northbay Grants Copilot* sees by default, what opens on request, and how each kind of failure is explained. By the end you will be able to:

1. Write a confidence line whose band label and percentage agree, that states its reason, and that offers a safer option when confidence is not High.
2. Render one agent turn as cumulative Essential, Expanded, and Technical views that keep system details out of the first two, reference earlier context, and auto-expand after a failed or retried step.
3. Turn a structured agent error into a category-specific message (transient, user input, capability limit, policy violation) that hides internals by default.
4. Check a model-drafted Essential summary for leaked internals, invented or dropped figures, and mismatched confidence, and fall back to the template when it fails.

The full scenario, line formats, hint ladder, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1BK7Unt5qQIR6MmfJHWMoRguibXEiTTYW). If you are not the owner, use **File → Save a copy in Drive** (or **Copy to Drive**) so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository, installs `requirements.txt` (which pulls in `labkit` and pins `openai==2.30.0`), and calls `labkit.connect(needs={"text"}, call_budget=30)`.
3. `labkit.doctor()` should report **`colab_ai`**: Colab's built-in `google.colab.ai` model, which is free and needs no API key.
4. A key is optional. If you want Gemini (or another backend) instead of or in addition to Colab AI, open the **Secrets** panel (key icon, left sidebar), add `GEMINI_API_KEY` (free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run the setup cell. Never put a key in a cell, a file, or git. Use a dedicated training key with a low spend limit.
5. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.1A_layered_response_renderer/starter.py`). The Colab machine is temporary: **download `starter.py` before you close the tab**.
6. Self-check:
   - Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 30 tests` and `OK (skipped=3)`.
   - Layer 2 (real model, at most 9 calls): **`%run test_lab.py --live`**. Use `%run`, not `!python3 test_lab.py --live`, so the tests run in this kernel and can see Colab's model and Secrets. Success: the three `TestLive` tests pass.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.report(llm)` and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository (so `labs/_kit` is available). A model backend is optional: without one, everything except the model cells and Layer 2 still works.

```bash
# from the repository root (recommended once per machine)
bash labs/_kit/setup.sh
source .venv/bin/activate

cd labs/1.1A_layered_response_renderer
pip install -r requirements.txt
python3 starter.py      # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py     # Layer 1: offline self-check
```

Success for Layer 1 is the same as in Colab: `Ran 30 tests` and `OK (skipped=3)` after you implement the TODOs. Before you change anything, the four `TestGuided` tests pass, the TODO tests are reported as `ERROR` with `NotImplementedError`, and the three `TestLive` tests are skipped.

To run Layer 2 locally you need a backend from `labs/_kit/README.md` (a free `GEMINI_API_KEY`, a local Ollama model, or another supported key). Then:

```bash
python3 test_lab.py --live
```

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, TODOs, hints, self-check, analyst path) |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (22 cells). It uses the same labkit bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1BK7Unt5qQIR6MmfJHWMoRguibXEiTTYW) is a longer 32-cell version with more of the `lab.md` explanation, a Secrets check, starter stubs, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: provided We Do helpers plus TODO 1–4 |
| [`session_data.py`](session_data.py) | The recorded seven-turn session (application GA-2291) |
| [`fixtures/drafts.json`](fixtures/drafts.json) | Recorded model drafts used when no backend is available |
| [`test_lab.py`](test_lab.py) | Self-check (Layer 1 offline, Layer 2 with `--live`) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | Installs labkit's pin (`-r ../_kit/requirements.txt`, currently `openai==2.30.0`) |

