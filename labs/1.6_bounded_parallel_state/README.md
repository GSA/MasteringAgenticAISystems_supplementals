# Lab 1.6: Bounded, Parallel Research State

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18iMlaGZ-i-Hemi9G3l71jcTEmj0jiajB)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/18iMlaGZ-i-Hemi9G3l71jcTEmj0jiajB)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.6_bounded_parallel_state` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Model: none needed for any graded part. One optional, ungraded cell (2 model calls) and the optional Layer 2 tests (at most 4 calls) use Colab's built-in `google.colab.ai` (free, no key); the notebook's budget is 8 model calls.

**Synthetic data only.** The transit office, district, routes, and figures in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support *TransitDesk*, a fictional city transit office whose research assistant helps an analyst draft a brief on late-night bus service for the Riverside district. Each turn the assistant runs five searches one after another and appends everything to its history; by turn 15 the history no longer fits the model's context limit. A quick fix that kept only the last 15 messages made it fast again, but the brief then ignored the $1.2M budget cap the analyst gave in turn 2. You make the assistant bounded, fast, and still faithful to what it was told. By the end you will be able to:

1. Write a reducer that keeps only the last `n` messages without changing the lists it is given.
2. Move facts and decisions into long-term memory before their messages are dropped, so that all four critical notes survive a 40-turn session.
3. Run independent searches at the same time with `asyncio.gather`, keeping their order and turning a failed search into an error entry.
4. Compare the options with numbers: state size, latency, notes kept, and search time.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/18iMlaGZ-i-Hemi9G3l71jcTEmj0jiajB). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (this lab needs only the Python standard library, so nothing is installed), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=8, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`), and only the optional cells use it. If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.6_bounded_parallel_state/starter.py`) to implement TODO 1 `keep_last_n`, TODO 2 `compact`, and TODO 3 `gather_searches`. `show_session()`, `compare_growth()`, and `compare_search()` need no model. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 21 tests` and `OK (skipped=2)`: all 19 Layer 1 tests print `ok` (4 guided and 5 for each TODO). `starter.compare_growth()` should show only `keep_last_n(15) + memory` reading `PASS` (4,439 peak tokens, 4 of 4 critical notes kept), and `starter.compare_search()` should show `asyncio.gather` as `overlapped` (about 0.30 s, 5 in flight).
6. Self-check, Layer 2 (optional, real model, at most 4 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. It checks that the bare prompt `"Continue the task."` cannot name the task, and that the context rebuilt by your `compact` lets the model state the budget cap and the hearing date in at least 2 of 3 tries. It is skipped when there is no model.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare_growth()` and `solution.compare_search()` plus an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. The graded parts use only the standard library, so there is nothing to install:

```bash
cd labs/1.6_bounded_parallel_state
pip install -r requirements.txt   # optional: a no-op, the file lists no packages
python3 starter.py                # prints the session and both tables, with TODO markers
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 15 tests are reported as `ERROR` with `NotImplementedError`, and the two `TestLiveOptional` tests are skipped. Success after the TODOs is `Ran 21 tests` and `OK (skipped=2)`.

For the optional model demo and `python3 test_lab.py --live` (Layer 2), run `bash labs/_kit/setup.sh` from the repository root (or `pip install -r ../_kit/requirements.txt`) and set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment. Then:

```bash
python3 -c "import sys; sys.path.insert(0, '../_kit'); import labkit, starter; \
starter.demo_amnesia(labkit.connect(call_budget=8, required=False), \
starter.run_session('append_only', turns=2)['state'])"
```

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (26 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/18iMlaGZ-i-Hemi9G3l71jcTEmj0jiajB) is a longer 38-cell walkthrough with the full TODO wording and hint ladder, starter stubs, a TODO progress probe, the expected tables, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `keep_last_n`, TODO 2 `compact`, TODO 3 `gather_searches`; `compare_growth` and `compare_search` are provided |
| [`research_env.py`](research_env.py) | The TransitDesk world: the session, the token and latency rules, the search stub, and the report printers. Read it; do not edit it |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests plus 2 optional live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | No third-party packages (standard library only); the optional model cell uses repo-local labkit from `labs/_kit` |
