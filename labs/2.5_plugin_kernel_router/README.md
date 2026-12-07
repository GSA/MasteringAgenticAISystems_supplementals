# Lab 2.5: Mini Plugin Kernel Router

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1e7HAxk4_e3HSg22I_gCAWURX47s-U-2z)

**The live lab runs in Google Colab:** <https://colab.research.google.com/drive/1e7HAxk4_e3HSg22I_gCAWURX47s-U-2z>. Click the badge (or the link) to work through the exercises, run the model demos, and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

To run cells or edit `starter.py`, open the notebook and use **File → Save a copy in Drive**; running cells requires a signed-in Google account.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works while `labs/2.5_plugin_kernel_router` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 30–40 minutes. Framework: plain Python plus the repository's `labkit` (`labs/_kit`, whose only dependency is `openai==2.30.0`). Real Semantic Kernel (`semantic-kernel==1.47.0`) is used only in one optional, ungraded cell and is **not** in `requirements.txt`. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 60 calls: a full run uses about 35 (We Do 3 makes 12, the renderer check 1, the demo about 6, and Layer 2 at most 20).

**Synthetic data only.** Riverbend County Permit Services, the applicants, and the permits are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You support the help-desk copilot for the fictional *Riverbend County Permit Services*. It started with one permit lookup and now has plugins for permits, inspections, and applicant messages, and last week it quoted an inspection date to an applicant who asked about fees. You build the pieces of a small plugin kernel (in the style of Semantic Kernel: `plugin-function` names, native and semantic functions, `Auto` / `Required` / `NoneInvoke` choices with `included_` / `excluded_` filters) and show that it routes each request correctly, never runs a function an agent may not use, and keeps dates and amounts in code, not model text. By the end you will be able to:

1. Fill a prompt template so that every variable goes in exactly once, a missing one stops the call, and text you insert is never treated as template syntax.
2. Work out which functions a model is allowed to see under Auto, Required, and NoneInvoke, with plugin and function filters, and reject a filter that is written wrongly.
3. Route a request so that the model only *proposes* a function and your code decides whether to run it.
4. Measure how much routing depends on function names and descriptions, and decide what to fix before adding more plugins.

Microsoft now presents Microsoft Agent Framework as Semantic Kernel's successor (checked 2026-12-07); this lab teaches Semantic Kernel's plugin ideas with a kernel you can read in a few minutes (`mini_kernel.py`). The full scenario, TODO wording, hint ladder, self-check conditions, analyst path, independent challenge, and further reading are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1e7HAxk4_e3HSg22I_gCAWURX47s-U-2z) and save a copy in your Drive (**File → Save a copy in Drive**).
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (labkit's `openai==2.30.0` pin via `../_kit/requirements.txt`), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=60, required=False)`. `labkit.doctor()` should report `colab_ai`. If Colab asks you to restart the session, restart and run the setup cell again.
3. No API key is required: the default backend is Colab AI (`colab_ai`). If you want Gemini instead (also what the optional Semantic Kernel cell needs, because plain Colab AI has no native tool calling), add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do steps: inspect the five-function catalog (`print_catalog`), inject a fake records client and read the audit (no model calls), and compare clear versus vague function descriptions (`compare_descriptions(llm)`, 12 model calls). Then edit `starter.py` in the Files pane (`repo/labs/2.5_plugin_kernel_router/starter.py`) to implement TODO 1 (`render_template`), TODO 2 (`advertise`), and TODO 3 (`route`). An offline cell runs one TODO's tests at a time; then try your renderer through a semantic function and run `starter.demo(llm)`. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=3)`: all 19 Layer 1 tests print `ok` (4 guided, 4 for TODO 1, 5 for TODO 2, 6 for TODO 3).
6. Self-check, Layer 2 (real model, at most 20 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. All three `TestLive` tests (P1 to P3) must pass; a skipped test is not a pass.
7. Optional: the analyst path (the reference solution's comparison and demo, plus an offline replay of the recorded replies in `fixtures/replies.json` showing what the kernel enforces), a clearly marked reference-solution section (a Layer 1 run with `LAB_MODULE=solution` that does not overwrite your `starter.py`), the ungraded real-Semantic-Kernel cell (`RUN_FRAMEWORK = True`; needs a Gemini key or Ollama, installs `semantic-kernel==1.47.0`, about 90 packages, may need a runtime restart, makes at most 3 calls that labkit does not count, not yet tested in Colab), the independent challenge, and `labkit.report()` for the calls used (they should add up to 60 or fewer).

## Run the lab locally (offline)

You need Python 3.11+ and a clone of this repository, so `labs/_kit` (labkit) sits next to this folder. From the repository root, `bash labs/_kit/setup.sh` makes a `.venv` with labkit's requirement; then:

```bash
cd labs/2.5_plugin_kernel_router
pip install -r requirements.txt   # -r ../_kit/requirements.txt (openai==2.30.0); nothing else
python3 starter.py                # prints the function catalog, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the four `TestGuided` tests pass, 15 TODO tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the three `TestLive` tests are skipped (`Ran 22 tests`, `FAILED (errors=15, skipped=3)`). Success after the TODOs is `Ran 22 tests` and `OK (skipped=3)`.

Without a model, the offline tests and We Do steps 1 and 2 still work; We Do 3, the demo, and Layer 2 are skipped. For those and for `python3 test_lab.py --live`, set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama. For the optional Semantic Kernel run, `pip install semantic-kernel==1.47.0`, then from this folder:

```bash
python3 -c 'import asyncio, sk_optional, labkit; asyncio.run(sk_optional.run_sk(labkit.connect(needs={"text", "tools"}, call_budget=6, required=False)))'
```

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, setup, We Do, TODOs, hint ladder, self-check, analyst path, independent challenge, key points, further reading) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (24 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1e7HAxk4_e3HSg22I_gCAWURX47s-U-2z) is the live, more complete walkthrough (40 cells): scenario and file table, a Secrets status cell, expected output for each We Do step, the full TODO rules, routing-rule table and hint ladder, a per-TODO offline test cell, an offline replay of recorded routing decisions for the analyst path, a marked solution section, notes on the optional Semantic Kernel cell, and the independent challenge |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `render_template`, TODO 2 `advertise`, TODO 3 `route` (`build_kernel`, `compare_descriptions`, `demo`, and `main` are provided) |
| [`mini_kernel.py`](mini_kernel.py) | Provided: the kernel, the plugins (permits, inspections, comms, and the vague permits plugin), `FunctionChoice`, the routing prompt (`pick`), and the audit. Read it; do not edit it |
| [`permit_desk.py`](permit_desk.py) | Provided: the synthetic permits, the records client, the routing requests and their targets, the applicant messages, and the prompt templates. Read it; do not edit it |
| [`sk_optional.py`](sk_optional.py) | Optional, ungraded: the same functions in real Semantic Kernel 1.47.0 with a plugin filter; imports Semantic Kernel only when run |
| [`fixtures/replies.json`](fixtures/replies.json) | Recorded model replies replayed by the offline tests |
| [`test_lab.py`](test_lab.py) | Self-check: 19 offline Layer 1 tests plus 3 live Layer 2 tests |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (labkit's pinned `openai==2.30.0`); Semantic Kernel is deliberately not listed |
