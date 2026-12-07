# Lab 1.5A: Checkpointed State Machine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1jsu4xCv-N98R-77mnN2RVAw4AQrfeQWN)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1jsu4xCv-N98R-77mnN2RVAw4AQrfeQWN)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.5A_checkpointed_state_machine` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 40–50 minutes. Model: none needed for any graded part. One optional, ungraded cell uses Colab's built-in `google.colab.ai` (free, no key); the notebook's budget is 8 model calls (that cell makes at most 3), and the optional Layer 2 test makes 2 (never more than 4).

**Synthetic data only.** Every application, business, and system in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You maintain *PermitDesk*, a fictional county service whose intake agent reads uploaded permit applications, classifies them, extracts fields, validates them, and files a record with the county records service. Last Tuesday the records service timed out *after* saving a record, and the intake script restarted the application from scratch and filed a second copy, so the inspection team scheduled two visits for one building. You rebuild the intake engine so that a failure resumes from the last completed step and a retried filing can never create a duplicate. By the end you will be able to:

1. Apply a workflow step's changes to the state without editing the old state, and reject a misspelled field or a wrong type.
2. Move a workflow one step at a time using a table of allowed transitions, and record every move in an audit log.
3. Save progress after each step, and after a failure carry on from the last saved step instead of starting over.
4. Build an idempotency key so that retrying a write cannot file the same record twice.

The full scenario, TODO wording, hint ladder, analyst path, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1jsu4xCv-N98R-77mnN2RVAw4AQrfeQWN). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (this lab needs only the Python standard library, so nothing is installed), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=8, required=False)`. `labkit.doctor()` should report `colab_ai`.
3. No API key is required: the default backend is Colab's key-free `google.colab.ai` (`colab_ai`), and only the optional model cell uses it. If `labkit.doctor()` does not report `colab_ai`, or you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.5A_checkpointed_state_machine/starter.py`) to implement TODO 1 `apply_update`, TODO 2 `step`, TODO 3 `run`, and TODO 4 `idempotency_key`. `show_machine()`, `run_batch()`, `demo_p104()`, and `compare()` need no model. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 22 tests` and `OK (skipped=1)`: all 21 Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 5 for TODO 2, 5 for TODO 3, 3 for TODO 4). `starter.compare()` should print three rows with only `checkpoint + resume + idempotency key` reading `PASS` (6 classify calls, 26 node calls, 3 records, 0 duplicates).
6. Self-check, Layer 2 (optional, real model, 2 calls, never more than 4): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. It checks that resuming reuses the label already saved instead of asking the model again, and is skipped when there is no model.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.compare()` and `solution.print_trace(solution.demo_p104())` plus an optional Layer 1 run with `LAB_MODULE=solution`, and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. The graded parts use only the standard library, so there is nothing to install:

```bash
cd labs/1.5A_checkpointed_state_machine
pip install -r requirements.txt   # optional: a no-op, the file lists no packages
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the three `TestGuided` tests pass, 18 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the one `TestLiveOptional` test is skipped. Success after the TODOs is `Ran 22 tests` and `OK (skipped=1)`.

For the optional model demo and `python3 test_lab.py --live` (Layer 2), run `bash labs/_kit/setup.sh` from the repository root (or `pip install -r ../_kit/requirements.txt`) and set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment. Then:

```bash
python3 -c "import sys; sys.path.insert(0, '../_kit'); import labkit, starter; \
starter.demo_llm_classifier(labkit.connect(call_budget=8, required=False))"
```

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official notebook shipped in the repo (24 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1jsu4xCv-N98R-77mnN2RVAw4AQrfeQWN) is a longer 36-cell walkthrough with the full TODO wording and hint ladder, starter stubs, a TODO progress probe, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `apply_update`, TODO 2 `step`, TODO 3 `run`, TODO 4 `idempotency_key`; `compare`, `demo_p104`, and `demo_llm_classifier` are provided |
| [`permit_env.py`](permit_env.py) | The PermitDesk world: state schema, transition table, six synthetic applications, workflow nodes, records service, checkpoint helpers. Read it; do not edit it |
| [`permit_tools.py`](permit_tools.py) | The demos and reports that run your engine (`show_machine`, `run_batch`, `compare`, `print_trace`, the optional model classifier) |
| [`test_lab.py`](test_lab.py) | Self-check: 21 offline Layer 1 tests plus 1 optional live Layer 2 test |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | No third-party packages (standard library only); the optional model cell uses repo-local labkit from `labs/_kit` |
