# Lab 1.8: Autoscaler Replay and Manifest Audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1I34d3Qih3EJz6VMqiVDD4TeggTTDcSP2)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1I34d3Qih3EJz6VMqiVDD4TeggTTDcSP2)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this folder from [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals) on GitHub, so it only works once `labs/1.8_autoscaler_replay_audit` is on `master` there. If the setup cell says the lab files were not found, the folder has not been pushed yet.

Time: 60–75 minutes. No graded part uses a model. The notebook connects to Colab's built-in `google.colab.ai` (free, no key) with a budget of 12 calls, only for an optional, ungraded "second reviewer" cell and its optional Layer 2 test (at most 9 calls).

**Synthetic data only.** The agency, the agent (*FileRight Assistant*), the traffic, and the manifests in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What this lab teaches

You run the platform for a fictional state tax-filing help agent. On deadline day, traffic jumps to more than three times business-hours load within ten minutes, and each new pod needs three minutes to load its model. You build the autoscaler's decision logic, replay it against a four-hour trace, and audit a colleague's draft launch manifest before it ships. By the end you will be able to:

1. Compute an autoscaler's replica recommendation from several agent metrics, applying tolerance, highest-wins, and min/max bounds (queue-to-compute ratio as the primary metric).
2. Apply stabilization windows and rate-limit policies so the autoscaler scales up fast and down cautiously.
3. Audit a Deployment, Service, and HPA manifest against pre-launch rules for probes, resources, replica bounds, budget, scaling metric, behavior, and routing.
4. Replay six configurations and choose one using breach minutes, cost, and scaling reversals.

The full scenario, TODO wording, hint ladder, analyst path, and citations are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1I34d3Qih3EJz6VMqiVDD4TeggTTDcSP2). If you are not the owner, use **File → Save a copy in Drive** so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository (only `labs/_kit` and this lab), runs `%pip install -q -r requirements.txt` (standard library only; nothing to install), adds `labs/_kit` to the path, changes into this lab folder, and calls `labkit.connect(needs={"text"}, call_budget=12, required=False)`. `labkit.doctor()` should report `colab_ai` when a Colab model is available; the lab works without one.
3. No API key is required. If you want Gemini instead, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. An optional cell only reports which secrets are `set` or `not set`. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. We Do shows the trace (`show_trace()`), metric snapshots (`observe`), the static 20-pod baseline (0 breach minutes, 80.00 pod-hours, $480.00), and the two audit rules that already exist (R3 and R8). Then edit `starter.py` in the Files pane (`repo/labs/1.8_autoscaler_replay_audit/starter.py`) to implement TODO 1 `desired_replicas`, TODO 2 `next_replicas`, and TODO 3 `audit`. Then run `compare()`, which replays all six configurations. The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check, Layer 1 (offline): `!python3 test_lab.py`. Success is `Ran 24 tests` and `OK (skipped=1)`: all 23 Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2, 6 for TODO 3). Your `compare()` table must match the one in `lab.md`.
6. Self-check, Layer 2 (optional, real model, at most 9 calls): `%run test_lab.py --live`. If `%run` stops with `SystemExit` instead of a test summary, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`. It passes if, in 2 of 3 tries, the model names at least 3 of the draft manifest's 6 broken rules.

The hosted notebook also includes an analyst path (no coding), a clearly marked reference-solution section (`solution.compare()`, and an optional Layer 1 run with `LAB_MODULE=solution`; it does not overwrite your `starter.py`), and an optional independent challenge.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository, so `labs/_kit` (labkit) is next to this folder. There is nothing to install for the graded parts. From the repository root, `bash labs/_kit/setup.sh` installs the kit's one dependency (only needed for the optional model cell); or from this folder:

```bash
cd labs/1.8_autoscaler_replay_audit
pip install -r requirements.txt   # no third-party dependencies
python3 starter.py                # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py               # Layer 1: offline self-check
```

Before you change anything, the five `TestGuided` tests pass, 18 tests are reported as `ERROR` with `NotImplementedError: TODO n`, and the `TestLive` test is skipped (`FAILED (errors=18, skipped=1)`). Success after the TODOs is `Ran 24 tests` and `OK (skipped=1)`.

For the optional model review and `python3 test_lab.py --live` (Layer 2), set up one backend from [`labs/_kit/README.md`](../_kit/README.md), for example a free `GEMINI_API_KEY` in your environment, or Ollama.

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, We Do, TODOs, hints, self-check, analyst path, citations) |
| [`lab.ipynb`](lab.ipynb) | Official short notebook shipped in the repo (27 cells), with the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1I34d3Qih3EJz6VMqiVDD4TeggTTDcSP2) is the live, more complete walkthrough (37 cells): scenario, a Secrets status cell, a TODO summary and hint ladder, printed starter stubs, a marked solution section, and an independent challenge. |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `desired_replicas`, TODO 2 `next_replicas`, TODO 3 `audit` |
| [`autoscale_env.py`](autoscale_env.py) | Provided: the trace, the metrics, three audit rules, the replay loop, the reports. Read it; do not edit it |
| [`manifests/draft.json`](manifests/draft.json) | The colleague's draft launch manifest |
| [`manifests/reference.json`](manifests/reference.json) | The chapter's worked example, adapted to this agent |
| [`test_lab.py`](test_lab.py) | Self-check: 23 offline Layer 1 tests plus 1 live Layer 2 test |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only) |
