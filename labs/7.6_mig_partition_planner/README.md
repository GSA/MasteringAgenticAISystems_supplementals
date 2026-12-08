# Lab 7.6: MIG Partition Planner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1T9y4Lzdzxcs_Juz8mmhSsnUSH-z0hxBZ)

**Open the lab in Colab: https://colab.research.google.com/drive/1T9y4Lzdzxcs_Juz8mmhSsnUSH-z0hxBZ**

The live lab runs there: a hosted notebook with the Commonwealth Agent Hub scenario, the four guided We Do steps (read the GPU's profile table, right-size two workloads, watch first-fit strand a GPU, and isolation and Kubernetes strategies), a checkpoint, the three TODOs with the full task and a hint ladder, the self-check, the optional model-proposal cell, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** Every office, workload, and tenant in this lab is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You run the shared GPU platform for *Commonwealth Agent Hub*, a fictional state shared-services office that hosts 16 agent workloads on NVIDIA A100 80GB servers. Procurement needs a GPU count by Friday, and a spreadsheet that adds up "sevenths of a GPU" says five GPUs are plenty. You plan the MIG partitions properly:

1. Check a proposed MIG layout against the GPU's profile table: unknown names, illegal start slices, overlapping memory slices, and compute and instance limits.
2. Place a set of MIG profiles on one GPU with an exact search that does not depend on the order of the requests, and show when no layout exists.
3. Right-size and pack an agent fleet onto the fewest A100 80GB GPUs while keeping one spare, and report utilization and every workload that does not fit.
4. Decide which workloads go on MIG and which may time-slice, and say which Kubernetes resources the `none`, `single`, and `mixed` strategies advertise.

Estimated time: 35-45 minutes. Status in `lab.md`: `maturity: draft`. No GPU is needed: MIG does not run on Colab's free GPUs, so this lab plans partitions instead of creating them, and nothing in it runs `nvidia-smi`. The three TODOs and Layer 1 run offline. The optional model-proposal cell and Layer 2 use a model (at most 3 calls each in the proposal cell; at most 9 calls for Layer 2).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 12 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). `requirements.txt` says the lab is standard-library only (Python 3.10+), so nothing is installed; the optional model cells use labkit from `labs/_kit`. Nothing graded needs a model.
3. Open the Files pane, go to `repo/labs/7.6_mig_partition_planner/`, edit `starter.py` (TODO 1 `validate_layout`, TODO 2 `place`, TODO 3 `plan_fleet`), and re-run the two try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 27 tests` and `FAILED (errors=22, skipped=1)` (the 4 guided tests pass; the 22 errors are your worklist); when finished, `Ran 27 tests` and `OK (skipped=1)`. Then `compare()` should print no `TODO` message and show `Plan check: PASS`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It passes if one of three model proposals is a valid layout of the requested instances. Without a model backend it is skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.6_mig_partition_planner
python3 starter.py                        # We Do steps, TODO status, your report
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

The lab itself installs nothing. A model backend is optional locally and only for the optional model cells (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`); that needs `pip install -r ../_kit/requirements.txt`. Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1T9y4Lzdzxcs_Juz8mmhSsnUSH-z0hxBZ) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `validate_layout`, TODO 2 `place`, TODO 3 `plan_fleet` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 26 offline Layer 1 tests (4 guided, 7 for TODO 1, 6 for TODO 2, 9 for TODO 3) and 1 Layer 2 live test |
| [`mig_provided.py`](mig_provided.py) | Provided: the profile-table parser, `show_profiles`, `weights_gib`, `pick_profile`, `naive_first_fit`, `show_gpu`, `show_isolation`, `advertise`, `compare()` and the model-proposal helper |
| [`fleet_data.py`](fleet_data.py) | The fictional Commonwealth Agent Hub fleet (W01-W16), the chapter's three-tier example, the 95%-full cluster and the 50-tenant platform |
| [`data/`](data/) | Two illustrative `nvidia-smi mig` listings (`a100_80gb_lgip.txt`, `a100_80gb_lgipp.txt`) and `ABOUT.md` |
| [`requirements.txt`](requirements.txt) | Standard library only, Python 3.10+ (installs nothing) |
