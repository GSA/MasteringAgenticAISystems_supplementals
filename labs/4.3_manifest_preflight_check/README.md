# Lab 4.3: Manifest Preflight Check

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1uelqAsNySVHVlTxvfPe-ToHihj8cGB3b)

**Open the lab in Colab: https://colab.research.google.com/drive/1uelqAsNySVHVlTxvfPe-ToHihj8cGB3b**

The live lab runs there: a hosted notebook with the GrantDesk scenario, the guided We Do steps (read the bundle, run the rules that exist, do the quota math, read the rule catalog), the three TODOs with a hint ladder and a try cell, the comparison of three health-probe designs, the preflight of your fixed bundle, the self-check, the optional model-reviewer cell, an analyst path, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The help desk, the agents, the images, and the manifests in this lab are made up. Do not paste agency data or real manifests into the lab, a prompt, or the notebook. Do not apply these manifests to any cluster.

## What you will learn

You run the platform for *GrantDesk*, a fictional state grants help desk. A coordinator agent routes applicant questions to a GPU-backed policy-expert agent that loads an 8-billion-parameter model in about 150 seconds on a warm node and up to 240 seconds on a cold one. A colleague adapted the manifests from a tutorial, and in the last pilot the policy-expert pods restart-looped while the Service sent applicants to pods that could not answer. You preflight-check the bundle and ship a version that passes. You will:

1. Check a container's CPU, memory, and GPU requests and limits, reading Kubernetes units such as `500m` and `16Gi` and applying the rules for GPUs.
2. Work out what three health probes do to an agent that loads a large model slowly: how often it is restarted, when it starts serving, and how long it is offered traffic it cannot answer.
3. Fix a draft bundle until all ten preflight rules pass, including a GPU quota that limits how a new version can be rolled out.

Estimated time: 35-45 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed, and no graded part needs a model. No Kubernetes cluster is used. If a model is available, the default is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit). Optionally add `GEMINI_API_KEY` to Colab Secrets. Only the optional model-reviewer cell (1 call, 3 at most) and Layer 2 (at most 9 calls) use a model; the budget is 12 calls.
3. Open the Files pane, go to `repo/labs/4.3_manifest_preflight_check/`, edit `starter.py` (TODO 1 `check_resources`, TODO 2 `simulate_pod`, TODO 3 `fix_bundle`), and re-run the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 22 tests` and `FAILED (errors=16, skipped=1)` (the 5 guided tests pass; the 16 errors are your worklist); when finished, `Ran 22 tests` and `OK (skipped=1)`. Then compare `starter.compare_probe_designs()` with the table in `lab.md` (section "Self-Check"), and check that `print_findings(lint(fix_bundle(...)))` prints `0 findings`.
5. Layer 2 (live, optional): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). Without a model backend the live test is skipped.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.3_manifest_preflight_check
pip install -r requirements.txt           # installs nothing: standard library only, Python 3.10+
python3 starter.py                        # the We Do walk-through, then the unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded works offline: the probe simulator and the ten preflight rules are plain Python, and no cluster is used. Only the optional model-reviewer cell and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); for those, also run `pip install -r ../_kit/requirements.txt` and see `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1uelqAsNySVHVlTxvfPe-ToHihj8cGB3b) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `check_resources`, TODO 2 `simulate_pod`, TODO 3 `fix_bundle` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 5 for TODO 1, 7 for TODO 2, and 4 for TODO 3 (all offline); the one Layer 2 live test is skipped offline |
| [`k8s_env.py`](k8s_env.py) | Provided: reading and printing the bundle, eight of the ten rules, the reports, and the optional model reviewer (read, do not edit) |
| [`manifests/draft.json`](manifests/draft.json) | The colleague's bundle: nine objects in one JSON file |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+) |
