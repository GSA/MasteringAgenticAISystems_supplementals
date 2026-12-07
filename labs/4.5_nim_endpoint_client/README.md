# Lab 4.5: Portable NIM Client

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1yC4m-cwxr2BvcZ9mEhfzVMV_TeQLU7OW)

**Open the lab in Colab: https://colab.research.google.com/drive/1yC4m-cwxr2BvcZ9mEhfzVMV_TeQLU7OW**

The live lab runs there: a hosted notebook with the GrantDesk scenario, the catalog of hosted, self-hosted and stand-in NIM endpoints, the three guided We Do steps (tour a NIM's API, same code with two clients, pick a profile), the three TODOs with the full task, a hint ladder and a try cell, the three-endpoint comparison, an optional hosted-NIM cell, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** GrantDesk, the State Grants Office, its FAQ, and its host names are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You are on the platform team for *GrantDesk*, a fictional state grants help assistant. It was prototyped against NVIDIA's hosted NIM API and next quarter moves to a NIM container in your own cluster. The move must be a configuration change, not a rewrite, and the agent must never send traffic to a model that is still loading or misconfigured. You will:

1. Point the same agent at a hosted, self-hosted, or local NIM endpoint by changing configuration only, and reject configuration that cannot work.
2. Let traffic through only when the model is ready: wait while it loads, give up quickly when nothing answers, and always stop at a timeout.
3. Turn status codes and connection errors into named findings that say who fixes what, and check one test reply against the OpenAI response format.
4. Run one unchanged agent against a NIM stand-in and NVIDIA's hosted API, and pick a NIM profile that fits a given GPU.

Estimated time: 35-45 minutes. Status in `lab.md`: `maturity: draft`.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe. No GPU or real NIM is needed: your test NIM is a stand-in (`NimStub`) with a NIM's HTTP API.
2. No key is needed. The default model is Colab's built-in `google.colab.ai` (`colab_ai`, free, via labkit; call budget 16). Optionally add `NVIDIA_API_KEY` to Colab Secrets for the optional hosted-NIM cell.
3. Open the Files pane, go to `repo/labs/4.5_nim_endpoint_client/`, edit `starter.py` (TODO 1 `resolve_endpoint`, TODO 2 `wait_until_ready`, TODO 3 `preflight`), and re-run the try cell after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 20 tests` and `FAILED (errors=13, skipped=2)` (the 5 guided tests pass; the 13 errors are your worklist); when finished, `Ran 20 tests` and `OK (skipped=2)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). `test_live_stub_agent` should pass; `test_live_hosted_nim` may be skipped without an NVIDIA key.
6. In the three-endpoint table, `lab.md` expects the `selfhosted` row to show `NotReady UNREACHABLE (3 probes)` because its made-up host does not resolve. On a network with a catch-all DNS answer it can show `DOWN` instead, which reflects the network, not your code.
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/4.5_nim_endpoint_client
pip install -r requirements.txt           # installs openai==2.30.0 (via labs/_kit), Python 3.10+
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

Everything graded in Layer 1 works offline: the stand-in, the readiness traces, the preflight rules, and the diagnosis table are plain Python. Only the chat steps and Layer 2 (`python3 test_lab.py --live`) need a model backend (a free `GEMINI_API_KEY`, or Ollama); without one they print `SKIP`. See `labs/_kit/README.md`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1yC4m-cwxr2BvcZ9mEhfzVMV_TeQLU7OW) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `resolve_endpoint`, TODO 2 `wait_until_ready`, TODO 3 `preflight` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 4 for TODO 1, 4 for TODO 2, and 5 for TODO 3 (all offline); the two Layer 2 live tests are skipped offline |
| [`nim_env.py`](nim_env.py) | Provided: the endpoint catalog, the NIM stand-in (`NimStub`), `NimClient`, and the response-contract check (read, do not edit) |
| [`nim_views.py`](nim_views.py) | Provided: the We Do demos, readiness traces, profile table, three-endpoint comparison, and diagnosis table (read, do not edit) |
| [`fixtures/engine_replies.json`](fixtures/engine_replies.json) | Recorded replies the stand-in can return |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`, used inside labkit) |
