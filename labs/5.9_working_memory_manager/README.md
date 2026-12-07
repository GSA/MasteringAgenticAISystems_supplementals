# Lab 5.9: Working-Memory Manager

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rvS0CS774MqjOhxCh9mKMHCjMLPwaVeB)

**Open the lab in Colab: https://colab.research.google.com/drive/1rvS0CS774MqjOhxCh9mKMHCjMLPwaVeB**

The live lab runs there: a hosted notebook with the Larch County service-desk copilot scenario, notes on word-tokens and the scaled-down window, the five guided We Do steps (the session and the budget, truncation forgets, what matters, three baselines, one real summary), a checkpoint, the three TODOs with the full task, a hint ladder, cells that show your budget and your turn-40 context, the strategy comparison and handoff notes, the self-check, an analyst path with answers, a marked reference solution, and the optional independent challenge.

> **Synthetic data only.** The county, the people, the tablet, and every code in this lab are made up. Do not paste agency data into the lab, a prompt, or the notebook. Free model services may let the provider read and keep what you send.

## What you will learn

You maintain the service-desk copilot for the fictional Larch County building-inspections office. Inspectors' field tablets hold unsynced forms, and troubleshooting sessions run 40 turns. The copilot has room for about 1,100 tokens of history. Version one kept only the newest turns and forgot the asset tag. Version two summarized as it went, and its handoff reported an error code nobody ever saw. You will build the memory manager that stays inside the budget and still hands off every fact that matters:

1. Work out a working-memory budget that sets aside the answer's space and a safety margin before it splits the rest of the history space into tiers.
2. Build each turn's context from pinned facts, checked summaries, turns recalled from an archive, and recent turns, and record everything you leave out.
3. Check a summary for dropped identifiers, invented identifiers, and excess length, and decide what to store when it fails.
4. Measure which facts four strategies still hold at the handoff turn, and which identifiers they made up, then choose one.

Estimated time: 75-90 minutes. Status in `lab.md`: `maturity: draft`. All three TODOs, We Do steps 1 to 4, the budget and context cells, and Layer 1 of the self-check run offline. We Do step 5 (one model call), the live comparison (at most 11 new calls), the handoff notes (up to 4 calls), the analyst path (4 calls) and Layer 2 (at most 16 calls) use a model; without one, those steps say `SKIP` and Layer 2 is skipped.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe.
2. No key is needed. The setup cell connects to a text model with a budget of 40 calls; on Colab, `labkit.doctor()` should report `colab_ai` (Colab's built-in `google.colab.ai`, free, no key). Without a backend the cell says so, and the model steps and Layer 2 are skipped. `requirements.txt` pulls in `labs/_kit/requirements.txt` (`openai==2.30.0`, used inside labkit).
3. Open the Files pane, go to `repo/labs/5.9_working_memory_manager/`, edit `starter.py` (TODO 1 `plan_budget`; TODO 2 `assemble_hierarchical`; TODO 3 `validate_summary`), and re-run the budget, context and comparison cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 24 tests` and `FAILED (errors=16, skipped=3)` (the 5 guided tests pass; the 16 errors are your worklist); when finished, `Ran 24 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). It makes at most 16 model calls and passes when the three `TestLive` tests pass. Without a model backend they are skipped. A skipped test is not a pass.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists):

```bash
cd labs/5.9_working_memory_manager
pip install -r requirements.txt           # openai==2.30.0, used inside labkit
python3 starter.py                        # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1rvS0CS774MqjOhxCh9mKMHCjMLPwaVeB) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `plan_budget`, TODO 2 `assemble_hierarchical`, TODO 3 `validate_summary` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 5 guided tests, 4 for TODO 1, 6 for TODO 2 and 6 for TODO 3 (all offline); 3 Layer 2 live tests are skipped offline |
| [`wm_env.py`](wm_env.py) | Provided: the one module to import from, with the printers for the We Do steps and the comparisons |
| [`wm_session.py`](wm_session.py) | Provided: archive search, summarizers, validate-and-route (`compact`), session driver, baselines |
| [`wm_data.py`](wm_data.py) | Provided: types, the 40-turn session, token and identifier rules |
| [`fixtures/summaries_fixture.json`](fixtures/summaries_fixture.json) | Hand-written placeholder model summaries, with mistakes put in on purpose. No model produced it |
| [`fixtures/compacted_fixture.json`](fixtures/compacted_fixture.json) | Hand-written fixture: what validate-and-route stores for the placeholder summaries. No model produced it |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (openai==2.30.0). Python 3.10+ |
