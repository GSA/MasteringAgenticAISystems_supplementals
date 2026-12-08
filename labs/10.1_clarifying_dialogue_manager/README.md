# Lab 10.1: A Dialogue Manager That Clarifies, Confirms, and Hands Off

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ZUBrD4TqiQHr5uj9z7MdmjW43IdFquaZ)

**Open the lab in Colab: https://colab.research.google.com/drive/1ZUBrD4TqiQHr5uj9z7MdmjW43IdFquaZ**

The live lab runs there: a hosted notebook with the InspectLine scenario, the four guided We Do steps (the service, understanding is not policy, the pilot's rigid form-filler, and letting a model read), a checkpoint, the four TODOs with the full task and a hint ladder, try-it cells for each TODO, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Synthetic data only.** The county, its residents, permits, and bookings are made up, and nothing in this lab books anything real. Do not paste agency data into the lab, a prompt, or the notebook.

## What you will learn

You support InspectLine, the chat assistant of the fictional Riverbend County building department. Residents and contractors use it to book, move, cancel, or check building inspections. The pilot used a rigid form-filler. It booked the wrong day when a contractor corrected themselves, cancelled an inspection that a resident only wanted to move, and kept asking for a date after someone asked for a person. Before the county widens the pilot, you will build a dialogue manager that clarifies, confirms, and hands off, and you will prove with numbers that it is better.

1. Decide for each message whether to proceed, ask a clarifying question at the right level of detail, or hand off to a person.
2. Track a conversation so that details fill in one question at a time, corrections replace earlier values, and no booking, move, or cancellation runs without a clear yes to a read-back.
3. Score conversations on success, turns, clarifications, repairs, and handoffs, and show why completion rate alone ranks a rigid form-filler as high as a careful manager.
4. Run your manager with a live model reading the messages, and again with the model playing the resident, and check that the confirmation rule still holds.

Estimated time: 60-80 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs, `compare()`, and Layer 1 run offline. We Do Step 4, the optional chat, and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 30 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except We Do Step 4 (which then shows labelled hand-written placeholder frames), the optional chat, and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/10.1_clarifying_dialogue_manager/`, edit `starter.py` (TODO 1 `clarification_decision`, TODO 2 `update_state`, TODO 3 `next_action`, TODO 4 `score_conversation` and `summarize`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 55 tests` and `FAILED (errors=36, skipped=4)` (the 15 `TestGuided` and `TestGuidedGuards` tests pass; the 36 errors are your worklist); when finished, `Ran 55 tests` and `OK (skipped=4)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The four `TestLive` tests pass: at least 2 of 3 phrasings are read as "cancel BK-1043", at least 2 of 3 vague requests lead to a clarifying question, and on the scripted C3 messages and on the pretend-resident run no wrong and no unconfirmed action happens (at most 19 model calls). Without a backend they skip, and a skipped test is not a pass.
6. `compare()` shows this for your manager: success 1.0, completion 0.7, wrong actions 0, unconfirmed actions 0, mean turns to completion 3.571, clarification rate 0.125, repair rate 0.094. `labkit.report()` should show 29 calls or fewer.
7. Optional: set `TRY_CHAT = True` to talk to your manager (at most 6 messages). It is off by default so **Run all** does not wait for typing.
8. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/10.1_clarifying_dialogue_manager
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for We Do Step 4, the optional chat, and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`; `bash labs/_kit/setup.sh` sets up the kit). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1ZUBrD4TqiQHr5uj9z7MdmjW43IdFquaZ) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `clarification_decision`, TODO 2 `update_state`, TODO 3 `next_action`, TODO 4 `score_conversation` and `summarize` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 51 offline Layer 1 tests (15 provided-code checks, 7 for TODO 1, 6 for TODO 2, 18 for TODO 3, 5 for TODO 4) and 4 Layer 2 live tests |
| [`inspect_env.py`](inspect_env.py) | Services, required details, bookings, the fake booking system, and every sentence the assistant says |
| [`dialogues.py`](dialogues.py) | Ten scripted conversations, the label schema, and the model prompts |
| [`guards.py`](guards.py) | Code checks that do not take the model's word for what the resident said |
| [`dialogue_kit.py`](dialogue_kit.py) | The data classes, the rigid baseline bot, the model steps, and the printouts |
| [`fixtures/`](fixtures/) | `nlu_recorded.json`: hand-written placeholder frames shown in We Do Step 4 when no model is available |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
