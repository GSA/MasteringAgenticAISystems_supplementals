# Lab 9.7: Subject-Rights Service for an Agent's Memory

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1k4fa3WRXO61eOxK-9ElW9fL5KV4OQbwV)

**Open the lab in Colab: https://colab.research.google.com/drive/1k4fa3WRXO61eOxK-9ElW9fL5KV4OQbwV**

The live lab runs there: a hosted notebook with the HarborPass scenario, the six guided We Do steps (read the register, use data after consent was withdrawn, erase by user ID, search the stale index, optionally rewrite a digest, and try the front door), a checkpoint, the four TODOs with the full task and a hint ladder, the self-check, a marked reference solution with the analyst path, and the independent challenge.

> **Not legal advice.** This lab teaches engineering patterns and simplifies the law on purpose. The section "Legal simplifications" in `lab.md` lists every shortcut. Your privacy office and legal counsel decide real cases.

> **Synthetic data only; do not paste real personal data.** Every person, company, processor, and record in this lab is made up. Do not paste real personal data into the lab, a prompt, or the notebook.

## What you will learn

You are on the privacy engineering team of *HarborPass*, a fictional visitor-services company established in an EU member state. Its agent books harbor tours and accessibility support, so the GDPR applies to it. The agent remembers people in five places: episodes, profile facts, chat logs, a search index, and weekly staff digests. The company also keeps a consent ledger, an audit log, and backups.

A visitor, Mara Quinlan (fictional), asked on 16 November 2026 for a copy of everything held about her, and today, 20 November, she asks for erasure. Miss one copy and her details come back the next time the agent rewrites a digest. Delete too much and the company loses an accounting record that, in this story, national law requires it to keep.

1. Check, each time the agent reads its memory, that the purpose matches, the retention period has not ended, and the latest consent is still valid.
2. Find every copy of one person's data, including copies the agent made and mentions in other people's records, and package them as an access export.
3. Erase one person across the agent's stores, keep what the law requires you to keep, say why, and issue a receipt that does not name the person.
4. Check the erasure by searching again, including after a model rewrites a summary.

Estimated time: 60-75 minutes. Status in `lab.md`: `maturity: draft`. The four TODOs and Layer 1 run offline. The digest rewrite and Layer 2 use a model. On Colab the default is Colab's built-in `google.colab.ai` (free, no key).

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. The setup cell connects to a text model with a budget of 20 calls if one is available; on Colab, `labkit.doctor()` should report `colab_ai`. If it reports SKIP, everything except the digest rewrite and Layer 2 still works. A free `GEMINI_API_KEY` in Colab Secrets is an optional alternative. `requirements.txt` pulls `labs/_kit/requirements.txt` (`openai==2.30.0`).
3. Open the Files pane, go to `repo/labs/9.7_subject_rights_service/`, edit `starter.py` (TODO 1 `may_process`, TODO 2 `find_subject_data`, TODO 3 `erase_subject`, TODO 4 `verify_erasure`), and re-run the try cells after each change.
4. Self-check Layer 1 (offline): `!python3 test_lab.py`. Before editing, expect `Ran 57 tests` and `FAILED (errors=33, skipped=3)` (the 21 guided tests pass; the 33 errors are your worklist); when finished, `Ran 57 tests` and `OK (skipped=3)`.
5. Layer 2 (live): `%run test_lab.py --live` (if it hits `SystemExit`, use `labkit.testing.run_tests_in_kernel("test_lab.py", live=True)`). The three `TestLive` tests pass: after a proper erasure both digests rebuild with nothing of hers in them (3 of 3 runs) and stay useful (2 of 3), and a digest rebuilt from the old one is flagged (3 of 3). Without a backend they skip, and a skipped test is not a pass. `labkit.report()` should show 20 calls or fewer.
6. `report(llm)` shows: your gate allows nothing for marketing; an access export of 31 items (27 key, 3 identifier, 1 lineage); the naive erasure `FAIL` with 18 residues and `facts:F05` wrongly deleted or changed; and your erasure `PASS` with 0 residues and 2 documented exceptions (`backups:BK-2026-11-15`, `facts:F05`).
7. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/9.7_subject_rights_service
pip install -r requirements.txt
python3 starter.py                        # We Do steps, then unfinished TODOs
python3 test_lab.py                       # Layer 1, offline
LAB_MODULE=solution python3 test_lab.py   # check the reference solution
```

A model backend is optional locally and only for the digest rewrite and Layer 2 (a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Layer 2 is `python3 test_lab.py --live`.

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, legal simplifications, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1k4fa3WRXO61eOxK-9ElW9fL5KV4OQbwV) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: TODO 1 `may_process`, TODO 2 `find_subject_data`, TODO 3 `erase_subject`, TODO 4 `verify_erasure` |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 54 offline Layer 1 tests (21 guided, plus TODO tests) and 3 Layer 2 live tests |
| [`harbor_data.py`](harbor_data.py) | The made-up records, the register of purposes, and helpers (`mentions`, `redact`, `subject_ref`, `hold_reason`, `retained_entry`, `origin`, `rebuild_index`) |
| [`harbor_service.py`](harbor_service.py) | The memory read, the access export, the weekly digest, and the report |
| [`intake.py`](intake.py) | The front door: identity check, request types, reply deadlines |
| [`fixtures/`](fixtures/) | Hand-written model replies for the digest rewrite (`digest_replies.json`) |
| [`requirements.txt`](requirements.txt) | `-r ../_kit/requirements.txt` (`openai==2.30.0`) |
