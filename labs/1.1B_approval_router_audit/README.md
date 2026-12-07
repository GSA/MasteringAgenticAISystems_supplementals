# Lab 1.1B: Approval Router and Accessible Approval Cards

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1SlV2fEY_16zfvotJvaRXj6e3GELTmNXD)

**The live lab runs in Google Colab.** Click the badge (or open [this Colab notebook](https://colab.research.google.com/drive/1SlV2fEY_16zfvotJvaRXj6e3GELTmNXD)) to work through the exercises and run the self-checks. The files in this folder are the source for that notebook; they are not a substitute for opening the Colab link.

The notebook's setup cell sparse-clones this repository from GitHub. **It will not find this lab until the `labs/1.1B_approval_router_audit` folder has been pushed** to [GSA/MasteringAgenticAISystems_supplementals](https://github.com/GSA/MasteringAgenticAISystems_supplementals). After that push, open the Colab and run the setup cell.

This lab is part of the same supplementals repository. Time: 30–40 minutes. No API key is needed for the graded work.

**Synthetic data only.** The utility, its accounts, and every figure in this lab are made up. Do not paste agency, customer, or personal data into the lab, a prompt, or the notebook.

## What this lab teaches

You will route each action proposed by a fictional operations agent to the right level of human control, shrink the review queue without hiding risky work, and check the approval cards the agent writes for accessibility. By the end you will be able to:

1. Route each agent action to notify, approve, detailed review or monitor by combining a confidence gate, a risk gate and a reversibility rule, and record the reasons.
2. Cut reviewer decisions by batching similar low-stakes approvals with sampling, and attach a time-based default only where a missed review can be undone.
3. Write automated WCAG checks that flag missing or uninformative chart alt text, color-only status badges, and streaming regions without a polite live region in agent-generated approval cards, and know what those checks cannot tell you.

The full scenario, TODO wording, hint ladder, and citation table are in [`lab.md`](lab.md).

## Run the live lab in Colab (recommended)

1. Open the [Colab notebook](https://colab.research.google.com/drive/1SlV2fEY_16zfvotJvaRXj6e3GELTmNXD). If you are not the owner, use **File → Save a copy in Drive** (or **Copy to Drive**) so you can edit `starter.py` and run cells in your own copy. Running cells requires a signed-in Google account.
2. In the copy, use **Runtime → Run all**, or run the setup cell first. It sparse-clones this repository, adds the repo-local `labkit` helper (used by the tests and one optional cell), and changes into this lab folder. This lab's `requirements.txt` installs no third-party packages. The graded work uses only the Python 3.10+ standard library.
3. No API key is required. One optional, ungraded cell can use Colab's built-in `google.colab.ai` to draft an approval card. If you prefer Gemini, add a `GEMINI_API_KEY` secret (key icon, left sidebar; free at [Google AI Studio](https://aistudio.google.com/apikey)), allow the notebook to access it, and re-run setup. Never put a key in a cell, a file, or git.
4. Work the We Do and You Do sections. Edit `starter.py` in the Files pane (`repo/labs/1.1B_approval_router_audit/starter.py`). The Colab machine is temporary: **download `starter.py` before you close the tab**.
5. Self-check: `!python3 test_lab.py`. Success is `Ran 29 tests` and `OK`. This lab has no live-model tests (no Layer 2); `python3 test_lab.py --live` runs the same offline tests and says so.

The hosted notebook also includes a clearly marked reference-solution section. It runs `solution.report()` and does not overwrite your `starter.py`.

## Run the lab locally (offline)

You need Python 3.10+ and a clone of this repository (so `labs/_kit` is available for `test_lab.py`). Nothing to install for the graded work, and no model is needed.

```bash
cd labs/1.1B_approval_router_audit
python3 starter.py     # prints the We Do steps and shows unfinished TODOs
python3 test_lab.py    # offline self-check (29 tests)
```

Success for the self-check is `Ran 29 tests` and `OK` after you implement the TODOs. Before you change anything, the six `TestGuided` tests pass and the 23 TODO tests are reported as `ERROR` with `NotImplementedError`. `python3 starter.py` should also print these four lines, and no `TODO` anywhere:

- `notify 8 · approve 18 · approve_detailed 3 · monitor 1`
- `22 items → 13 decisions (5 with a 2-hour default, 8 on hold)`
- `v1 cards: 8 findings (6 FAIL, 2 ADVISORY)`
- `rendered cards: 13, findings: 0, PASS`

To try the optional, ungraded model card locally, install labkit's requirement and pass a backend from `labs/_kit/README.md`:

```bash
pip install -r ../_kit/requirements.txt
PYTHONPATH=../_kit python3 -c "import labkit, starter; starter.try_model_card(labkit.connect(call_budget=5))"
```

## Files in this folder

| File | Role |
|---|---|
| [`lab.md`](lab.md) | Full lab instructions (objectives, scenario, TODOs, hints, self-check, analyst path) |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (22 cells). It uses the same GitHub bootstrap. The [hosted Colab](https://colab.research.google.com/drive/1SlV2fEY_16zfvotJvaRXj6e3GELTmNXD) is a longer 31-cell version with more of the `lab.md` explanation, starter stubs, and a marked solution section. |
| [`starter.py`](starter.py) | Your working copy: provided We Do helpers plus TODO 1–5 |
| [`queue_data.py`](queue_data.py) | The 30 synthetic actions and `POLICY` thresholds |
| [`cards/`](cards/) | The agent's first approval-card HTML (A28, A30, and the batch card) |
| [`lab_support.py`](lab_support.py) | Provided gates, contrast helpers, and finished rules |
| [`lab_report.py`](lab_report.py) | Printing and report helpers used by `starter.report()` |
| [`test_lab.py`](test_lab.py) | Offline self-check (29 tests; no Layer 2) |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`requirements.txt`](requirements.txt) | Comment only: this lab uses the Python 3.10+ standard library |

