---
title: "Build an Evidence-Backed Framework Selection Scorecard for an Agent Project Portfolio"
chapter: "2.1"
knowledge_items:
  - "2.1: framework selection criteria (control flow complexity, state management requirements, collaboration patterns, deployment context) applied through the five-step decision process, including the Step 5 determinism check for compliance"
  - "2.1: control flow model as the primary differentiator (linear chains, graphs with cycles, conversation-driven coordination, role-based hierarchy, plugin orchestration) and the power-simplicity trade-off"
  - "2.1: recognizing architectural mismatch: over-engineering a linear FAQ in LangGraph, forcing iteration through CrewAI delegation, AutoGen non-determinism in compliance-critical decisions, Semantic Kernel abstraction for a focused agent"
  - "2.1: hybrid sequential-iterative workflows with structured state favor LangGraph; start simple and migrate only when iteration is demonstrated"
prerequisites:
  - "Chapter 2.1 read first; chapters 1.2 and 1.5B helpful, not required"
  - "Comfortable reading Python dicts, loops, and sorting (managers can use the Analyst path instead)"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Rank five agent frameworks for a workflow profile with a weighted fit matrix whose every non-zero cell cites the chapter, applying the determinism veto and a simplest-first tie-break"
  - "Flag architectural mismatches in a team's proposed framework using the chapter's contrastive cases"
  - "Measure how stable a recommendation is across 255 weight settings and label it ROBUST, SENSITIVE, or FRAGILE"
  - "Run a small generate-validate spike and use its first-pass rate to decide whether a workflow needs a cycle, then re-rank"
estimated_lab_time: "45-50 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 2.1: Framework Selection Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.1_framework_selection_scorecard/lab.ipynb)

> **Synthetic data only.** Every agency, project, and notice in this lab is made
> up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Rank five agent frameworks for a workflow, using a weighted matrix in which
   every score points to a sentence of the chapter, with a hard veto for
   compliance and "simplest first" to settle ties.
2. Flag a proposed framework that fights its workflow, using the chapter's
   "when selection goes wrong" cases.
3. Measure how much a recommendation depends on the weights you chose, and label
   it ROBUST, SENSITIVE, or FRAGILE.
4. Run a few model calls to find out whether a "linear" workflow really needs a
   revise loop, then re-rank with that evidence.

## Scenario

You sit on the AI architecture review board of the *Westmarch Office of Digital
Services*, a fictional state agency. Eight teams have each proposed an agent and
the framework they want to build it with. Some chose by popularity ("it's the
most powerful"), and two teams are unsure whether their workflow needs a revise
loop at all. Approve a mismatched framework and the team spends a year fighting
it; reject a good one without evidence and you lose their trust.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` before
you leave.

**Locally:** Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or Ollama;
see `labs/_kit/README.md`) is needed only for the spikes and Layer 2.

```bash
cd labs/2.1_framework_selection_scorecard
pip install -r requirements.txt
python3 starter.py     # portfolio, one hand score, and the unfinished scorecard
python3 test_lab.py    # run the self-check now, before changing anything
```

**Model calls.** Only the two spikes call a model. Each spike makes 3 to 9 calls,
so a full run (both spikes, then Layer 2) makes 12 to 36. The spikes use the
model's default sampling, as an untuned deployment would.

**What the matrix is.** The matrix encodes the chapter's claims as written.
Frameworks change (see Further reading), so edit a cell only when you can cite
new evidence. Some changes are already large. As checked on 2026-12-07:

- Microsoft has archived the AutoGen repository, provides no fixes for it, and
  advises against production use. It names Microsoft Agent Framework as the
  successor to both AutoGen and Semantic Kernel.
- LangChain 1.0 makes `create_agent` the standard way to build agents and moved
  legacy functionality to `langchain-classic`.
- CrewAI documents Flows, with conditional logic, loops, and branching.
- LangChain's deployment documentation describes LangSmith Agent Server, where
  the chapter says LangGraph Platform.

The lab scores what the chapter says. Before you approve anything real, check the
current status of the framework.

## We Do: read the evidence before you rank

The notebook runs these steps for you. To run them locally, start `python3` in
the lab folder and enter:

```python
import sys; sys.path.insert(0, "../_kit")
import labkit
from spike import apply_evidence, run_spike
from starter import PROJECTS, board_report, score, show_matrix, show_portfolio
llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
```

**Step 1: read the portfolio and the matrix.** Run `show_portfolio()` and
`show_matrix()`. The matrix prints each 0/1/2 score and the cited chapter
sentence for every non-zero cell. The rule: 2 = the chapter names the framework
as a fit, 1 = it works with overhead or a workaround, 0 = it struggles or the
chapter does not address it. *Why this matters:* a matrix is only as defensible
as its cells. A number nobody can trace is an opinion.

**Step 2: score the worked example by hand.** Run
`score(PROJECTS["P2"], "LangGraph", explain=True)`. It prints the four
dimensions and returns `1.0`. The same call for `"LangChain"` returns `0.5`. The
formula is the sum of weight times fit, divided by twice the sum of the weights.
*Why this matters:* P2 is the chapter's research assistant, and the number
reproduces its conclusion: hybrid sequential and iterative work with structured
state favors LangGraph.

**Step 3: gather evidence.** Run

```python
ev_faq = run_spike(llm, "faq")        # P1: answer three questions from one article
ev_notice = run_spike(llm, "notice")  # P8: rewrite three notices to plain-language rules
print(apply_evidence(PROJECTS["P1"], ev_faq)[1])
print(apply_evidence(PROJECTS["P8"], ev_notice)[1])
```

Each spike asks for a draft, checks it with a fixed validator (`spike.py`), and
sends failing drafts back with their errors, up to three rounds per item. It
prints PASS or FAIL for every round. The verdict is:

| Verdict | Rule |
|---|---|
| `UNRESOLVED` | fewer than 2 of 3 items ever passed |
| `CYCLE_NEEDED` | otherwise, fewer than 80% passed on the first try (with 3 items, 2 or fewer) |
| `LINEAR_CONFIRMED` | otherwise |

*Why this matters:* P1 and P8 claim linear workflows. If first drafts often fail
acceptance, production needs a revise loop, and that loop must carry its
iteration count and feedback (the chapter's `ResearchState`, code example 01), so
the profile becomes cyclic with structured state. Either verdict is a valid
result. Three items are a smoke test, not a measurement. If as many items passed
on the first try as passed in the end, the loop repaired nothing: read the drafts
before you act on `CYCLE_NEEDED`.

Without a model, skip this step. The scorecard then shows `spike not run`.
Replies are cached, so running the same spike again costs no calls and returns
the same drafts.

**Step 4: preview the board.** Run `board_report(evidence=None)`. It prints
`TODO 1 (rank) not implemented yet`.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The data is in
`selection_data.py`, and `score()` is already written.

- **TODO 1, `rank(profile, weights=None)`** returns a list of
  `(framework, score)`, best first.
  - `None` means `EQUAL_WEIGHTS`.
  - Raise `ValueError` when the weight keys are not exactly `DIMENSIONS`; when a
    weight is not an `int` or `float` (a `bool` does not count) or is negative;
    when all weights are 0; or when a profile value is not in `FIT[dimension]`
    (name the dimension in the message).
  - Drop every framework in `VETOES[flag]` for each flag that is true in the
    profile (`determinism_required` drops AutoGen).
  - Score the rest with `score()`. Sort by the unrounded weighted result, highest
    first. Break ties by `FRAMEWORKS` order, which is simplest first: LangChain,
    LangGraph, CrewAI, AutoGen, Semantic Kernel.
  - Return each score rounded to 3 decimals.
- **TODO 2, `audit(profile, proposed)`** returns the mismatch codes that apply,
  in `MISMATCH_CODES` order, or `[]`. Raise `ValueError` for an unknown
  framework.

  | Code | Proposed framework and condition |
  |---|---|
  | `OVER_ENGINEERING` | LangGraph, with linear control flow and `simple` state |
  | `UNNECESSARY_ABSTRACTION` | Semantic Kernel, with `focused` deployment |
  | `CYCLES_AS_WORKAROUNDS` | LangChain, with `cyclic` control flow |
  | `FORCED_ITERATION` | CrewAI, with `cyclic` control flow |
  | `DETERMINISM_VIOLATION` | AutoGen, with `determinism_required` |

- **TODO 3, `weight_stability(profile, levels=(0, 1, 2, 3))`** asks how often the
  equal-weight winner survives other weights.
  - Try every vector in `itertools.product(levels, repeat=4)`, in `DIMENSIONS`
    order, skipping the all-zero vector (255 settings by default).
  - Count how often `rank(...)[0][0]` equals the equal-weight winner.
  - Return `{"winner", "share", "n", "others", "label"}`: `share` is matches
    divided by `n`, rounded to 3 decimals; `others` maps each other winner to its
    count, highest count first, then `FRAMEWORKS` order; `label` is `ROBUST`
    (share at least 0.90), `SENSITIVE` (at least 0.70), or `FRAGILE`.

Then run `board_report(evidence={"P1": ev_faq, "P8": ev_notice})` (or
`board_report()` if you skipped the spikes). It is provided, and it prints the
scorecard, the reason for each flag, four what-ifs, and the dated project status.
Locally, start `python3` again after you edit `starter.py` and repeat the imports;
the cached spikes cost no new calls.

### Hint Ladder

**Hint 1 (Gentle):** Two reviewers with the same inputs must get the same order.
What happens on a tie, and when a requirement rules a framework out entirely?

**Hint 2 (Moderate):**
- TODO 1: validate, filter out the vetoed frameworks, then `sorted` with a
  two-part key.
- TODO 2: one `if` per code, appending in the listed order.
- TODO 3: `itertools.product` plus a `collections.Counter` of winners.

**Hint 3 (Strong):**
- TODO 1: the sort key is `(-raw, FRAMEWORKS.index(f))` with
  `raw = sum(weights[d] * FIT[d][profile[d]][f] for d in DIMENSIONS)` (or use
  `score()`, which gives the same order). Note that `isinstance(True, int)` is
  `True`.
- TODO 2: start with `found = []`, then, for example,
  `if proposed == "CrewAI" and profile["control_flow"] == "cyclic": found.append("FORCED_ITERATION")`.
- TODO 3: `base = rank(profile)[0][0]`, then
  `for w in product(levels, repeat=4):`, `if not any(w): continue`, and
  `counts[rank(profile, dict(zip(DIMENSIONS, w)))[0][0]] += 1`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=2)`: all 20
      Layer 1 tests print `ok` (5 guided and 5 for each TODO), with no edits to
      `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass too: the FAQ spike passes at least
      2 of 3 questions on the first try, and the notice spike gets at least 2 of 3
      notices to pass within three rounds. They make at most 18 calls. This counts
      whenever a model backend exists, which is always the case in Colab. Without
      one, they are skipped with a message.
- [ ] `board_report(...)` prints no `TODO` line, rows P2 to P7 match the table
      below, and rows P1 and P8 match the row for your spike verdict.

| Project | Proposed | Recommended | Runner-up | Flags | Stability |
|---|---|---|---|---|---|
| P1 (LINEAR_CONFIRMED, UNRESOLVED, or not run) | LangGraph | LangChain 1.000 | LangGraph 0.625 | OVER_ENGINEERING | 1.000 ROBUST |
| P1 (CYCLE_NEEDED) | LangGraph | LangGraph 1.000 | LangChain 0.500 | none | 0.941 ROBUST |
| P2 | Semantic Kernel | LangGraph 1.000 | LangChain 0.500 | UNNECESSARY_ABSTRACTION | 0.941 ROBUST |
| P3 | AutoGen | LangChain 0.750 | LangGraph 0.625 | DETERMINISM_VIOLATION | 0.890 SENSITIVE |
| P4 | CrewAI | LangGraph 0.750 | LangChain 0.250 | FORCED_ITERATION | 0.906 ROBUST |
| P5 | Semantic Kernel | Semantic Kernel 0.750 | LangChain 0.250 | none | 0.867 SENSITIVE |
| P6 | CrewAI | CrewAI 0.750 | LangChain 0.250 | none | 0.867 SENSITIVE |
| P7 | AutoGen | AutoGen 1.000 | CrewAI 0.125 | none | 1.000 ROBUST |
| P8 (LINEAR_CONFIRMED, UNRESOLVED, or not run) | LangChain | LangChain 1.000 | LangGraph 0.625 | none | 1.000 ROBUST |
| P8 (CYCLE_NEEDED) | LangChain | LangGraph 1.000 | LangChain 0.500 | CYCLES_AS_WORKAROUNDS | 0.941 ROBUST |

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell near the end
runs the reference solution's scorecard on your spike evidence. Read it and
answer:

1. Which proposals go back to their teams, and which chapter case does each
   repeat? Is any unflagged proposal still a problem?
2. Which recommendations are SENSITIVE, and which weight change flips each one?
3. What did the spikes change?

<details>
<summary>Answers</summary>

1. P1 is `OVER_ENGINEERING` (Contrastive Example 1; not flagged if your FAQ spike
   said `CYCLE_NEEDED`). P2 is `UNNECESSARY_ABSTRACTION` (the worked example makes
   the same point). P3 is `DETERMINISM_VIOLATION` (Example 3). P4 is
   `FORCED_ITERATION` (Example 2). P8 also goes back if your notice spike said
   `CYCLE_NEEDED`. P7 is not flagged and scores 1.000 for AutoGen on workflow
   shape, but the status note under the table says AutoGen is archived, so the
   board should not approve it for new work on this score alone.
2. P3 (0.890): weighting state 3 times makes CrewAI win at 0.583. P5 (0.867):
   weighting control flow 3 times ties LangChain with Semantic Kernel at 0.500,
   and LangChain wins as the simpler one. P6 (0.867): weighting deployment 3 times
   gives a three-way tie that LangChain wins. Agree on the weights before debating
   frameworks.
3. Read your two verdict lines. If the FAQ spike said `LINEAR_CONFIRMED`, P1 stays
   with LangChain. If the notice spike said `CYCLE_NEEDED` (fewer than 80% of
   drafts passed first time, and at least 2 of 3 passed in the end), P8 moves to
   LangGraph at 1.000 and its LangChain proposal is flagged. If it said
   `LINEAR_CONFIRMED`, LangChain stays. `UNRESOLVED` or `spike not run` means you
   have no evidence either way.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini with the table your run printed: "Our review board scored agent framework
proposals. Here is the printed scorecard. As a skeptical reviewer, which two
recommendations would you challenge first, and what evidence would you ask each
team for?"

## Independent challenge (optional, no solution provided)

1. **Latency (Step 5).** Add a `latency_subsecond` bonus ("favoring lightweight
   frameworks"), cite each cell you change, and re-run the stability check.
2. **Current releases.** Update the matrix for CrewAI Flows, LangChain 1.0
   `create_agent`, and Microsoft Agent Framework, citing release documents for
   every changed cell, and decide how to treat an archived project. Which board
   rows change?
3. **Line counts.** Rebuild P8's revise loop in a pinned version of LangGraph and
   compare its length with `run_spike`. The chapter's "about 80 versus 30 lines"
   compares two different tasks and cites no source, so measure your own.

## Key Points

- Choose by workflow shape, not popularity: control flow comes first, then state,
  collaboration, and deployment.
- Hard requirements are vetoes, not weights. If a veto leaves no good fit
  (`NO_FIT`), redesign the workflow.
- Each chapter mismatch is a framework fighting the workflow's control flow or
  compliance needs. A short rule catches it at review time.
- A recommendation that flips under plausible weights is a conversation about
  priorities, not a settled decision. ROBUST means stable under the weights, not
  that the matrix is right.
- "Do we need a loop?" costs a few calls to test. Start linear, and migrate when
  the evidence shows iteration.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Rank with a cited weighted matrix, veto, and tie-break | 2.1: selection criteria through the five-step process, including the Step 5 determinism check | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1Rank` (all 5); `TestGuided.test_matrix_cells_are_cited` |
| Flag architectural mismatches | 2.1: recognizing architectural mismatch | You Do, TODO 2 | `test_lab.py::TestTodo2Audit` (all 5) |
| Measure stability across weights | 2.1: control flow model as the primary differentiator and the power-simplicity trade-off | You Do, TODO 3; the what-ifs | `test_lab.py::TestTodo3Stability` (all 5) |
| Decide on a cycle from spike evidence, then re-rank | 2.1: hybrid workflows with structured state favor LangGraph; migrate when iteration is demonstrated | We Do, Step 3; the board's P1 and P8 rows | `TestGuided.test_spike_cyclic_evidence`; `TestTodo3Stability.test_todo3_board_rows_with_fixture_evidence`; `TestLive` (both) |

## Further reading

All links were checked on 2026-12-07.

- LangChain, "What's new in LangChain v1":
  <https://docs.langchain.com/oss/python/releases/langchain-v1>
- CrewAI documentation, "Flows": <https://docs.crewai.com/en/concepts/flows>
- Microsoft, "Introducing Microsoft Agent Framework" (October 1, 2025):
  <https://devblogs.microsoft.com/foundry/introducing-microsoft-agent-framework-the-open-source-engine-for-agentic-ai-apps/>.
  It says both older projects remain supported; AutoGen has been archived since.
- AutoGen repository (archive notice): <https://github.com/microsoft/autogen>
- Semantic Kernel repository (successor notice):
  <https://github.com/microsoft/semantic-kernel>
- LangChain documentation, deploying agents with LangSmith:
  <https://docs.langchain.com/langsmith/deploy-overview>
