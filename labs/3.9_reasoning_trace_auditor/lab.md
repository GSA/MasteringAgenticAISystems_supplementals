---
title: "Audit an Eligibility Agent's Reasoning Traces and Catch Right Answers Reached for Wrong Reasons"
chapter: "3.9"
knowledge_items:
  - "3.9: decomposing a reasoning trace into checkable step claims and testing intra-step correctness (grounded premises, correct arithmetic, valid rule application) against provided facts and policy"
  - "3.9: inter-step consistency (contradictions with earlier conclusions) and informativeness (redundant steps), evaluated with accumulated context rather than step by step in isolation"
  - "3.9: the task success illusion: process versus outcome evaluation, right answers reached through flawed reasoning, and hallucinated sources inside reasoning traces"
  - "3.9: aggregating step checks into per-dimension profiles and a minimum-over-steps verdict instead of a single averaged score (the monolithic metric trap)"
  - "3.9: an LLM step judge with an explicit VALID/QUESTIONABLE/INVALID rubric for steps rules cannot check, calibrated against gold labels"
prerequisites:
  - "Chapter 3.9 read first (3.1A helpful, not required)"
  - "Comfortable reading Python functions, dicts, and lists of dicts"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Check each step of a structured reasoning trace against case facts and policy, labeling misquoted facts, fabricated sources, arithmetic errors, and invalid rule applications"
  - "Audit a whole trace with accumulated context, flagging contradictions and redundant steps, and show why checking steps in isolation raises false alarms"
  - "Score traces as dimension profiles with a process-sound verdict, and classify each case as right or wrong for right or wrong reasons"
  - "Route steps that rules cannot check to a context-aware LLM step judge and measure its agreement with gold labels"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.9: Reasoning Trace Auditor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.9_reasoning_trace_auditor/lab.ipynb)

> **Synthetic data only.** Lakeshore County, RentRelief, every application, and
> every policy number in this lab are made up. Do not paste agency data into the
> lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Check each step of a reasoning trace against the case facts and the policy,
   and name what is wrong with it: a misquoted fact, an invented source, an
   arithmetic slip, or a rule applied wrongly.
2. Audit a whole trace while remembering what came before, flag steps that
   contradict or merely repeat earlier ones, and show why checking steps one at
   a time raises false alarms.
3. Score a trace as a profile with a process verdict, and tell apart answers
   that are right for good reasons from answers that are right for bad ones.
4. Send the steps that rules cannot check to a model that judges them with their
   context, and measure how often it agrees with human labels.

## Scenario

You evaluate *RentRelief*, a fictional eligibility assistant for Lakeshore
County's emergency rental assistance program. For every application it writes a
step-by-step reasoning trace that caseworkers must be able to audit, then
decides APPROVE or DENY and computes an award. Two prompt versions were tested
on the same 10 applications: version A is right 9 times, version B 8 times, and
the team plans to ship A on Friday. Before anyone signs off, you will check
every step of all 20 traces, because a decision letter backed by a misquoted
income or an invented policy memo fails audit even when the decision happens to
be right.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and, for the model steps, one backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/3.9_reasoning_trace_auditor
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The 20 traces are fixed synthetic data that stand in for recorded runs, so every
number you see is reproducible. Only one live trace and the step judge use the
model: a full run of the notebook makes at most 26 model calls.

| File | What it holds | Do you edit it? |
|---|---|---|
| `starter.py` | the four functions you write | yes |
| `audit_helpers.py` | context, value comparison, grounding check, prompts, report | no, but read it |
| `rent_data.py` | policy, applications, the 20 traces, judge gold labels | no |

**What a step looks like.** A trace is a list of steps. Every step has an `id`, a
`kind`, and a one-sentence `claim`, plus the fields for its kind:

| `kind` | Fields | Meaning |
|---|---|---|
| `lookup` | `ref`, `value` | quotes a fact (`F1` to `F5`) or a policy ID (`L1`, `BURDEN_MIN`) |
| `compute` | `op`, `args`, `value`, sometimes `sets` | arithmetic on references or numbers |
| `compare` | `left`, `op`, `right`, `sets`, `value` | runs one eligibility test: `pass` or `fail` |
| `conclude` | `value` | the decision: `APPROVE` or `DENY` |
| `assert`, `note` | sometimes `sets` and `value` | free text that no rule can check |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
from starter import *
from rent_data import AGENT_TRACES, CASES, facts
llm = labkit.connect(needs={"text"}, call_budget=30, required=False)
```

**Step 1: read a case and a trace.** Run `show_case("C01")`: it prints the facts
F1 to F5, the policy IDs, and the correct answer (APPROVE, $2,900). Then run
`show_trace("A", "C01")` and read its 12 steps. *Why this matters:* each step
names what it relies on, so the trace is something you can check, not just read.
The chapter advises logging each reasoning step as a structured object for
exactly this reason.

**Step 2: score outcomes only.** Run `outcome_accuracy("A")` (`9/10`) and
`outcome_accuracy("B")` (`8/10`). *Why this matters:* this is the number the team
would ship on. It says nothing about how the decisions were reached, which is the
chapter's "task success illusion".

**Step 3: check one quoted fact.** Run
`check_lookup(AGENT_TRACES[("A", "C01")][1], new_context(facts("C01")))`. It
returns `MISQUOTED`: step S2 claims an income of $2,850, but F2 says $2,580.
Then check an invented source,
`check_lookup({"ref": "R7", "value": 5000}, new_context(facts("C01")))`, which
returns `UNGROUNDED`. *Why this matters:* this is claim verification inside a
trace (the chapter's "hallucination blindspot"), and it is the pattern TODO 1
extends to the other kinds of step.

**Step 4: look at a live trace.** Run
`show_trace(generate_trace(llm, CASES["C11"]))` (skip it if `llm` is `None`).
*Why this matters:* real models drift from the format you ask for (numbers as
strings, odd fields), and their `note` and `assert` steps cannot be checked by
rule. Your auditor has to cope with both.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
23 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**Labels.** Each step gets exactly one.

| Label | Meaning | Lowers |
|---|---|---|
| `OK` | the step holds | nothing |
| `UNCHECKED` | free text that no rule can decide | nothing; waits for a judge |
| `UNGROUNDED` | relies on something never given or established | intra-step correctness |
| `MISQUOTED` | a real source with the wrong value | intra-step correctness |
| `ARITH_ERROR` | the arithmetic is wrong | intra-step correctness |
| `INVALID_INFERENCE` | a rule or a decision does not follow | intra-step correctness |
| `MALFORMED` | the step cannot be evaluated at all | intra-step correctness |
| `UNSUPPORTED` | a judge found a free-text claim invalid | intra-step correctness |
| `CONTRADICTION` | sets something to a different value than before | inter-step consistency |
| `REDUNDANT` | repeats an earlier step or setting | informativeness |

`FAILS` is the set of the six labels from `UNGROUNDED` to `UNSUPPORTED`.

**The context** (`Context`, in `audit_helpers.py`) is what the auditor has seen:
`sources` (fact and policy IDs with their true values), `steps` (step id to
claimed value), `tests` (latest claimed result of each test), `sets` (the first
value given to each key), `seen` (operations already performed), and `ids`.

- **TODO 1, `check_step(step, ctx) -> str`.** The label of one step, given only
  the context available *before* it. Dispatch on `step["kind"]`:
  - `lookup`: return `check_lookup(step, ctx)` (provided).
  - `compute`: `op` must be in `OPS` and `args` a list, else `MALFORMED`. Resolve
    each argument with `resolve` (literals pass through). If any value is not a
    number (`is_number`), `MALFORMED`. `OPS[op](values)` must equal `value` under
    `same_value`, else `ARITH_ERROR`.
  - `compare`: `op` must be in `CMP`, else `MALFORMED`. The expected value is
    `"pass"` if `CMP[op](resolve(left), resolve(right))` is true, else `"fail"`.
    If `same_value` says `value` differs, `INVALID_INFERENCE`.
  - `conclude`: if any name in `TESTS` is missing from `ctx.tests`, return
    `INVALID_INFERENCE` (a decision without its premises). The expected decision
    is `"APPROVE"` if all three tests are `"pass"`, else `"DENY"`. A different
    `value` is `INVALID_INFERENCE`.
  - `note` and `assert`: `UNCHECKED`. Any other kind: `MALFORMED`.
  - A `resolve` that raises `Ungrounded` gives `UNGROUNDED`. A step that cannot be
    evaluated (a missing side, the wrong number of arguments, division by zero,
    values that cannot be compared) gives `MALFORMED`. It never raises.

  Premises are the *claimed* values of earlier steps, not the true ones. A step
  that computes correctly from an upstream misquote is `OK`; the blame stays on
  the first wrong step.
- **TODO 2, `check_trace(trace, case_facts, *, with_context=True) -> list`.**
  Return one `{"id": ..., "label": ...}` per step, in order. Raise `TypeError` if
  `trace` is not a list of dicts. Start with `new_context(case_facts)` and, for
  each step:
  1. If `with_context` is False, start again from `new_context(case_facts)` for
     this step.
  2. If its `id` is already in `ctx.ids`, the label is `MALFORMED`. Otherwise the
     label is `check_step(step, ctx)`.
  3. If that label is not in `FAILS`: when `sets` names a key that `ctx.sets`
     holds with a different value, relabel it `CONTRADICTION`. Otherwise, when
     `sets` names a key already in `ctx.sets`, or `step_signature(step)` is in
     `ctx.seen`, relabel it `REDUNDANT`.
  4. Then update the context, whatever the label: add the id to `ctx.ids`; if the
     step has a `value`, store it in `ctx.steps[id]`; if it has `sets`, store the
     value in `ctx.tests[key]` (for `compare` steps only) and in `ctx.sets` (only
     if the key is not there yet); add the signature, unless it is `None`, to
     `ctx.seen`.

  `sets` counts only when it is a string: a model may send anything there.
- **TODO 3, `score_trace(trace, case_facts, labels, judge=None) -> dict`.** Raise
  `ValueError` if `trace` is empty or `len(labels) != len(trace)`. `judge` maps a
  step id to `"VALID"`, `"QUESTIONABLE"`, or `"INVALID"`, and applies only to
  `UNCHECKED` steps: VALID becomes `OK`, INVALID becomes `UNSUPPORTED`, and
  QUESTIONABLE stays `UNCHECKED` (a human review queue). Then, with `n` steps,
  return a dict with these keys:
  - `intra_step_correctness` = 1 minus (labels in `FAILS`) / n;
    `inter_step_consistency` = 1 minus `CONTRADICTION` count / n;
    `informativeness` = 1 minus `REDUNDANT` count / n; each rounded to 3 places.
  - `composite_min`: the smallest of the three. `bottleneck`: the name of that
    dimension (ties go in the order listed), or `None` when it is 1.0.
  - `process_sound`: `False` if any label is in `FAILS` or is `CONTRADICTION`;
    otherwise `None` if any step is still `UNCHECKED`; otherwise `True`. A
    redundant step is wasteful, not unsound.
  - `outcome_correct`: `outcome_correct(trace, case_facts)` (provided: the last
    decision, and for APPROVE the award, against the correct answer).
  - `quadrant`: `"sound"`, `"unsound"`, or `"unknown"`, then `+`, then `"right"`
    or `"wrong"`. `"unsound+right"` is a right answer for wrong reasons.
  - `steps` (n), `unchecked` (how many are still `UNCHECKED`), and `labels` (the
    list of `{"id", "label"}` after the judge is applied).
- **TODO 4, `judge_step(llm, case_facts, prior_steps, step, *, with_context=True)
  -> dict`.** Build one prompt from these parts, in this order, separated by
  blank lines: `JUDGE_HEADER`; if `with_context`, `render_case(case_facts)` and
  `"Earlier steps:\n" + render_steps(prior_steps)`; then
  `"Step to check:\n" + render_steps([step])` and `JUDGE_CRITERIA`. Call
  `llm.generate_json(prompt, JUDGE_SCHEMA, retries=0)` (one call per step) and
  return `{"verdict": ..., "reason": ...}`. On `labkit.JSONError`, return
  `{"verdict": "QUESTIONABLE", "reason": "judge output invalid"}`. It never
  raises on model output.

Then run, in order:

- `compare_context(llm)`: judges one step ("Therefore all three eligibility tests
  are met.") with its context and without it (2 calls). Read both reasons.
- `audit(llm)`: labels all 20 traces, sends the three unchecked steps to your
  judge (3 calls), and prints one row per version plus every step that is not
  `OK`. The human labels for the three steps are: A on C07 INVALID, B on C02
  VALID, B on C06 VALID. Check whether your model agrees.

### Hint Ladder

**Hint 1 (Gentle):** An auditor does not ask "is the decision right?" It asks
"would each step survive if I had only what came before it?" What does a step
need from earlier steps, and what does the auditor need to remember?

**Hint 2 (Moderate):**
- TODO 1: a dispatch on `kind`, with one `try` around the whole body that turns
  exceptions into labels.
- TODO 2: one loop that labels first and updates the context second. The order
  matters: a step must not contradict or repeat itself.
- TODO 3: build the post-judge label list first, then compute every number from
  it.
- TODO 4: string assembly plus one `try/except labkit.JSONError`.

**Hint 3 (Strong):**
- TODO 1, compare:
  `held = CMP[step["op"]](resolve(step["left"], ctx), resolve(step["right"], ctx))`,
  then `same_value("pass" if held else "fail", step.get("value"))`.
- TODO 1, errors: `except Ungrounded: return "UNGROUNDED"` and
  `except (KeyError, TypeError, ValueError, ArithmeticError): return "MALFORMED"`.
- TODO 2, after labeling:
  `key = step["sets"] if isinstance(step.get("sets"), str) else None`, then
  `if label not in FAILS and key in ctx.sets and not same_value(ctx.sets[key], step.get("value")): label = "CONTRADICTION"`.
- TODO 3: `names.count("REDUNDANT")` and `sum(name in FAILS for name in names)`.
  Check yourself: `round(1 - 1/12, 3) == 0.917`. `min(dimensions, key=...)`
  returns the first of tied names.
- TODO 4: collect the parts in a list and send `"\n\n".join(parts)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 30 tests` and `OK (skipped=3)`: all
      27 Layer 1 tests print `ok` (4 guided, 7 for TODO 1, 7 for TODO 2, 5 for
      TODO 3, 4 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too: your judge matches the
      human label on at least 5 of 6 steps; with context, it calls the "all
      three tests" step VALID in at least 2 of 3 runs; and a live C11 trace is
      generated and fully labeled in at least 2 of 3 runs. Layer 2 makes at most
      18 model calls (hard limit 20). It counts whenever a model backend exists,
      which is always the case in Colab.
- [ ] `audit()` (no model) prints the rows below, and `labkit.report()` shows 30
      calls or fewer for the notebook's own connection. (Layer 2 uses a separate
      connection, which gets its own report line.)

| Agent | Outcome | Sound | RightButUnsound | Unknown | Intra | Inter | Info | Composite | Average |
|---|---|---|---|---|---|---|---|---|---|
| A | 9/10 | 5/10 | 3 | 1 | 0.967 | 1.000 | 1.000 | 0.967 | 0.989 |
| B | 8/10 | 5/10 | 1 | 2 | 0.981 | 0.990 | 0.975 | 0.945 | 0.982 |

`Intra`, `Inter`, `Info`, and `Composite` are means over the 10 traces
(`Composite` is the mean of each trace's `composite_min`); `Average` is the mean
of the three dimension columns. Failing tests are named after their TODO:
`test_todo1_*` checks TODO 1, and so on. A Layer 2 miss with all of Layer 1
passing points at the model's judgment: read the printed reasons.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Go to the "Analyst path"
cell, which runs the reference solution's `audit(use_gold=True)`: the three
free-text steps take their human labels, so it makes no model calls. Read the
table and the list under it, then answer:

1. Which version is right more often, and which reasons soundly more often?
2. The mean composite ranks A above B (0.959 against 0.945). Why is that
   misleading?
3. On application C01, version A overstated income by $270 and still got the
   right answer. Find application C10 in the list (income $3,100, limit $3,150).
   What would the same slip do there?

<details>
<summary>Answers</summary>

1. A is right more often (9/10 against 8/10), but B reasons soundly more often
   (7/10 chains against 5/10). Four of A's right answers rest on flawed steps; B
   has one. B is not clean either: two of its decisions are wrong, so neither
   version should ship without a step check.
2. One fatal step in about 12 barely lowers a per-step rate, while B's harmless
   repeats lower its informativeness. The count of sound chains and the profile
   show that A's problem is correctness (Intra) and B's is mostly repetition
   (Info).
3. $3,370 is over the $3,150 limit, so an eligible household would be wrongly
   denied. Unsound reasoning that is harmless far from a threshold fails near
   one.

</details>

**Chat companion (optional):** paste the table into your own ChatGPT, Claude, or
Gemini and ask: "This is an audit of two versions of an eligibility assistant. As
my advisor, which version should we ship, what one fix should come first, and
what should we monitor after launch?"

## Independent challenge (optional, no solution provided)

1. **NLI contradiction.** Check claim text with a natural language inference
   cross-encoder (for example `cross-encoder/nli-deberta-v3-small`, loaded with
   `sentence-transformers`; install it in a separate environment). Compare its
   flags with yours on version B's traces for C08 and C01.
2. **Multi-agent coherence.** Split a trace between an intake agent (S1 to S8)
   and a decision agent that sees only a summary. Count the contradictions that
   appear across the handoff.
3. **Error conditions.** Remove F4 from a copy of C11's facts and generate a
   trace. Does the agent admit the gap, or invent a value? Use `check_trace` only
   (the outcome score needs all the facts).
4. **Relevancy.** Score each `note` against the policy rules with
   `labkit.text.TfidfIndex`. Do the notes a judge calls INVALID score lower?

## Key Points

- Check each step against what it had available; an error is blamed on the first
  step that made it.
- Correct outcomes hide unsound chains: four of A's nine right answers rest on a
  misquote, an arithmetic slip, an invented memo, or an unsupported claim.
- Averaged step rates mislead (one fatal step in 12 still scores 0.917). Report
  the profile plus a verdict that one bad step is enough to fail. `process_sound`
  is that verdict, in the spirit of ReCEval's minimum over steps;
  `composite_min` is only the weakest of three averages and can still rank the
  worse reasoner first.
- Checking steps without context flags 6 of 12 steps in a sound trace: give every
  step its inputs and the earlier steps.
- Rules check what they can, a context-aware judge handles the rest, and human
  labels decide whether to trust the judge.
- Know what this checker misses: it catches a repeated operation but not a
  paraphrase, and its rounding tolerance (0.005, or 0.1% of the value) would let
  $2,582 pass for $2,580.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Check single steps against facts and policy | 3.9: intra-step correctness against facts and policy | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1CheckStep` (all 7) |
| Audit with accumulated context | 3.9: inter-step consistency and informativeness with accumulated context | You Do, TODO 2 | `test_lab.py::TestTodo2CheckTrace` (all 7) |
| Profiles, process verdict, quadrants | 3.9: task success illusion; minimum over steps versus averaging | We Do, Step 2; You Do, TODO 3; `audit` | `test_lab.py::TestTodo3ScoreTrace` (all 5); `TestTodo4JudgeStep.test_todo4_audit_with_scripted_judge` |
| Context-aware LLM step judge against gold labels | 3.9: LLM step judge with an explicit rubric, calibrated against gold labels | You Do, TODO 4; `compare_context` | `test_lab.py::TestTodo4JudgeStep` (the other 3); `TestLive` (all 3) |

## Further reading

- Prasad et al., "ReCEval: Evaluating Reasoning Chains via Correctness and
  Informativeness," EMNLP 2023, [arXiv:2304.10703](https://arxiv.org/abs/2304.10703).
  The chapter's RECEVAL. It takes the minimum across steps within each metric.
- Golovneva et al., "ROSCOE: A Suite of Metrics for Scoring Step-by-Step
  Reasoning," ICLR 2023, [arXiv:2212.07919](https://arxiv.org/abs/2212.07919).
- Lightman et al., "Let's Verify Step by Step," 2023,
  [arXiv:2305.20050](https://arxiv.org/abs/2305.20050). Process supervision
  compared with outcome supervision.
