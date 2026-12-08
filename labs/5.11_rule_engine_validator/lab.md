---
title: "Build a Forward-Chaining Rule Engine With Explanations and a Rule-Base Validator That Gates LLM-Translated Policy"
chapter: "5.11"
knowledge_items:
  - "5.11: forward chaining over working memory with refraction and quiescence; the knowledge base kept separate from per-case working memory"
  - "5.11: conflict resolution by order of entry, priority (salience), specificity, recency, and the hybrid priority-specificity-recency chain"
  - "5.11: inference traces and explanation generation, including contradiction handling (flag, overwrite, halt) and overruled rules"
  - "5.11: rule validation: logical consistency (run-time conflicts, general-versus-specific subsumption), redundancy, unreachable rules, and coverage gaps that expose brittleness"
  - "5.11: backward (goal-driven) versus forward (data-driven) chaining: inputs consulted versus alternative conclusions noticed"
prerequisites:
  - "Chapter 5.11 read first (5.10 helpful, not required)"
  - "Comfortable reading Python functions, dicts, tuples, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional and used only by one cell and Layer 2"
learning_objectives:
  - "Select the next rule to fire from a conflict set under order, priority, specificity, recency, and hybrid strategies"
  - "Implement a forward-chaining engine with working memory, refraction, a contradiction policy, and a per-cycle trace that stops at quiescence or a cycle limit"
  - "Generate a why-explanation from the trace that names every rule and input behind a conclusion, including overruled rules"
  - "Validate a rule base for unreachable rules, redundancy, subsumption conflicts, run-time conflicts, and coverage gaps, and use the validator to gate LLM-translated rules"
  - "Contrast backward and forward chaining on the same case by inputs consulted and conflicts noticed"
estimated_lab_time: "65-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.11: Rule Engine and Rule-Base Validator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.11_rule_engine_validator/lab.ipynb)

> **Synthetic data only.** The county, the program, the rules, the households,
> and the amendment in this lab are made up. Do not paste agency data into the
> lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Pick the next rule to fire when several match, under five strategies: order
   of entry, priority, specificity, recency, and a hybrid of the last three.
2. Build a forward-chaining engine that keeps rules apart from case facts, never
   repeats a firing, handles contradictions, records every cycle, and always
   stops.
3. Explain any conclusion: which rules and inputs produced it, and which rules
   were overruled.
4. Check a rule base for rules that can never fire, redundant rules, rules that
   disagree, and cases no rule decides, and use that check on rules a model
   wrote.
5. Compare backward and forward chaining on the same household.

## Scenario

You support the eligibility team for *Harbor County Winter Heating Assistance*,
a fictional county program. A caseworker-facing agent triages applications with
twelve rules that policy staff wrote over two years, and every decision letter
must cite the rules behind it. Last week a resident with a shutoff notice and an
open overpayment hold was approved without review, and an applicant at exactly
150 percent of the guideline got no decision at all. Now policy staff want an
LLM to turn a new amendment into rules. Before anyone trusts that, you will
build the engine, its explanations, and a validator that catches these defects.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). Only one cell and Layer 2 use the
model, so the lab still works if `labkit.doctor()` shows no backend. The Colab
machine is temporary: download your `starter.py` when you finish.

**Locally:** Python 3.10 or newer. A model backend is optional (see
`labs/_kit/README.md`).

```bash
cd labs/5.11_rule_engine_validator
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | The four TODOs. This is the only file you edit. |
| `rules_kit.py` | Provided: rule data types, the condition interpreter, the We Do tools, candidate parsing. |
| `policy_data.py` | Provided: the 12 rules, test households, a 96-case grid, the amendment. |
| `lab_reports.py` | Provided: the printed tables. They call your functions. |
| `solution.py` | A complete reference implementation. |

A rule is data, not code: each condition is a triple such as
`("shutoff_days", "<=", 7)`, and the engine evaluates it with a fixed set of
operators (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `missing`). Nothing in the lab
uses `eval` or `exec`, including on what a model returns.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from rules_kit import *` and `from policy_data import *`). All the functions
are provided.

**Step 1: read the knowledge base.** Run `show_rules(BASE_RULES)`. Each row has
an id, a priority, the date it was added, its specificity (how many conditions
it has), and the IF ... THEN. Find the rules that can write `decision` for an
eligible county resident. There is more than one, and nothing in a single rule
says which should win. *Why this approach:* the rules are data; the engine you
are about to write never mentions eligibility, so policy staff can change rules
without touching it.

**Step 2: run an engine with no memory.** Run
`print(naive_run(BASE_RULES, CASE_A, max_cycles=10))`. It fires `R02` ten times
and stops with `max_cycles`. *Why this approach:* without refraction (not firing
the same rule on the same values twice), the first match fires forever and every
other rule is starved.

**Step 3: look at the agenda.** The agenda, or conflict set, is every rule that
could fire now.

```python
first = activations(BASE_RULES, CASE_A, set())
print([a.rule.id for a in first])        # R02 and R05
fired = {a.key for a in first}           # suppose both have now fired
third = activations(BASE_RULES, AGENDA3_WM, fired)
print([a.rule.id for a in third])        # R06, R07, R09, R11
```

`AGENDA3_WM` is `CASE_A` plus what those two rules concluded. Pass `set()`
instead of `fired` and `R02` and `R05` come back, because their conditions are
still true. Before you write any code, predict which of `R06`, `R07`, `R09`, and
`R11` each strategy picks, using the table from Step 1. TODO 1 checks your
prediction. *Why this approach:* the agenda is where written policy priority
turns into behavior.

**Step 4: reason backward from a goal.** `CASE_B` is a resident with a shutoff
in 3 days and an open overpayment hold.

```python
show_proof(prove(BASE_RULES, ("decision", "approve_expedited"), INPUTS, CASE_B.get))
```

The goal is proven. It examined `R07`, `R05`, and `R02`, and asked only for
`shutoff_days`, `income_ratio_pct`, and `county_resident`. *Why this approach:*
goal-driven reasoning needed 3 of the 5 facts. It also never asked about
`overpayment_hold`, so it could not notice that another rule wants this
household reviewed. In TODO 2 you run the same household forward.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
24 tests reported as `ERROR` with `NotImplementedError: TODO n`, and the two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures. The data classes (`Activation`, `Firing`, `Contradiction`,
`RunResult`, `Finding`) are in `rules_kit.py`. Work in order: TODO 2 needs
TODO 1, and TODOs 3 and 4 need TODO 2.

**TODO 1, `resolve(acts, strategy)`:** return the one activation to fire.

| Strategy | Winner |
|---|---|
| `"order"` | lowest `act.index` |
| `"priority"` | highest `act.rule.priority` |
| `"specificity"` | most conditions |
| `"recency"` | newest `act.rule.added` (ISO date strings) |
| `"hybrid"` | priority, then specificity, then recency |

All ties go to the lowest index. Raise `ValueError` for an empty list or an
unknown strategy.

**TODO 2, `run(rules, facts, strategy="hybrid", on_contradiction="flag", max_cycles=100)`:**
forward-chain and return a `RunResult`.

- Work on `wm = dict(facts)`. Never change `facts` or `rules`: working memory
  belongs to one case, the knowledge base to all of them.
- Each cycle, take `acts = activations(rules, wm, fired)`. If it is empty, stop
  with `"quiescence"`. Otherwise, if `max_cycles` firings have happened, stop
  with `"max_cycles"`. Otherwise resolve, and add `act.key` to `fired`.
- A **clash** is an action whose attribute already holds a different value.
  Record each as
  `Contradiction(cycle, attr, kept, proposed, kept_by, rejected_by)`, where
  `kept_by` is `derived_by.get(attr, "INPUT")`.
- What a clash does depends on the policy. These are three of the chapter's
  strategies for contradictions:
  - `"flag"` (mark it): the overruled rule applies none of its actions.
  - `"overwrite"`: it applies all of them.
  - `"halt"` (report an error): it applies none, the firing is still recorded,
    and the run stops with `"contradiction"`.
- Without a clash, apply the actions that change `wm`. Whenever you write an
  attribute, set `derived_by[attr]` to the rule id.
- Append `Firing(cycle, rule_id, bindings, changed, agenda)` each cycle, where
  `changed` is a dict of what was written and `agenda` is a tuple of the ids in
  `acts`, in list order. Cycles start at 1.
- Raise `ValueError` for an unknown policy.

**TODO 3, `explain(result, attr)`:** return a list of text lines, depth-first,
two spaces of indent per level, each attribute explained once.

- Written by a rule: `{attr} = {value!r} <- {rule_id} (cycle {c}): a=v, b=w`,
  from the firing that set it.
- Supplied as a fact: `{attr} = {value!r} (input)`.
- Not in working memory: `{attr} is unknown: no rule concluded it`.
- Under a written or supplied line, one level deeper, one line per contradiction
  on that attribute:
  `note: {rejected_by} (cycle {c}) proposed {proposed!r}; kept {kept!r} from {kept_by}`.
  If that cycle's firing did write the attribute (the overwrite policy), "kept"
  would be false, so write instead:
  `note: {rejected_by} (cycle {c}) replaced {kept!r} from {kept_by} with {proposed!r}`.
- Then explain the firing's bindings, in condition order.

For `CASE_A`, the decision must be explained exactly like this:

```text
decision = 'approve_expedited' <- R07 (cycle 3): urgency='emergency', income_status='eligible', county_resident=True
  note: R06 (cycle 6) proposed 'approve'; kept 'approve_expedited' from R07
  urgency = 'emergency' <- R05 (cycle 1): shutoff_days=3
    shutoff_days = 3 (input)
  income_status = 'eligible' <- R02 (cycle 2): income_ratio_pct=120
    income_ratio_pct = 120 (input)
  county_resident = True (input)
```

**TODO 4, `validate(rules, inputs, grid, decision_attr="decision", strategy="hybrid")`:**
return a list of `Finding(kind, rules, detail, count, example)`.

| Kind | What it means | `rules` |
|---|---|---|
| `unreachable` | One per rule, for its first offending condition: the attribute is neither an input nor written by any action, or the condition is `==` on a non-input with a value no action writes. A `missing` condition never counts. | the rule |
| `redundant` | Rule A's conditions are a subset of rule B's, and their actions are identical. | A, B |
| `subsumed_conflict` | A's conditions are a subset of B's, and they give one attribute different values. | A, B (A is the general rule) |
| `conflict` | Run every case of `grid_cases(grid)` with `strategy` and the `"flag"` policy. Each sorted `(kept_by, rejected_by)` pair is one finding; `count` is the number of cases, `example` the first. | the pair |
| `gap` | Cases that end without `decision_attr`, as one finding with `count` and `example`. | empty tuple |

When two rules have equal condition sets, report them once, with the earlier
rule as A. Sort by kind in the order of the table, then by `rules`. `detail` is
free text.

**Then look at what you built.** Run `python3 starter.py`, or in the notebook run
the cells that follow the You Do cell. You will see CASE_A under each strategy,
CASE_B under each contradiction policy, the CASE_B explanation, the validator on
the 12 rules, and the validator after the `R02` boundary is fixed
(`fixed_rules()`).

**The amendment.** With a model backend, `amendment_review(llm)` asks the model
to translate this text into candidate rules, then prints how often each candidate
fires and every finding that names one:

> Amendment HC-2026-12 (fictional). (a) A county-resident household whose
> utility shutoff is 3 days away or less is approved on an expedited basis.
> (b) A household that includes a member aged 60 or older or under 6 is
> income-eligible up to 175 percent of the county guideline.

The model's reply is only a candidate. It is parsed as data, items with unknown
operators or malformed conditions are rejected with a reason, and nothing is
added to the rule base. A candidate that fires in 0 cases usually uses a wrong
attribute name or writes a number as text; the validator reports a wrong name as
`unreachable`, but only the firing count reveals the second. "No finding" is not
approval.

### Hint Ladder

**Hint 1 (Gentle):** An agenda is a list and a strategy is an ordering. An engine
asks "what can fire that hasn't?"; a validator asks "where would two rules
disagree, and where would none speak?"

**Hint 2 (Moderate):**
- TODO 1: `min` with a tuple key; negate what should be largest.
- TODO 2: `while True` with a `fired` set; compute clashes before writing.
- TODO 3: a nested recursive function and a `seen` set.
- TODO 4: `set(A.conditions) <= set(B.conditions)`, `itertools.product` (the
  provided `grid_cases` wraps it), and a dict from each pair to its cases.

**Hint 3 (Strong):**
- TODO 1: convert `added` with `date.fromisoformat(d).toordinal()`, so the hybrid
  key is `(-priority, -len(conditions), -ordinal, index)`.
- TODO 2: `clash = [(a, v) for a, v in act.rule.actions if a in wm and wm[a] != v]`.
- TODO 3: find the firing whose `rule_id == derived_by[attr]` and whose `changed`
  holds `attr`. For the note, check whether
  `result.trace[c.cycle - 1].changed` holds `attr`.
- TODO 4: first build `produced`, a dict from each attribute to the set of values
  any action writes.

**Solution:** see `solution.py`. Try to get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 31 tests` and `OK (skipped=2)`: all 29
      Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 7 for TODO 2, 4 for
      TODO 3, 7 for TODO 4), with no edits to `test_lab.py`.
- [ ] `strategy_table()` shows `approve` for order and specificity, and
      `approve_expedited` for priority, recency, and hybrid.
- [ ] The validator prints 8 findings for the 12 base rules, the last a `gap`
      with count 12, and 7 findings with no gap for `fixed_rules()`.
- [ ] With `--live`, the two `TestLive` tests pass, or are skipped because no
      model backend exists. They ask for three translations (at most 9 model
      calls): at least two must parse, your validator must handle them
      deterministically, and at least two must raise a conflict that names a
      candidate rule.

The last test depends partly on the model. If it fails, read the candidates that
`amendment_review(llm)` prints before changing your code. A full notebook run
usually makes 4 model calls and never more than 15.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The code cells that need your
TODOs will say they are not finished, and the Layer 1 self-check will list errors;
both are expected. The analyst cell near the end runs the reference solution's
`report(llm)`. Read it and answer:

1. CASE_B has a shutoff in 3 days and an overpayment hold. What was decided, and
   what was overruled?
2. How many of the 96 cases got no decision, and why?
3. What changes if rules fire in order of entry instead of by priority?
4. Only with a model backend: would you adopt the translated amendment as is?

<details>
<summary>Answers</summary>

1. `approve_expedited`, by `R07`. `R08` wanted `refer_review` and was overruled in
   cycle 4; `R06` wanted plain `approve` and was overruled in cycle 6. Whether a
   hold should block expedited aid is a policy call, not a code fix: the
   validator lists the `R07`/`R08` disagreement in 2 cases, and 4 after the
   boundary fix.
2. 12, all county residents at exactly 150 percent. `R02` says "below 150" and
   `R03` "above 150", so neither speaks; policy meant "at or below". After the
   fix, 0.
3. CASE_A is decided `approve` instead of `approve_expedited`: an emergency
   household loses expedited processing without any rule changing.
4. Your model's translation may differ, so judge it from your own table. For a
   faithful translation the answer is no. Clause (a), read literally, also
   approves over-income residents (a conflict with `R04`) and overrides holds
   (a conflict with `R08`). Clause (b) disagrees with `R03` at 170 percent, which
   is intended, so `R03` needs an explicit exception. (With the hand-written
   example translation the tests use, those are 6, 5, and 12 cases.)

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the findings table your run printed in place of the last line:

```text
Here is a validator report for a fictional benefits rule base. As my policy
advisor, which findings need a policy decision rather than a code fix, and what
question should I bring to the program owner for each?
(paste the findings table here)
```

## Independent challenge (optional, no solution provided)

1. **Certainty factors.** Give facts and rules a certainty and propagate the
   minimum through a chain (chapter §Working Memory and State Management).
2. **Counterfactual.** Find the smallest single change to one input that flips
   CASE_B's decision (chapter §Explanation and Traceability).
3. **Coverage and precision.** Label 40 seeded households by hand-written ground
   truth and score each candidate rule against them (chapter §Rule Validation and
   Confidence Scoring).
4. **Lexicographic shortcut.** Replace the engine with three ordered checks and
   count how often it disagrees with the full engine on the grid (chapter
   §Heuristics in Rule-Based Systems).

## Key Points

- Conflict resolution chooses an order, not a winner. The overruled rule still
  fires; only contradiction handling and validation reveal it.
- The strategy is policy: here it changes a resident's decision. "Recency" here
  means the newest rule, as in the chapter; CLIPS's LEX and MEA strategies, like
  OPS5, rank by the newest matched facts instead.
- A trustworthy explanation names the inputs, the chain of rules, and the rules
  that were overruled.
- Backward chaining asks fewer questions, and so can miss a rule that disagrees.
- Brittleness is measurable: count the cases with no decision.
- LLM-translated rules are candidates. The validator finds what a reviewer must
  look at; a person decides what enters the rule base.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Select a rule under five strategies | 5.11: conflict resolution strategies | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Resolve` (all 6) |
| Forward-chaining engine | 5.11: forward chaining; knowledge base versus working memory; contradiction handling | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2Run` (all 7) |
| Why-explanation with overruled rules | 5.11: inference traces and explanation generation | You Do, TODO 3 | `test_lab.py::TestTodo3Explain` (all 4) |
| Validate a rule base and gate LLM rules | 5.11: rule validation | You Do, TODO 4; `amendment_review` | `test_lab.py::TestTodo4Validate` (all 7); `TestLive` (both) |
| Contrast backward and forward chaining | 5.11: backward versus forward chaining | We Do, Step 4; CASE_B in TODO 2 | `TestGuided.test_guided_backward_chaining_case_b`; `TestTodo2Run.test_todo2_contradiction_policies` |

## Further reading

- *CLIPS Basic Programming Guide*, version 6.4.2, section 5.3, "Conflict
  Resolution Strategies",
  <https://www.clipsrules.net/documentation/v642/bpg642.pdf>. A production rule
  engine's salience and seven strategies.
- Regulation B, 12 CFR 1002.9(b)(2), "Statement of specific reasons",
  <https://www.consumerfinance.gov/rules-policy/regulations/1002/9/>. A real
  requirement that an adverse decision state its specific, principal reasons.
