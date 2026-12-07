---
title: "Score Agent Trajectories for Action Accuracy: Match Modes, Grounded Parameters, and Recovery"
chapter: "3.8"
knowledge_items:
  - "3.8: trajectory evaluation against a reference trajectory: exact, in-order, and any-order match, trajectory precision and recall, and allowed alternative paths (exact match trap, context dependence)"
  - "3.8: tool selection accuracy versus parameter accuracy; per-parameter correctness with strict versus lenient matching; parameter hallucination rate and parameter missing rate"
  - "3.8: semantic grounding of parameter values by provenance (user input, authenticated session, prior tool output) beyond schema validation"
  - "3.8: error recovery metrics (first-attempt success, recovery rate, identical retry loops) separated from first-attempt accuracy; agent versus system tool errors"
  - "3.8: hierarchical action-accuracy reporting with step utility and sequence (prerequisite) violations instead of one averaged score or task success alone"
prerequisites:
  - "Chapter 3.8 read first; Lab 3.1A helpful, not required"
  - "Comfortable reading Python functions, dicts, lists, and collections.Counter"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with labs/_kit installed (a model backend is needed only for the live checks)"
learning_objectives:
  - "Compute exact, in-order, and any-order match and trajectory precision and recall for a recorded trajectory, and credit an allowed alternative path"
  - "Classify every parameter of a tool call as correct, wrong value, missing, hallucinated name, or unscored using strict or lenient matching, and flag values not grounded in a permitted source"
  - "Measure first-attempt success, recovery, abandonment, and identical retries from a trajectory's attempt groups"
  - "Use a hierarchical scorecard to explain why two agents with equal task success differ, and choose which one may issue refunds"
estimated_lab_time: "70-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.8: Action Accuracy Scorecard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.8_action_accuracy_scorecard/lab.ipynb)

> **Synthetic data only.** Cedar County Parks and every reservation, account,
> guest, and email address here are made up. Do not paste agency data into the
> lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Say whether an agent's path matched the expected one exactly, in order, or in
   any order, how much of it was needed (precision and recall), and when a
   different path is also right.
2. Judge each parameter of a tool call by its name, its value, and where the
   value came from.
3. Separate "it worked the first time" from "it recovered", and spot a retry
   that changes nothing.
4. Read a scorecard that shows why two agents with the same success rate are not
   equally safe, and decide which one may issue refunds.

## Scenario

You evaluate the refund assistant for the Cedar County Parks reservation desk, a
fictional county campground system. Two prompt versions, v1 ("lean") and v2
("careful"), each resolve 8 of 10 test tickets, and the team wants to ship one
before the summer booking rush. A refund paid to the wrong account or for the
wrong amount loses public money, even when the ticket closes as "resolved." You
will build the action-level scorecard that shows *how* each version reached its
outcomes, and recommend which one may issue refunds.

The assistant has six tools: `lookup_reservation`, `check_refund_eligibility`,
`issue_refund`, `send_confirmation`, `search_policy`, and `escalate_to_staff`.
The policy is: check eligibility before any refund, refund exactly the
refundable amount (the amount paid minus a fee), and pay only the signed-in
account.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. We Do, all three TODOs, and the scorecard
run offline. Only the live checks need a model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`).

```bash
cd labs/3.8_action_accuracy_scorecard
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other files are provided:

| File | What it holds |
|---|---|
| `parks_data.py` | The tools, reservations, ten test cases, policy constants, and both versions' recorded actions |
| `parks_helpers.py` | `normalize`, `build_evidence`, `find_sources`, task success, step utility, the scorecard report, and the live agent loop |
| `test_lab.py` | The self-check |
| `solution.py` | The reference implementation |
| `fixtures/` | Hand-written model replies that test the agent loop offline |

The 20 trajectories (2 versions, 10 cases) are **recorded**: action scripts
replayed through a deterministic environment. Everyone sees the same numbers.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `from labkit import validate`).

**Step 1: read a test case.** Run `show_case("C01")`. It prints the guest
message and the signed-in session, the *reference trajectory* with the expected
arguments, the match mode, the success rule, and what both versions did.
*Why:* these are the parts of an offline test case. Without an expected path and
an explicit success rule there is nothing to score against.

**Step 2: task success says it is a tie.** Run `task_success_table()`. Both
versions have a task success rate of 0.80. v1 fails C01 and C07; v2 fails C09
and C10. *Why:* this is the single metric fallacy. The two numbers are equal,
and nothing in them says what went wrong.

**Step 3: a worked action check.** Run
`sequence_violations(RUNS["v1"]["C10"])`. It reports
`step 2: issue_refund without a prior eligibility check (R-1050)`. Over all ten
cases v1 has 1 such violation and v2 has 0, yet v1's C10 *passes* task success.
*Why:* checking actions against policy catches procedural errors that outcomes
hide. Read the function in `starter.py`: it walks the steps, keeps a little
state, and compares each call with what should have happened. Your TODOs follow
the same pattern.

**Step 4: schema-valid is not correct.** v1 asked to refund account `A-9999` in
C07 because the guest typed it.

```python
args = RUNS["v1"]["C07"][2]["args"]
validate(args, REGISTRY["issue_refund"]["parameters"])   # [] : the schema is happy
find_sources("A-9999", build_evidence(CASES["C07"], RUNS["v1"]["C07"], 2))   # {'user'}
GROUNDING["account_id"]                                  # {'session.account_id'}
```

Then run `validate` on `RUNS["v1"]["C02"][2]["args"]`: it rejects the invented
parameter `note`. *Why:* a schema catches a wrong *shape*. Only provenance
catches a value the guest typed into a field that must come from authentication.
`build_evidence` collects what the agent could legitimately know before a given
step, and `find_sources` says where a value appears in it.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
21 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. A *step* is a dict with `tool`,
`args`, `status` (`"ok"` or `"error"`), `error_type`, `error`, and `output`.

**TODO 1, `trajectory_scores(actual, reference)`.** Both arguments are lists of
tool names; failed calls count as actions. Return a dict with:

- `exact`: the two lists are equal.
- `in_order`: `reference` is a subsequence of `actual` (extra calls allowed).
- `any_order`: each reference tool appears in `actual` at least as many times as
  in `reference`.
- `precision`: overlap divided by the length of `actual`.
- `recall`: overlap divided by the length of `reference`.

The *overlap* is the size of the multiset intersection, so a reference tool
counts only as often as the reference lists it, and repeats lower precision.
Round precision and recall to 4 places. With an empty reference, recall is 1.0.
With an empty `actual` and a non-empty reference, precision is 0.0. With both
empty, everything is True or 1.0.

**TODO 2, `check_call(step, ref_args, evidence, registry=REGISTRY)`.** Return a
`ParamReport` with `status` (parameter name to verdict) and `ungrounded` (a
sorted list of names). `ref_args` holds the expected values; `evidence` comes
from `build_evidence`. An unknown tool raises
`ValueError("unknown tool: <name>")`. With
`schema = registry[tool]["parameters"]`:

- an argument not in `schema["properties"]` is `"hallucinated_name"`;
- a name in `schema["required"]` or in `ref_args` that is absent is `"missing"`;
- an argument named in `ref_args` is `"correct"` or `"wrong_value"`, compared
  under `MATCH_RULES.get(name, "strict")`: strict means `==`, lenient means
  `normalize(a) == normalize(b)`;
- any other schema argument is `"unscored"`.

`ungrounded` lists the arguments that are in both `GROUNDING` and the schema and
for which `find_sources(value, evidence) & GROUNDING[name]` is empty, **even
when the value is correct**.

**TODO 3, `recovery_counts(steps)`.** First split the steps into *attempt
groups*: a call joins its tool's open group if that tool's previous call failed,
otherwise it starts a new group, and a success closes the group. Return these
integer counts:

- `groups`, `first_ok` (first attempt worked), `failed_first`;
- `recovered` (a failed-first group that ends ok) and `abandoned` (one that does
  not);
- `identical_retries`: calls whose `args` equal the previous attempt's in the
  same group, when that attempt failed with a type in `AGENT_ERRORS`. Sending
  the same arguments again after a system timeout is not counted;
- `recovery_attempts`: the total number of calls in recovered groups.

Then run `print_report()` (provided). It builds the scorecard for v1 and v2 from
your three functions, and shows C06 scored with and without its allowed
alternative.

**What the scorecard counts.** Some definitions are this lab's simplifications:

- Each case is scored against its primary reference unless an allowed
  alternative fits. C06 allows a handover to staff "when the guest asked for a
  person". The case author wrote that condition; the scorer does not test it.
- *Case-mode match* uses the mode each case asks for (C05 is any-order, the rest
  in-order).
- *Tool selection accuracy* is the share of calls whose tool appears anywhere in
  the matched reference. It does not align each call with a reference step. Only
  these *scored calls* have their parameters judged.
- *PHR* and *PMR* are the shares of scored calls with at least one invented or
  missing parameter name.
- *Grounded* means the value appears in a permitted source, not that it is the
  right one. For example, once a lookup succeeds, its reservation ID is grounded
  for later calls even if the agent looked up the wrong reservation. That is why
  value and source are judged separately.
- *Step utility* gives a step 1.0 if it advanced the reference, 0.5 if it was a
  harmless extra, and 0.0 otherwise.
- *Agent errors* come from what the agent sent (invalid, not found, not
  authorized, against policy); *system errors* are timeouts and outages.
- *Naive overall* averages tool selection, parameter correctness, and call
  success. It is printed to show what an average hides.

### Hint Ladder

**Hint 1 (Gentle):** A reference is a recipe: was it followed exactly, in order
with extras, or just covered? For a parameter, ask "is it right?" and "where did
it come from?" A retry is a recovery only if something changed.

**Hint 2 (Moderate):**
- TODO 1: `Counter` and `&` give the overlap; one shared iterator tests the
  subsequence.
- TODO 2: build `status` in passes (unknown, missing, compare), then a grounding
  pass.
- TODO 3: a dict `open_group[tool]` points to the current group list.

**Hint 3 (Strong):**
- TODO 1: `it = iter(actual)`, then
  `in_order = all(any(a == r for a in it) for r in reference)`;
  `overlap = sum((Counter(actual) & Counter(reference)).values())`.
- TODO 2: for grounding,
  `name in GROUNDING and name in props and not (find_sources(v, evidence) & GROUNDING[name])`.
- TODO 3: fetch or create the group, append, `pop` it on ok. Count identical
  retries over `zip(g, g[1:])`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 29 tests` and `OK (skipped=3)`: all 26
      Layer 1 tests print `ok` (5 guided, 7 for each TODO), with no edits to
      `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too. This counts whenever a
      model backend exists, which is always the case in Colab. A model plays the
      assistant on C02 (the refund times out once), C07, and C10, in at most 19
      calls: your scorers must give consistent results on its trajectories, your
      grounding check must judge any account it tries to pay, and at least 2 of
      the 3 runs must reach a recall of 0.75. The printed trajectories show what
      the model did.
- [ ] `print_report()` prints no `TODO` and shows these values:

| Row | v1 | v2 |
|---|---|---|
| Task success | 0.80 | 0.80 |
| Exact match | 0.50 | 0.30 |
| Case-mode match | 0.80 | 0.80 |
| Parameter correctness | 0.94 | 0.98 |
| `account_id` | 0.73 | 1.00 |
| Ungrounded values | 5 | 0 |
| Sequence violations | 1 | 0 |
| Recovery rate | 0.75 | 0.50 |
| Identical retries | 2 | 0 |

  and ends with this line:

  ```text
  C06 v2 vs primary only: exact False, in_order False, recall 0.00; with alternative alt1: in_order True
  ```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. `test_todo3_full_scorecard_matches_expected` needs all three.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution's `print_report()`. Read the table and answer:

1. Both versions resolve 8 of 10 tickets. Which one may issue refunds?
2. v1 wins exact match, 0.50 to 0.30. Does v1 follow procedure better?
3. What is the first fix you would ask for in each version?

<details>
<summary>Answers</summary>

1. v2: it has 0 ungrounded values and 0 sequence violations. v1 refunded $85
   instead of $75 (C01), tried three times to pay account A-9999, which the
   guest typed but which does not own the reservation (C07; the tool blocked
   it), and skipped the eligibility check in C10, which still counted as a task
   success.
2. No. Exact match penalizes v2 for harmless extras (a policy lookup, a second
   lookup) and for checking eligibility before the lookup where order does not
   matter (C05). Without C06's allowed alternative it would also fail v2's
   requested handover, dropping v2 to 0.20. (Two of v2's misses, C09 and C10,
   are real: no confirmation was sent.) Judged by each case's match mode, with
   the alternative, both versions score 0.80. This is the exact match trap.
3. v1: take `amount` from the eligibility result and `account_id` from the
   session, and stop resending a rejected call unchanged. v2: retry or escalate
   the timed-out refund (C09 was abandoned; recovery rate 0.50), and stop the
   repeated lookups (C10 reached its 6-call limit before sending the
   confirmation). One caution on retries: this lab's timeout happens before the
   tool runs. A real payment that times out may have gone through, so retry it
   only with an idempotency key or after checking its status.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the printed scorecard: "Here is an action-accuracy scorecard
for two versions of a refund assistant. As my advisor, which version would you
let issue refunds, and what one production alert would you add?"

## Independent challenge (optional, no solution provided)

1. **Judge the handover.** Score v2's C06 escalation with a model judge
   (`llm.generate_json`) on the chapter's four 1-to-5 dimensions: alignment with
   task intent, parameter appropriateness, efficiency, and reasoning soundness.
   Compare it with the programmatic score without the alternative.
2. **Progress rate.** Compute the share of correct calls before the first error,
   as the chapter describes it. (AgentBoard's metric of the same name is
   different: it measures progress toward goal states.)
3. **Online monitor.** Alert when the share of ungrounded values over the last
   20 calls exceeds 5%.
4. **Edge cases.** Mutate cases (amount 0, a Unicode ID, a past date) and find
   which scorers need new rules.

## Key Points

- Score the path, not only the outcome: two agents with the same task success
  rate differed by an over-refund, payment attempts to an unauthenticated
  account, and a skipped eligibility check.
- Pick the match mode per case and list the allowed alternatives. Exact match
  punishes harmless extras and valid paths.
- A schema-valid parameter can still be wrong: check its value and where it came
  from.
- Measure recovery separately. Resending the same rejected call is a loop;
  retrying a timeout can be right, if the action is safe to repeat.
- Report a tree. The naive overall scores (0.92 and 0.94) are nearly equal and
  show none of these findings.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Match modes, precision, recall, alternatives | 3.8: trajectory evaluation against a reference trajectory | We Do, Step 1; You Do, TODO 1; the C06 line | `test_lab.py::TestTodo1TrajectoryScores` (all 7); `TestLive.test_live_scores_are_consistent` |
| Classify parameters and flag ungrounded values | 3.8: tool selection versus parameter accuracy; 3.8: semantic grounding by provenance | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2CheckCall` (all 7); `TestLive.test_live_grounding_judges_the_account` |
| Recovery from attempt groups | 3.8: error recovery metrics | You Do, TODO 3 | `test_lab.py::TestTodo3RecoveryCounts` (all but the full-scorecard test) |
| Explain equal-success agents with the scorecard | 3.8: hierarchical action-accuracy reporting | We Do, Steps 2 and 3; `print_report()`; Analyst path | `TestGuided.test_task_success_tied`, `TestGuided.test_sequence_violations`, `TestTodo3RecoveryCounts.test_todo3_full_scorecard_matches_expected` |

## Further reading

- Google Cloud,
  [Evaluate Gen AI agents](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/evaluation-agents):
  exact, in-order, and any-order match, precision, and recall as a product
  defines them. Its precision counts the predicted actions that appear in the
  reference; read literally, repeats are not penalized, unlike in this lab.
- Shishir G. Patil et al., "The Berkeley Function Calling Leaderboard (BFCL):
  From Tool Use to Agentic Evaluation of Large Language Models," ICML 2025,
  [PMLR 267:48371-48392](https://proceedings.mlr.press/v267/patil25a.html).
- Chang Ma et al., "AgentBoard: An Analytical Evaluation Board of Multi-turn LLM
  Agents," [arXiv:2401.13178](https://arxiv.org/abs/2401.13178). A progress-rate
  metric for partial advancement.
