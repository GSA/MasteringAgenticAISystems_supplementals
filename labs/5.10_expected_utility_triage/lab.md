---
title: "Build an Expected-Utility Triage Agent That Decides When to Approve, Ask for Documents, or Escalate"
chapter: "5.10"
knowledge_items:
  - "5.10: expected utility EU(a) = sum of P(s|a) * u(s) and the maximum expected utility (MEU) principle for choosing among agent actions, versus a fixed threshold rule"
  - "5.10: risk attitude encoded by utility-function shape (concave risk-averse, linear risk-neutral, convex risk-seeking) and the utility-versus-money confusion"
  - "5.10: sequential decisions where an information-gathering action (requesting documents) changes later options, valued by expected utility over the updated probability"
  - "5.10: probability uncertainty and sensitivity analysis, checking that a decision stays the same across a plausible range of probability estimates"
prerequisites:
  - "Chapter 5.10 read first; Chapter 5.3 (escalation by confidence) helpful"
  - "Comfortable reading Python functions, dicts, and loops; high-school probability (multiply and add)"
  - "A Google account for Colab, or Python 3.10+ locally; no API key for any graded part"
learning_objectives:
  - "Encode a risk-averse, risk-neutral, or risk-seeking attitude as a utility function over dollar outcomes and convert expected utility back to a certainty equivalent in dollars"
  - "Compute the expected utility of approving, escalating, and asking for documents first, where the document check updates the probability before the follow-up choice"
  - "Choose the maximum-expected-utility action with a conservative tie-break and show what it saves against a fixed 0.80 auto-approve threshold"
  - "Test whether each decision survives a plus-or-minus 0.03 error in the probability, fall back to the safer action when it does not, and compare model-estimated probabilities with reference rates"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; optional calibration cell and Layer 2 only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.10: Expected-Utility Triage

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.10_expected_utility_triage/lab.ipynb)

> **Synthetic data only.** Every application, cost, and audit rate in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn a program's appetite for risk (cautious, neutral, or bold) into a
   utility function over dollar results, and translate expected utility back
   into dollars you can explain.
2. Work out the expected utility of approving, escalating, and asking for
   documents first, where the document check changes your belief before you
   make the second choice.
3. Pick the action with the highest expected utility, break ties toward caution,
   and show what this saves compared with "auto-approve at 0.80".
4. Check whether each decision survives a 0.03 error in the probability, take
   the safer action when it does not, and compare probabilities a model writes
   down with audit rates.

## Scenario

You run the intake agent for *GrantDesk*, a fictional county program that pays
$3,000 recovery grants to small businesses after a flood. For each application
the agent may auto-approve, ask the applicant for more documents, or escalate to
a caseworker; by policy only a caseworker may deny. Today the agent auto-approves
anything its validity score rates 0.80 or higher, which sends improper payments
out the door while eligible owners wait in the caseworker queue. Leadership wants
a policy derived from what each outcome actually costs and from the program's
risk appetite, and wants to know how far to trust a probability that a language
model writes down.

All applications, costs, and audit rates are fictional and fixed in
`grant_data.py`, so everyone gets the same numbers.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and looks for a model. You will see `colab_ai` or a `SKIP` line;
either is fine, because nothing graded needs a model. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ is all you need; there is nothing to install.

```bash
cd labs/5.10_expected_utility_triage
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

To try the optional model estimates locally, also run
`pip install -r ../_kit/requirements.txt` and set up one backend as described in
`labs/_kit/README.md`.

## We Do (Guided)

The functions at the top of `starter.py` are provided. Run each step in the
notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from grant_data import *`, `import math`).

**Step 1: the chapter's portfolios.** Each strategy is a *lottery*: a list of
(probability, value) pairs.

```python
for name, bet in PORTFOLIOS.items():
    print(name, expected_utility(bet, math.sqrt), expected_utility(bet, lambda x: x))
```

With the square-root utility, A, B and C score 335.54, 331.93 and 322.80, so A
wins. With plain dollars (`lambda x: x`), A still wins. *Why this matters:*
expected utility is a probability-weighted sum, and the utility function is a
separate piece you can swap. Here the swap changes the scores but not the winner;
in the triage problem it will change decisions.

**Step 2: the triage problem.** Run `show_outcomes()`. Results are written from
the program's side, so a cost is negative:

| Action | Applicant is valid | Applicant is invalid |
|---|---|---|
| APPROVE | $0 | -$3,000 (improper payment) |
| ESCALATE | -$250 (staff time and 10 days of delay) | -$100 (staff time) |
| REQUEST_DOCS | -$120 now, then APPROVE or ESCALATE | -$120 now, then APPROVE or ESCALATE |

The document check then says PASS for 90% of valid and 15% of invalid
applications, and FLAG otherwise.

Now compare `threshold_rule(0.85)` with `expected_dollars("APPROVE", 0.85)` and
`expected_dollars("ESCALATE", 0.85)`. The rule says APPROVE, yet approving costs
$450.00 on average and escalating costs $227.50. *Why this matters:* a cut-off on
the probability ignores what being wrong costs.

**Step 3: update the belief.** Run `posterior(0.90, "PASS")` and
`posterior(0.90, "FLAG")`. Each returns the new probability that the application
is valid, then how often you see that result: (0.981818, 0.825) and
(0.514286, 0.175). *Why this matters:* asking pays only if the answer can change
what you do next. Decision theory calls the worth of such a step the *value of
information*; this lab reports it net of what asking costs.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the six functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

The utility of a dollar result `x` is its position on a scale from the worst to
the best result, raised to a power:

```text
u(x) = ((x - WORST) / (BEST - WORST)) ** rho     WORST = -5000, BEST = 0
```

`rho = 0.5` is the chapter's square-root shape (risk-averse), `rho = 1` is linear
(risk-neutral), and `rho = 2` is the squared shape (risk-seeking). The two ends of
the scale are a design choice too: when `rho` is not 1, moving them changes the
results. The *certainty equivalent* (CE) is the sure dollar result that is worth
as much to you as the gamble.

- **TODO 1, `utility(x, rho=1.0)` and `certainty_equivalent(eu, rho=1.0)`.**
  `utility` returns the formula above. Raise `ValueError` if `rho <= 0` or `x` is
  outside `WORST` to `BEST` by more than 1e-9. `certainty_equivalent` is the
  inverse: `WORST + (BEST - WORST) * eu ** (1 / rho)`. Raise `ValueError` if
  `rho <= 0` or `eu` is outside 0 to 1 by more than 1e-12. In both, clamp a tiny
  overshoot that is inside the tolerance (a negative number to the power 0.5
  gives a complex number in Python).
- **TODO 2, `follow_up(q, rho=1.0)` and `evaluate_actions(p_valid, rho=1.0)`.**
  `follow_up` is the choice you make *after* the documents arrive. Score APPROVE
  and ESCALATE with `lottery(action, q, shift=DOC_COST)` and return
  `(action, eu)` for the better one; a tie within 1e-12 goes to ESCALATE.
  `evaluate_actions` returns a dict with the expected utility of `"APPROVE"` and
  `"ESCALATE"` (from `lottery(action, p_valid)`) and of `"REQUEST_DOCS"`: for
  each check result, the chance of seeing it times the utility of the follow-up
  at the updated probability, added up. Raise `ValueError` if `p_valid` is
  outside 0 to 1; 0 and 1 themselves must work.
- **TODO 3, `pick(eus)` and `sensitivity(p_valid, rho=1.0, band=BAND)`.**
  `pick` returns the action with the highest utility; among actions within 1e-12
  of the best, take the one that comes first in
  `CONSERVATIVE_ORDER = ("ESCALATE", "REQUEST_DOCS", "APPROVE")`. Raise
  `ValueError` for an empty dict or an unknown key.
  `sensitivity` asks whether the choice would change if the probability were a
  little wrong. With `lo = max(0, p_valid - band)` and
  `hi = min(1, p_valid + band)`, call `choose(p, rho)` at `p_valid` and at every
  `k / 1000` for `k` from `ceil(round(lo * 1000, 6))` to
  `floor(round(hi * 1000, 6))`. Return a dict with exactly these keys:
  `action` (the choice at `p_valid`), `actions_in_band` (a list of the actions
  seen, in `CONSERVATIVE_ORDER`), `robust` (true when only one action was seen),
  and `safe_action` (`action` if robust, else the first of `actions_in_band`).
  Raise `ValueError` if `p_valid` is outside 0 to 1 or `band` is negative.

Then run the reports. `run_reports()` (or `python3 starter.py`) calls
`decision_regions_table()`, `triage_report("neutral")`,
`triage_report("averse")` and `compare_policies()`. In the triage tables, *CE*
is each action's certainty equivalent (higher is better), *Ask $* is the value of
asking first instead of acting now, and *Status* says whether the decision
survives the 0.03 stress test.

**Optional:** `calibration_report(llm)` asks a model to read each intake note and
write down a probability that the application is valid, then shows which
decisions change against the audit rate and which are fragile. It uses 8 calls
(16 at most if replies need a JSON retry). The prompt contains no audit rate, no
cost, and no threshold. A case with no usable reply is listed as `NO ESTIMATE`.

### Hint Ladder

**Hint 1 (Gentle):** Each action is a bet with two results. What does the program
lose in each, how likely is each, and how much does it dislike one big loss
compared with a small, certain one? Asking for documents is a bet on a later bet.

**Hint 2 (Moderate):**
- TODO 1 is one power and its inverse root.
- TODO 2 is a two-branch tree: for each check result, update the probability,
  take the better follow-up, and weight it by that result's probability.
- TODO 3 is `max` with a tie-break, then a loop over a probability grid.

**Hint 3 (Strong):**
- TODO 1: `share = (x - WORST) / (BEST - WORST)`, then
  `min(max(share, 0.0), 1.0) ** rho`. Check the inputs first, and clamp `eu` the
  same way before taking the root.
- TODO 2:
  `q, s = posterior(p, "PASS"); r, f = posterior(p, "FLAG")`, then
  `docs = s * follow_up(q, rho)[1] + f * follow_up(r, rho)[1]`.
- TODO 3, `pick`: `best = max(eus.values())`, then
  `return next(a for a in CONSERVATIVE_ORDER if a in eus and best - eus[a] <= 1e-12)`.
- TODO 3, `sensitivity`:
  `seen = {choose(k / 1000, rho) for k in range(k_lo, k_hi + 1)} | {choose(p_valid, rho)}`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=3)`: all
      22 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 8 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `decision_regions_table()` prints these boundaries:
      neutral ESCALATE 0.000-0.840, REQUEST_DOCS 0.841-0.941, APPROVE
      0.942-1.000; averse breaks at 0.862/0.863 and 0.952/0.953; seeking breaks
      at 0.800/0.801 and 0.918/0.919.
- [ ] `compare_policies()` ends with `threshold total -1800.00`,
      `expected-utility total -1313.70`, and `saved 486.30`.

**Optional, not required for success:** `python3 test_lab.py --live` (in Colab,
`%run test_lab.py --live`) asks a real model for probabilities, using 20 calls at
most. It checks that four notes yield numbers from 0 to 1, that in at least 2 of
3 tries the clearly invalid application is escalated, and that in at least 2 of 3
tries the clearly valid one is not. Without a model it is skipped.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The cell under *Analyst path*
runs the reference solution's reports: the decision regions, the neutral and
risk-averse triage tables, and the comparison with the 0.80 rule. Read them and
answer:

1. How much expected loss does the 0.80 rule add across these 8 applications,
   and which applications does it approve that the expected-utility agent would
   ask about?
2. At what probability does auto-approve start for each risk attitude, and which
   applications change when the program is risk-averse instead of neutral?
3. Which neutral decisions are FRAGILE, and what should the agent do with them?

<details>
<summary>Answers</summary>

1. $486.30 of expected loss: -$1,800.00 under the rule against -$1,313.70. The
   rule approves G-103, G-104, and G-106; the agent asks for documents first.
2. Averse 0.953, neutral 0.942, seeking 0.919. For a risk-averse program G-102
   changes from APPROVE to REQUEST_DOCS and G-104 from REQUEST_DOCS to ESCALATE.
   (G-106 keeps its action but turns FRAGILE, with ESCALATE as its safe action.)
3. G-102 and G-104. Take the safer action in the band: ask for documents for
   G-102, and escalate G-104.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the tables your run printed: "Here are grant-triage
decisions under neutral and risk-averse settings and a comparison with a 0.80
auto-approve rule. As my advisor, which risk attitude fits a public grant
program, and what should we measure before trusting a model's probability
estimates?"

## Independent challenge (optional, no solution provided)

1. **Find your own rho.** Name the sure loss you would accept instead of a 50/50
   chance of $0 or -$3,000, then solve for `rho` by bisection. With these scale
   ends the family can only express sure losses up to about $1,837; if your
   answer is larger, say what that tells you about the choice of `WORST`.
2. **Price delay higher.** Set `DELAY_COST_PER_DAY` to 30 in `grant_data.py`,
   restart Python (in Colab, restart the runtime and run the setup cell again),
   and explain how the decision regions move. Set it back to 15 before running
   the self-check.
3. **Applicants who give up.** Assume 10% of valid applicants abandon after a
   document request, at -$500 each, and recompute the value of asking.
4. **Does order matter?** Reorder the facts in the G-104 and G-107 notes so the
   red flags come first and then last. With the original order that is two notes
   in three orders, 6 calls. Compare the model's probabilities.

## Key Points

- A utility function is the risk policy written down. The same probabilities give
  different actions for a cautious program and a bold one, and a certainty
  equivalent turns the score back into dollars.
- Asking first is a two-step bet. It pays only where the answer could change the
  next action: it is worth $39.00 net for G-103 and loses the full $120.00 for
  G-101, where the agent would approve whatever the check said.
- An expected-utility agent weighs every outcome. The 0.80 cut-off ignored that
  one improper payment costs as much as 12 escalations of a valid application.
- Check whether an error of 0.03 changes the decision. If it does, take the safer
  action. A probability a model writes down needs this check most, and needs
  comparing with real audit results before anyone relies on it.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Utility and certainty equivalent for three risk attitudes | 5.10: risk attitude by utility shape; utility versus money | We Do Step 1; TODO 1 | `test_lab.py::TestTodo1` (all 5) |
| Expected utility of approve, escalate, and ask-first | 5.10: sequential decision with an information-gathering action | We Do Steps 2 and 3; TODO 2 | `test_lab.py::TestTodo2` (all 5) |
| Maximum-expected-utility choice against the 0.80 rule | 5.10: expected utility and MEU versus a fixed threshold | TODO 3 `pick`; `compare_policies()` | `TestTodo3`: both `test_todo3_pick_*`, `test_todo3_neutral_case_decisions`, `test_todo3_risk_attitude_changes_decisions`, `test_todo3_policy_comparison_totals` |
| Robustness to probability error | 5.10: probability uncertainty and sensitivity analysis | TODO 3 `sensitivity`; calibration cell | `TestTodo3`: both `test_todo3_sensitivity_*`, `test_todo3_calibration_report_scripted`; `TestLive` (informative) |

## Further reading

- John von Neumann and Oskar Morgenstern, *Theory of Games and Economic
  Behavior*, 1944; 60th anniversary edition,
  [doi:10.1515/9781400829460](https://doi.org/10.1515/9781400829460). The axioms
  behind expected utility.
- John W. Pratt, "Risk Aversion in the Small and in the Large," *Econometrica*
  32, 1964, [doi:10.2307/1913738](https://doi.org/10.2307/1913738).
- Ronald A. Howard, "Information Value Theory," *IEEE Transactions on Systems
  Science and Cybernetics* 2(1), 1966, pp. 22-26,
  [doi:10.1109/TSSC.1966.300074](https://doi.org/10.1109/TSSC.1966.300074).
- Stuart Russell and Peter Norvig, *Artificial Intelligence: A Modern Approach*,
  4th ed., chapter 16, "Making Simple Decisions"
  ([contents](https://aima.cs.berkeley.edu/contents.html)).
- Katherine Tian et al., "Just Ask for Calibration," EMNLP 2023,
  [arXiv:2305.14975](https://arxiv.org/abs/2305.14975). On question-answering
  benchmarks, confidence that chat models state in words was often better
  calibrated than their token probabilities. That does not show it is calibrated
  on your cases.
