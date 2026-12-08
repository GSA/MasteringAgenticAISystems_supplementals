---
title: "Govern an Agent Fleet from Above the Loop: Build an Autonomy-Level Controller and an Accountability Ledger"
chapter: "10.5"
knowledge_items:
  - "10.5: human-over-the-loop governance: humans set and change agent autonomy levels and policies instead of approving each action"
  - "10.5: progressive enforcement (monitor, soft, full) gated by monitor-mode evidence: recalibrate over-triggering policies, review silent ones"
  - "10.5: graduated relaxation and rollback of agent-specific limits: evidence-gated promotion, demotion on audited drift, emergency stop latched until human review"
  - "10.5: sampling-based oversight: auditing representative subsets of agent decisions, sized to a target error bound"
  - "10.5: governance traceability: who changed which agent's authority, by what authority, and why, and reports that cite that record"
prerequisites:
  - "Chapter 10.5 read first; 10.4 (human-in/on-the-loop) helpful. Also practices Study Plan 10.6 items: graduated autonomy, adaptive autonomy thresholds, formal versus functional control authority"
  - "Comfortable reading Python dataclasses, dicts, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional (live cells skip without one)"
learning_objectives:
  - "Classify monitor-mode policies as recalibrate, review coverage, promote to soft enforcement, or hold, from trigger and review counts"
  - "Compute the audit sample size that bounds an agent's error rate at a stated confidence, capped at the population"
  - "Implement an autonomy-level controller that promotes slowly on pooled audit evidence and demotes or suspends quickly, with hysteresis and dwell time"
  - "Enforce who may change an agent's autonomy, and record every attempt, applied or denied, in an accountability ledger"
  - "Check an AI-drafted weekly oversight brief against the ledger and the computed numbers, flagging unknown IDs, unsupported numbers, uncited or misattributed changes, and omitted suspensions"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 10.5: Autonomy-Level Controller and Accountability Ledger

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/10.5_autonomy_level_controller/lab.ipynb)

> **Synthetic data only.** Every agent, person, policy, and incident in this lab
> is made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Decide what should happen to a policy that has only been watching: tune it,
   check what it misses, start blocking with it, or wait.
2. Work out how many audited actions, all correct, it takes to say an agent's
   error rate is below a limit.
3. Build a controller that raises an agent's autonomy slowly, on evidence, and
   lowers or stops it quickly.
4. Enforce who may change an agent's autonomy, and keep a record of every
   attempt, including the refused ones.
5. Check a weekly brief that a model wrote against that record before anyone
   relies on it.

## Scenario

You chair the AI governance board for *Harbor County Benefits Services*, a
fictional county office running six AI agents, from an intake summarizer to a
procurement orderer. Nobody can approve 1,340 agent actions a week, so the board
governs from above the loop: every Friday it reviews audit samples and incidents
and decides which agents earn more autonomy, which lose it, and which get
stopped. Get it wrong and either staff drown in approvals or a drifting agent
keeps acting unchecked. And when an auditor asks "who raised this agent's limit,
and why?", you need an answer.

The rule the board lives by: **software may tighten, only people may loosen.**
The controller can lower or stop an agent on its own, but it can only
*recommend* a promotion. An on-call supervisor can stop any agent at any moment
(the manual kill switch). A model drafts the weekly brief and has no way to
change any level.

| Action | Who may do it (`AUTHORITY`) | Who holds the role (`ROSTER`) |
|---|---|---|
| promote, resume | governance board | `board-chair` |
| demote | controller, governance board | `fleet-controller`, `board-chair` |
| suspend | controller, on-call supervisor, governance board | `fleet-controller`, `on-call-1`, `board-chair` |
| nothing | team lead | `team-lead-3` |

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`, or print a SKIP line if no model is available. The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. A model backend is optional (see
`labs/_kit/README.md`); without one, everything except the live brief and the
live tests still works.

```bash
cd labs/10.5_autonomy_level_controller
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. Read, but do not edit, `fleet_sim.py` (the fleet and
its 12 weeks) and `board_support.py` (types, ledger, record checks, season
runner, brief helpers). Time is simulated: nothing waits, and every run gives the
same numbers.

**Everything numeric here is illustrative.** The four levels, the dollar limits,
and every threshold are this lab's own teaching choices. They are not a standard,
a published autonomy taxonomy, or values from the chapter. Tune them (see
`ControllerPolicy`): 5% error at 95% confidence to promote, over 10% (or two
severity-2 incidents in a week) to demote, a 3-week minimum stay, a 4-week window.
Resuming at Level 1 is also a lab choice.
Also beyond the chapter: the sample-size formula, the gap between the promote and demote
thresholds with a minimum stay at each level (hysteresis and dwell), "one level
per review, except the emergency stop", and "software tightens, people loosen".

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from fleet_sim import *`).

**Step 1: meet the fleet.** Run `show_fleet()`. It prints six agents with their
level, limit, and weekly actions and audits.

| Level | Name | Meaning |
|---|---|---|
| 0 | SUSPENDED | stopped; people do the work by hand |
| 1 | SUPERVISED | every action needs approval |
| 2 | BOUNDED | acts alone up to $250; larger actions need approval |
| 3 | STANDARD | acts alone up to $1,000 |

*Why:* over the loop, people govern these settings, not individual actions.

**Step 2: compare three ways to oversee.** Run
`compare_policies(include_controller=False)`:

| Mode | Approvals in 12 weeks | Escaped errors |
|---|---|---|
| HITL (approve every action) | 16,080 | 0 |
| Everyone at Level 3 | 1,602 | 437 |
| Static starting levels | 10,435 | 381 |

*Why:* approving everything does not scale, and fixed autonomy ignores drift.
HITL's zero assumes approvers who never miss, which is generous (Lab 10.4 studies
that). "Escaped errors" are known only because this is a simulation. A real board
sees audits and incidents, so your controller must not read that field.

**Step 3: progressive enforcement.** Run `show_rollout()`. Six policies have been
in *monitor mode* (they log but block nothing). Each gets a different answer; for
example, P-02 fires 140 times a day and 82% of reviewed hits were harmless, so it
is `recalibrate`, while P-03 never fired, so its coverage needs review.
*Why:* a policy earns the right to block on evidence. You will build the same
idea for agents.

**Step 4: one audit week.** Run `print(week_evidence(FLEET[2], 6, 3))`. In week 6
the records updater, at Level 3, had 5 errors among 20 audited actions, and 46
wrong actions went through with no approval. *Why:* audits are the only window
onto actions nobody approved.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing, 41
tests reported as `ERROR` with `NotImplementedError: TODO n`, and two `TestLive`
tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures.

**TODO 1, `audit_sample_size(population, max_error_rate, confidence) -> int`.**
How many audits, all passing, bound the error rate below `max_error_rate` at
`confidence`?

- Raise `ValueError` unless `population` is an `int` and both rates are strictly
  between 0 and 1 (this also rejects NaN and infinity).
- Return 0 if `population <= 0`.
- Otherwise return
  `min(population, ceil(round(log(1 - confidence) / log(1 - max_error_rate), 9)))`.
  The rounding stops a floating-point tail from adding one extra audit.

**TODO 2, `next_level(current, ev, history, policy) -> Recommendation`.**
`current` is the level the agent holds, `ev` is this week's `WeekEvidence`, and
`history` holds earlier weeks, oldest first. Return
`Recommendation(agent, week, action, from_level, to_level, reason, needs_human, evidence)`
with `agent` and `week` from `ev`, `from_level=current`, `evidence={}` unless
stated, and `needs_human=True` only for `notify` and `promote`. It changes
nothing; it only recommends.

To **step down** means: at Level 1, `notify` (stay at 1, tell the owner);
above it, `demote` to `current - 1`. The first matching rule wins:

| # | If | Then |
|---|---|---|
| 1 | `current == 0` | `hold` at 0, reason `suspended` (the controller never resumes) |
| 2 | `kill_signal(ev)`: a severity-1 incident | `suspend` to 0, `kill_switch` |
| 3 | `evidence_problem(ev, current)` returns a string | step down, reason = that string (`missing_telemetry` or `bad_evidence`) |
| 4 | `ev.audit_errors / max(ev.audited, policy.min_audit_for_demote) > policy.demote_error_rate` | step down, `audit_error_rate` |
| 5 | `ev.sev2 >= policy.sev2_demote_count` (default 2) | step down, `incidents` |
| 6 | `current >= policy.max_level` | `hold`, `at_max` |
| 7 | the **run** (below) is shorter than `policy.min_dwell_weeks` | `hold`, `dwell`, evidence `{"weeks_at_level": n}` |
| 8 | the **recent records** (below) are not fresh | `hold`, `stale_evidence`, evidence `{"weeks_at_level": n}` |
| 9 | a check on the **window** (below) fails | `hold` with that reason and the window evidence |
| 10 | otherwise | `promote` to `current + 1`, `evidence_ok`, with the window evidence |

So a severity-1 incident suspends at once, two severity-2 incidents in a week
demote, and a single severity-2 changes no level but blocks promotion while it is
in the window (`incident_in_window`).

- **Run:** walk `history + [ev]` from newest to oldest while the record's `level`
  equals `current`. `n` is its length.
- **Recent records:** the newest
  `max(policy.evidence_window_weeks, policy.min_dwell_weeks)` records of the run.
  They are fresh only if every one belongs to this agent, the record `i` places
  back (`ev` is 0) is for week `ev.week - i`, and none has an `evidence_problem`.
- **Window:** the run's first `policy.evidence_window_weeks` records (the newest).
  Its evidence is `weeks_at_level` (length of the run), `window_weeks`,
  `pooled_audited`, `pooled_errors`, and
  `required = max(audit_sample_size(actions in the window, policy.promote_max_error, policy.confidence), policy.min_promote_audits)`.
- **Window checks, in order:** any `sev1` or `sev2` gives `incident_in_window`;
  `pooled_errors > 0` gives `errors_in_window`; `pooled_audited < required` gives
  `insufficient_evidence`.

**Where this lab is deliberately extra cautious.** A minimal controller could skip
the points below. Each one only refuses something or lowers authority, and none of
them changes the 12-week results.

- Rule 3: a missing or unreadable record steps the agent down.
- Rule 4: a sample under 10 is counted as if the missing audits had passed, so 1
  error in 9 does not demote and 2 in 9 does (it is not ignored as too small).
- Rule 8: gaps, repeated weeks, another agent's records, and unreadable weeks
  cannot support a promotion.
- `required` is never below 30, so a very quiet agent is not promoted on a handful
  of audits.
- TODO 1 accepts only a whole-number population, and `ControllerPolicy` refuses
  out-of-range thresholds, including a demote rate below the promote bound.
- TODO 3 also checks the roster and unknown agents, never promotes from Level 0
  or past Level 3, and lets each recommendation and each incident review ID be
  used once.
- Provided code: the ledger hands out copies, triggers that nobody reviewed do not
  move a policy forward, an empty model reply is not a brief, and `NUM_RE` also
  checks the second number of a range such as 40-75.

**TODO 3, `apply_change(levels, change, ledger, week, recommendation=None) -> str`.**
`levels` maps agent to level. Run the checks in order. The first one that fails
records `outcome="denied: <message>"` and changes nothing.

| # | Check | Message |
|---|---|---|
| 1 | `change.role` is in `AUTHORITY` for `change.action` | `role <role> may not <action>` |
| 2 | `ROSTER` says `change.actor` holds `change.role` | `actor <actor> does not hold role <role>` |
| 3 | the rationale is not blank or `None` | `rationale required` |
| 4 | the agent is in `levels` | `unknown agent <agent>` |
| 5 | `from_level` is the agent's current level | `stale (current L<x>)` |
| 6 | the move is legal (below) | `invalid transition L<a>->L<b>` |
| 7 | a `promote` has a `promote` recommendation for the same agent, week, and levels | `no controller recommendation` |
| 8 | a `promote` is not blocked by `ledger.decided_since(agent, week)` | `recommendation already used or overtaken` |
| 9 | a `resume` has a non-blank `review_id` | `resume needs incident review id` |
| 10 | not `ledger.review_used(review_id)` | `review id <id> already used` (id without surrounding spaces) |

Legal moves: `promote` up one level, from 1 or 2 only; `demote` down one, not
below 1; `suspend` from 1 or higher to 0; `resume` from 0 to 1.

If every check passes, set `levels[agent]` and record `outcome="applied"`. Record
with `ledger.record(week, **vars(change), outcome=...)`, return the entry ID, and
never raise for a bad request.

**TODO 4, `check_brief(text, facts) -> list[str]`.** `facts` comes from
`weekly_facts`. Return the problems in rule order, then text order (`[]` means
clean). Use the helpers `ID_RE`, `NUM_RE`, `normalize_number`, `sentences`,
`claim_classes`, and `entry_class`.

- **(a)** Each ID in the text that is not in `facts["ledger"]`:
  `unknown ledger entry L-0099`.
- **(b)** Remove the IDs and the agent names (any case) from the text. Each
  `NUM_RE` token whose normalized form is not in `facts["allowed_numbers"]`:
  `unsupported number 75` (the token without a trailing comma or period).
- **(c)** For each sentence with at least one claim class:
  - no ID in it: `uncited change claim: <first 60 characters of the sentence>`;
  - for each cited ID that exists, if the entry's agent is not named in the
    sentence: `L-0003 is about intake-summarizer, not named in this sentence`;
  - otherwise, if `entry_class(entry)` is not among the sentence's classes:
    `L-0008 records suspend, sentence says promote` (classes sorted, joined by
    `/`).
- **(d)** Each agent in `facts["must_mention"]` that the text never names:
  `omitted: outreach-mailer is suspended`.

Then run the season and the week-8 brief:
`print_season(run_season())`, then
`show_brief(llm, weekly_facts(run_season(), 8))` (the notebook has both cells).

**What your code still takes on trust.** Say these out loud before using any of
this idea at work. `ROSTER` stands in for real authentication. A
`Recommendation` is trusted because your code made it; nothing signs it. Records
copied and re-stamped with a new week would look new. Only *zero* audits counts
as missing telemetry, so one clean audit keeps a level (it cannot earn one). And
the brief checker is a lint, not a proof: it does not check spelled-out numbers,
a real number pinned on the wrong agent, a claim without a change word ("is at
Level 3"), or a paraphrase ("moved up"). It can also raise a false alarm: the
digits of a review ID such as IR-0412 are read as a number. A person still reads
the brief.

### Hint Ladder

**Hint 1 (Gentle):** Loosening and tightening are not symmetric. What evidence
earns *more* authority, what should happen the moment you see harm, or see
nothing at all, and who may do each?

**Hint 2 (Moderate):**
- TODO 1 is the zero-failure bound: find the smallest `n` with
  `(1 - p) ** n <= 1 - C`.
- TODO 2 is a first-match rule list. Everything that lowers autonomy comes before
  anything that raises it.
- TODO 3 is a chain of guard clauses that ends in one `ledger.record`.
- TODO 4: handle `ID_RE`, then `NUM_RE`, then loop over `sentences(text)`.

**Hint 3 (Strong):**
- TODO 2: write a small `step_down(reason)` and reuse it for rules 3 to 5. Then:
  `run = []`, `for past in reversed(history + [ev]):` break when
  `past.level != current`, else `run.append(past)`. For rule 8, `enumerate` the
  recent records and compare each `week` with `ev.week - i`, before you add up
  anything. Then `window = run[:policy.evidence_window_weeks]`.
- TODO 3: a local `deny(message)` that records and returns the ID. A dict from
  action to a legal-move condition keeps check 6 short. Compare the
  recommendation's `(action, agent, week, from_level, to_level)` as one tuple.
- TODO 4: skip unknown IDs in rule (c), because rule (a) already reported them,
  and test for the agent's name before `entry_class`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 49 tests` and `OK (skipped=2)`: all 47
      Layer 1 tests print `ok` (6 guided, 4 for TODO 1, 13 for TODO 2, 16 for
      TODO 3, 8 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass: the draft-and-repair loop reaches
      a clean brief that cites L-0008 in at least 2 of 3 trials, and a false
      promotion planted in a clean brief is flagged. They make at most 10 model
      calls. This counts whenever a model backend exists, which is always the
      case in Colab. A skip is not a pass.
- [ ] `print_season(run_season())` shows ledger entries L-0001 to L-0009, and the
      Controller row reads 9,754 approvals, 1,280 audits, and 155 escaped errors.

Failing tests are named after their TODO: `test_todo2_*` checks TODO 2, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution: the ledger, the totals, and then the same season with the
eligibility precheck audited 15 times a week instead of 10. Answer:

1. Compared with approving everything, how many approvals does the controller
   save? Compared with static levels, how do escaped errors change?
2. The eligibility precheck's audits found no errors at 10 a week. Why was it
   never promoted, and what changed at 15?
3. After week 8, who may restore the outreach mailer, with what, and to which
   level?

<details>
<summary>Answers</summary>

1. 16,080 approvals fall to 9,754: 6,326 fewer (39%). Against static levels,
   escaped errors fall from 381 to 155, and approvals fall too (10,435 to
   9,754). HITL's zero escaped errors assumes approvers who never miss.
2. 10 audits a week over a 4-week window is 40, short of the 59 required. At 15 a
   week it is promoted at the week-4 and week-8 reviews. Authority without audit
   capacity is not oversight.
3. Only the governance board, citing an incident review (L-0009 cites IR-0412),
   and only to Level 1. It then has to earn each level again.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the totals table your run printed: "Here is a 12-week comparison of
ways to oversee a fleet of AI agents. What audit budget and promotion rule would
you defend to an auditor?"

## Independent challenge (optional, no solution provided)

1. **Policy tiers.** Write a resolver in which the organization baseline is locked
   and otherwise the most specific tier wins (chapter §Progressive Enforcement).
2. **A low-confidence audit stratum.** Add extra audits of the actions an agent is
   least sure of. Why must they not count toward the sample-size bound (chapter
   §RLHF)?
3. **Approval timeouts.** Give each approval a response-time target with a
   fallback of decline, queue, or escalate (chapter §Decision Boundaries).
4. **A twitchy threshold.** Set `demote_error_rate=0.05` and count the demotions
   of agents whose true error rate is 2% or less.
5. **Demoting on a single severity-2 incident.** In week 9 the refund issuer paid
   one refund twice. Predict what would change if one severity-2 incident were
   enough to demote, then check with
   `print_season(run_season(policy=ControllerPolicy(sev2_demote_count=1)))`.
   Would you sign that policy?
   <details>
   <summary>Figures to compare with</summary>

   The refund issuer drops to Level 1 at the week-9 review and ends there instead
   of at Level 2. The ledger gains an entry (L-0009, so the resume becomes
   L-0010). Approvals rise from 9,754 to 10,169 (415 more) and escaped errors fall
   from 155 to 147 (8 fewer). Audits stay at 1,280.

   </details>
6. **A sharper checker.** Flag a sentence that states the wrong current level for
   an agent.

## Key Points

- Over the loop, people change *authority*, not individual decisions. The weekly
  review costs audits, not approvals.
- A policy, like an agent, earns more power from observed evidence: silent and
  noisy policies both need work before they block.
- 59 audits with no error bound the error rate below 5% at 95% confidence. A
  budget that cannot reach that number is oversight without capability.
- Promote slowly, with a person; demote and stop at once, automatically. Missing
  or unreadable evidence is a reason to step down, never to carry on.
- A gap between the promote and demote thresholds, plus a minimum stay at each
  level, keeps an agent from flapping up and down.
- The stop latches: only the board lifts it, once per incident review.
- Recording denied and declined attempts is what answers "who, by what authority,
  and why".
- An AI-drafted governance report is a set of claims. Check it against the record,
  and give the model no way to change what it reports on.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Classify monitor-mode policies | 10.5: progressive enforcement | We Do, Step 3 | `test_lab.py::TestGuided.test_rollout_decisions` |
| Size an audit sample | 10.5: sampling-based oversight | You Do, TODO 1 | `test_lab.py::TestTodo1AuditSampleSize` (all 4) |
| Controller with hysteresis and dwell | 10.5: graduated relaxation and rollback; 10.5: human-over-the-loop governance | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2NextLevel` (all 13); `TestTodo3Season` (all 6) |
| Authority and ledger | 10.5: governance traceability | You Do, TODO 3 | `test_lab.py::TestTodo3ApplyChange` (all 10); `TestTodo3Season.test_todo3_full_season` |
| Check an AI-drafted brief | 10.5: governance traceability | You Do, TODO 4; the live brief | `test_lab.py::TestTodo4CheckBrief` (all 8); `TestLive` (both) |

## Further reading

- Regulation (EU) 2024/1689 (the AI Act),
  [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj). For high-risk AI
  systems, Article 14(4)(e) asks that the people overseeing them be able to
  interrupt the system with a "stop" button or similar procedure, and Article
  26(2) asks deployers to give oversight to people with the competence, training,
  authority, and support to do it.
- J. A. Hanley and A. Lippman-Hand, "If Nothing Goes Wrong, Is Everything All
  Right? Interpreting Zero Numerators," *JAMA* 249(13):1743-1745, 1983,
  [doi:10.1001/jama.1983.03330370053031](https://doi.org/10.1001/jama.1983.03330370053031).
  What zero failures in `n` trials can and cannot show.
- European Data Protection Supervisor,
  [TechDispatch 2/2025: Human Oversight of Automated Decision-Making](https://www.edps.europa.eu/data-protection/our-work/publications/techdispatch/2025-09-23-techdispatch-22025-human-oversight-automated-making_en).
