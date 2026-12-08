---
title: "Build a Proactive Alert Policy That Knows When to Interrupt, When to Batch, and When to Stay Quiet"
chapter: "10.2"
knowledge_items:
  - "10.2: push-based monitoring with trigger rules over event streams (threshold, schedule, repeat-contact context, and document events) and threshold calibration against alert fatigue"
  - "10.2: temporal intelligence: interrupt versus batch into a digest, quiet hours, deferral to natural break points, and stale alerts that miss their opportunity window"
  - "10.2: alert-fatigue controls: consolidating overlapping alerts with dedup windows, per-user interruption budgets, and measuring interrupts per user-day and interrupt precision"
  - "10.2: implicit-feedback acceptance metrics for proactive suggestions (acted versus ignored, per-rule ignore rate) as data-flywheel signals"
  - "10.2: granular consent and opt-out for proactive behaviors, audit trails of data access, and explainable proactive messages (trigger, data used, next step, opt-out)"
prerequisites:
  - "Chapter 10.2 read first; Lab 10.1 helpful, not required"
  - "Comfortable reading Python functions, dicts, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is needed only for the message-drafting cell and Layer 2"
learning_objectives:
  - "Implement a dedup window that consolidates repeated and overlapping alerts per user and topic while letting escalations through"
  - "Implement a notification policy that chooses interrupt, defer, digest, or suppress from staleness, opt-outs, data-scope consent, urgency, recent engagement, quiet hours, calendar busy blocks, and a daily interruption budget"
  - "Measure a proactive policy by interrupts per user-day, interrupt precision, on-time recall, acceptance, per-rule ignore rate, and consent violations, and compare it with push-all and digest-only baselines"
  - "Validate model-drafted proactive messages for required facts, a stated reason, an opt-out instruction, length, alarm words, and unfilled placeholders"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 10.2: Proactive Alert Policy

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/10.2_proactive_alert_policy/lab.ipynb)

> **Synthetic data only.** Every office, case, person, and system in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Fold repeated and overlapping alerts into one, while letting a problem that
   gets worse through.
2. Decide for each alert whether to interrupt now, wait for a break, put it in a
   digest, or stay quiet, and say why.
3. Measure a policy: how often it interrupts, how often that was worth it, what
   it missed, what people ignored, and whether it respected their choices. Then
   compare it with "send everything" and "batch everything".
4. Check a model-written alert before it reaches anyone: the facts, the reason,
   the way to opt out, the length, and the tone.

## Scenario

You run the operations desk at the Eastside office of *CaseBridge*, a fictional
benefits case-management system. Its new proactive assistant watches the office
feed (intake queue, payment gateway, applicant contacts, uploads, decision
deadlines) and pings three caseworkers and a duty lead. In the pilot it sent the
lead 31 pings in one day, interrupted a caseworker during a hearing, and still
let an applicant's third call go unanswered past the callback window. You will
build the policy that decides who gets interrupted, what waits for a digest, and
what stays quiet, and prove on one replayed week that it is better.

`week_data.py` generates the week from fixed rules, so everyone gets the same
numbers. The dedup window, budget, and digest times are lab choices, not chapter
values.

## Setup

**In Colab (recommended):** click the badge above and run the first cell.
`labkit.doctor()` should report `colab_ai` (free, no key). The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. Everything except the message-drafting cell
and Layer 2 runs with the standard library and the repository's `labs/_kit`, so
there is nothing to install to start. For a model backend, install the
requirement and see `labs/_kit/README.md`.

```bash
cd labs/10.2_proactive_alert_policy
python3 starter.py     # walks through the first We Do steps, then lists TODOs
python3 test_lab.py    # run the self-check now, before changing anything
pip install -r requirements.txt   # only needed to call a model
```

| File | What it is |
|---|---|
| `starter.py` | yours to edit: four TODOs |
| `casefeed.py` | provided: rules, context, replay harness, reports, messages |
| `week_data.py` | provided: the synthetic week |
| `solution.py` | the reference answer |
| `test_lab.py`, `fixtures/` | the self-check; the draft messages in `fixtures/` are hand-written placeholders, not model output |

**Lab choices** (change them and see what happens):

- Repeats are folded for 240 minutes per user and topic. A repeated *critical*
  alert is folded for 60 minutes only, then it pages again.
- Each person gets at most 2 interrupts a day (critical alerts are never held
  back, but they count). A limit of 2 binds exactly once in the replayed week, so
  you see the control work and see what it costs, and it stays well under the
  point (the 4th interrupt of a day) after which the simulated users stop
  responding.
- Digests go out at 10:30 and 15:00.
- Someone who opened a case in the last 60 minutes is already on it.

**How the simulated users behave.** They act on the first delivery of an alert
that really needs action, and they ignore repeats, false alarms, and any
interrupt after the 4th of the day. This is a simplification, not a model of real
people. Whether an alert "really needs action" is written into the synthetic data
(`actionable`, `issue`); your policy never reads those two fields.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: meet the feed.** Run `feed_summary()`. It reports 286 events (240 ops
samples, 29 contacts, 10 uploads, 5 daily ticks, 2 case views), the four people
with their shifts, data scopes and muted rules, and 56 candidate alerts: R1 12,
R2 14, R3 10, R4 10, R5a 6, R5b 4. *Why this matters:* four kinds of trigger turn
raw streams into candidates: a threshold (R1, R5a, R5b), a schedule (R2),
context (R3, the "third call about the same case"), and an event (R4). A
candidate is not yet an alert. Some contact events also carry a free-text
`note`, including one that says "do not alert anyone". No rule, policy step, or
prompt reads it.

**Step 2: calibrate a threshold.** Run
`calibrate_r1([0.01, 0.05, 0.10, 0.20, 0.30, 0.40])`.

| R1 threshold above baseline | Fires | True | Precision | Surges caught (of 2) |
|---|---|---|---|---|
| 1% | 115 | 12 | 0.104 | 2 |
| 5% | 33 | 12 | 0.364 | 2 |
| 10% | 12 | 12 | 1.000 | 2 |
| 20% | 12 | 12 | 1.000 | 2 |
| 30% | 11 | 11 | 1.000 | 2 |
| 40% | 4 | 4 | 1.000 | 1 |

*Why this matters:* the chapter warns about alerting on "every 1% variance". At
1% the lead hears 115 times about 2 real surges. At 40% the Thursday surge is
missed entirely. The rest of the lab uses 20%.

**Step 3: two naive policies.** Run `show(replay(push_all, r1_pct=0.01))`, then
`show(replay(digest_all))`. Sending everything at the 1% threshold makes 159
interrupts, 7.95 per user-day, with 31 on one person's worst day (the lead,
Wednesday). Batching everything makes no interrupts, and 22 alerts expire before
any digest, including every payment alert from the outage. *Why this matters:*
these are the two failure modes. `interrupt_load()` in `casefeed.py` is the
worked example of a metric; you will write the others.

**Step 4: consent and audit.** Run

```python
ctx = Context()
ctx.busy_until("cw1", T(1, 13, 20))   # 2310, which is Tue 14:30
ctx.audit                             # one entry: (2240, "cw1", "calendar")
ctx.busy_until("cw2", T(2, 10, 45))   # raises ConsentError
```

*Why this matters:* consent is enforced where the data lives, not left to each
caller's good intentions, and every access leaves a trail. cw2 never shared a
calendar, so the assistant cannot know about the Wednesday hearing.

**Checkpoint:** `python3 test_lab.py` shows the ten `TestGuided*` tests passing,
37 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one live
test skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four pieces marked TODO in `starter.py`, keeping their names and
signatures. A candidate is a dict with the keys `t`, `rule`, `user`, `group`,
`case`, `expires`, `urgency`, `mandatory`, `actionable`, `issue`, `evidence`.
Time is in minutes since Monday 00:00.

An alerting system must fail safe. Three things hold in every part below: a
critical alert is never held back by quiet hours, the budget, or a model; a
candidate whose urgency cannot be read still reaches a person or a digest; and
every alert that is held back is recorded with its reason. A broken sensor
reading (missing, or not a finite number) becomes a candidate with urgency
`None`, so you will meet that case.

**TODO 1: `Deduper.admit(c) -> bool`.** Return `True` to pass the candidate on to
the policy, `False` if it is a repeat. The *reference* is the last **admitted**
candidate with the same `self.key(c)`; keep it in `self.last[key]`. Admit when:

- there is no reference, or
- the reference is at least `self.window_for(c, reference)` minutes old, or
- `c` has a higher `rank_of` than the reference (an escalation).

Rejected candidates never replace the reference. `key` normally returns the user
and topic; `window_for` returns 240 minutes, or 60 for a critical repeating a
critical. Both also keep unreadable items apart, so they can never hide a real
alert. The harness calls `release(c)` when an admitted item ends up reaching
nobody, so that it does not hide the next one.

**TODO 2: `decide(c, user, now, ctx) -> Decision`.** `user` is the profile dict
and `Decision(action, reason, until=None)` is provided. **The first rule that
matches wins.**

| # | Condition | Action | Reason |
|---|---|---|---|
| 0 | `not known_urgency(c)` | return `route_unknown(c, user, now, ctx)` | |
| 1 | `c["expires"] <= now` | `SUPPRESS` | `stale` |
| 2 | the user muted the rule and it is not `mandatory` | `SUPPRESS` | `opted_out` |
| 3 | urgency is `critical` | `INTERRUPT` | `critical` |
| 4 | `ctx.viewed_recently(...)` for this user and case | `SUPPRESS` | `engaged` |
| 5 | not `ctx.on_shift(...)` | `DIGEST` | `quiet_hours` |
| 6 | urgency `low` or `normal`, and it expires after `ctx.next_digest(now)` | `DIGEST` | `batched` |
| 7 | the user granted the `calendar` scope and `ctx.busy_until(...)` returns an end | `DEFER`, with `until` set to that end | `busy` |
| 8 | `ctx.interrupts_today(...)` has reached `MAX_INTERRUPTS_PER_DAY` | `DIGEST` | `budget` |
| 9 | otherwise | `INTERRUPT` | `ok` |

Never call `busy_until` for a user without the calendar scope.

Two consequences of this order are worth knowing. An alert that is already out of
date, or a muted rule that is not mandatory, is suppressed even when critical, so
every rule that can be critical must be mandatory (a test checks that). And the
chapter says to *defer* for a user who is already engaged; here the case is
already open, so the policy records it and stays quiet.

**TODO 3: `score(log, truth, users=USERS, n_users=4, n_days=5) -> dict`.** Start
from `interrupt_load(log, n_users, n_days)` (keys `interrupts`, `per_user_day`,
`max_user_day`), then add:

- `precision`: INTERRUPT entries with `useful` divided by all INTERRUPT entries.
- `recall`: of the issues that are actionable **and** consented in `truth`, the
  share that was delivered.
- `acceptance`: deliveries with `response == "acted"` divided by all deliveries
  (a delivery is an `INTERRUPT` or a `DIGEST` entry).
- `ignore_rate`: for each rule with at least one delivery, ignored divided by
  delivered, with the rules in sorted order.
- `consent_violations`: the number of deliveries of a non-mandatory rule that the
  user muted.

Round ratios to 3 places. A ratio with a zero denominator is `None`.

**TODO 4: `check_message(text, alert) -> list`.** Return the problems in this
order; an empty list means the message passes.

1. `["empty"]` on its own for blank text.
2. `length: N > 280` when the text is longer than `MAX_CHARS`.
3. `missing: <token>` for each token of `alert["must_include"]` that is absent
   (ignore case; treat any run of whitespace as one space).
4. `no_reason` unless one of `REASON_CUES` appears as a whole word or phrase.
5. Only for alerts that are not critical: `alarm: <word>` for each of
   `ALARM_WORDS` that appears as a whole word.
6. `placeholder: <char>` for the first square, curly, or angle bracket.

Then run `compare(starter)` for the four-policy table, and the notebook's
message cell, which drafts one real message. The model only words the message: if
it fails the check twice, or cannot be reached, the provided `compose()` sends a
fixed template instead. "Sending" appends to a list in memory.

### Hint Ladder

**Hint 1 (Gentle):** Every rule here protects one scarce thing: the user's
attention, the user's consent, or the alert's window of usefulness. For each
check, ask which one it protects and what goes wrong if it runs later in the
order.

**Hint 2 (Moderate):**

- TODO 1: a dict keyed by `self.key(c)` that holds the last admitted candidate.
- TODO 2: the order is the specification; only the busy check touches the
  calendar.
- TODO 3: collect the wanted issues and the delivered issues as two sets.
- TODO 4: `_normalize` lowercases and collapses whitespace. A word-boundary
  regular expression, `\b` on both sides, matches whole words only.

**Hint 3 (Strong):**

- TODO 1: `prev = self.last.get(key)`, then admit if
  `prev is None or c["t"] - prev["t"] >= self.window_for(c, prev) or rank_of(c) > rank_of(prev)`;
  only then store `self.last[key] = c`.
- TODO 2: for rule 7, test `"calendar" in user["scopes"]` first, then
  `end = ctx.busy_until(c["user"], now)`, and if `end` is not `None` return
  `Decision("DEFER", "busy", end)`.
- TODO 3:
  `want = {i for i, v in truth.items() if v["actionable"] and v["consented"]}`
  and `recall = _ratio(len(want & {e["issue"] for e in delivered}), len(want))`.
- TODO 4: `re.search(rf"\b{word}\b", _normalize(text))` for cues and alarm words;
  the brackets form one character class, searched in the original text.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- `python3 test_lab.py` ends with `Ran 48 tests` and `OK (skipped=1)`: all 47
  Layer 1 tests print `ok` (10 guided, 8 for TODO 1, 15 for TODO 2, 6 for TODO 3,
  8 for TODO 4), with no edits to `test_lab.py`.
- `compare(starter)` prints these four rows:

  | Policy | Interrupts | Per user-day | Max | Precision | Recall | Acceptance | Consent viol. | Busy int. | REVIEW |
  |---|---|---|---|---|---|---|---|---|---|
  | naive: 1% threshold, push all | 159 | 7.95 | 31 | 0.164 | 1.000 | 0.132 | 3 | 10 | R1, R5a, R5b |
  | push all (20%) | 56 | 2.80 | 9 | 0.464 | 1.000 | 0.446 | 3 | 7 | R1, R5a, R5b |
  | digest only (20%) | 0 | 0.00 | 0 | n/a | 0.783 | 0.618 | 3 | 0 | none |
  | your policy | 11 | 0.55 | 2 | 0.818 | 0.957 | 0.733 | 0 | 1 | none |

- With `--live`, the `TestLive` test passes: at least 4 of 5 drafted messages
  pass your check after at most one repair, in at most 10 model calls. This
  counts whenever a model backend exists, which is always the case in Colab.
  Without a backend it is skipped.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. Some TODO 2 tests also replay events through your TODO 1.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution's comparison and prints the table above plus the share of
deliveries ignored for each rule. Read them and answer:

1. Which configuration would you deploy, and what does it cost the staff?
2. Which issue did that policy miss, and how would you fix it?
3. Under "push all", R1, R5a, and R5b pass the chapter's 65% "ignored" line.
   Would you retire those rules?

<details>
<summary>Answers</summary>

1. The "your policy" row (here, the reference solution): 11 interrupts in 20
   user-days (0.55 a day, about 13 minutes a day at the chapter's 23-minute
   figure), reaching 22 of the 23 consented actionable issues. "Push all" costs
   56 interrupts (2.8 a day, about 64 minutes), and the naive version 159 (7.95 a
   day, about 183 minutes).
2. The third contact on case C-107, Thursday 16:20, after cw1's shift: its
   4-hour window closed before Friday's digest. Route it to a colleague who is
   still on shift (cw3 works until 18:00) rather than dropping quiet hours.
3. No. Duplicates and fatigue cause those numbers; under "your policy" the same
   rules are ignored 0% of the time. The real signal is R2 at 54%: people
   ignore the same deadline reminder repeated the next day.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the table your run printed: "Here is a table comparing four
notification policies for a case-management assistant over one week. As my
operations advisor, which policy should we pilot, which metric would you watch
weekly, and what would you change first?"

## Independent challenge (optional, no solution provided)

1. Hand off-shift `high` items to a teammate who is on shift; re-measure recall
   and interrupt load.
2. Make the budget priority-aware: reserve one slot a day for `high` items.
3. Add a clarifying "ask" action for low-confidence R3 alerts (the contacts on
   C-112 were appointment confirmations).
4. Give R2 a 48-hour dedup window and re-measure its ignore rate.

## Key Points

- Most candidates should never become interruptions. Calibrate thresholds against
  labelled incidents: at 1% the queue rule fired 115 times for 2 surges.
- Consolidate by user and topic but let escalations through: Wednesday's payment
  outage raised nine candidates and paged the lead twice.
- Timing is correctness: batching everything lost callback windows, and pushing
  everything got only 45% of deliveries acted on.
- Consent is enforced at the data layer and has a visible cost (cw2 was
  interrupted during a hearing the assistant was not allowed to see).
- Read implicit feedback under the policy you ship: R1 is 83% ignored under
  "push all" and 0% under yours.
- A proactive message says why, what to do, by when, and how to opt out. A model
  may word it, but it never decides whether it is sent.
- Fail toward a person: unreadable severity, a repeated critical, and a failed
  draft must not turn into silence.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Dedup window with escalation | 10.2: alert-fatigue controls | You Do, TODO 1 | `test_lab.py::TestTodo1Dedup` (all 8), including `test_todo1_week_duplicates` |
| Notification policy | 10.2: temporal intelligence; 10.2: granular consent and opt-out | We Do, Steps 3 and 4; You Do, TODO 2 | `test_lab.py::TestTodo2Decide` (all 15), including `test_todo2_week_reason_counts` |
| Measure and compare policies | 10.2: push-based monitoring; 10.2: implicit-feedback metrics; 10.2: alert-fatigue controls | We Do, Steps 2 and 3; You Do, TODO 3; `compare` | `TestGuided.test_threshold_calibration`; `test_lab.py::TestTodo3Score` (all 6) |
| Validate drafted messages | 10.2: explainable proactive messages | You Do, TODO 4; the message cell | `test_lab.py::TestTodo4CheckMessage` (all 8); `TestLive.test_live_messages_pass_checks` |

## Further reading

- Lauren Bell et al., "How Notifications Affect Engagement With a Behavior Change
  App: Results From a Micro-Randomized Trial," *JMIR mHealth and uHealth* 11,
  2023, [doi:10.2196/38342](https://doi.org/10.2196/38342)
  ([PMC10337295](https://pmc.ncbi.nlm.nih.gov/articles/PMC10337295/)). The source
  of the chapter's 3.5-fold figure. It studied one alcohol-reduction app, and the
  lower effect it saw for already-engaged users was not statistically
  significant.
- Vectra AI,
  [2023 State of Threat Detection](https://www.vectra.ai/resources/2023-state-of-threat-detection).
  A vendor survey of security operations teams; the source of the 4,484 alerts a
  day, 67% not dealt with.
