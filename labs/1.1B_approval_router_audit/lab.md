---
title: "Build an Approval Router for Agent Actions and Audit Its Approval Cards for Accessibility"
chapter: "1.1B"
knowledge_items:
  - "1.1B: control-pattern selection (notification, approval, monitoring) from risk magnitude, confidence level, and reversibility"
  - "1.1B: confidence gate (automate at 85% routine or 95% important, approval below, detailed review below 65%) combined with a risk-based gate (scored risk factors; approval at 5, monitoring at 8)"
  - "1.1B: approval-fatigue mitigation with batched review by sampling and clearly communicated time-based defaults"
  - "1.1B: WCAG checks of agent-generated approval UI: text alternatives, color not the only signal, 4.5:1 contrast, live regions for streaming status, and the limits of automated accessibility testing"
prerequisites:
  - "Chapter 1.1B read first (1.1A helpful, not required)"
  - "Able to read short Python functions, dataclasses and if-statements; reading basic HTML tags is enough"
  - "A Google account for Colab, or Python 3.10+ locally; no API key needed"
learning_objectives:
  - "Route each agent action to notify, approve, detailed review or monitor by combining a confidence gate, a risk gate and a reversibility rule, and record the reasons"
  - "Cut reviewer decisions by batching similar low-stakes approvals with sampling, and attach a time-based default only where a missed review can be undone"
  - "Write automated WCAG checks that flag missing or uninformative chart alt text, color-only status badges, and streaming regions without a polite live region in agent-generated approval cards"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.1B: Approval Router and Accessible Approval Cards

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.1B_approval_router_audit/lab.ipynb)

> **Synthetic data only.** The utility, its accounts, and every figure in this lab
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Decide, for each action an agent proposes, whether it runs with a notice,
   waits for approval, waits for a detailed review, or runs under live
   monitoring, and record why.
2. Shrink a review queue by batching similar low-stakes requests with sampling,
   and let something proceed on silence only where a mistake can be undone.
3. Write automated accessibility checks for the approval cards an agent writes,
   and know what those checks cannot tell you.

## Scenario

You support operations at the Port Alder Water Authority, a fictional public
utility whose operations agent proposes 30 actions a day, from account notes and
late-fee waivers to a data purge, an outage text blast, and a $186,000 billing
re-run. Today one rule decides what runs unattended ("auto-run above 85%
confidence"), and reviewers have started clicking "approve" on everything
because the queue never empties. Your job is to route each action to the right
level of human control, shrink the review queue without hiding risky work, and
make sure the approval cards the agent writes work for a reviewer who is
colorblind or uses a screen reader.

The levels of control, from least to most severe:

| Pattern | What the person does |
|---|---|
| `notify` | Hears about it after it ran, and can undo it. |
| `approve` | Says yes or no before it runs. |
| `approve_detailed` | Examines the evidence before saying yes or no, because the agent is unsure. |
| `monitor` | Approves the start, then watches it run with Pause and Stop. |

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and the repo-local `labkit` helper. Nothing is installed and no
model is needed. The Colab machine is temporary, so download your `starter.py`
when you finish.

**Locally:** Python 3.10+, with nothing to install.

```bash
cd labs/1.1B_approval_router_audit
python3 starter.py     # prints the We Do steps and shows unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The data is in `queue_data.py` and `cards/`, and the
provided code is in `lab_support.py` and `lab_report.py`.

Four rules in this lab are **lab assumptions**, not statements from the chapter:

- An action is *important* (automation threshold 95% instead of 85%) when its
  risk score is 3 or more. The chapter gives both thresholds without defining
  "important".
- Batching and time-based defaults apply only to *low-stakes* items: a plain
  `approve`, reversible, with a risk score of 0.
- A status shown only by a colored emoji counts as color-only.
- The attributes `data-status`, `data-kind="chart"`, `data-agent-stream` and
  `data-default` mark what each part of a card is. Real checkers infer this from
  roles and page structure, and often cannot.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`).

**Step 1: read the queue.** Run `starter.show_queue()`. It prints the 30 actions
as 9 grouped rows. *Why this matters:* confidence, amount, reach, reversibility,
external calls and deletion are everything the gates will see. Which rows would
you not let run on their own?

**Step 2: try each gate alone.** Run `starter.compare_gates()`. A flat
confidence gate (the old 85% rule) gives `notify 13 · approve 14 ·
approve_detailed 3` and lets A26 to A30 run unattended. The risk score alone gives
`notify 26 · approve 3 · monitor 1` and lets 18 actions through (A09 to A26).
The combined line says `TODO 1` until you write it. *Why this matters:* the
gates answer different questions (how sure is the agent, how bad is a mistake),
and neither asks whether the action can be undone. Check the points too: an
external call (+3) or more than 500 recipients (+4) does not reach the approval
score of 5 on its own, although comments in the chapter's risk-gate code say each
one needs approval.

**Step 3: check the chapter's colors.** Run `starter.check_chapter_colors()`.
WCAG asks for a contrast ratio of at least 4.5:1 for normal text.

| Text on background | CSS comment in the chapter | Measured | Result |
|---|---|---|---|
| `#212121` on white | 16:1 | 16.10:1 | PASS |
| `#2E7D32` on white | 4.5:1 | 5.13:1 | PASS |
| `#F57C00` on white | 4.5:1 | 2.70:1 | FAIL |
| `#E65100` on `#FFF3E0` | 4.52:1 | 3.46:1 | FAIL |

*Why this matters:* compute contrast, do not trust a label. The same function
powers one of the provided rules.

**Step 4: run two finished rules on the agent's cards.** Run
`starter.audit_cards(rules=[starter.rule_contrast, starter.rule_timing_default])`.
You get one contrast FAIL (2.70:1) on the A30 card and one timing-default FAIL on
the batch card: "Expires in 2 hours." never says what happens next, and there is
no Extend button. *Why this matters:* open `rule_contrast` and
`rule_timing_default` in `lab_support.py`. Every rule has this shape: elements in,
findings out. The timing rule is a simplified stand-in for WCAG 2.2.1, which also
asks for a warning before time runs out or a way to adjust or turn off the limit.

**Checkpoint:** `python3 test_lab.py` shows the six `TestGuided` tests passing and
23 tests reported as `ERROR` with `NotImplementedError: TODO n`. The errors are
your worklist.

## You Do (Independent)

### Task

Implement the five functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `confidence_gate`, `risk_gate` and
`POLICY` (the thresholds) are provided.

**TODO 1: `route(action, policy=POLICY) -> Route`**

1. Raise `ValueError` if `action.confidence` is not between 0 and 1.
2. Call `risk_gate(action, policy)` for the score and factors. If the score is 3
   or more the action is important and the automation threshold is 0.95;
   otherwise it is 0.85.
3. Call `confidence_gate(confidence, threshold, 0.65)`.
4. Build `reasons` in this order, keeping only those that apply:
   `moderate_confidence` (the gate said `approve`) or `low_confidence` (it said
   `approve_detailed`); `risk_monitor` (score 8 or more) or `risk_approval`
   (score 5 to 7); `irreversible`.
5. `low_confidence` asks for `approve_detailed`, `risk_monitor` asks for
   `monitor`, and every other reason asks for `approve`. The pattern is the most
   severe one under `SEVERITY`, or `notify` when there are no reasons.

Return `Route(action_id, pattern, reasons, risk_score, risk_factors,
auto_threshold)`.

**TODO 2: `plan_reviews(actions, routes, *, batch_min=5, sample_size=3,
default_hours=2) -> list[ReviewTask]`**

1. Raise `ValueError` if the two lists differ in length, or in `action_id` at any
   position.
2. Skip `notify` routes.
3. An item is low-stakes if its pattern is `approve`, the action is reversible,
   and its risk score is 0.
4. Group low-stakes items by `kind`. A group of `batch_min` or more becomes one
   `batch` task with sorted `action_ids`, and `sample_ids` set to the first
   `sample_size` of them.
5. Every other item becomes a `single` task with `sample_ids=[]`.
6. `default` is `proceed_after_{default_hours}h` for low-stakes tasks and `hold`
   for all others.
7. Sort by `(-SEVERITY[pattern], default != "hold", action_ids[0])`, so at equal
   severity the held tasks come first.

A task is `ReviewTask(kind, pattern, action_ids, sample_ids, default)`.

**TODOs 3 to 5: three accessibility rules.** Each takes `list[El]` (an element
has `tag`, `attrs`, `text` and `line`) and returns a list of
`Finding(rule, sc, kind, line, message)`, where `kind` is `"fail"` or
`"advisory"` and the message is yours to write.

| TODO | Function (rule id, success criterion) | Report |
|---|---|---|
| 3 | `rule_img_alt` (`img-alt`, `1.1.1`) | An `img` with no `alt` attribute: fail. An `img` with `data-kind="chart"` whose `alt` contains no digit: advisory. `alt=""` on any other image marks it decorative and passes. |
| 4 | `rule_use_of_color` (`use-of-color`, `1.4.1`) | An element with `data-status` whose text does not contain that value, ignoring case: fail. A red-circle emoji with no word fails, because such circles differ only by color. |
| 5 | `rule_status_live` (`status-live`, `4.1.3`) | An element with `data-agent-stream`: `aria-live="polite"` passes, and so does `role="status"` or `role="log"` with no `aria-live`. `aria-live="assertive"`: advisory, with the word assertive in the message. Anything else, including `aria-live="off"`: fail. |

Then run `starter.report()`.

**Optional, ungraded: let a model write a card.** `starter.try_model_card(llm)`
asks a model for the A28 approval card without mentioning accessibility, audits
it with your rules, and sends any findings back for one fix (at most 2 calls).
The notebook has a cell for it. Locally, from the lab folder:

```bash
pip install -r ../_kit/requirements.txt
PYTHONPATH=../_kit python3 -c "import labkit, starter; starter.try_model_card(labkit.connect(call_budget=5))"
```

You need a backend from `labs/_kit/README.md`. Read the chart's alt text in the
result: a model pushed to add a figure may add one that nothing supports.

### Hint Ladder

**Hint 1 (Gentle):** Each gate answers a different question: how sure is the
agent, how bad is a mistake, can it be undone? A person steps in if any one says
so. A reviewer shortcut is safe only where a missed review can be repaired. For
the HTML rules, ask what a screen-reader user or a colorblind reviewer actually
receives from each element.

**Hint 2 (Moderate):**
- TODO 1: run the risk gate first, because its score picks the threshold. Then
  use `max(patterns, key=SEVERITY.get)`.
- TODO 2: mark each item low-stakes or not, group with a `dict` keyed by `kind`,
  and sort with a tuple key.
- TODOs 3 to 5: filter with `el.tag == "img"` or `"data-status" in el.attrs`,
  compare lowercased strings, and use `any(c.isdigit() for c in alt)`.

**Hint 3 (Strong):**
- TODO 1: `score, factors = risk_gate(action, policy)`;
  `threshold = 0.95 if score >= 3 else 0.85`;
  `gate = confidence_gate(action.confidence, threshold, 0.65)`; start with an
  empty list of (reason, pattern) pairs. Add one for the gate result, one for the
  score, and one for `not action.reversible`, in that order. Then take
  `max((p for _, p in pairs), key=SEVERITY.get, default="notify")`.
- TODO 2: low-stakes ids go into `groups.setdefault(kind, [])`; every other
  non-notify item becomes a held single right away. Then each group of
  `batch_min` or more becomes one batch, and smaller groups become defaulted
  singles. Sort last.
- Rules: for example
  `Finding("img-alt", "1.1.1", "fail", el.line, "image has no alt attribute")`.
  In TODO 5, read `live = el.attrs.get("aria-live", "").lower()` and handle
  `assertive`, then `polite`, then the empty string.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 29 tests` and `OK`, with no edits to
      `test_lab.py`.
- [ ] `python3 starter.py` prints these four lines, and no `TODO` anywhere:
      `notify 8 · approve 18 · approve_detailed 3 · monitor 1` (on the combined
      policy line);
      `22 items → 13 decisions (5 with a 2-hour default, 8 on hold)`;
      `v1 cards: 8 findings (6 FAIL, 2 ADVISORY)`;
      `rendered cards: 13, findings: 0, PASS`.

This lab has no live-model tests. `python3 test_lab.py --live` runs the same
offline tests and says so. Failing tests are named after their TODO:
`test_todo1_*` checks TODO 1, and so on. The two `TestTodo5AuditIntegration`
tests need TODOs 3, 4 and 5 together.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last part runs the
reference solution's `report()`. Read it and answer:

1. How many actions would "auto-run above 85%" execute with no human, despite a
   risk factor or being irreversible?
2. How many reviewer decisions does the plan save, and what may proceed after 2
   hours of silence?
3. Which problems on the agent's first cards block a colorblind or screen-reader
   reviewer, and which findings need a person's judgment?

<details>
<summary>Answers</summary>

1. Five, A26 to A30, including the record purge, the $12,500 credit, and the
   $186,000 billing re-run.
2. 22 become 13 (41% fewer). Only the 10 small fee waivers (one sampled batch)
   and the 4 appointment moves may proceed.
3. Two color-only badges, a progress area with no live region, a logo with no alt
   text, 2.70:1 text, and an unexplained expiry. The two advisories (a chart alt
   with no figure and an assertive stream) need human judgment.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, filling in the two printed lines: "Our agent's approval policy routes 30
daily actions as follows (counts and review-load line pasted below). As my
advisor, what one risk does this policy still carry, and what should we monitor
in the first month?"

## Independent challenge (optional, no solution provided)

1. **Smart thresholds.** Write `adapt_auto_limit(history, limit=1000)`: if at
   least 95% of requests under the limit were approved, raise it ($1,000, then
   $1,200, then $1,500); if at least 40% were rejected, lower it; never exceed
   $10,000. Test it on seeded synthetic history.
2. **Sentence-boundary announcer.** Port the chapter's streaming announcer to
   Python and count the announcements for 40 recorded chunks.
3. **Markdown audit.** Audit Markdown cards for `![](chart.png)` and emoji-only
   status.
4. **Monitoring status line.** From a simulated progress log, write a status line
   for A30 that a reviewer can judge "normal" or "needs attention" in 5 seconds.

## Key Points

- Confidence and risk are separate gates. The stricter one wins, and an
  irreversible action never runs on notification alone.
- Recorded reasons make each escalation auditable and fill the card's "why you
  are seeing this" line.
- Batching with sampling and time-based defaults belong only where a missed
  review can be undone. Here they cut 22 decisions to 13 without touching risky,
  low-confidence, or irreversible work.
- A colored dot or emoji is still color-only. Status needs a word.
- Compute contrast instead of trusting labels: `#F57C00` on white is 2.70:1, and
  `#E65100` on `#FFF3E0` is 3.46:1.
- Automated rules catch missing alt text, low contrast, and missing live regions.
  They cannot judge whether alt text is true or test keyboard flow and visible
  focus, so keyboard-only and screen-reader passes remain necessary.
- This lab targets WCAG 2.1 Level AA, as the chapter does. Revised Section 508
  incorporates WCAG 2.0 Level AA, which does not include 4.1.3 (Status Messages).

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Route actions by combined gates, with reasons | 1.1B: control-pattern selection; 1.1B: confidence gate combined with a risk-based gate | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1Route` (all 6); the combined policy line of `report()` |
| Batch low-stakes approvals; defaults only where a miss can be undone | 1.1B: approval-fatigue mitigation | You Do, TODO 2 | `test_lab.py::TestTodo2PlanReviews` (all 6); the review-load line of `report()` |
| Write WCAG checks for agent-generated cards | 1.1B: WCAG checks of agent-generated approval UI | We Do, Steps 3 and 4; You Do, TODOs 3 to 5 | `test_lab.py::TestTodo3ImgAlt`, `TestTodo4UseOfColor`, `TestTodo5StatusLive` (3 each), `TestTodo5AuditIntegration` (2) |

## Further reading

- W3C, [Web Content Accessibility Guidelines (WCAG) 2.1](https://www.w3.org/TR/WCAG21/).
- W3C, [Understanding Success Criterion 4.1.3: Status Messages](https://www.w3.org/WAI/WCAG21/Understanding/status-messages.html).
- W3C, [Understanding Success Criterion 2.2.1: Timing Adjustable](https://www.w3.org/WAI/WCAG21/Understanding/timing-adjustable.html).
- WebAIM, [Contrast Checker](https://webaim.org/resources/contrastchecker/).
- U.S. Access Board, [Information and Communication Technology (Section 508) standards](https://www.access-board.gov/ict/).
