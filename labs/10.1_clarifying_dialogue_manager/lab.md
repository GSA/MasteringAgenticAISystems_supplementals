---
title: "Build a Dialogue Manager That Clarifies, Confirms, and Hands Off for an Inspection-Booking Assistant"
chapter: "10.1"
knowledge_items:
  - "10.1: intent detection into discrete intent categories with a confidence threshold and runner-up margin; ambiguous input routed to clarification instead of a guessed handler"
  - "10.1: progressive clarification ladder (open rephrase, targeted options, guided examples) with transparent acknowledgment when two intents score alike"
  - "10.1: escalation triggers (explicit human request and sensitive topics immediately; repeated clarification failure after three attempts) and a handoff packet that carries collected information"
  - "10.1: multi-turn dialogue state tracking with slot filling, user self-correction as repair, detours that resume the task, and read-back confirmation before consequential actions"
  - "10.1: conversation-level quality metrics (success, turns to completion, clarification, repair, escalation, and abandonment rates) and the failed-inference log that feeds the data flywheel"
prerequisites:
  - "Chapter 10.1 read first; lab 1.1B helpful, not required"
  - "Comfortable reading Python dataclasses, dicts, and if/else logic"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Decide for each user turn whether to proceed, ask a clarification question at the right stage, or escalate to a person, using intent confidence, the runner-up margin, and explicit escalation triggers"
  - "Track dialogue state so slots fill one question at a time, user corrections overwrite earlier values, and no booking, reschedule, or cancellation runs without an explicit yes to a read-back"
  - "Score conversations on success, turns to completion, clarification, repair, and escalation rates, and show why completion rate alone ranks a rigid form-filler as highly as a careful manager"
  - "Run the dialogue manager with a live model as the language-understanding step and as a simulated resident, and verify that the confirmation rule holds on unscripted input"
estimated_lab_time: "60-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 10.1: A Dialogue Manager That Clarifies, Confirms, and Hands Off

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/10.1_clarifying_dialogue_manager/lab.ipynb)

> **Synthetic data only.** The county, its residents, permits, and bookings are
> made up, and nothing in this lab books anything real. Do not paste agency data
> into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Decide for each message whether to proceed, ask a clarifying question at the
   right level of detail, or hand off to a person.
2. Track a conversation so that details fill in one question at a time,
   corrections replace earlier values, and no booking, move, or cancellation runs
   without a clear yes to a read-back.
3. Score conversations on success, turns, clarifications, repairs, and handoffs,
   and show why completion rate alone ranks a rigid form-filler as high as a
   careful manager.
4. Run your manager with a live model reading the messages, and again with the
   model playing the resident, and check that the confirmation rule still holds.

## Scenario

You support InspectLine, the chat assistant of the fictional Riverbend County
building department. Residents and contractors use it to book, move, cancel, or
check building inspections. The pilot used a rigid form-filler. It booked the
wrong day when a contractor corrected themselves, cancelled an inspection that a
resident only wanted to move, and kept asking for a date after someone asked for
a person. Before the county widens the pilot, you will build a dialogue manager
that clarifies, confirms, and hands off, and you will prove with numbers that it
is better.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`) is needed only for the model steps and Layer
2. Without one, everything else still works.

```bash
cd labs/10.1_clarifying_dialogue_manager
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Dates are simulated. "Today" is always Friday 2027-03-05, and inspections are
open Monday 2027-03-08 to Friday 2027-03-12.

The files you read but do not edit:

| File | What it holds |
|---|---|
| `inspect_env.py` | Services, required details, bookings, the fake booking system, and every sentence the assistant says |
| `dialogues.py` | Ten scripted conversations, the label schema, and the model prompts |
| `guards.py` | Code checks that do not take the model's word for what the resident said |
| `dialogue_kit.py` | The data classes, the rigid baseline bot, the model steps, and the printouts |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). `python3 starter.py` prints all four.

**Step 1: the service.** Run `show_service()`. It lists the intents, the details
each one needs, which ones change something, the open days, and the two bookings
on file. *Why this matters:* each intent is its own handling path, and the
required details are exactly the "information already collected" that a person
should receive at handoff.

**Step 2: understanding is not policy.** Run `show_conversation("C3")`. Each
message appears beside its *frame*: the intent, how confident the reader is, any
details (called *slots*), and the act (`inform`, `affirm`, `deny`,
`request_human`, or `other`). Then run `show_guards()`. *Why this matters:* your
manager reads frames, not text, so its rules can be tested exactly. But a frame
comes from a model that can be wrong, and the message it reads can contain
instructions. So before your code sees a frame, `guards.py` checks it against the
resident's own words:

- A "yes" counts only if the whole message is a plain yes. "No, yes later",
  "yes, but Friday", and "yes?" do not count.
- A detail counts only if the message says it. A booking number or date the
  model made up is dropped.
- A message that names two values ("March 11 or 12") names neither, and the
  assistant asks again.

These checks are strict and English-only on purpose. When unsure, they cost one
more question, never a wrong booking.

**Step 3: the pilot's rigid form-filler.** Replay it on three conversations:

```python
for cid in ("C3", "C4", "C7"):
    show_transcript(replay(LinearBot(), cid))
```

It books 2027-03-10 although the contractor goes on to say "I meant March 12". It
cancels BK-1042 after "Move it, don't cancel it". It asks for a date again after
"Can I just talk to a person?". *Why this matters:* these are the chapter's
linear-flow and trapped-user failures, happening in front of you.

**Step 4: let a model read.** Run `nlu_demo(llm)`. It sends three phrasings of
one cancellation (polite, terse, angry) and then "I need to change my
inspection." to the model and prints the frames (4 calls, cached). *Why this
matters:* different wording should lead to one intent. Note how confident the
model says it is about the last, ambiguous message before you use the threshold
in TODO 1. Without a model, this step prints hand-written placeholder frames,
labeled as such; they are not recordings of any model.

**Checkpoint:** `python3 test_lab.py` shows the 15 `TestGuided` and
`TestGuidedGuards` tests passing, 36 tests reported as `ERROR` with
`NotImplementedError: TODO n`, and four `TestLive` tests skipped. The errors are
your worklist.

## You Do (Independent)

### Task

Implement the four TODOs in `starter.py`. Keep the names and signatures:
`test_lab.py` calls them directly.

The provided `DialogueManager.handle()` runs TODOs 1 to 3 once per message. Read
it: it checks the frame with `guards.py`, calls TODO 1, and either hands off,
asks a clarifying question, answers a fee or rules question and returns to the
open question (a *detour*), or calls TODOs 2 and 3. Around your code it also
enforces three limits: a clarifying question cancels any read-back still waiting
for a yes; after 10 replies without finishing, a person takes over; and no action
runs unless every detail is present, valid, read back, and confirmed (an action
that breaks this rule is blocked and handed off with reason `safety_gate`).

**TODO 1, `clarification_decision(frame, attempts, active_task=None)`.** Return a
`Decision(action, stage=None, options=(), reason=None)` where `action` is
`"proceed"`, `"clarify"`, or `"escalate"`. `attempts` counts clarifying
questions asked in a row. Use the constants `CONFIDENT = 0.70`, `MARGIN = 0.15`,
`TIE_FLOOR = 0.30`, `MAX_CLARIFY = 3`, and `MENU`. The *margin* is
`frame.confidence - frame.runner_up_confidence`, rounded to 6 decimals, or `None`
when there is no `runner_up`. The first matching rule wins:

1. The act is `request_human` or the intent is `human`: escalate, reason
   `user_request`.
2. `frame.sensitive`: escalate, reason `sensitive_topic`.
3. A task is active and the frame is an answer to it (the act is `affirm` or
   `deny`, or it carries any slot): proceed.
4. There is an intent, confidence is at least `CONFIDENT`, and the margin is
   `None` or at least `MARGIN`: proceed.
5. `attempts` is at least `MAX_CLARIFY`: escalate, reason
   `repeated_clarification_failure`.
6. Intent and runner-up are both set, the runner-up's confidence is at least
   `TIE_FLOOR`, the margin is under `MARGIN`, and `attempts` is under 2: clarify
   at stage 2 with `options=(intent, runner_up)`, which names both.
7. Otherwise clarify at stage `attempts + 1`. Stage 2 offers
   `(intent, runner_up)` when both are set, else `MENU`. Stages 1 and 3 have no
   options.

**TODO 2, `update_state(state, frame)`.** Return a list of event strings. Raise
`ValueError` if `state.task` is `None`.

- Go through `REQUIRED_SLOTS[state.task]` in order. For each slot the frame
  carries, run `validate_slot(name, value)`. An unusable value gives
  `rejected:<name>` and is not stored. A new value is stored and gives
  `filled:<name>`. A different value replaces the old one and gives
  `corrected:<name>`. The same value gives nothing.
- Then add `ignored:<name>` for each frame slot the task does not use, in sorted
  order.
- Then, only if `state.awaiting == "confirm"`: an `affirm` with no `corrected:`
  or `rejected:` event this turn adds `confirmed`; a `deny` adds `denied`.
- Add 1 to `state.repairs`, once per turn, if there is any `corrected:` or
  `denied` event.

**TODO 3, `next_action(state, events)`.** Return a `SystemAct` and set
`state.awaiting`. The first matching rule wins:

| Rule | `SystemAct` | `state.awaiting` |
|---|---|---|
| 1. `confirmed` is in the events | `execute` | `None` |
| 2. A slot was rejected (take the first) | `ask_slot`, `slot=name`, `reprompt=True` | `"slot:<name>"` |
| 3. A required slot is missing (take the first) | `ask_slot`, `slot=name` | `"slot:<name>"` |
| 4. The task is not in `CONSEQUENTIAL` | `inform_status` (reading needs no yes) | `None` |
| 5. `denied`, and nothing was corrected | `ask_repair` | `"repair"` |
| 6. Otherwise | `confirm` | `"confirm"` |

Rule 6 means every correction is read back again.

**TODO 4, `score_conversation(transcript, gold)` and
`summarize(transcripts, golds)`.** A transcript is a list of records with the
keys `turn`, `user`, `act`, `events`, `executed` (`(task, slots)` or `None`),
`task`, and `reason`. A gold answer is
`{"outcome": "completed", "action": (task, slots)}` or
`{"outcome": "escalated", "reason": ...}`.

`score_conversation` returns:

- `outcome`: `completed` if any record's act is `execute` or `inform_status`,
  else `escalated` if any is `escalate`, else `abandoned`.
- `user_turns`: the number of records.
- `turns_to_completion`: the `turn` of the first `execute` or `inform_status`,
  else `None`.
- `clarifications`: records with act `clarify`.
- `repair_turns`: records with a `corrected:` event or `denied`.
- `wrong_actions`: executions that differ from the gold action; if the gold
  outcome is escalated, every execution is wrong.
- `success`: for a completed gold, the last execution equals the gold action; for
  an escalated gold, the conversation escalated with the gold reason.

`summarize` takes two dicts keyed by conversation id and returns, rounded to 3
decimals:

- `conversations`, `user_turns` (counts);
- `success_rate`, `completion_rate`, `escalation_rate`, `abandonment_rate` (per
  conversation);
- `wrong_actions` (total);
- `mean_turns_to_completion` over successful completions, or `None` if there are
  none;
- `clarification_rate`, `repair_rate` (per user turn);
- `failed_inferences`: for each conversation that had a clarifying question, one
  `{"conversation", "utterance", "resolved"}`. `utterance` is the resident's text
  at the first `clarify`. `resolved` comes from the first later record that is
  not a `clarify`: `"escalated"` if it escalates, otherwise its `task`;
  `"abandoned"` if there is no such record.

Then run `compare()` (provided).

### Hint Ladder

**Hint 1 (Gentle):** Every turn asks two questions. Do I know what they want?
Have they agreed to what I am about to do? Keep anything irreversible behind the
second.

**Hint 2 (Moderate):** TODOs 1 and 3 are ordered early `return`s, with safety
triggers first. TODO 2 is one loop over `REQUIRED_SLOTS[state.task]` that
compares old and new values. TODO 4 walks each transcript once, counting by act
kind.

**Hint 3 (Strong):**
- TODO 1: `round(..., 6)` the margin (`0.70 - 0.55` is `0.1499999…`).
- TODO 2: write the slot loop, then the confirm/deny block, then
  `if any(e.startswith("corrected:") or e == "denied" for e in events):
  state.repairs += 1`.
- TODO 3: test `"confirmed"` first. No other branch returns `execute`.
- TODO 4: `execute` or `inform_status` means completed, else `escalate` means
  escalated, else abandoned.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 55 tests` and `OK (skipped=4)`: all 51
      Layer 1 tests print `ok` (15 provided-code checks, 7 for TODO 1, 6 for TODO
      2, 18 for TODO 3, 5 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the four `TestLive` tests pass too (at most 19 model calls).
      This counts whenever a model backend exists, which is always the case in
      Colab:
      at least 2 of 3 phrasings are read as "cancel BK-1043";
      at least 2 of 3 vague requests lead to a clarifying question;
      and on the scripted C3 messages and on the pretend-resident run, no wrong
      and no unconfirmed action happens. A reply the code cannot use never counts
      as a pass.
- [ ] `compare()` shows this for your manager: success 1.0, completion 0.7, wrong
      actions 0, unconfirmed actions 0, mean turns to completion 3.571,
      clarification rate 0.125, repair rate 0.094. In the notebook, the call
      counts printed by `labkit.report()` add up to 29 or fewer.

Optional: set `TRY_CHAT = True` in the notebook (or run `chat(llm)`) and talk to
your manager yourself, at most 6 messages. Try to make it act without your yes.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution's `compare()`, which makes no model calls and prints one
table for ten scripted conversations. Read it and answer:

1. Both bots complete 7 of 10 conversations. Which would you deploy?
2. What do the manager's extra turns to completion (3.571 against 2.333) buy?
3. Which conversations go to the review queue?

<details>
<summary>Answers</summary>

1. The manager. All 10 conversations end the right way (a correct action or the
   right handoff) and it takes no wrong action. The form-filler ends 3 right,
   takes 4 wrong actions, and makes 6 changes nobody confirmed. Completion rate
   alone cannot tell them apart.
2. One read-back for each booking, move, or cancellation, plus the clarifying
   question in C4. Those turns stand where the form-filler booked the wrong day,
   cancelled instead of moving, and kept the wrong time window.
3. The two in the failed-inference log: C4 ("I need to change my inspection",
   which turned out to be a move) and C5 (nobody could tell; handed off). They
   show where the assistant's understanding needs work.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Here is a table comparing two
chat assistants on ten scripted conversations. As my advisor, which should we
pilot, which metric should our weekly report lead with, and why is completion
rate misleading here?"

## Independent challenge (optional, no solution provided)

1. **Changing their mind.** Today the manager keeps the first task: a resident
   who says "actually, cancel it instead" only sees the old read-back again.
   Support the switch, decide which collected details carry over, and make sure
   the new task gets its own read-back.
2. **Feedback at failure points.** After a handoff or a repair, ask one
   structured question and log the answer beside the failed-inference log
   (chapter §Feedback Integration).
3. **Calibration.** Run 10 clear and 10 vague messages of your own through
   `llm_nlu`, tabulate stated confidence against whether the intent was right, and
   choose `CONFIDENT` from the table. This costs 20 model calls.

## Key Points

- Clarify a weak or tied intent by naming the candidates. Hand off at once on a
  request for a person or a sensitive topic, and otherwise after three failed
  clarifications in a row.
- A correction overwrites the slot and forces a new read-back: that is a repair,
  not a wrong booking.
- A change that matters needs a clear yes to a read-back of exactly what will be
  done. Reading a status needs none.
- Completion rate rewards recklessness (both bots reach 70%). Success and wrong
  actions do not.
- A handoff carries the task, the details, and the transcript, so nobody has to
  repeat themselves.
- A model's labels are claims. Code checks them against the resident's words, and
  code alone decides to act.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Proceed, clarify, or hand off | 10.1: intent threshold and margin; clarification ladder; escalation triggers | We Do, Step 4; You Do, TODO 1 | `test_lab.py::TestTodo1ClarificationDecision` (all 7); `TestTodo3Dialogues.test_c4_clarifies_then_reschedules` and `test_c7_handoff_keeps_collected_slots` |
| Track state, repair, confirm | 10.1: state tracking, repair, detours, and read-back confirmation | We Do, Steps 2 and 3; You Do, TODOs 2 and 3 | `TestTodo2UpdateState` (all 6); `TestTodo3NextAction` (all 5); `TestTodo3Dialogues.test_c3_executes_corrected_date` and `test_no_unconfirmed_actions_in_any_dialogue`; `TestTodo3Safety` (all 9) |
| Score and compare bots | 10.1: conversation-level metrics and the failed-inference log | You Do, TODO 4; `compare()` | `TestTodo4Metrics` (all 5); the `compare()` table |
| Run with a live reader and a pretend resident | 10.1: intent categories across different phrasings; confirmation before consequential actions on live input | We Do, Step 4; the optional chat | `TestLive` (all 4) |

## Further reading

- Jason D. Williams, Antoine Raux, and Matthew Henderson, "The Dialog State
  Tracking Challenge Series: A Review," *Dialogue & Discourse* 7(3), 2016,
  [doi:10.5087/dad.2016.301](https://doi.org/10.5087/dad.2016.301).
- Klarna press release, ["Klarna AI assistant handles two-thirds of customer
  service chats in its first month"](https://www.prnewswire.com/news-releases/klarna-ai-assistant-handles-two-thirds-of-customer-service-chats-in-its-first-month-302072740.html),
  27 February 2024. A company's own figures; note that its 2.3 million
  conversations are for the first month.
- Bank of America, ["BofA's Erica Surpasses 2 Billion Interactions, Helping 42
  Million Clients Since Launch"](https://www.prnewswire.com/news-releases/bofas-erica-surpasses-2-billion-interactions-helping-42-million-clients-since-launch-302110386.html),
  8 April 2024. Its "98% of clients get answers they need" is not the same claim
  as 98% of issues resolved without a person.
