---
title: "Build a Layered Response Renderer for an Agent's Answers, Errors, and Confidence"
chapter: "1.1A"
knowledge_items:
  - "1.1A: progressive disclosure with Essential, Expanded and Technical views, the ~7-item working-memory limit, and auto-expanding when a step errors"
  - "1.1A: confidence communication: band label and percentage that agree, the reason behind them, and a safer alternative when confidence is not high"
  - "1.1A: error communication by category (transient, user input, capability limit, policy violation) with plain-language messages by default and technical details on request"
  - "1.1A: context awareness: last three to five exchanges with timestamps, explicit references to earlier context, and a context-limit warning"
  - "1.1A: separating user-facing results from system-level details, including checking model-drafted summaries for leaked internals and unsupported figures"
prerequisites:
  - "Chapter 1.1A read first; no earlier lab required"
  - "Comfortable reading Python functions, strings, lists and dicts"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Write a confidence line whose band label and percentage agree, that states its reason, and that offers a safer option when confidence is not High"
  - "Render one agent turn as cumulative Essential, Expanded and Technical views that keep system details out of the first two, reference earlier context, and auto-expand after a failed or retried step"
  - "Turn a structured agent error into a category-specific message (transient, user input, capability limit, policy violation) that hides internals by default"
  - "Check a model-drafted Essential summary for leaked internals, invented or dropped figures and mismatched confidence, and fall back to the template when it fails"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.1A: Layered Response Renderer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.1A_layered_response_renderer/lab.ipynb)

> **Synthetic data only.** Every application, person, and system in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a confidence line whose label and percentage agree, that says why, and
   that offers a safer option when confidence is not High.
2. Show one agent answer as three layers (Essential, Expanded, Technical) that
   keep system details out of the first two, point to earlier questions, and
   open automatically when a step failed or needed a retry.
3. Turn a raw agent error into a message that fits its category (temporary
   problem, unclear request, something the agent can't do, or a policy block)
   and hides the internals unless someone asks.
4. Check a summary that a model wrote for leaked internals, invented or dropped
   figures and a muddled confidence statement, and show a safe template instead
   when the check fails.

## Scenario

You support the *Northbay Grants Copilot*, a fictional assistant that helps
county grants-office staff check small-business grant applications. Its first
release printed a full debug log under every answer and said "An error
occurred" for every failure. Within a month, staff stopped opening it, and
nobody filed a complaint.

Before the pilot restarts, you will build the layer that decides what a
reviewer sees by default, what opens on request, and how each kind of failure is
explained. Get it wrong and reviewers either drown in tool logs or trust a
confident summary that quotes a figure the agent made up.

You have one recorded session (`session_data.py`): seven questions about
application GA-2291 from Maple Street Bakery. Three were answered (T1, T2, T7)
and four failed in four different ways (T3 to T6).

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/1.1A_layered_response_renderer
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

One display rule belongs to this lab, not the chapter: confidence bands are
**High** at 80% or more, **Medium** from 60% to 79%, and **Low** below 60%.
Deciding *whether to act* on a confidence level (approval gates) is Lab 1.1B's
topic; this lab only decides how confidence is *shown*.

## We Do: what the v1.0 screen got wrong

Open `starter.py`. The functions at the top are provided; the We Do steps use
them. Run each step in the notebook, or in a Python shell started in the lab
folder (`from starter import *`, `from session_data import *`).

**Step 1: see the v1.0 screen.** Run `show_session()`, then
`print(dump_debug(SESSION["T2"]))`. Count the lines: 16, with the answer on the
last one. *Why this matters:* this is the chapter's "v1.0" debug dump. A person
can hold about seven items (plus or minus two) in working memory, so a reviewer
who has to read 16 lines to find one answer stops reading.

**Step 2: read the conversation strip.** Run
`print(context_strip(SESSION, ORDER, current="T7", context_used=27200, context_limit=32000))`.
It shows the last five exchanges with their times and warns that the context is
85% full. *Why this matters:* T1 and T2 have scrolled out of the strip, but T7's
answer builds on them. The answer itself must say what it builds on (you will
do that in TODO 2), and the warning tells the reviewer that older details may
soon drop out of the agent's memory.

**Step 3: ask a model for the summary two ways.** Run
`print(build_draft_prompt(SESSION["T7"], SESSION, scoped=False))` and look at
what the "naive" prompt sends: the whole turn record, tool names, timings, and
token counts included. Then compare
`print(draft_essential(llm, SESSION["T7"], SESSION, scoped=False))` with the same
call using `scoped=True`. Circle tool names, timings, token counts, and any
figure that is not in the facts. *Why this matters:* whatever you put in a prompt
can leak into the answer. Sending the model only the facts a reviewer should see
applies progressive disclosure to the model's *input*. Without a model, these
cells print two recorded drafts, labeled "Recorded example".

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
23 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1, `confidence_line(score, basis, alternative=None)`.** Raise
  `ValueError` if `score` is outside 0 to 1 or `basis` is blank. Round to a whole
  percent first (`pct = round(score * 100)`), then pick the band from
  `CONFIDENCE_BANDS`, so the label and the number always agree. Line 1 is
  `Confidence: {band} ({pct}%), based on {basis}`, with any trailing period
  removed from `basis`. When the band is not High, add line 2:
  `Safer option: {alternative}`, or
  `Safer option: Check the details before relying on this answer.` when there is
  no alternative. High never shows a safer option.
- **TODO 2a, `default_view(turn)`.** Return `"expanded"` if the turn failed or
  any step's status is `"retried"` or `"error"`; otherwise `"essential"`. Never
  `"technical"`.
- **TODO 2b, `render_view(turn, view, session)`.** Return the `"essential"`,
  `"expanded"`, or `"technical"` view (anything else raises `ValueError`). Views
  are cumulative: each deeper view is the previous view, a blank line, then its
  own block. Use the line formats below.
- **TODO 3, `error_card(err, attempt=1, max_attempts=MAX_ATTEMPTS)`.** Classify
  the error, write its card, and return an `ErrorCard`. Classify in this order,
  so a policy block is never retried even if the service also returned 503:
  1. a non-empty `policy_id` means `policy_violation`;
  2. a non-empty `unsupported` means `capability_limit`;
  3. two or more `candidates`, or a non-empty `missing_field`, means
     `user_input`;
  4. `retryable` is `True`, or `http_status` is 408, 429, 500, 502, 503 or 504,
     means `transient`;
  5. anything else raises
     `ValueError("unclassified error: the tool must emit a category signal")`.

  `card.essential` is the bold title, the category's lines, then an `Actions:`
  line built from `card.actions`. It never contains the error's `code`,
  `exception`, `tool`, `timestamp`, `http_status`, or `policy_id`; those belong
  in `card.technical = technical_block(err)`. `card.auto_retry` is true only for
  a transient error with `attempt < max_attempts`.
- **TODO 4, `check_essential(text, turn)`.** Check a drafted Essential summary of
  an answered turn and return the problems in this order (`[]` means safe).
  Raise `ValueError` for a failed turn.
  1. `too long: {n} words > 70` when `len(text.split())` is over
     `MAX_ESSENTIAL_WORDS`.
  2. `technical leak: {match}` for each distinct, lowercased match of any
     `TECH_PATTERNS` pattern (case-insensitive).
  3. `confidence mismatch: expected {band} ({pct}%)` unless the text contains
     the band word (as a whole word, any case) and the literal `{pct}%`.
  4. `unsupported number: {n}` for each distinct number in the text (use
     `numbers_in`) that is not among the turn's facts: its question, headline,
     caveat, basis, alternative, the percentage, and each referenced turn's
     question and time.
  5. `missing headline figure: {n}` for each number in the headline that the
     text leaves out.

Then run `compare_drafts(llm)` (provided). It asks the model for naive and
scoped drafts of T1, T2 and T7, runs each through your guard, and prints one row
per draft: word count, number of violations, the first violation, whether the
model's text or the template is shown, and whether what is shown passes the
guard.

**Line formats for `render_view`.**

- *Essential, answered turn*, in this order, skipping lines that don't apply:
  `**Answer:** {headline}`; the `confidence_line(...)` output (one or two
  lines); `Note: {caveat}`; `Builds on: ` followed by each referenced turn as
  `"{question}" ({time})`, joined with `"; "`; `Actions: ` followed by each action
  in square brackets, joined with spaces.
- *Essential, failed turn:* `error_card(turn.error, turn.attempt).essential`.
- *Expanded block:* the heading `**How I got this:**` (answered) or
  `**What I tried:**` (failed); numbered step labels (`1. Pulled the budget
  worksheet`), adding ` (needed a retry)` to a retried step and
  ` (did not complete)` to a step that errored; then, if the turn has evidence,
  `**Evidence:**` and one `- {item}` line each.
- *Technical block:* `**Technical details:**`; for a failed turn, the lines of
  `technical_block(turn.error)`; one `tool_line(step)` per step; then
  `- Tokens: {tokens_in} in / {tokens_out} out`.

T1's Essential view must come out exactly as:

```text
**Answer:** Application GA-2291 (Maple Street Bakery) is complete and waiting for budget review.
Confidence: High (93%), based on all 6 required documents on file
Actions: [Show Details] [Ask Follow-up]
```

**Error card wording.** Each card starts with its bold title and ends with the
`Actions:` line.

| Category | Title | Lines | Actions |
|---|---|---|---|
| Transient, `attempt < max_attempts` | Temporary Issue | `I couldn't {user_action} because a service is busy right now. This is usually temporary.` then `Automatically retrying... attempt {attempt+1} of {max_attempts}.` | Cancel, Skip This Step |
| Transient, out of attempts | Temporary Issue | the same first line, then `Expected fix: about {eta_minutes} minutes.` (or `Expected fix: not known yet.`), `What you can do: try again later or skip this step.`, `What we're doing: checking the service and logging the problem for support.` | Try Again, Check Status |
| User input, several candidates | Need More Information | `I found {n} matches for "{query}". Which one did you mean?` then `1. {candidate}`, `2. ...` | 1, 2, ... (one per candidate) |
| User input, missing field | Need More Information | `I need the {missing_field} to {user_action}. {hint}` | Add {missing_field} |
| Capability limit | Outside My Capabilities | `I can't handle {unsupported}.`, `I can help with: {capabilities, comma-separated}.`, `Suggested: {suggestion}` | OK, Ask Something Else |
| Policy violation | Request Blocked | `I can't {user_action} without: {requires, comma-separated}.`, `Why: {policy_reason}` | Request Approval, Learn More |

A user-input card never uses the words error, invalid, failed, or wrong: the
reviewer did nothing wrong by being ambiguous. A policy card never offers Try
Again.

### Hint Ladder

**Hint 1 (Gentle):** Every fact has one home: the layer whose reader needs it.
Before you write a line, ask who it serves: the reviewer deciding now, the
reviewer checking why, or the developer debugging. Then ask whether you would
still trust the line if a model had written it.

**Hint 2 (Moderate):**
- TODO 1: round to a whole percent *before* you pick the band.
- TODO 2: build a list of lines for each view. Make the deeper view the
  shallower view plus a block.
- TODO 3: test the signals in the stated order. Only `technical_block` may touch
  `code`, `exception`, `tool`, `timestamp`, or `http_status`.
- TODO 4: run `numbers_in()` on the draft and on the facts, then compare the two
  sets both ways.

**Hint 3 (Strong):**
- TODO 1: `pct = round(score * 100)`, then
  `band = next(name for floor, name in CONFIDENCE_BANDS if pct >= floor)`
  (the provided `band_of(pct)` does exactly this).
- TODO 2: start with
  `ess = [f"**Answer:** {turn.headline}", *confidence_line(...).split("\n")]`,
  then append the Note, Builds on, and Actions lines when they apply.
  `exp = "\n".join(ess) + "\n\n" + "\n".join(details)` and
  `tech = exp + "\n\n" + "\n".join(["**Technical details:**", *pre, *map(tool_line, turn.steps), tokens])`,
  where `pre` is `technical_block(turn.error).split("\n")` for a failed turn.
- TODO 3: `if err.get("policy_id"): category = "policy_violation"`, then
  `elif err.get("unsupported"): ...`, and so on;
  `auto_retry = category == "transient" and attempt < max_attempts`.
- TODO 4: `facts = set(numbers_in(" ".join(sources)))`;
  `extra = [n for n in dict.fromkeys(numbers_in(text)) if n not in facts]`;
  `missing = [n for n in dict.fromkeys(numbers_in(turn.headline)) if n not in set(numbers_in(text))]`.
  For the leak rule, loop over the patterns and use `re.finditer(p, text, re.IGNORECASE)`.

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
      27 Layer 1 tests print `ok` (4 guided, 4 for TODO 1, 6 for TODO 2, 6 for
      TODO 3, 7 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too: scoped drafts for T7
      and for T2 each pass your guard in at least 2 of 3 runs, and every text the
      guard shows for 3 naive T2 drafts passes `check_essential`. This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] `compare_drafts(llm)` prints six rows with no `TODO` message and `PASS` in
      every Guard column, and `labkit.report()` shows 30 calls or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution's `report(llm)`, which prints three tables: view sizes, error
handling, and model drafts through the guard. Read them and answer:

1. How many lines did v1.0 show for T2, and how many lines does a reviewer see
   first now? Which turns open more than the Essential view by default?
2. Which failure does the copilot retry on its own, and which must it never
   retry?
3. In the drafts table, how many rows show `template`, and do naive or scoped
   prompts account for more of them? What does that tell you about showing
   model-written text to users without a check?

<details>
<summary>Answers</summary>

1. v1.0 printed 16 lines for T2, answer last. Now the reviewer's answer block is
   6 lines. T2 opens the Expanded view by default (13 lines) because its budget
   step needed a retry, and T3 to T6 open Expanded because they failed. No turn
   opens the Technical view by default.
2. Only T3, the temporary service problem, is retried automatically. T6 is a
   records-policy block: retrying it would look like working around a rule, so
   the card offers Request Approval instead.
3. Read the counts from your run. Naive prompts usually fail more often (leaked
   tool names and timings, reformatted confidence, too many words). Every Guard
   column still says PASS, because a draft that fails the check is replaced by
   the template: reviewers only see text that meets the contract.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the two tables your run printed: "Here are two tables from
a lab on agent UI design. As my advisor, which default-view rule and which retry
rule would you adopt for a grants-review copilot, and what one usage metric would
reveal silent abandonment?"

## Independent challenge (optional, no solution provided)

1. **Repair round.** When the guard fails, re-prompt once with the violations.
   Over 6 calls, compare how many repaired drafts pass with how many fall back to
   the template.
2. **Counterfactual answer.** Add a T8, "Is GA-3310 eligible?" (it isn't), whose
   Expanded view lists what would have to change for it to qualify (chapter
   §Principle 2).
3. **Session persistence.** Save `ORDER` and `SESSION` to JSON, and on reload
   print "Welcome back" with `[Resume Session] [Start Fresh]` (chapter
   §Principle 5).
4. **Feature attribution.** Show T2's confidence as weighted factors in its
   Expanded view (chapter §Principle 2).

Confidence gates and accessibility are covered in Lab 1.1B.

## Key Points

- Transparency means *discoverable*, not *everything at once*: a short default
  view, reasoning and evidence on request, tool calls, timings and tokens for
  specialists.
- A failed or retried step opens the Expanded view automatically, never the
  Technical one.
- A confidence number needs a matching label, a reason, and a safer option when
  it is not High.
- Each error category has its own pattern: temporary problems retry with visible
  progress, unclear requests get a clear question, capability limits name an
  alternative, and policy blocks show the approval path and are never retried.
  Raw exceptions stay in the Technical view.
- When earlier messages have scrolled away, the answer says what it builds on.
- A model-written summary is a draft: code checks it for leaked internals and
  invented or dropped figures, with a checked template as the fallback.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Confidence line with agreeing band, reason, and safer option | 1.1A: confidence communication | You Do, TODO 1 | `test_lab.py::TestTodo1ConfidenceLine` (all 4) |
| Cumulative three-view rendering with context references and auto-expand | 1.1A: progressive disclosure; 1.1A: context awareness | We Do, Steps 1 and 2; You Do, TODO 2 | `test_lab.py::TestTodo2Views` (all 6); `TestGuided.test_context_strip_last_five_and_warning` |
| Category-specific error messages that hide internals | 1.1A: error communication by category | You Do, TODO 3 | `test_lab.py::TestTodo3ErrorCards` (all 6) |
| Guard model drafts and fall back to the template | 1.1A: separating user-facing results from system-level details | We Do, Step 3; You Do, TODO 4; `compare_drafts` | `test_lab.py::TestTodo4Guard` (all 7); `TestLive` (all 3) |

## Further reading

- George A. Miller, "The Magical Number Seven, Plus or Minus Two," *Psychological
  Review* 63(2), 1956, [doi:10.1037/h0043158](https://doi.org/10.1037/h0043158).
  The working-memory limit the chapter cites.
- Saleema Amershi et al., "Guidelines for Human-AI Interaction," CHI 2019,
  [doi:10.1145/3290605.3300233](https://doi.org/10.1145/3290605.3300233).
- Nielsen Norman Group, "Progressive Disclosure,"
  <https://www.nngroup.com/articles/progressive-disclosure/>.
