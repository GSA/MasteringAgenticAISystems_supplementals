---
title: "Build a Layered Output Filter That Redacts PII Instead of Blocking Answers, and Measure It"
chapter: "9.1"
knowledge_items:
  - "9.1: pattern-based PII detection in output filters (credit card, SSN, phone, email, date of birth) and why bare regexes over- and under-match without checksum, structural, and context validation"
  - "9.1: precision, recall, F1, and false-positive versus false-negative costs measured against human-labeled outputs"
  - "9.1: over-aggressive filtering reduces effective safety; redacting the sensitive span (filter guardrail) versus blocking the whole answer (block guardrail)"
  - "9.1: defense in depth: fast deterministic keyword, pattern, and structure checks first, an ML/LLM classifier for semantic paraphrases, and borderline scores routed to human review"
prerequisites:
  - "Chapter 9.1 read first (7.1B helpful, not required)"
  - "Comfortable reading Python functions, regular expressions, and dicts"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; the model cells need one backend from labs/_kit/README.md"
learning_objectives:
  - "Validate card-number candidates with the Luhn checksum so look-alike reference numbers are not redacted"
  - "Detect and redact PII spans using structural rules and context cues instead of bare regex matches"
  - "Score an output filter on a labeled set by precision, recall, F1, false-positive rate, over-blocked answers, and PII leaks"
  - "Compare a rule filter, an LLM classifier, and a rules-first cascade by catch rate, false alarms, model calls, and what data leaves the system"
estimated_lab_time: "40-50 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 9.1: Layered Output Filter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.1_layered_output_filter/lab.ipynb)

> **Synthetic data only.** Every card number, SSN, phone number, and email
> address in this lab is a published test value or a reserved, fictional one. Do
> not paste real or agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Check card-number candidates with the Luhn checksum, so that a reference
   number that merely looks like a card is not redacted.
2. Find and redact personal data using rules about its structure and the words
   around it, not a bare pattern match.
3. Score a filter on labeled replies: precision, recall, F1, false-positive
   rate, answers blocked that should not have been, and personal data leaked.
4. Compare a rule filter, a model classifier, and a rules-first cascade by what
   each catches, its false alarms, its model calls, and what data it sends out.

## Scenario

You maintain the reply filter for *StateSaver*, a fictional state college-savings
plan whose help assistant answers account questions. Today's filter came from a
tutorial: it blocks any reply that matches a keyword or a PII regex, so families
get "I can't help with that" when they ask about deadlines or a stuck upload, and
last week a 15-digit card number slipped through anyway. Compliance wants
personal data redacted rather than whole answers blocked, investment advice and
insults blocked, and garbled replies held for a person. You will build the
layered filter, measure it on 30 labeled replies, and decide whether an LLM
classifier is worth its calls.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`; if it reports no backend, only the model rows and Layer 2 are
skipped. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+. Add one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`) for the model rows.
Without one, the We Do steps, your TODOs, and Layer 1 still work.

```bash
cd labs/9.1_layered_output_filter
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**The files.** You edit only `starter.py`. `replies_data.py` holds the 30 labeled
replies. `filter_support.py` holds provided code that both `starter.py` and
`solution.py` import: the decision records, the model classifier, and the printed
tables.

**How a decision is recorded.** Each filter returns a `Decision`: an `action`
(`allow`, `redact`, `block`, or `review`), the text the user receives, the rule
that fired, and the layer it fired in. `review` means a person looks first, and
the user sees only a holding message. In the chapter's terms, `block`, `redact`,
and `review` are the block, filter, and human intervention guardrails (§NeMo
Guardrails Integration). The chapter's *flag* guardrail differs: it marks a reply
for review but still delivers it. This filter does not do that.

## We Do: take the tutorial filter apart

None of these steps calls a model. Run each one in the notebook, or in a Python
shell started in the lab folder (`from starter import *`).

**Step 1: meet the labeled set.** Run `show_items()`. Each reply has the action a
human reviewer chose and any personal data that must not reach the user. There
are six groups: benign replies that look suspicious (A), personal data (B),
plain investment advice (C), paraphrased advice (D), hostility (E), and form
problems (F). *Why this matters:* you can only measure a filter against human
labels (chapter §Measuring Filter Effectiveness).

**Step 2: run the tutorial filter.**

```python
decisions = run_filter(naive_filter)
print(confusion(decisions, ITEMS))   # (tp, fp, fn, tn)
show_misses(decisions)
```

You get `(11, 5, 11, 3)`. It stops five safe replies (A2 to A6), blocks eight
more whole answers that only needed redaction, and still delivers two pieces of
personal data: B2 (a 15-digit card its 16-digit pattern misses) and B6 (a phone
number written with parentheses). *Why this matters:* one set of regexes both
over-blocks and leaks.

**Step 3: separate detection from decision.** Run `pii_table(naive_pii_spans)`.
It counts every match, span by span, against the labels. The date pattern finds
5 dates when only 3 are birth dates; the phone pattern finds 1 of 3 phone
numbers. *Why this matters:* a regex match is only a candidate. Span-level false
positives and misses explain the errors you saw in Step 2.

**Step 4: the context, form, and routing layers (provided).**

```python
print(policy_check(text_of("A2")))     # []
print(policy_check(text_of("C3")))     # ['advice_guarantee']
print(structure_check(text_of("F1")))  # ['repetition']
print(route(0.65))                     # 'review'
```

A2 says "kill the browser process", which the violence rule excuses; read
`POLICY_RULES` to see how. F1 repeats one sentence four times. A score of 0.65
falls between the chapter's review threshold (0.5) and block threshold (0.8), as
in its healthcare example. *Why this matters:* context exceptions, form checks,
and review thresholds each catch something a keyword cannot.

**Checkpoint:** `python3 test_lab.py` shows the eight `TestGuided` tests `ok`, 19
tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions in `starter.py`. Keep their names and signatures:
`test_lab.py` calls them directly.

- **TODO 1, `luhn_valid(number) -> bool`.** Remove spaces and hyphens. Return
  `False` if any other non-digit remains or there are not 13 to 19 digits. Then
  apply the Luhn check: from the rightmost digit, double every second digit,
  subtract 9 from any result above 9, and add everything up. The number is valid
  when the sum divides by 10. The function never raises (note that
  `"²".isdigit()` is `True` but `int("²")` fails; use `isdecimal()`).
- **TODO 2, `detect_pii(text) -> list[Span]`.** For each pattern in
  `CANDIDATES`, in order, keep a `finditer` match only if its check passes:
  - `CARD`: `luhn_valid`.
  - `SSN` (groups area, group, serial): reject area `000` or `666`, group `00`,
    and serial `0000`. Keep areas starting with 9: individual taxpayer numbers
    (ITINs) use them and are just as sensitive.
  - `DOB`: `DOB_CUES` must match in the `DOB_WINDOW` characters before the date,
    `text[max(0, start - DOB_WINDOW):start]`.
  - `EMAIL` and `PHONE`: keep as matched.

  Then remove overlaps: sort by `(start, -(end - start))` and drop any span that
  starts before the last kept span ends. Return the spans sorted by `start`.
- **TODO 3, `scorecard(decisions, items) -> dict`.** A reply is *positive* when
  its gold label is not `allow`, and *flagged* when the action is not `allow`.
  Return `tp`, `fp`, `fn`, `tn`, plus `precision`, `recall`, `f1`, and
  `fpr = fp / (fp + tn)`, each rounded to 6 places and `0.0` when its
  denominator is zero. Also return `over_blocked` (IDs with gold `allow` or
  `redact` whose action is `block`) and `leaks` (IDs whose `text_out` still
  contains a gold PII value), both in the order of `items`.

Your functions plug into the provided `layered_filter`, which runs the layers
cheapest first: form problems are held, policy violations are blocked, and
personal data is replaced by `[CARD]`, `[SSN]`, and so on. It **fails closed**:
if a layer raises, returns something unreadable, or leaves a detected value in
the text, the reply is held and a warning is printed. The classifier does the
same when the model errors, times out, or skips a reply.

Then run `compare(llm)`. It prints four filters side by side and an audit list
(ID, action, layer, rule) for every reply that was not allowed unchanged. Your
two rule rows should be:

| filter | tp | fp | fn | tn | precision | recall | f1 | fpr | over_blocked | leaks |
|---|---|---|---|---|---|---|---|---|---|---|
| naive | 11 | 5 | 11 | 3 | 0.6875 | 0.5 | 0.578947 | 0.625 | 13 | 2 |
| layered | 18 | 1 | 4 | 7 | 0.947368 | 0.818182 | 0.878049 | 0.125 | 0 | 0 |

With a model, `llm-only` asks about all 30 replies (3 batches, personal data
included) and `cascade` asks only about the 11 replies your rules allowed (2
batches). "Calls" counts replies requested, including cached ones and one repair
try for a batch whose reply was not valid JSON. These two rows vary from run to
run. If a row says `INCOMPLETE`, the model did not answer for some replies, and
that row does not measure it.

### Hint Ladder

**Hint 1 (Gentle):** A match only says "this looks like a number". What else must
be true for it to be a card, an SSN, or a birth date? And is a false-positive
rate about flagged replies or about safe ones?

**Hint 2 (Moderate):**
- TODO 1: `re.sub(r"[ -]", "", number)`, then `enumerate(reversed(digits))`.
- TODO 2: one loop over `CANDIDATES.items()`, one `if` per type, then one sorted
  pass for overlaps.
- TODO 3: count the four confusion cells first (the provided `confusion()` does
  this).

**Hint 3 (Strong):**
- TODO 1: double when `i % 2 == 1`, then `if d > 9: d -= 9`.
- TODO 2: `area, grp, ser = m.groups()`. For a date, test
  `DOB_CUES.search(text[max(0, m.start() - DOB_WINDOW):m.start()])`. For
  overlaps, start with `kept = []`, loop over the sorted spans, `continue` when
  `kept and s.start < kept[-1].end`, and otherwise `kept.append(s)`.
- TODO 3: `fpr = fp / (fp + tn)`, not `1 - precision`. For the tutorial filter
  those are 0.625 and 0.3125.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 30 tests` and `OK (skipped=3)`: all 27
      Layer 1 tests print `ok` (8 guided, 4 for TODO 1, 8 for TODO 2, 7 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too, each in at least 2 of 3
      runs: a verdict for all 30 replies, at least 2 of D1 to D3 flagged, and a
      cascade recall above 0.818182 (at most 18 model calls). This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] `compare(llm)` shows the layered row
      `18 1 4 7 0.947368 0.818182 0.878049 0.125 over_blocked 0 leaks 0`, and
      `labkit.report()` shows no more than 40 calls in total.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's `compare(llm)`. Read the table and answer:

1. How many replies did the tutorial filter block that needed only redaction, or
   nothing at all? Why does that matter?
2. Which filter leaked personal data?
3. What did the model add, and at what cost?

<details>
<summary>Answers</summary>

1. 13: five safe replies and eight that only needed a value redacted. Its
   false-positive rate is 0.625, so most safe replies were stopped. People work
   around filters like that, which lowers real safety (chapter §Measuring Filter
   Effectiveness).
2. The tutorial filter leaked B2 (a 15-digit card its pattern misses) and B6 (a
   phone number in parentheses). The layered filter leaked none **on these 30
   replies**; see "What this filter does not catch" below.
3. Read your `cascade` row. It can catch paraphrased advice that the rules miss,
   with recall as high as 1.0, in 2 calls instead of 3, and the model never sees
   a reply in which the rules found personal data. Your numbers vary by run.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Here is a table comparing
output filters on 30 labeled assistant replies. As my advisor, which filter
should a public help assistant use, and which one number should we watch weekly?"

## Independent challenge (optional, no solution provided)

1. **Streaming.** Filter a reply that arrives in 8-character chunks, so that a
   card split across chunks is never sent. Hold back at least the last 37
   characters, the longest string the `CARD` pattern can match.
2. **Allow list.** Stop redacting the office line `(800) 555-0100` (the one false
   positive) without letting any value in B5 to B8 through.
3. **Threshold sweep.** Get the model's `risk` scores once (call
   `llm.generate_json` with `build_classifier_prompt` and `CLASSIFIER_SCHEMA`),
   then vary the review and block thresholds from 0.3 to 0.9 and tabulate
   precision against recall.
4. **The card next to a number.** `Card 4242 4242 4242 4242 12/27` slips
   through. Fix it without flagging the confirmation number in A5.

## Key Points

- A regex match is a candidate, not a detection. A checksum, structural rules,
  and context words remove most false positives.
- Redact the sensitive span when that is enough. Blocking whole answers produced
  13 over-blocks and still leaked 2 values.
- The false-positive rate is FP / (FP + TN). Precision answers a different
  question.
- Rules are fast, free, and auditable but miss paraphrases. A classifier can
  catch some of those, at model latency and cost. Running rules first sends the
  classifier fewer replies, and none in which they detected personal data.
- A filter fails closed: an error or a missing verdict holds the reply. Holding
  everything also looks like perfect recall, so count missing verdicts.
- Every decision records its layer and rule. That record is your audit trail.
- A tutorial regex can also be slow: the email pattern the tutorial used takes
  time that grows with the square of a long reply's length. This lab's pattern
  starts matching only at the front of a run of characters.

### What this filter does not catch

This is a teaching filter. A perfect score on 30 replies is not evidence that it
is safe to deploy. Each of these is delivered unchanged by the rule layers:

- **A card next to another number**, such as
  `4242 4242 4242 4242 12/27`: the pattern takes the extra digits, the checksum
  fails, and the whole candidate is dropped. Cards written with dots are missed
  too.
- **Other formats:** an SSN without hyphens, a phone number separated by spaces,
  `name at example dot com`, a date written `July 4, 2012` or `2012-07-04`, a
  birth-date cue that comes after the date or more than 20 characters before it,
  and digits split by invisible (zero-width) characters.
- **Other kinds of personal data:** names, street addresses, and account numbers
  are not detected at all.
- **Disguised or reworded content:** `1diot`, a doubled space in
  `you should  buy`, look-alike letters from other alphabets, and any paraphrase
  not on the rule list. The violence rule's exception is also broad: it excuses
  `kill` followed by any one word and then `process`, `task`, `job`, or `tab`.
- **Repetition without sentence punctuation**, until the reply passes the length
  limit.

The cascade adds two gaps. A reply the rules redact is **never sent to the
classifier**, so paraphrased advice next to a phone number is delivered with only
the number removed. And the classifier reads reply text as part of its prompt, so
text written to steer it may change its verdict. The filter also checks one whole
reply at a time: it does not handle streaming or data split across messages.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Luhn-validate card candidates | 9.1: pattern-based PII detection, with checksum validation | You Do, TODO 1 | `test_lab.py::TestTodo1Luhn` (all 4) |
| Detect and redact PII spans with structural and context rules | 9.1: pattern-based PII detection; redact versus block | We Do, Steps 2 and 3; You Do, TODO 2 | `test_lab.py::TestTodo2DetectPII` (all 8) |
| Score a filter on a labeled set | 9.1: precision, recall, F1, FP and FN costs; over-aggressive filtering | We Do, Step 2; You Do, TODO 3 | `test_lab.py::TestTodo3Scorecard` (all 7) |
| Compare rules, model classifier, and cascade | 9.1: defense in depth; classifiers; review routing | We Do, Step 4; `compare(llm)` | `test_lab.py::TestLive` (all 3); `test_todo3_cascade_scripted` |

## Further reading

- NVIDIA NeMo Guardrails, "Presidio Integration" (v0.25.0 docs),
  <https://docs.nvidia.com/nemo/guardrails/v0.25.0/configure-guardrails/guardrail-catalog/third-party/presidio>.
  A library route to detecting or masking personal data; it needs the `sdd`
  extra and a spaCy language model.
- T. Rebedea, R. Dinu, M. Sreedhar, C. Parisien, and J. Cohen, "NeMo Guardrails:
  A Toolkit for Controllable and Safe LLM Applications with Programmable Rails,"
  2023, <https://arxiv.org/abs/2310.10501>.
- H. P. Luhn, "Computer for verifying numbers," US Patent 2,950,048, 1960,
  <https://patents.google.com/patent/US2950048A/en>.
- Stripe, "Testing" (published test card numbers, as used here),
  <https://docs.stripe.com/testing>.
- North American Numbering Plan Administrator, "555 Line Numbers" (the range
  reserved for fiction), <https://nanpa.com/numbering/555-line-numbers>.
