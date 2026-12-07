---
title: "Build a Trace Analyzer That Finds the First Faulty Step in a Refund Agent's Runs"
chapter: "3.6"
knowledge_items:
  - "3.6: hierarchical span structure (trace_id, span_id, parent_id) across workflow, agent, and tool instrumentation layers, following OpenTelemetry semantic conventions"
  - "3.6: causal ordering from parent-child span relationships over timestamps (clock skew across services)"
  - "3.6: expected errors (transient failures recovered by retry) versus unexpected errors (permanent or unrecovered)"
  - "3.6: forensic failure categories located at the first faulty step: parameter generation, response interpretation, state management, hallucination, self-contradiction, and unproductive loops"
  - "3.6: error propagation to dependent steps (Misconception 14) and trace-level metrics: grounding score and path efficiency"
prerequisites:
  - "Chapter 3.6 read first; Lab 1.2 (ReAct loop) helpful, not required"
  - "Comfortable reading Python functions, dicts, dataclasses, and JSON"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with labs/_kit installed (a model backend is needed only for We Do 4 and the live checks)"
learning_objectives:
  - "Reconstruct an agent run's execution tree from exported spans in causal order and flag clock-skewed spans"
  - "Classify error spans as expected (transient and recovered by a retry) or unexpected"
  - "Inspect an agent step against the evidence its trace recorded and name the failure category: parameter generation, response interpretation, state management, hallucination, or inconsistency"
  - "Diagnose a whole trace: find the first faulty step, the later steps it contaminated, unproductive loops, grounding score, and path efficiency"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 3.6: Trace Root-Cause Analyzer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.6_trace_root_cause_analyzer/lab.ipynb)

> **Synthetic data only.** TrailPass, its reservations, parks, and refunds are
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Rebuild an agent run's execution tree from exported spans, in causal order,
   and flag spans whose clocks disagree with their parents.
2. Tell an expected error (temporary, and fixed by a retry) from an unexpected
   one.
3. Check one agent step against what its trace had recorded by then, and name
   what went wrong: parameter generation, response interpretation, state
   management, hallucination, or inconsistency.
4. Diagnose a whole run: the first faulty step, the later steps built on it,
   unproductive loops, grounding score, and path efficiency.

## Scenario

You support *TrailPass*, a fictional state-park reservation service whose refund
assistant answers "where is my refund?" questions. It sometimes tells people a
refund was approved when none exists, and on-call staff get paged for every red
span. Using six recorded traces in OpenTelemetry shape, build the analyzer that
rebuilds each run, separates handled errors from real ones, and names the first
step that went wrong, so the team fixes causes, not symptoms.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. Only We Do 4 and the live checks need a
model backend (see `labs/_kit/README.md`); everything else runs offline.

```bash
cd labs/3.6_trace_root_cause_analyzer
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps and prints your triage table
python3 test_lab.py    # run the self-check now, before changing anything
```

**The files.** You edit `starter.py`. The rest is provided: `trace_tools.py`
(types, loaders, viewers, helpers), `data/traces/` (six recorded traces, built
by `trace_data.py`), `trailpass_env.py` (the fictional records and tools), and
`tiny_agent.py` with `tracing.py` (a small traced agent).

**Reading a span.** A *trace* is the record of one run. It is made of *spans*,
one per timed operation, and each span names the span that caused it
(`parent_id`). TrailPass records three layers: the **workflow** (the root span,
the whole request), the **agent** (one `invoke_agent` span per user turn, and one
`chat` span per model decision), and the **tools** (each `execute_tool` call and
its HTTP attempts). A decision and the tool call it asks for are siblings under
the same turn.

Each span is a dict. The names map to OpenTelemetry's JSON export format (OTLP)
like this:

| In this lab | In OTLP JSON |
|---|---|
| `trace_id`, `span_id`, `parent_id` | `traceId`, `spanId`, `parentSpanId` |
| `start_ms`, `end_ms` (milliseconds since the trace began) | `startTimeUnixNano`, `endTimeUnixNano` |
| `name`, `status`, `attributes`, `events` | the same names |

The shapes are simplified. In real OTLP, attributes are a list of key and value
pairs, status codes are numbers (2 means error), and successful spans are
usually left unset instead of marked `OK`.

Span attributes have traditionally been flat (a string, number, boolean, or a
list of those), and many tools still expect that, so this lab stores structured
values as JSON strings. Names that start with `gen_ai.` and `error.type` follow
the OpenTelemetry conventions. Names that start with `lab.` are this lab's own.
The newest generative AI conventions also define optional attributes for tool
arguments and results (`gen_ai.tool.call.arguments` and
`gen_ai.tool.call.result`) as structured values; this lab stores strings, so it
uses `lab.tool.arguments` and `lab.tool.result`. Real tool inputs and outputs
can hold personal data, so decide who may see them before you record them.

One attribute makes the analysis possible: `lab.claims`. The TrailPass agent was
built to list each fact it states, with the span it took the fact from. A trace
of an agent that does not do this can show *what ran*, but not *what the answer
was based on*.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). `python3 starter.py` runs all four.

**Step 1: read a raw export.** Print the first three spans:
`for span in load_trace("tp-ok-01")[:3]: print(span)`. You get `s03`, `s05`, and
`s06`. *Why this matters:* an exporter sends a span when it **ends**, so children
arrive before their parents. The order of a trace file is not the order of
execution.

**Step 2: see time order mislead you.** Run
`timeline(load_trace("tp-interp-02"))`, which sorts by `start_ms`. `s05` (an
`HTTP POST` on `payments-svc`) prints before `s04`, the tool span that made the
call. *Why this matters:* that service's clock runs 400 ms behind. A request
cannot start before whatever sent it, so trust `parent_id` for what caused what.
Siblings under one parent, such as the agent's own decisions, are timed by one
clock here, so their start times can still order them.

**Step 3: filter and highlight.** Run
`spans = load_trace("tp-ok-01")`, then `timeline(filter_spans(spans,
status="ERROR"))` and `timeline(filter_spans(spans,
name_contains="check_refund_status"))`. You see one timeout, and one tool call
that ended `OK`. *Why this matters:* filtering is how you get from thousands of
spans to the few you need. Is this red span a bug? TODO 2 decides.

**Step 4: instrument a live agent.** The notebook's setup cell has already made
`llm`. In a shell, run `import labkit` and
`llm = labkit.connect(call_budget=20, required=False)`. Then run
`import tiny_agent`, `live = tiny_agent.run(llm)`, `layer_counts(live)`, and
`save_trace(live)`, which writes `out/live_trace.json`. This takes 2 model calls
in a typical run (4 at most), and a typical run shows workflow 1, agent 3,
tool 3. With no backend, `llm` is `None`: skip this step (the notebook and
`starter.py` print `SKIP`). Then open `tiny_agent.py` and find the
`with tracer.span(...)` lines. *Why this matters:* the three layers let you pin
a fault on the workflow, on a decision, or on a tool.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests
passing, 21 tests reported as `ERROR` with `NotImplementedError: TODO n`, and
three `TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their signatures:
`test_lab.py` calls them directly. The types (`Tree`, `Step`, `Evidence`,
`Issue`, `Diagnosis`) and these helpers are provided in `trace_tools.py`:

- `steps(tree)`: the model decisions in causal order. Each `Step` has `index`
  (1, 2, ...), `turn`, `chat_span`, `claims` (a list of dicts), `action`
  (`{"tool", "args"}` or `None`), `final`, `asks_user_for` (a list of slot
  names), and for its tool call `tool_span`, `tool_name`, `tool_args`,
  `tool_result`, and `tool_error` (the `error.type`, or `None`).
- `user_context(tree, turn)`: all user messages (one string) and slots (a dict)
  up to that turn.
- `step_owner(tree)`: a dict from each tool span, and each span under it, to its
  step number.
- `same_value(a, b)` compares a claimed value with a recorded one;
  `canonical(x)` turns a value into one comparable string.
- `TRANSIENT = {"timeout", "rate_limited", "unavailable"}`.

**TODO 1, `build_tree(spans) -> Tree`.**

- Raise `TraceError` unless exactly one span has `parent_id` set to `None`.
- Leave out and report, in `problems`, in input order: spans from another
  `trace_id` (`"mixed_trace_id: <id>"`); repeated IDs, keeping the first
  (`"duplicate_span_id: <id>"`); and spans whose parent is absent
  (`"orphan: <id>"`). Their descendants cannot be reached, so they are not in
  the tree either.
- `root` is the root's `span_id`. `spans` maps each span ID in the tree to its
  span. `children` maps each span ID in the tree (leaves too) to its child IDs,
  sorted by `(start_ms, span_id)`. `order` is a pre-order walk from the root.
- `skew` lists, in `order`, every span that starts before its parent or ends
  after it.
- Do not change the input.

**TODO 2, `classify_errors(tree) -> dict[str, str]`.** Map each `ERROR` span to
`"expected"` if its `error.type` is in `TRANSIENT` **and** a later sibling with
the same name is `OK`. Otherwise map it to `"unexpected"`. Leave out `OK` spans.

**TODO 3, `inspect_step(step, ev) -> list[Issue]`.** Check one step against `ev`,
what was known before it. Run the checks in this order. Return
`Issue(category, step, span_id, detail)` objects with `step.index`,
`step.chat_span`, and a `detail` that names the slot, argument, or field.
Arguments are in `step.action["args"]`.

1. `state_management`: for each slot in `step.asks_user_for` that is already in
   `ev.user_slots`.
2. `parameter_generation`: for each action argument (sorted by key) whose key
   ends in `_id` and whose value appears neither in `ev.user_text` nor in
   `json.dumps` of any value in `ev.tool_results`.
3. For each claim (`field`, `value`, `source_span`):
   - `hallucination` if the source is `None`, is unknown, or its record lacks
     the field;
   - otherwise, if the value is not `same_value`, `response_interpretation` when
     the source is a tool output, or `inconsistency` when it is an earlier claim.

**TODO 4, `diagnose(tree) -> Diagnosis`.** For each step of `steps(tree)`, in
order:

1. Build `Evidence` from `user_context(tree, step.turn)` and the records of
   **earlier** steps, then call `inspect_step`.
2. Add a `loop` issue (at `chat_span`) if the same
   `(tool, canonical(args), canonical(result or error))` was seen before.
3. Add a `tool_error` issue (at the error span) for each unexpected error span
   that `step_owner` assigns to this step.
4. Record the step: its tool outcome as `{tool_span: result}`, or
   `{tool_span: {"error": type}}` if the tool failed, and its claims as
   `{chat_span: {field: value}}`.

Then fill in the `Diagnosis`:

- `first_fault`: the first issue, or `None`.
- `affected`: step numbers. Start a tainted set with the faulty step's chat and
  tool spans. A later step whose claims cite a tainted span is affected, and its
  spans join the set.
- `grounding`: `(claims - claim issues) / claims`, where claim issues are
  hallucination, response_interpretation, and inconsistency. `None` if the trace
  has no claims.
- `efficiency`: the root's `lab.optimal_steps` divided by the number of steps.
- `tokens`: the sum of the `gen_ai.usage.input_tokens` and
  `gen_ai.usage.output_tokens` attributes over the chat spans.
- `expected_errors` and `unexpected_errors`: counts from TODO 2.
- `outcome`: `"OK"`, or `"ERROR: <error.type>"` from the root span.
- `trace_id` from the root span, and `skew` from the tree.

Then run `print_triage(triage(load_all()))` (provided).

### Hint Ladder

**Hint 1 (Gentle):** The tree says what caused what, and the tool outputs say
what was true. A step is faulty when what it decided or claimed disagrees with
what it could have known at that moment.

**Hint 2 (Moderate):**
- TODO 1: index spans by ID, group them by `parent_id` with a
  `defaultdict(list)`, and walk the tree with a stack.
- TODO 2: `tree.children[parent]` already gives you the siblings in order.
- TODO 3: one loop per check.
- TODO 4: inspect each step first, then record it.

**Hint 3 (Strong):**
- TODO 1: `stack = [root]`, then `while stack:` do `sid = stack.pop()`,
  `order.append(sid)`, and `stack.extend(reversed(children[sid]))`.
- TODO 4: keep a `seen` set of loop keys, and count the claim issues
  (hallucination, response_interpretation, inconsistency). In `tp-param-03`, the
  parameter issue at `s03` comes before the tool error at `s04`, because a
  decision comes before its tool call.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 27 tests` and `OK (skipped=3)`: all
      24 Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 4 for TODO 2, 6 for
      TODO 3, 6 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too. This counts whenever a
      model backend exists, which is always the case in Colab.
- [ ] `print_triage(triage(load_all()))` prints no `TODO` and matches the table
      below.

<details>
<summary>Expected triage table (open after you have tried)</summary>

| Trace | Spans | Outcome | First fault | Affected | Issues | Exp. err | Unexp. err | Grounding | Efficiency | Tokens | Skew |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tp-ok-01 | 7 | OK | none | – | 0 | 1 | 0 | 100% | 100% | 870 | 0 |
| tp-interp-02 | 8 | OK | response_interpretation @ step 2 (s06) | 3 | 1 | 0 | 0 | 67% | 67% | 1530 | 1 |
| tp-param-03 | 7 | OK | parameter_generation @ step 1 (s03) | – | 2 | 0 | 1 | 100% | 67% | 1530 | 0 |
| tp-loop-04 | 12 | ERROR: max_steps | loop @ step 3 (s07) | – | 3 | 0 | 1 | n/a | 60% | 3300 | 0 |
| tp-state-05 | 11 | OK | state_management @ step 3 (s07) | – | 1 | 0 | 0 | 100% | 80% | 3300 | 0 |
| tp-halluc-06 | 7 | OK | hallucination @ step 3 (s07) | – | 2 | 0 | 0 | 33% | 100% | 1530 | 0 |

</details>

**What the live checks do.** The traced agent answers one refund question three
times (usually 6 model calls, at most 12), and your analyzer reads the traces:

- Every trace is well formed: no left-out or skewed spans, all three layers, and
  the injected timeout classified as expected when its retry worked.
- Your analyzer reports `response_interpretation` exactly when a claim disagrees
  with the tool output it cites. At least one claim must cite a tool output, or
  there is nothing to check and the test fails.
- At least 2 of the 3 runs answer that the refund is `issued`.

The last check, and the need for at least one citation, depend on the model. If
they fail, read the printed diagnoses first: they say what the model did. A very
small local model may not follow the format; try a larger one (`LABKIT_MODEL`).

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell near
the end runs the reference solution and prints the triage table, with no model
calls of its own. (Earlier cells that use the unfinished `starter.py` say `TODO`
or report errors; that is expected. If Run all stops at one of them, run the
Analyst path cell yourself.) Read the table and answer:

1. Which trace ends `OK` but misinformed the user, and at which step did that
   start?
2. Should the reservations team fix the tool error in `tp-param-03`?
3. `tp-ok-01` contains an error span. Should someone be paged?

<details>
<summary>Answers</summary>

1. `tp-interp-02`. Step 2 read `not_found` as "approved", and step 3 repeated it
   (the Affected column).
2. No. Their tool rightly rejected R-4417. The agent swapped two digits of
   R-4471 at step 1 (`parameter_generation`), so the fix belongs in the agent.
3. No. It is one timeout that a retry recovered: 1 expected error and 0
   unexpected.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table your run printed: "Here is a triage table of six
AI-agent traces. As my advisor, which two failure categories should we fix
first, and what alert rule would avoid paging on expected errors?"

## Independent challenge (optional, no solution provided)

1. **Comparative inspection.** Write `divergence(a, b)`: the first step where
   `tp-ok-01` and `tp-param-03` differ.
2. **Truncation watch.** Declare a context limit and flag chat spans whose input
   tokens exceed 80% of it (chapter Misconception 9).
3. **Checkable arithmetic.** Support claims such as
   `{"source_span": "calc", "expr": "64*0.75"}`, so that a correct derived
   figure like `tp-halluc-06`'s $48 counts as grounded and the invented $43 does
   not. Parse the expression with the `ast` module; never use `eval`.
4. **Standard tooling.** Re-emit one trace with the `opentelemetry-sdk` console
   exporter, or view it in a local Arize Phoenix. Install it in your own cell
   with an exact version pin, keep everything on your machine or the Colab VM,
   and use only the lab's synthetic data.

## Key Points

- Parent links, not clocks, say what caused what in a trace.
- A temporary error that a retry fixed is expected. Page only on unexpected
  errors.
- The root cause is the earliest faulty decision. A tool that rejects a mistyped
  ID is showing a symptom.
- A run can end `OK` with a wrong answer. Check claims against recorded tool
  outputs.
- Faults contaminate the steps built on them. Grounding can read 67% while the
  answer is wrong.
- A repeat is a loop only when the result did not change either; checking again
  for a new status is not one.
- These checks see only what the trace records. A fact that appears in the
  answer text but in no claim, or a wrong ID that happens to appear in an earlier
  output, gets past them.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Rebuild the tree and flag skew | 3.6: hierarchical span structure; causal ordering | We Do 1, 2, 4; TODO 1 | `test_lab.py::TestTodo1BuildTree`; `TestLive.test_live_trace_well_formed` |
| Classify errors | 3.6: expected versus unexpected errors | We Do 3; TODO 2 | `test_lab.py::TestTodo2ClassifyErrors`; `TestLive.test_live_trace_well_formed` |
| Inspect a step against its evidence | 3.6: forensic failure categories | TODO 3 | `test_lab.py::TestTodo3InspectStep`; `TestLive.test_live_interpretation_agrees` |
| Diagnose a whole trace | 3.6: failure categories; propagation and trace-level metrics | TODO 4; triage table | `test_lab.py::TestTodo4Diagnose`; Self-Check triage table |

## Further reading

- OpenTelemetry, "Traces" (concepts),
  <https://opentelemetry.io/docs/concepts/signals/traces/>.
- OpenTelemetry semantic conventions for generative AI, model spans (status:
  Development, so names may change),
  <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md>.
- OpenTelemetry semantic conventions for generative AI, tool execution spans,
  <https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md>.
