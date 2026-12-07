---
title: "Build a Checkpointed State Machine That Resumes a Permit-Intake Workflow Without Duplicate Records"
chapter: "1.5A"
knowledge_items:
  - "1.5A: explicit state schema (TypedDict-style fields and types) and state updates as pure functions that return new state (separation of state and logic)"
  - "1.5A: state machine with an explicit transition table (states, events, valid transitions, enumerable logic-tree paths) and a logged audit trail of every transition"
  - "1.5A: recovery from mid-workflow failure by checkpointing after each successful transition and resuming from the last one, versus restarting from scratch"
  - "1.5A: idempotent operations: a stable idempotency key that makes a retried write safe"
prerequisites:
  - "Chapter 1.5A read first (Chapter 1.2's ReAct and Plan-and-Execute help but are not required)"
  - "Comfortable reading Python functions, dicts, and exceptions"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Apply a node's update to workflow state as a pure, schema-checked function that rejects unknown fields and wrong types"
  - "Execute one explicit state transition from a transition table, rejecting invalid events and recording an audit entry"
  - "Checkpoint state after each successful transition and resume a failed run from the last checkpoint without repeating completed steps"
  - "Derive a stable idempotency key so that a retried write after an ambiguous timeout files no duplicate record"
estimated_lab_time: "40-50 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.5A: Checkpointed State Machine

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.5A_checkpointed_state_machine/lab.ipynb)

> **Synthetic data only.** Every application, business, and system in this lab is
> made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Apply a workflow step's changes to the state without editing the old state,
   and reject a misspelled field or a wrong type.
2. Move a workflow one step at a time using a table of allowed transitions, and
   record every move in an audit log.
3. Save progress after each step, and after a failure carry on from the last
   saved step instead of starting over.
4. Build an idempotency key so that retrying a write cannot file the same record
   twice.

## Scenario

You maintain *PermitDesk*, a fictional county service whose intake agent reads
uploaded permit applications, classifies them, extracts fields, validates them,
and files a record with the county records service. Last Tuesday the records
service timed out *after* saving a record, and the intake script restarted the
application from scratch: it re-classified it, re-extracted it, and filed a
second copy. The inspection team then scheduled two visits for one building.
Your job is to rebuild the intake engine so that a failure resumes from the last
completed step and a retried filing can never create a duplicate.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model (`google.colab.ai`, free,
no key). `labkit.doctor()` should report `colab_ai`. Only one optional,
ungraded cell uses the model. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** you need Python 3.10+ and nothing to install.

```bash
cd labs/1.5A_checkpointed_state_machine
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: four functions marked TODO |
| `permit_env.py` | The PermitDesk world: schema, transition table, six applications, workflow nodes, records service, checkpoint helpers. Read it; do not edit it |
| `permit_tools.py` | The demos and reports that run your engine |
| `solution.py` | Reference answer |

The graded parts use a rule-based classifier, so every run gives the same
numbers.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`). `python3 starter.py` prints all three.

**Step 1: read the machine.** Run `starter.show_machine()`. It prints the state
schema (8 typed fields), the 9-row transition table, and the 5 paths from
`INGESTING` to a terminal stage. Check that every path through `STORING` passes
through `VALIDATING` just before it, and that no path validates before it
extracts. *Why this matters:* the table is the logic tree written as data, so
every route can be listed and tested. The schema is also data:
`permit_env.py` declares a matching `TypedDict`, but Python does not check a
`TypedDict` while the program runs, so your engine has to.

**Step 2: run one node by hand.**

```python
nodes, counts = starter.make_nodes(starter.RecordsService())
event, update = nodes["INGESTING"](starter.new_state("P-104"))
print(event)
print(update)
```

*Why this matters:* a node returns an event and an update and never assigns to
the state, so you can test it alone, and the engine stays in control of what
changes.

**Step 3: watch restart-from-scratch fail.** Run
`result = starter.run_batch(starter, "restart")`. It processes all six
applications and ends with:

```text
classify calls 7 · node calls 30 · records 4 · duplicates 1 (P-104 ×2)
```

*Why this matters:* the records service saved P-104 and then lost the
acknowledgement. The caller cannot tell whether the write happened (an
*ambiguous* failure). Restarting repeats every completed step, including the
write.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError`, and one test skipped.
The errors are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly. The exceptions,
`RunResult`, `new_state`, `save_checkpoint` and `load_checkpoint` are already
imported.

**TODO 1: `apply_update(state, update, schema) -> dict`**

- Return a *new* state in which each key of `update` replaces the old value.
- Raise `SchemaError` if a key is not in `schema`. The message contains the key
  in quotes, for example `unknown field 'permit_tpye'`.
- Raise `SchemaError` if `type(value) is not schema[key]` (the exact type, so
  `True` is not an `int`). The message names the field, the expected type, and
  the actual type.
- Modify neither input, and share no nested object with either. An empty update
  returns an equal but distinct dict.

**TODO 2: `step(state, nodes, transitions, schema, log, clock) -> dict`**

- Look up `nodes[state["stage"]]`. A stage with no node (a terminal stage) raises
  `InvalidTransition`.
- Call the node with a deep copy of `state`. It returns `(event, update)`. Let
  node exceptions through unchanged, leaving `state` and `log` unchanged.
- If `update` contains `"stage"`, raise
  `InvalidTransition("nodes may not set stage")`.
- Look up `transitions.get((stage, event))`. If there is none, raise
  `InvalidTransition(f"no transition from {stage} on {event!r}")`.
- Merge with `apply_update`, then set the new stage.
- Append exactly one record to `log`:
  `{"seq": len(log) + 1, "from": stage, "event": event, "to": nxt,
  "changed": sorted(update), "ts": clock()}`.
- Return the new state. On any error, `log` gets nothing.

**TODO 3: `run(doc_id, nodes, checkpoint_path, transitions, schema, clock) ->
RunResult`** (the last three arguments already have defaults)

- If `checkpoint_path` exists, `load_checkpoint` gives `(state, log)` and
  `resumed` is `True`. A checkpoint whose `doc_id` differs from `doc_id` raises
  `ValueError`.
- Otherwise start from `new_state(doc_id)` with an empty log.
- Until `state["stage"]` is in `TERMINAL`, call `step`. After each successful
  step, call `save_checkpoint(checkpoint_path, state, log)`.
- Catch only `TransientError`: return
  `RunResult("failed", state, log, resumed, str(exc))` with the last good state,
  without saving. Let every other exception through: a bug must not look like a
  timeout.
- At the end the status is `"done"` for `DONE` or `"manual_review"` for
  `MANUAL_REVIEW`. Running a finished checkpoint again calls no node.

**TODO 4: `idempotency_key(state) -> str`**

The key names *this exact write*: the same document with the same content gives
the same key, in any process, today or next week.

- The format is `permit:<doc_id>:<digest>`.
- `<digest>` is the first 12 hex characters of the SHA-256 of `state["fields"]`,
  written as JSON with sorted keys and `separators=(",", ":")`, encoded as UTF-8.
- Use only `doc_id` and `fields`. Never use `stage`, `record_id`, a timestamp,
  `uuid4()`, or Python's built-in `hash()` (its value for a string changes from
  one process to the next).

**Then look at your engine at work.** In the notebook, or in a shell:

```python
starter.compare()
starter.print_trace(starter.demo_p104())
```

(`python3 starter.py` prints both once all four TODOs are written.) To read a
checkpoint file, run `starter.demo_p104("demo_run")` and open
`demo_run/P-104.json`.

**Optional, not graded: a model as the classifier.** The notebook's optional cell
runs `starter.demo_llm_classifier(llm)`: P-104 is classified by a model, once
with checkpoint and resume (1 model call) and once restarting from scratch (2
calls, which may not agree). Locally, install `../_kit/requirements.txt`, set up
a backend (see `labs/_kit/README.md`), and run:

```bash
python3 -c "import sys; sys.path.insert(0, '../_kit'); import labkit, starter; \
starter.demo_llm_classifier(labkit.connect(call_budget=8, required=False))"
```

### Hint Ladder

**Hint 1 (Gentle):** A crash can happen between any two lines of your engine. For
each TODO, ask: if the process dies right here, what does the next run find on
disk, and is it safe to do the step again?

**Hint 2 (Moderate):**

- TODO 1: `copy.deepcopy` both inputs, then check every key before you change
  anything.
- TODO 2: get the event from the node, look it up in the table, merge, then log,
  in that order, so that a failure leaves nothing half-done.
- TODO 3: one `while` loop with `try` / `except TransientError`, saving after
  each successful `step`.
- TODO 4: `hashlib`, plus `json.dumps(..., sort_keys=True)` so that key order
  cannot change the key.

**Hint 3 (Strong):**

- Remember that `dict.copy()` is shallow.
- In `step`, build the log record only after `apply_update` succeeds.
- `run` in pseudocode:

```text
if the checkpoint file exists:
    state, log = load_checkpoint(path); resumed = True   (check doc_id)
else:
    state, log, resumed = new_state(doc_id), [], False
while state["stage"] not in TERMINAL:
    try:
        state = step(state, nodes, transitions, schema, log, clock)
    except TransientError as exc:
        return RunResult("failed", state, log, resumed, str(exc))
    save_checkpoint(path, state, log)
status = "done" if the stage is DONE else "manual_review"
```

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # in the notebook: !python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 22 tests` and `OK (skipped=1)`: all 21 Layer 1
      tests print `ok` (3 guided, 5 for TODO 1, 5 for TODO 2, 5 for TODO 3, 3 for
      TODO 4), with no edits to `test_lab.py`.
- [ ] `starter.compare()` prints exactly this table:

  ```text
  | Strategy | Classify calls | Node calls | Records filed | Duplicates | Result |
  |---|---|---|---|---|---|
  | restart from scratch | 7 | 30 | 4 | 1 | FAIL |
  | checkpoint + resume, no key | 6 | 26 | 4 | 1 | FAIL |
  | checkpoint + resume + idempotency key | 6 | 26 | 3 | 0 | PASS |
  ```

- [ ] `starter.print_trace(starter.demo_p104())` shows Run 1 as a new run with
      transitions 1 to 4 and then `failed at STORING`, and Run 2 as resumed from
      checkpoint with one transition, number 5 (`STORING`, `stored`, `DONE`),
      ending `finished: done · record_id R-001`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

**Optional, not required:** `python3 test_lab.py --live` (in Colab:
`%run test_lab.py --live`) runs `TestLiveOptional`, which checks with a real
model that resuming reuses the label already saved instead of asking again. It
makes 2 model calls (never more than 4) and is skipped when there is no model.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report errors, which is expected: they are the unfinished TODOs. Scroll to the
Analyst path cell near the end, which runs the reference solution and prints the
comparison table and the P-104 trace. Read them and answer:

1. How many duplicate permit records did restart-from-scratch file, and which
   strategy filed none?
2. Checkpointing alone (row 2) still filed a duplicate. Why?
3. In the P-104 trace, which step ran again after the failure, and how many
   classification calls did the batch save?

<details>
<summary>Answers</summary>

1. One, for P-104. Only checkpoint + resume + idempotency key filed none.
2. The records service saved P-104 before the timeout. Resuming correctly re-ran
   only `STORING`, but without a key the service could not tell the retry from a
   new filing.
3. Only `STORING`. The batch made 6 classification calls instead of 7. With a
   model-based classifier each saved call is real cost, and a restart could also
   return a different label.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the three-row table your run printed: "Our permit-intake
agent compared three recovery strategies. As my advisor, what should we require
of any agent workflow that writes to a system of record, and what one metric
should we monitor in production?"

## Independent challenge (optional, no solution provided)

Work in a copy of `starter.py`: some of these change behavior that the tests
check.

1. **Bounded retry.** In `run`, retry a `TransientError` up to 2 times before
   returning `failed`. Argue why this is safe only for idempotent nodes.
2. **Replay.** Keep a snapshot of the state at each `seq`. Replay P-103 from
   `seq` 3 with a relaxed parcel rule, without re-running ingest or classify.
3. **Parallel partitions.** Run the six documents in a `ThreadPoolExecutor`.
   Explain why one checkpoint file per document needs no locking, then look at
   what the one thing they share, `RecordsService`, would need.
4. **Hybrid logic tree.** With the model classifier, route any reply that is not
   exactly one allowed word to `MANUAL_REVIEW` through a new event `is_unclear`.
   Add the row to your own copy of the table, pass it to `run`, and re-run
   `list_paths()` on it.

## Key Points

- A schema is only a promise until the engine checks every update against it.
  Pure, deep-copied updates mean no node can silently corrupt shared state.
- A transition table turns "what can happen next" into data you can list, test,
  and log. Every change gets one audit record.
- Checkpointing after each successful transition makes the last checkpoint a safe
  restart point. A failure costs one step, not the whole workflow.
- Resuming re-runs the failed step. If that step had already committed a write,
  checkpoints cannot prevent a duplicate: the write needs an idempotency key (or
  another unique identifier) that the receiving service checks.
- Use both. The extractor here is deterministic, so a key alone would also stop
  the duplicate, while still repeating all the work. With a model-based step, a
  restart can produce different content, and therefore a different key; resuming
  from the checkpoint keeps the content, and the key, the same.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Pure, schema-checked state update | 1.5A: explicit state schema and pure updates | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1ApplyUpdate` (all 5) |
| Explicit transition with audit entry | 1.5A: state machine, transition table, audit trail | We Do, Step 1; You Do, TODO 2 | `test_lab.py::TestTodo2Step` (all 5); `TestGuided.test_guided_transition_table_paths` |
| Checkpoint and resume | 1.5A: recovery by checkpoint and resume versus restart | We Do, Step 3; You Do, TODO 3 | `test_lab.py::TestTodo3Run` (all 5); the `print_trace` check |
| Stable idempotency key | 1.5A: idempotent operations, idempotency keys | You Do, TODO 4; `compare()` | `test_lab.py::TestTodo4IdempotencyKey` (all 3); `compare()` row 3 reads PASS |

## Further reading

- Python documentation,
  [`typing.TypedDict`](https://docs.python.org/3/library/typing.html#typing.TypedDict)
  (the types are not checked at run time) and
  [`os.replace`](https://docs.python.org/3/library/os.html#os.replace) (the
  rename used to swap a checkpoint file into place).
- LangGraph documentation,
  [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) and
  [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers):
  the same ideas in a framework, with a checkpoint at each super-step, grouped by
  thread.
- IETF HTTPAPI working group,
  [The Idempotency-Key HTTP Header Field](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/),
  Internet-Draft revision 09, 21 November 2026. It is a work in progress, not an
  RFC.
