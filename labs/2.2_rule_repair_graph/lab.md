---
title: "Build a Self-Correcting LangGraph That Repairs a Fine Rule and Time-Travels From Its Checkpoints"
chapter: "2.2"
knowledge_items:
  - "2.2: StateGraph built from nodes, static and conditional edges, and an explicit TypedDict state with an accumulating (operator.add) reducer, forming a generate-test-analyze cycle"
  - "2.2: routing functions as pure, unit-testable conditional-edge logic with an iteration limit; the recursion limit as the framework's backstop for a cycle that never stops"
  - "2.2: checkpointing with a checkpointer and thread_id: state snapshots, resume after a mid-workflow failure, and time-travel debugging by forking from an earlier checkpoint"
  - "2.2: when LangGraph and checkpointing justify their complexity and overhead versus a simpler sequential approach"
prerequisites:
  - "Chapter 2.2 read first (1.5A/1.5B labs helpful, not required)"
  - "Comfortable reading Python functions, dicts, and TypedDict classes"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Write a routing function that sends a failed test run to analysis, a passing run to finalization, and an exhausted or untested run to a human"
  - "Assemble a LangGraph StateGraph with START/END, static edges, a conditional edge that closes a repair cycle, and a checkpointer keyed by thread_id"
  - "Fork a finished run from an earlier checkpoint with an edited state, replaying only the steps after that checkpoint while the original history stays intact"
  - "Diagnose a non-terminating cycle and a mid-run crash from checkpoint history, and judge when checkpoint overhead and LangGraph itself are worth their cost"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "langgraph==1.2.25"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.2: Self-Correcting Rule-Repair Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.2_rule_repair_graph/lab.ipynb)

> **Synthetic data only.** The library, its fine policy, and the tickets in this
> lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook. If LangSmith tracing is switched on in your shell
> (`LANGSMITH_TRACING=true`), unset it: LangGraph runs would be sent to that
> service.

## Objectives

By the end of this lab you will be able to:

1. Write the function that decides what happens after a test run: fix again,
   accept the fix, or hand the ticket to a person.
2. Build a LangGraph graph with a repair loop, and have it save its progress
   after every step.
3. Go back to an earlier saved step of a finished run, add a hint, and run
   forward from there without losing the first run.
4. Read the saved history to see why a loop did not stop or where a run crashed,
   and say when this machinery is worth what it costs.

## Scenario

You maintain the fines calculator for the fictional *Maple Hollow County
Library*. Its overdue-fine rule is one line written years ago, and it fails 4 of
the 8 policy tests: it charges patrons on the second grace day and never halves
fines for patrons under 18. The team wants an agent that repairs rules like this
one by running the tests, reading the failures, proposing a fix, and repeating.
When the tests themselves disagree, it must hand the ticket to a person instead
of looping until the model quota runs out. Its fixes are scored by a restricted
evaluator and are never run as Python.

The policy, in the words the model sees:

1. No fine during the grace period: 2 days late or less costs 0.
2. Otherwise 25 cents for every day late, counting the grace days, capped at
   1000 cents.
3. Patrons under 18 pay half of the rule 2 amount, rounded down.

There are two tickets. **FR-1** has 8 tests that agree with the policy. **FR-2**
has the same 8 plus one added by the policy office ("round minors' fines up")
that contradicts one of them, so no rule can pass FR-2.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. Google's published Colab package list (2026-12-04) already includes
`langgraph` 1.2.25; the kit's `openai==2.30.0` pin replaces Colab's newer
`openai` in this temporary machine. The Colab machine is temporary, so download
your `starter.py` when you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, the offline
tests, We Do steps 1 and 4, and the misspelled-key demo in step 2 still work.

```bash
cd labs/2.2_rule_repair_graph
pip install -r requirements.txt
python3 starter.py     # tests the old rule, times checkpoints, lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Once your TODOs work, `python3 starter.py` also runs `compare()` on your model
(up to 9 calls). Do the TODOs in order; TODO 3 uses your TODO 2 graph.

| File | What it is |
|---|---|
| `starter.py` | Your work: three functions marked TODO |
| `repair_graph.py` | The state schema, the nodes, the chapter's graph, and the demos. Read it; do not edit it |
| `fines_env.py` | The tickets, the policy tests, and the restricted evaluator. Read it; do not edit it |
| `solution.py` | Reference answer |

A pinned `langgraph` still pulls in other packages. A fresh local install on
2026-12-07 also got `langgraph-checkpoint` 4.3.2, `langgraph-prebuilt` 1.1.3,
`langgraph-sdk` 0.4.14, `langchain-core` 1.9.2, and `pydantic` 2.14.4.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder.
The shell needs the model connection first:

```python
import starter
import labkit
llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
```

(`starter` puts `labs/_kit` on the path, so import it first.)

**Step 1: meet the ticket and the evaluator.**

```python
starter.show_tests(starter.LEGACY_EXPRESSION, starter.TICKET_A["cases"])
starter.safe_eval("__import__('os')", {"days_late": 1, "is_minor": False})
```

The first line prints eight PASS or FAIL rows and `4 of 8 passed`. The second
stops with `UnsafeExpression: Call is not allowed here`. *Why this matters:*
testing a rule needs no model (not every node calls one), and text from a model
is only ever *scored*. `safe_eval` reads the syntax tree and accepts integers,
two variable names, a few operators, `min`, and `max`. It never calls `eval` or
`exec`. Running model-written code in a temporary folder, as the chapter's test
node does, does not stop that code from reaching the rest of the machine.

**Step 2: watch the chapter's loop fail to stop.**

```python
starter.demo_chapter_loop(llm)
starter.demo_unknown_key()
```

The first demo runs a copy of the chapter's graph on FR-2 with
`recursion_limit=12` and prints:

```text
GraphRecursionError after 4 model calls; iteration is still 0
With no limit set, langgraph 1.2.25 allows 10,007 steps (about 3,336 model calls in this loop).
```

The router stops at `iteration >= max_iterations`, but the chapter's generate
node returns `"iteration": state["iteration"]`, so the counter never moves. The
recursion limit counts graph steps (three per lap here), not laps. `labkit`
answers a repeated prompt from its cache, so `labkit.report()` may show fewer
than 4 calls; in production each one would be paid for.

Now open `repair_graph.py` and find this line in `FixState`:

```python
attempts: Annotated[list[dict], operator.add]  # reducer: updates are appended
```

A **reducer** decides how a node's update merges into the state. Without one, the
new value replaces the old; with `operator.add`, the new list is appended.
`add_messages`, which the chapter names for chat histories, plugs in the same way.
The second demo prints `Final state: {'a': 1}`: a node returned the misspelled
key `iteraton`, and LangGraph dropped it without an error. *Why this matters:*
the framework runs the cycle, but stopping it is your job, and the schema will
not catch a typo for you at run time.

**Step 3: crash, then resume.**

```python
starter.demo_resume(llm)
```

This is the chapter's graph with the counter fixed, an `InMemorySaver`, and
`thread_id="fr-2-demo"`. The second model call times out on purpose:

```text
Crashed: simulated 504 from the model gateway
Saved at the crash: next ('generate',), iteration 1, 5 checkpoints
Resumed: gave_up after 3 model calls, 3 test runs, 11 checkpoints
```

Then a table lists every checkpoint: its step, where it came from, which node is
next, and the counter. *Why this matters:* the checkpointer saved the state after
every completed step, so `app.invoke(None, config)` on the same thread carried on
at `generate`. No finished step ran again.

**Step 4: price the checkpoints.**

```python
starter.print_overhead(starter.measure_checkpoint_overhead())
```

It times a short run (one canned rule, no model) 50 times with and without
`InMemorySaver`, and reports `5 checkpoints per run`. On the laptop used to build
this lab a run took about 0.55 ms without a checkpointer and 1.0 to 1.4 ms with
one: roughly twice as long. Your numbers will differ. *Why this matters:* this is
the chapter's trade-off. When nodes take under a millisecond, saving state is a
large share of the time; next to a model call that takes hundreds of milliseconds
or more, it hardly shows. A checkpointer that writes to a database has more work
to do than this in-memory one.

**Checkpoint:** `python3 test_lab.py` shows the seven `TestGuided` tests passing,
13 tests reported as `ERROR` with `NotImplementedError`, and three `TestLive`
tests skipped. The errors are your worklist. (TODO 3's tests report `TODO 2`
until your graph exists.)

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly. `StateGraph`, `START`,
`END`, `FixState`, the nodes, and `RECURSION_LIMIT` are already imported.

**TODO 1: `route_after_test(state: FixState) -> str`**

- Return `"finalize"` if `failed == 0` and `passed > 0`, even at the iteration
  limit.
- Return `"give_up"` if no test ran (`passed` and `failed` are both 0), or
  `iteration >= max_iterations`.
- Otherwise return `"analyze"`.
- Never change `state`.

**TODO 2: `build_fix_graph(llm, checkpointer=None)`** returns a compiled graph.

- Start from `StateGraph(FixState)` and add the nodes `"test"` (`test_node`),
  `"analyze"` (`analyze_node`), `"generate"` (`make_generate_node(llm)`),
  `"finalize"` (`finalize_node`), and `"give_up"` (`give_up_node`).
- Edges: `START → test` (the old rule is tested before any model call); a
  conditional edge from `test` that uses `route_after_test`, with a path map
  naming all three targets; `analyze → generate`; `generate → test`;
  `finalize → END`; `give_up → END`.
- Return `.compile(checkpointer=checkpointer)`.

**TODO 3: `fork_with_hint(app, config, hint, iteration=0) -> dict`**

- Raise `ValueError` if `hint.strip()` is empty.
- In `app.get_state_history(config)` (newest first), take the first snapshot
  whose `.next` is `("generate",)` and whose `.values["iteration"]` equals
  `iteration`. If there is none, raise `LookupError`.
- Call `app.update_state` on that snapshot's `.config`, setting `analysis` to the
  old analysis plus a new line, `Reviewer hint: <hint>`. It returns the config of
  the new branch.
- Return `app.invoke(None, {**fork_config, "recursion_limit": RECURSION_LIMIT})`.

The chapter's time-travel snippet does not run as written: `get_state` has no
`checkpoint_id` keyword, and `invoke(modified_state, config)` starts the graph
again with new input instead of continuing from a saved step.

**Then watch your agent work.** In the notebook, or in your shell after
`importlib.reload(starter)`:

```python
app = starter.build_fix_graph(llm, starter.InMemorySaver())
state = starter.run_ticket(app, starter.TICKET_A, "fr-1-try")
print(state["status"], state["final_expression"])
starter.print_history(app, starter.thread_config("fr-1-try"))
rows = starter.compare(llm)
```

Two things to know about threads. Give every new run a new `thread_id`: new input
on a used thread builds on the saved state, so `attempts` keeps growing. And
because history is listed newest first, forking the same thread a second time
branches from your first fork, so the two hints add up.

### Hint Ladder

**Hint 1 (Gentle):** A cycle ends only when some function says so. Which function
sees both the test results and the counter? A checkpoint is a saved state you can
start from. What must change before you start there again?

**Hint 2 (Moderate):** TODO 1 is three outcomes, checked in order: finalize, then
give up, then analyze. TODO 2 uses `add_node`, `add_edge(START, ...)`,
`add_conditional_edges(source, function, path_map)`, and
`compile(checkpointer=...)`. In TODO 3, snapshots carry `.next`, `.values`, and
`.config`, and `update_state` returns the fork's config.

**Hint 3 (Strong):** A run with no tests is never a success. For TODO 2:

```python
graph.add_conditional_edges(
    "test",
    route_after_test,
    {"analyze": "analyze", "finalize": "finalize", "give_up": "give_up"},
)
```

For TODO 3:

```python
snap = next(
    (s for s in app.get_state_history(config)
     if s.next == ("generate",) and s.values.get("iteration") == iteration),
    None,
)
```

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 23 tests` and `OK (skipped=3)`: all 20
      Layer 1 tests print `ok` (7 guided, 4 for TODO 1, 5 for TODO 2, 4 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass (at most 18 model calls).
      This counts whenever a model backend exists, which is always the case in
      Colab. FR-1 is fixed in at least 2 of 3 runs; FR-2 ends `needs_human` after
      exactly 3 calls; and a fork of an FR-1 run keeps the first run's last
      checkpoint.
- [ ] `starter.compare(llm)` shows no `TODO`; the FR-2 row reads `needs_human`
      with 3 iterations and 3 model calls; and the call counts that
      `labkit.report()` prints (Layer 2 gets its own line) add up to 60 or fewer.

The FR-1 rows depend on your model. With the replies used by the offline tests,
`compare()` prints:

```text
| Ticket | Run | Status | Iterations | LLM calls | Tests passed per attempt | Checkpoints |
|---|---|---|---|---|---|---|
| FR-1 | graph | fixed | 2 | 2 | 4, 6, 8 | 10 |
| FR-2 | graph | needs_human | 3 | 3 | 4, 8, 8, 8 | 13 |
| FR-1 | fork @ iteration 0 + hint | fixed | 1 | 1 | 4, 8 | 14 |
```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report errors, which is expected: they are the unfinished TODOs. Scroll to the
Analyst path cell near the end, which runs the reference solution's `compare()`
and the overhead timing. Read them, and the output of the two We Do cells for
steps 1 and 2, and answer:

1. How many model calls did FR-1 need, and which tests did the old rule fail?
2. Why did FR-2 stop at `needs_human` after exactly 3 calls, and what did the
   chapter's version of the graph do?
3. Would you fund a graph framework plus checkpoints for a one-step "summarize
   this policy" assistant?

<details>
<summary>Answers</summary>

1. Read the "LLM calls" cell of the FR-1 `graph` row (3 at most). The old rule
   failed both "2 days late" tests and the two tests where a minor pays a fine.
2. Two tests demand 37 and 38 cents for the same patron, so no rule can pass, and
   the router stops at the limit of 3 attempts. The chapter's version never
   counted attempts: it made 4 calls before a limit of 12 steps stopped it, and
   with no limit set it could have made about 3,336.
3. No. There is no loop and no branch to manage, so the graph and its saved state
   add code and time and buy nothing.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table and the overhead line your run printed: "Here is a
repair agent's results table and its checkpoint timing. As my advisor, which
workflows justify a graph framework with checkpoints, and what stop rule would
you require?"

## Independent challenge (optional, no solution provided)

1. **Approval gate.** Call `interrupt()` in a new finalize node, and resume the
   run with `Command(resume="approve")` (both are in `langgraph.types`). The node
   runs again from its first line when you resume.
2. **Survive a restart.** `pip install langgraph-checkpoint-sqlite==3.1.3`, pass
   `SqliteSaver(sqlite3.connect("fines.db", check_same_thread=False))` as the
   checkpointer, restart the runtime, and resume the thread. (The chapter's
   `SqliteSaver.from_conn_string(...)` returns a context manager, to be used in a
   `with` block.)
3. **Model-written analysis.** Replace `analyze_node` with one that asks the model
   what went wrong (chapter Step 4). Over 3 FR-1 runs, compare attempts and total
   model calls with the plain version.
4. **Quality route.** Add the chapter's `refactor` branch for a passing rule
   longer than 80 characters. Remember to add it to the path map.

## Key Points

- A cycle is one edge back. Its stop rule is a routing function you can test with
  a plain dictionary; the recursion limit (10,007 steps by default in langgraph
  1.2.25) is only a backstop.
- Reducers decide how updates merge: `attempts` accumulates, the other fields are
  replaced, and undeclared keys vanish.
- A checkpointer plus a `thread_id` saves the state at every step.
  `invoke(None, config)` resumes without redoing finished steps.
- A fork (`update_state`, then `invoke(None, fork_config)`) runs only the later
  steps and keeps the original run.
- Checkpoints cost time on every step, and a one-shot request needs neither a
  graph nor checkpoints.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Routing function with escalation | 2.2: routing functions with an iteration limit; the recursion limit as backstop | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1RouteAfterTest` (all 4); `TestGuided.test_chapter_loop_hits_recursion_limit` |
| Assemble a StateGraph with a checkpointer | 2.2: StateGraph with static and conditional edges and a reducer, forming a cycle | You Do, TODO 2 | `test_lab.py::TestTodo2BuildFixGraph` (all 5); `TestLive.test_live_fixes_ticket_a`; `TestLive.test_live_conflict_escalates` |
| Fork from an earlier checkpoint | 2.2: checkpointing and time-travel debugging | You Do, TODO 3 | `test_lab.py::TestTodo3ForkWithHint` (all 4); `TestLive.test_live_fork_branches` |
| Diagnose loops and crashes; judge the cost | 2.2: resume after a failure; when LangGraph and checkpointing are justified | We Do, Steps 2 to 4; `compare()` | `TestGuided.test_resume_after_crash`; `TestGuided.test_overhead_report`; `TestGuided.test_unknown_update_key_is_dropped`; the `compare()` table |

## Further reading

LangGraph documentation, checked 2026-12-07:

- [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api): state,
  reducers, conditional edges, super-steps, and the recursion limit.
- [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers):
  threads, checkpoints at each super-step, and durability modes.
- [Use time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel):
  replaying and forking from an earlier checkpoint.
- [GRAPH_RECURSION_LIMIT](https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT):
  what to check when the limit is hit.
