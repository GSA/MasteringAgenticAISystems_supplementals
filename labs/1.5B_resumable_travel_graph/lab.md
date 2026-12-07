---
title: "Build a Resumable Travel-Desk Graph That Routes Requests and Survives a Mid-Trip API Failure"
chapter: "1.5B"
knowledge_items:
  - "1.5B: stateless versus stateful agent architecture under a mid-workflow failure (lost progress, whole-workflow restart, repeated LLM and API calls)"
  - "1.5B: resumability from the last successful state transition (checkpoint) with surgical retry of only the failed, transient step"
  - "1.5B: pure state transformation functions returning partial updates, and Annotated[List[dict], add] accumulators"
  - "1.5B: logic tree routing with a classification decision node, a routing function on conditional edges, and a human escalation branch for ambiguous labels"
prerequisites:
  - "Chapter 1.5B read first (1.5A recommended)"
  - "Comfortable reading Python functions, dicts, and lists"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Write a pure graph node that returns only a partial update so an add-reducer accumulates one flight leg per step without duplicates or input mutation"
  - "Implement the routing function for a classification decision node that tolerates real model formatting and sends any unclear label to human review"
  - "Implement checkpoint recovery that resumes a failed run from its last checkpoint and retries only transient failures, up to an attempt limit"
  - "Compare stateless restart and stateful resume on the same failure by attempts, LLM calls, fare-API calls, and repeated steps, and state when each design is justified"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.5B: Resumable Travel-Desk Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.5B_resumable_travel_graph/lab.ipynb)

> **Synthetic data only.** Every request, fare, carrier, and department in this
> lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a workflow step that returns only what it changed, so the list of
   searched flight legs grows by exactly one per step, with nothing duplicated
   and the old state left alone.
2. Write the function that picks the branch for a request, so that it copes with
   how a model really formats an answer and sends anything unclear to a person.
3. After a failure, carry on from the last saved step, retry only failures that
   can go away, and stop after a set number of attempts.
4. Compare starting over with resuming, on the same failure, by attempts, model
   calls, fare calls and repeated steps, and say when the extra machinery is
   worth it.

## Scenario

You support *TravelDesk*, the internal travel copilot of the fictional Northvale
Department of Field Services. It reads employee requests and routes each one:
book flights, answer a reimbursement or policy question, or hand the request to a
human coordinator. It prices multi-city trips through a fare service that
rate-limits under load. Today the fare service returned 429 errors on the second
leg of an inspector's Sacramento → Denver → Chicago trip, and the prototype
responded by starting the whole request over, three times. Your job is to rebuild
TravelDesk as a stateful graph that resumes where it stopped and never sends a
grievance to an automated answer.

TravelDesk runs on a small graph runner, `minigraph.py`, that saves a checkpoint
after every step. Its method names follow LangGraph's, but it is much simpler, so
you can read all of it. (Lab 1.5A builds a checkpoint file and an idempotency key
from scratch. This lab is about what a step returns, which branch runs, and what
to do after a failure.)

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, the offline
tests and We Do steps 1, 3, and 4 still work.

```bash
cd labs/1.5B_resumable_travel_graph
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: three functions marked TODO |
| `travel_agent.py` | The state schema, prompts, other graph nodes, and wiring. Read it; do not edit it |
| `minigraph.py` | The graph runner: reducers, edges, checkpoints. Read it; do not edit it |
| `travel_env.py` | Requests, fares, and the fare service that fails on schedule |
| `travel_tools.py` | The stateless prototype, the demos, and the comparison |
| `solution.py` | Reference answer |

**About model calls.** The demos reuse a saved reply when the same prompt is sent
twice (`labkit`'s response cache, in `.labkit_cache/`), so restarts and re-runs
cost no quota. The tables still count every request an agent *makes*, because a
production system pays for each one. To get fresh replies, delete that folder
(`import shutil; shutil.rmtree(".labkit_cache", ignore_errors=True)`).

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder.
The shell needs the model connection first:

```python
import starter
import labkit
llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
```

(`starter` puts `labs/_kit` on the path, so import it first.)
`python3 starter.py` prints all five steps in one go.

**Step 1: meet the data.** Run `starter.show_data()`: four requests, the fares for
two legs, and the failure plan ("the fare API rate-limits Denver -> Chicago for
its first 2 calls"). *Why this matters:* every number later in the lab comes from
this page.

**Step 2: break the stateless agent.**

```python
counter = starter.CountingLLM(llm)
api = starter.FareAPI(starter.FAIL_PLAN_DEMO)
result = starter.run_stateless(counter, starter.REQUESTS[0], api)
starter.print_result(result, counter, api)
```

It prints three attempts, each starting again at `classify`, then this summary
line, then the flight recommendation:

```text
completed · attempts 3 · LLM calls 6 · fare-API calls 6 · repeated steps 6
```

*Why this matters:* nothing survived the error, so each restart asked the model
again and priced leg 1 again. It did finish, which is why a happy-path demo hides
the problem.

**Step 3: read the graph.**

```python
print(starter.build_travel_graph(None, starter.FareAPI()).describe())
```

*Why this matters:* the logic tree is data you can print and test, not `if`
statements buried in one function. Find the two conditional edges:
`route_request` (picks the branch) and `more_legs` (loops until every leg has
fares). The first one is yours to write.

**Step 4: watch a shallow copy corrupt the list.** Run
`starter.demo_shallow_copy()`. It runs the booking branch with a step called
`search_next_leg_shallow` and ends with:

```text
legs searched: [1, 1] · fare-API calls: 1 · best-value total: $578 (correct: $487) · FAIL
```

The step looks careful:

```python
new_state = state.copy()                      # copies the dict, not the list in it
new_state["flight_results"].append(leg_fares) # also changes state["flight_results"]
return {"flight_results": new_state["flight_results"], ...}
```

*Why this matters:* the schema declares `flight_results` as
`Annotated[list[dict], add]`, so the runner *adds* whatever a step returns to what
is already there. The step had already appended to the shared list, then returned
all of it, so leg 1 was added twice and leg 2 was never searched. The chapter's
stateful snippet uses the same `state.copy()` then `.append` pattern.

**Step 5: see real labels.** Run `starter.demo_routing(llm)`. It prints the label
your model gives each request, then what `route_naive` (an exact lookup with a
default) does with four possible labels:

```text
'booking'         -> extract_itinerary
'Booking.'        -> answer_policy
'escalation'      -> answer_policy
'I am not sure'   -> answer_policy
```

*Why this matters:* a grievance labeled with the chapter's own word, "escalation",
gets an automated policy answer. A default branch that answers by itself is the
wrong place for the unknown.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`, in order. Keep their
names and signatures: `test_lab.py` calls them directly. `copy`, `re`,
`NodeError`, `TransientAPIError`, `RunResult`, `LABELS`, and `ROUTES` are already
imported.

**TODO 1: `search_next_leg(state: dict, api: FareAPI) -> dict`**

- Let `i = len(state["flight_results"])`. If `i >= len(state["itinerary"])`,
  raise `ValueError("no leg left to search")`.
- Take `leg = state["itinerary"][i]` and call
  `api.search(leg["origin"], leg["destination"], leg["date"])`. Let
  `TransientAPIError` and `UnknownRouteError` pass through: the runner handles
  them.
- Return exactly two keys: `"flight_results"`, a list with **one** entry
  (`{"leg": i + 1, "origin": ..., "destination": ..., "date": ..., "options": ...}`),
  and `"current_step"`, the text `leg_<i+1>_searched`.
- Never change `state` or anything inside it.

**TODO 2: `route_request(state: dict) -> str`** (runs after `classify`)

- Take `state["raw_label"]`, lowercase it, replace each run of non-letters with a
  space, and split it into words. Read `escalation` as `escalate`.
- Find the *distinct* words that are in `LABELS` (`booking`, `reimbursement`,
  `policy`, `escalate`).
- Exactly one: return `ROUTES[that word]` (`extract_itinerary`,
  `answer_reimbursement`, `answer_policy`, or `human_review`). None, several, or
  an empty label: return `"human_review"`.
- Do not change `state`.

This rule counts words; it does not understand them. "This is not a booking"
contains one label word and would be routed to booking. Real systems also ask the
model for one of a fixed set of choices and test with replies they have collected.

**TODO 3: `run_with_recovery(graph, initial_state, max_attempts=3) -> RunResult`**

- Attempt 1 is `graph.invoke(initial_state, checkpoints, trace)`, with two lists
  you create. The runner writes checkpoint 0 and then one after each completed
  step: `{"step", "node", "next", "state"}`.
- A failing step raises `NodeError`; its `cause` is the original exception. Add
  `str(error)` to `errors`. Then:
  - if the cause is **not** a `TransientAPIError`, stop at once with status
    `"failed_permanent"`;
  - else, if you have used `max_attempts` attempts, stop with status `"failed"`;
  - else take `cp = checkpoints[-1]`, add `cp["step"]` to `resumed_from`, and try
    again with
    `graph.run_from(cp["next"], copy.deepcopy(cp["state"]), checkpoints, trace)`.
- On success the status is `"completed"` and `state` is the final state. On any
  failure, `state` is a deep copy of the last checkpoint's state, so a person can
  pick up the work.
- Return
  `RunResult(status, state, attempts, resumed_from, errors, checkpoints, trace)`.

Here only the fare service's rate limit counts as transient. A production system
would usually treat a model timeout the same way.

**Then watch your graph recover.** In the notebook, or in your shell after
`importlib.reload(starter)`:

```python
counter = starter.CountingLLM(llm)
api = starter.FareAPI(starter.FAIL_PLAN_DEMO)
graph = starter.build_travel_graph(counter, api)
result = starter.run_with_recovery(graph, starter.initial_state(starter.REQUESTS[0]))
starter.print_result(result, counter, api)
rows = starter.compare(llm)
```

### Hint Ladder

**Hint 1 (Gentle):** Each TODO answers "who owns the truth?" The runner owns the
accumulated list, the router owns the safe fallback, and the checkpoint owns the
progress. What should your function return, decide, or restore?

**Hint 2 (Moderate):**

- TODO 1: return a new two-key dict with a one-item list, and never call
  `.append` on anything that came from `state`.
- TODO 2: `re.sub(r"[^a-z]+", " ", text.lower()).split()`, then a set
  intersection with `LABELS`.
- TODO 3: `graph.invoke` for attempt 1, `graph.run_from(...)` for later attempts.
  Catch `NodeError` and look at `error.cause`.

**Hint 3 (Strong):**

- TODO 2: `"booking or policy"` yields two labels, so it goes to `human_review`.
- TODO 3 in pseudocode:

```text
checkpoints, trace, errors, resumed_from = four empty lists
attempts = 1 ; cp = nothing
loop:
    try:
        if cp is nothing: state = graph.invoke(initial_state, checkpoints, trace)
        else:             state = graph.run_from(cp.next, copy of cp.state, checkpoints, trace)
        status = "completed" ; stop
    on NodeError error:
        record str(error)
        cp = checkpoints[-1] ; state = deep copy of cp["state"]
        if error.cause is not a TransientAPIError: status = "failed_permanent" ; stop
        if attempts == max_attempts:               status = "failed" ; stop
        record cp["step"] in resumed_from ; attempts += 1
return RunResult(status, state, attempts, resumed_from, errors, checkpoints, trace)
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

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=2)`: all 20
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 4 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass (at most 18 model calls). This
      counts whenever a model backend exists, which is always the case in Colab.
      Routing: in at least 2 of 3 runs, at least 3 of the 4 requests reach the
      expected branch and the grievance (R4) reaches `human_review`. Recovery: in
      at least 2 of 3 runs, the booking trip (R1) completes through the two
      failures with 2 model calls, 4 fare calls, the right itinerary, and `$487`.
- [ ] `starter.compare(llm)` prints this table (the outage block follows it):

  ```text
  | Request | Route (graph) | Design | Status | Attempts | LLM calls | Fare-API calls | Repeated steps |
  |---|---|---|---|---|---|---|---|
  | R1 | extract_itinerary | stateless | completed | 3 | 6 | 6 | 6 |
  | R1 | extract_itinerary | stateful | completed | 3 | 2 | 4 | 0 |
  | R2 | answer_reimbursement | stateless | completed | 1 | 1 | 0 | 0 |
  | R2 | answer_reimbursement | stateful | completed | 1 | 1 | 0 | 0 |
  | R3 | answer_policy | stateless | completed | 1 | 1 | 0 | 0 |
  | R3 | answer_policy | stateful | completed | 1 | 1 | 0 | 0 |
  | R4 | human_review | stateless | completed | 1 | 1 | 0 | 0 |
  | R4 | human_review | stateful | completed | 1 | 1 | 0 | 0 |
  ```

- [ ] In the outage block both designs end `failed`; the stateless run hands over
      `none` and the stateful run hands over `current_step=leg_1_searched` with
      resume point checkpoint 3.
- [ ] `labkit.report()` shows 60 calls or fewer.

The routes come from your model, so a row can differ. If the model sends R1
somewhere other than `extract_itinerary`, the Route column shows where; delete
`.labkit_cache/` (see Setup) and run again.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report errors, which is expected: they are the unfinished TODOs. Scroll to the
Analyst path cell near the end, which runs the reference solution's comparison.
Read its two tables and answer:

1. For the booking trip (R1), how many model calls and fare calls did each design
   make, and why do they differ?
2. When the fare service stays down (outage block), what can each design hand a
   human coordinator?
3. For which requests did the stateful design buy nothing?

<details>
<summary>Answers</summary>

1. Stateless: 6 model calls and 6 fare calls. Stateful: 2 and 4. Each of the two
   restarts classified the request, extracted the itinerary, and priced leg 1
   again (6 repeated steps). The stateful run resumed twice from checkpoint 3 and
   repeated nothing.
2. Stateless: nothing. Stateful: the extracted itinerary, the leg 1 fares,
   `current_step=leg_1_searched`, and the resume point, checkpoint 3.
3. R2, R3, and R4. They are single-step requests: 1 model call in both designs.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table your run printed: "Here is a table comparing a
stateless and a stateful travel agent on the same rate-limited trip. As my
advisor, which design should we fund for multi-leg bookings versus one-line
questions, and which one number should we monitor in production?"

## Independent challenge (optional, no solution provided)

1. **LangGraph port (a preview of Chapter 2.2).** Build the same tree with
   `StateGraph(TravelState)`, `add_conditional_edges`, and an `InMemorySaver`
   with a `thread_id`. After the leg 2 failure, call `graph.invoke(None, config)`
   on the same thread. Compare the fare calls with your `run_with_recovery`.
2. **Parallel legs.** Search both legs at once with `concurrent.futures`, merging
   the one-item updates with `add`. What would a reducer that replaces the value
   lose?
3. **Faster model or better design?** Time four classifications on two backends.
   Then compare what resuming saved on R1 (4 fewer model calls) with what a 3×
   faster endpoint would save.

## Key Points

- Nodes return partial updates; the reducer owns accumulation. A shallow `copy()`
  shares inner lists, so `append` changes the old state too.
- The routing function is the logic tree's decision. An unclear label goes to a
  person, not to a default automated branch.
- A checkpoint is state plus the next node; resuming from it retries only the
  failed step. Retry transient errors only, stop on permanent ones, and cap the
  attempts.
- A stateless restart repeats every step that had already succeeded: here, 6
  repeated steps and three times the model calls for one rate-limited leg.
- Single-step requests cost the same in both designs. Keeping state pays off when
  later steps depend on earlier results and failures are expected.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Pure accumulating node | 1.5B: pure state transformation functions and accumulators | We Do, Step 4; You Do, TODO 1 | `test_lab.py::TestTodo1SearchNextLeg` (all 5); `TestGuided.test_shallow_node_duplicates_leg_one` |
| Fail-safe routing function | 1.5B: logic tree routing with a human escalation branch | We Do, Steps 3 and 5; You Do, TODO 2 | `test_lab.py::TestTodo2RouteRequest` (all 4); `TestLive.test_live_routing` |
| Checkpoint recovery | 1.5B: resumability from the last successful state transition | You Do, TODO 3 | `test_lab.py::TestTodo3RunWithRecovery` (all 6); `TestLive.test_live_booking_recovers` |
| Compare the two designs | 1.5B: stateless versus stateful under a mid-workflow failure | We Do, Step 2; `compare()` | `TestGuided.test_stateless_restart_repeats_work`; `TestTodo3RunWithRecovery.test_todo3_stateful_cheaper_than_stateless`; the `compare()` table |

## Further reading

- LangGraph documentation,
  [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) (state,
  reducers, conditional edges) and
  [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)
  (threads, checkpoints per super-step, pending writes). Read these before the
  first challenge: `minigraph.py` has neither super-steps nor pending writes.
- Python documentation,
  [`copy`](https://docs.python.org/3/library/copy.html): what a shallow copy
  shares and a deep copy does not.
