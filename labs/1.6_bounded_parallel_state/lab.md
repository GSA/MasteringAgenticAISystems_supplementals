---
title: "Bound a Research Agent's State and Run Its Searches in Parallel"
chapter: "1.6"
knowledge_items:
  - "1.6: LLM calls are stateless; the orchestrator rebuilds goal, memory, and recent observations into every prompt (context reconstruction)"
  - "1.6: unbounded state growth from append-only history (token growth, latency, context-window overflow) and the keep_last_n reducer that bounds it"
  - "1.6: sliding-window pruning loses early critical facts; extracting facts and decisions into long-term memory before pruning preserves them (summarization-based compression)"
  - "1.6: sequential execution of independent operations versus asyncio.gather parallel execution, bounded by the slowest call and defeated by blocking calls"
prerequisites:
  - "Chapter 1.6 read first (1.5A helpful, not required)"
  - "Comfortable reading Python functions, lists, and dicts; no prior asyncio experience needed"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Implement a keep_last_n reducer that bounds a state field without mutating its inputs"
  - "Compact agent state so that notes from pruned messages move into long-term memory, and show that all four critical notes survive a 40-turn session"
  - "Run independent searches concurrently with asyncio.gather, keeping input order and turning failures into error entries"
  - "Compare append-only, window, and window-plus-memory strategies, and sequential versus parallel search, using printed numbers"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.6: Bounded, Parallel Research State

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.6_bounded_parallel_state/lab.ipynb)

> **Synthetic data only.** The transit office, district, routes, and figures in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a reducer that keeps only the last `n` messages without changing the
   lists it is given.
2. Move facts and decisions into long-term memory before their messages are
   dropped, so that all four critical notes survive a 40-turn session.
3. Run independent searches at the same time with `asyncio.gather`, keeping
   their order and turning a failed search into an error entry.
4. Compare the options with numbers: state size, latency, notes kept, and search
   time.

## Scenario

You support *TransitDesk*, a fictional city transit office whose research
assistant helps an analyst draft a brief on late-night bus service for the
Riverside district. Each turn, the assistant runs five searches one after another
and appends everything to its history. By turn 15 the history no longer fits the
model's context limit, and every turn already spends a second waiting on
searches. A quick fix that kept only the last 15 messages made it fast again, but
the brief then ignored the $1.2M budget cap the analyst gave in turn 2. Make the
assistant bounded, fast, and still faithful to what it was told.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and connects to Colab's built-in model (`google.colab.ai`, free,
no key). `labkit.doctor()` should report `colab_ai`. Only one optional, ungraded
cell and the optional live tests use the model. The Colab machine is temporary,
so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+ and nothing to install.

```bash
cd labs/1.6_bounded_parallel_state
python3 starter.py     # prints the session and both tables, with TODO markers
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: three functions marked TODO |
| `research_env.py` | The TransitDesk world: the session, the token and latency rules, the search stub, and the report printers. Read it; you do not need to edit it |
| `solution.py` | Reference answer |
| `test_lab.py` | The self-check |

What is simulated: tool output is filler text, so token counts are exact; a rule
that picks out `FACT:` and `DECISION:` lines stands in for a production LLM
summarizer; the latency formula and the 32,000-token limit are invented for the
lab; and a "search" is a stub that only waits.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: meet the session.** Run `show_session(turns=3)`. Each turn is 7
messages (one from the user, five search results, one reply) and 2,150 tokens.
Note the four critical notes and the turns they arrive in (2, 5, 9, and 39), the
context limit of 32,000 tokens, and the toy latency formula. *Why this matters:*
every turn adds 2,150 tokens that every later call sends again.

**Step 2: rebuild the context; never assume memory.**

```python
state = run_session("append_only", turns=2)["state"]
context = build_context(state, NEXT_STEP_DEMO)
print(context[:1200])
print(f"{len(context):,} characters; budget cap included: {CRITICAL_NOTES[0] in context}")
```

*Why this matters:* the model sees only this string. It keeps nothing from one
call to the next, so the orchestrator puts the goal, the memory, the recent
observations, and the next step into every prompt. A ReAct loop "remembers" its
observations the same way.

*Optional, not graded (2 model calls):* the notebook's optional cell runs
`demo_amnesia(llm, state)`, which prints the model's reply to
`"Continue the task."` and then its reply to the rebuilt context. Locally,
install `../_kit/requirements.txt`, set up a backend (see `labs/_kit/README.md`),
and run:

```bash
python3 -c "import sys; sys.path.insert(0, '../_kit'); import labkit, starter; \
starter.demo_amnesia(labkit.connect(call_budget=8, required=False), \
starter.run_session('append_only', turns=2)['state'])"
```

**Step 3: watch append-only fail.** Run `compare_growth()`. Row 1 shows a peak of
86,000 tokens, the limit passed at turn 15, and 9.71 s of simulated latency at
turn 30. Rows 2 and 3 say which TODO they are waiting for. *Why this matters:* a
bigger context window only moves the failure to a later turn.

**Step 4: merge five parallel results.**

```python
updates = branch_updates(1)  # five searches, each writing back one message
print(len(merge_branches([], updates, replace_reducer)))  # 1
print(len(merge_branches([], updates, add_reducer)))  # 5
```

*Why this matters:* a hand-rolled `state.update(result)` keeps only the last
writer. LangGraph does not let that pass in silence: when parallel branches write
the same key in one step and the key has no reducer, it raises
`InvalidUpdateError`. An `add` reducer fixes the lost updates, but it is also
exactly what grows without bound.

**Step 5: time the for-loop.** Run `compare_search()`. The sequential row takes
about 1.00 s with at most 1 search in flight; the other rows are waiting for
TODO 3. *Why this matters:* the five searches do not depend on each other, yet
each one waits for the one before it.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError`, and 2 skipped. The
errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1: `keep_last_n(n: int) -> Callable[[list, list], list]`**

- Raise `ValueError` if `n` is not an `int`, is a `bool`, or is less than 1.
- Return a function `reducer(existing, new)`.
- `reducer` raises `TypeError` unless both arguments are lists.
- It returns a **new** list holding the last `n` items of `existing + new`, and
  changes neither argument.

The window counts 15 *messages*, as the chapter's code example does. (The
chapter's text speaks of 15 turns; a turn here is 7 messages.)

**TODO 2: `compact(state: dict, keep_last: int, extract=extract_notes) -> dict`**

- `state` has the keys `goal`, `messages`, `memory` (a list of strings), and
  `pruned` (an int).
- Return a new dict. Do not change `state` or the lists inside it.
- Check `keep_last` the same way TODO 1 checks `n`.
- Keep the last `keep_last` messages. For each dropped message, in order, append
  each string from `extract(msg["text"])` to `memory` unless it is already there.
- Do not extract from the messages you keep.
- `pruned` grows by the number of messages dropped. Copy the other keys.

**TODO 3: `async def gather_searches(questions: list[str], search) -> list[dict]`**

- `search(q)` is an async function. Start a search for every question and wait
  for them together with `asyncio.gather`.
- Return one entry per question, in input order: the result dict, or
  `{"question": q, "error": f"{type(e).__name__}: {e}"}` if that search raised an
  `Exception`.
- One failure must not lose the other results. `[]` gives `[]`.

**Then look at the numbers again:** run `starter.compare_growth()` and
`starter.compare_search()` (in the notebook, or `python3 starter.py`).

### Hint Ladder

**Hint 1 (Gentle):** Everything in state is sent again on every call. For each
TODO, ask: what must survive, what can go, and what is actually waiting on what?

**Hint 2 (Moderate):**

- TODO 1: a closure over `n`, list concatenation, and a negative slice.
- TODO 2: split the messages at `-keep_last`; extract from the dropped part only;
  remove duplicates with `not in`.
- TODO 3: create all the coroutines first, then use one
  `await asyncio.gather(..., return_exceptions=True)`. Never `await` inside the
  loop that creates them.

**Hint 3 (Strong):**

- TODO 1: check `n` first (`isinstance(True, int)` is `True`), then
  `def reducer(existing, new):` check both types and
  `return (existing + new)[-n:]`.
- TODO 2: check the size first (calling `keep_last_n(keep_last)` does it). With
  `msgs = state["messages"]` and `k = keep_last`,
  `dropped, kept = msgs[:-k], msgs[-k:]` also works when there are fewer than
  `k` messages. Start with `memory = list(state["memory"])`, append in a loop,
  and `return {**state, "messages": kept, "memory": memory, "pruned": state["pruned"] + len(dropped)}`.
- TODO 3:
  `results = await asyncio.gather(*(search(q) for q in questions), return_exceptions=True)`,
  then walk `zip(questions, results)` and turn each `Exception` into the error
  dict.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # in the notebook: !python3 test_lab.py
```

You have succeeded if:

- [ ] The run ends with `Ran 21 tests` and `OK (skipped=2)`: all 19 Layer 1 tests
      print `ok` (4 guided and 5 for each TODO), with no edits to `test_lab.py`.
- [ ] `starter.compare_growth()` prints exactly this table:

  ```text
  | Strategy | Peak state tokens | First turn over 32,000 | Sim. latency at turn 30 (s) | Critical notes kept (of 4) | Result |
  |---|---|---|---|---|---|
  | append-only (add) | 86,000 | 15 | 9.71 | 4 | FAIL |
  | keep_last_n(15) | 4,400 | none | 1.13 | 1 | FAIL |
  | keep_last_n(15) + memory | 4,439 | none | 1.13 | 4 | PASS |
  ```

- [ ] `starter.compare_search()` prints these rows. "Max in flight", "Results",
      and "Verdict" match exactly. Wall times are real, so they vary by a few
      hundredths of a second (more on a busy machine), and the speedup with them.

  ```text
  | Mode | Wall time (s) | Max in flight | Results | Speedup | Verdict |
  |---|---|---|---|---|---|
  | sequential | 1.00 | 1 | 5 | 1.0x | baseline |
  | asyncio.gather | 0.30 | 5 | 5 | 3.3x | overlapped |
  | gather with a blocking tool | 1.00 | 1 | 5 | 1.0x | NOT overlapped |
  ```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The search tests run on a simulated clock, so their timings are exact.

**Optional, not required:** `python3 test_lab.py --live` (in Colab:
`%run test_lab.py --live`) runs the two `TestLiveOptional` tests on a real model:
the bare prompt `"Continue the task."` cannot name anything about this task, and
the context rebuilt by your `compact` lets the model state the budget cap and the
hearing date in at least 2 of 3 tries. They make at most 4 model calls and are
skipped when there is no model.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report errors, which is expected: they are the unfinished TODOs. Scroll to the
Analyst path cell near the end, which runs the reference solution and prints both
tables. Read them and answer:

1. At which turn does the append-only history pass 32,000 tokens, and how does
   its latency at turn 30 compare with the bounded strategies?
2. The window alone is bounded and fast. Why does it still say FAIL?
3. Why does the parallel search take about 0.30 s, and why is there no gain when
   the search tool is "blocking"?

<details>
<summary>Answers</summary>

1. At turn 15. At turn 30 it takes 9.71 s (simulated) against 1.13 s.
2. It kept only 1 of the 4 critical notes: the turn-2 budget cap was dropped with
   its message. Adding memory keeps all 4 for 39 extra tokens.
3. The slowest search takes 0.30 s and the others finish while it is still
   waiting. A blocking call never hands control back, so the searches ran one at
   a time even though the code asked for them all at once.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the two tables your run printed: "Our research assistant
compared three state strategies and two search modes. As my advisor, what limits
should we require for any long-running agent, and which one metric should we
monitor in production?"

## Independent challenge (optional, no solution provided)

Work in a copy of `starter.py`: some of these change behavior that the tests
check.

1. **Loop guard.** Hash `(goal, tuple(memory), last action)` and stop when a hash
   repeats. Explain why hashing the whole append-only state would never repeat.
2. **Model summarizer.** Replace `extract_notes` with a model summary made every
   7 turns. Count the notes kept and the calls used.
3. **Dependencies.** Add a `fact_check` step that needs the `cost` and
   `ridership` results. Group the steps into waves that can run together and work
   out the longest chain.
4. **Concurrency limit.** Put an `asyncio.Semaphore(2)` around `search` and
   explain the new wall time.

## Key Points

- The model has no memory. The orchestrator rebuilds the goal, the memory, and
  the recent observations into every prompt; that is how ReAct "remembers".
- Append-only state slows every call and then overflows the context.
  `keep_last_n` bounds it.
- A window alone forgets. Moving facts and decisions into memory before pruning
  keeps state bounded *and* faithful, here for 39 extra tokens. Memory itself can
  grow, so a long-lived agent needs a rule for it too.
- Independent I/O should overlap: wall time drops from the sum of the searches
  (1.00 s) to the slowest one (0.30 s). A blocking call inside `async def`
  overlaps nothing.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| `keep_last_n` reducer | 1.6: unbounded state growth and the `keep_last_n` reducer | We Do, Steps 1 and 3; You Do, TODO 1 | `test_lab.py::TestTodo1KeepLastN` (all 5); `compare_growth()` row 2 |
| Compact into long-term memory | 1.6: window pruning loses early facts; extract them before pruning | You Do, TODO 2 | `test_lab.py::TestTodo2Compact` (all 5); `compare_growth()` row 3 reads PASS |
| Concurrent searches with `gather` | 1.6: sequential versus `asyncio.gather` execution | We Do, Steps 4 and 5; You Do, TODO 3 | `test_lab.py::TestTodo3GatherSearches` (all 5); `compare_search()` rows 2 and 3 |
| Compare strategies with numbers | 1.6: context reconstruction, and the three items above | We Do, Steps 2 and 3; both tables | `TestGuided.test_guided_build_context_sections`; both tables; optional `TestLiveOptional` |

## Further reading

- Python documentation,
  [`asyncio.gather`](https://docs.python.org/3/library/asyncio-task.html#asyncio.gather):
  result order and `return_exceptions`.
- LangGraph documentation,
  [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api)
  (section "Reducers") and
  [INVALID_CONCURRENT_GRAPH_UPDATE](https://docs.langchain.com/oss/python/langgraph/errors/INVALID_CONCURRENT_GRAPH_UPDATE).
- IPython documentation,
  [Asynchronous in REPL: Autoawait](https://ipython.readthedocs.io/en/stable/interactive/autoawait.html):
  a notebook already runs an event loop, which is why this lab's `run_async`
  helper starts its own loop on a second thread there.
