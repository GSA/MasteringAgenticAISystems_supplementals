---
title: "Build a ReAct Loop and Pit It Against Plan-and-Execute on Two Service-Desk Tickets"
chapter: "1.2"
knowledge_items:
  - "1.2: ReAct Thought-Action-Observation loop with grounding through observation, an iteration limit, and loop detection"
  - "1.2: invented tool output in ReAct traces (the model writes its own Observation) and why the orchestrator must supply observations"
  - "1.2: Plan-and-Execute call efficiency (one planning call plus N executions) versus per-step reasoning calls, and plan rigidity when a step needs a value only an earlier observation reveals"
  - "1.2: schema-driven tool interfaces; argument errors (unknown tool, missing, mistyped, or out-of-range arguments) returned to the model as observations"
prerequisites:
  - "Chapter 1.2 read first (1.1A/1.1B helpful, not required)"
  - "Comfortable reading Python functions, dicts, and loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Parse a model's ReAct step into a tool action or a final answer, discarding any observation the model invented"
  - "Validate a tool call against a schema registry and return the errors to the model as an observation instead of crashing"
  - "Implement a ReAct loop that stops with an explicit reason: final answer, step limit, or detected loop"
  - "Compare ReAct and Plan-and-Execute on a predictable and an adaptive ticket by success and LLM calls, and choose a pattern for each"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.2: ReAct versus Plan-and-Execute

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.2_react_vs_plan_execute/lab.ipynb)

> **Synthetic data only.** Every service, log line, and query in this lab is made
> up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Read one ReAct reply from a model as either a tool action or a final answer,
   and throw away any "observation" the model made up.
2. Check a tool call against the tool's schema, and hand the errors back to the
   model instead of crashing.
3. Write a ReAct loop that always stops for a stated reason: it has an answer, it
   ran out of steps, or it is repeating itself.
4. Compare ReAct with Plan-and-Execute on a predictable ticket and an adaptive
   one, by success and number of model calls, and pick a pattern for each.

## Scenario

You are on the platform team for *BenefitsConnect*, a fictional state benefits
portal. An operations copilot works two kinds of tickets: the weekly uptime
summary, which always takes the same steps, and outage diagnosis, where each
clue decides the next check. `payment-api` has been crashing intermittently, and
applicants lose half-finished forms each time. Leadership wants one agent pattern
per ticket type. Pick wrong and you either pay for reasoning you didn't need or
ship a copilot that never finds the root cause.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one you can
still write all three functions and pass Layer 1; the model steps are skipped.

```bash
cd labs/1.2_react_vs_plan_execute
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it holds | Edit it? |
|---|---|---|
| `starter.py` | the three functions you write | Yes |
| `ops_env.py` | the six tools, their schemas, the two tickets, the answer checks | No |
| `lab_support.py` | the ReAct prompt, Plan-and-Execute, printing and comparison | No, but read it |
| `test_lab.py`, `fixtures/` | the self-check and its hand-written model replies | No |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from ops_env import *`, `import labkit`,
`llm = labkit.connect(call_budget=60)`).

**Step 1: meet the tools.** Run `show_tools()`. It prints six tools: name,
parameters with their allowed values, and description. Find the parameter whose
value appears nowhere in this list or in either ticket. *Why this matters:* a
tool's schema is the only thing the model knows about it. `explain_query` needs a
`query_id`, and only another tool's output can supply one.

**Step 2: run Plan-and-Execute on the uptime report.**

```python
show_run(plan_and_execute(llm, TASK_REPORT), check_report)
```

You see the planned actions, each tool's output, the answer, and
`LLM calls: 2`. *Why this matters:* when the steps are known ahead of time, one
planning call plus one writing call is enough. The steps in between are ordinary
Python, so they cost no model calls however many there are.

**Step 3: run Plan-and-Execute on the incident.**

```python
show_run(plan_and_execute(llm, TASK_INCIDENT), check_incident)
```

Expect `Check: FAIL`. The planner writes every argument before any tool has run,
so it must guess a `query_id` (often a placeholder, which returns
`TOOL ERROR: unknown query_id ...`) or leave `explain_query` out. *Why this
matters:* this is plan rigidity. The value the plan needed only appears in an
observation.

**Step 4: read a ReAct prompt.**

```python
print(build_react_prompt(TASK_INCIDENT, REGISTRY, history=[]))
```

Find the one-step-per-reply rule and the instruction never to write
`Observation:` lines. *Why this matters:* an instruction is a request, not a
guarantee. A model can still write its own "observation" and reason from it, so
your code has to cope.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `Step`, `RunResult`, and
`ParseError` are provided in `lab_support.py` and already imported.

**TODO 1, `parse_step(text) -> Step`.** `Step` has `kind` (`"tool"` or
`"final"`), `thought`, `tool`, `args`, and `answer`. A label counts only at the
start of a line (leading spaces are fine).

1. Discard everything from the first line starting with `Observation:` onward.
   Those are invented observations.
2. In what remains, if there is an `Action:` line, read the JSON object after it
   with `labkit.extract_json`, which tolerates code fences. The object needs a
   `"tool"` string. `"args"` must be an object; if it is missing or `null`, use
   `{}`. Return `kind="tool"`. An Action beats a Final Answer.
3. Otherwise, a `Final Answer:` line gives `kind="final"`, and `answer` is all
   the text after the label, stripped.
4. Raise `ParseError` if there is neither, or if the Action JSON is invalid,
   has no `"tool"`, or has `"args"` that is not an object.
5. `thought` is the text after `Thought:` (up to the Action or Final Answer), or
   `""`.

**TODO 2, `check_call(registry, tool, args) -> list[str]`.** Return error
strings, or `[]` for a valid call. `registry[tool]["params"]` maps each parameter
name to `type`, `required`, and sometimes `enum`.

- An unknown tool returns one message that names it and lists the valid names.
- Otherwise report, in this order: each missing required parameter; each
  unexpected parameter; each type mismatch (`"string"` means `str`; `"number"`
  means `int` or `float`, but not `bool`); each `enum` violation. Check the enum
  only for values of the right type.
- Each of these messages starts with the parameter name in single quotes, for
  example `'week' is required`.

**TODO 3, `react(llm, task, registry, tools, max_steps=8) -> RunResult`.** Each
step makes one model call:

1. `reply = llm.generate(build_react_prompt(task, registry, history))`, then
   parse the reply. `history` starts as `[]`; each entry is
   `{"thought": ..., "action": ..., "observation": ...}`.
2. On `ParseError`, add an entry with `thought` `""`, `action` `None`, and the
   observation `f"FORMAT ERROR: {msg}. {FORMAT_HINT}"`.
3. On a final step, return with `stopped_reason="final"`.
4. On a tool step, `action` is `{"tool": ..., "args": ...}`. If the same tool and
   arguments are requested a third time (argument order does not matter), stop
   with `stopped_reason="loop_detected"` without running it.
5. Run `check_call`. If it reports errors, the observation is
   `"TOOL ERROR: " + "; ".join(errors)`. Otherwise call `tools[tool](**args)` and
   store `str(result)`. Catch any exception as `f"TOOL ERROR: {exc}"`.
6. After `max_steps` model calls, stop with `stopped_reason="max_steps"`.

`RunResult` takes `answer` (`None` unless final), `stopped_reason`, `steps` (your
history), `llm_calls`, and `tool_calls`. `tool_calls` counts calls that reached a
tool function, including ones that raised; calls rejected by `check_call` do not
count.

Then try `show_run(react(llm, TASK_INCIDENT), check_incident)` and run
`compare(llm)` (provided). It prints a four-row table, two patterns by two
tickets, with PASS or FAIL, model calls, tool calls, and why each run stopped.

### Hint Ladder

**Hint 1 (Gentle):** Your loop's only source of truth is what *your code*
observed. Anything the model claims happened is just text. What should happen to
it?

**Hint 2 (Moderate):**

- TODO 1: walk `text.splitlines()`, stop at the first line that starts with
  `Observation:`, and look for your labels only in the lines you kept.
- TODO 2: walk `registry[tool]["params"]` once per kind of error, so the order
  comes out right.
- TODO 3: one `for` loop over `range(max_steps)` with a `Counter` of
  `(tool, json.dumps(args, sort_keys=True))`.

**Hint 3 (Strong):** Pseudocode for `react`:

```text
history = []; seen = Counter(); tool_calls = 0
for each step up to max_steps:
    reply = llm.generate(prompt)           # count this call
    try: step = parse_step(reply)
    except ParseError as exc: add FORMAT ERROR to history; continue
    if step.kind == "final": return RunResult(step.answer, "final", ...)
    key = (step.tool, json.dumps(step.args, sort_keys=True)); seen[key] += 1
    if seen[key] == 3: return RunResult(None, "loop_detected", ...)
    errors = check_call(registry, step.tool, step.args)
    observation = errors, or the tool's result, or the exception
    add {thought, action, observation} to history
return RunResult(None, "max_steps", ...)
```

For TODO 2, remember that `isinstance(True, int)` is `True`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=3)`: all
      19 Layer 1 tests print `ok` (3 guided, 5 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the `TestLive` tests pass: ReAct finds the root cause within
      8 model calls in at least 1 of 2 runs; Plan-and-Execute gets the report
      right with exactly 2 model calls in at least 1 of 2 runs; and when both
      patterns get the report right, ReAct used more calls. That last test runs
      last and says `skipped` if either pattern got the report wrong, or if
      repeated runs left too few calls for it. Layer 2 makes about 12 calls when
      the first runs pass, and never more than 20.
- [ ] `compare(llm)` prints four rows with no `TODO`, the ReAct incident row says
      `PASS`, and the call counts printed by `labkit.report()` add up to 60 or
      fewer.

Replies are cached, so running `compare(llm)` again replays the same runs.
`compare(llm, trials=3)` asks the model afresh each time, at about 40 more calls.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs the
reference solution's `compare(llm)`. Read its table and answer:

1. Which pattern would you fund for the weekly report, and what is the ratio of
   model calls between the two?
2. Why did Plan-and-Execute fail the incident?
3. What would you risk by removing the step limit?

<details>
<summary>Answers</summary>

1. Plan-and-Execute: 2 calls. ReAct needs at least 4 for the same report (one for
   each of three services, then the answer), and 5 if it lists the services
   first, so it costs two to two and a half times as much or more. Use the
   figures in your own table.
2. `explain_query` needed the ID `Q-7731`, which appears only in the output of
   `get_slow_queries`. The plan was written before that output existed.
3. A confused model could keep calling until the quota runs out. The repeat guard
   only catches identical requests; the step limit caps everything else at 8
   calls per ticket and reports it as a failure.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the table your run printed: "Here is a table comparing two agent
patterns on two ticket types. As my advisor, which pattern should we standardize
on for each ticket type, and what one metric should we monitor in production?"

## Independent challenge (optional, no solution provided)

1. **Dynamic replanning.** When a Plan-and-Execute step returns `TOOL ERROR`,
   plan again with the observations so far. Measure calls and success on the
   incident.
2. **Reflection with an external check.** After a final answer, use
   `check_incident` as a verifier and give the model one critique round if it
   fails. Compare 1, 2, and 3 rounds.
3. **Tool overload.** Register 20 decoy tools with similar names and count wrong
   tool choices over 5 runs.

## Key Points

- The orchestrator, not the model, owns observations. Discard any observation the
  model writes.
- Bad tool calls are normal. Returning schema errors as observations lets the
  model correct itself instead of crashing the run.
- Every agent loop needs explicit stop reasons: an answer, a step limit, or a
  detected repeat.
- Plan-and-Execute is cheaper when the steps are predictable (2 calls here).
  ReAct is needed when a later step depends on a value that only an earlier
  observation reveals.
- A model that answers early ("add an index") without naming the column fails
  the incident check, and it should: its observations had not yet shown which
  column.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Parse a ReAct step, discarding invented observations | 1.2: invented tool output in ReAct traces | We Do, Step 4; You Do, TODO 1 | `test_lab.py::TestTodo1ParseStep` (all 5); `TestTodo3React.test_todo3_ignores_invented_observation_in_loop` |
| Validate tool calls; return errors as observations | 1.2: schema-driven tool interfaces; argument errors | We Do, Step 1; You Do, TODO 2 and the TODO 3 error path | `test_lab.py::TestTodo2CheckCall` (all 5); `TestTodo3React.test_todo3_bad_args_become_observation` |
| ReAct loop with explicit stop reasons | 1.2: ReAct loop with iteration limit and loop detection | You Do, TODO 3 | `test_lab.py::TestTodo3React` (all 6) |
| Compare patterns and choose one per ticket | 1.2: Plan-and-Execute call efficiency and plan rigidity | We Do, Steps 2 and 3; `compare(llm)` | `test_lab.py::TestLive` (all 3); `TestGuided.test_plan_with_guessed_id_records_tool_error`; the `compare` table |

## Further reading

- Shunyu Yao et al., "ReAct: Synergizing Reasoning and Acting in Language
  Models," ICLR 2023, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629).
- Lei Wang et al., "Plan-and-Solve Prompting: Improving Zero-Shot
  Chain-of-Thought Reasoning by Large Language Models," ACL 2023,
  [arXiv:2305.04091](https://arxiv.org/abs/2305.04091). A plan-first prompting
  method related to, but simpler than, the Plan-and-Execute agent in this lab.
- Noah Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement
  Learning," [arXiv:2303.11366](https://arxiv.org/abs/2303.11366). Background for
  challenge 2.
