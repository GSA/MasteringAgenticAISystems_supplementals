---
title: "Build a LangChain Permit-Desk Agent Whose Tools Explain Themselves, Survive Errors, and Remember the Conversation"
chapter: "2.3"
knowledge_items:
  - "2.3: tool description quality (what it does, when to use it, input format, return value, examples) as implicit prompt engineering that drives tool selection"
  - "2.3: graceful degradation in tools: descriptive error messages returned as observations instead of raised exceptions, so the agent can retry or ask"
  - "2.3: zero-shot versus conversational agents: conversation memory injected into the next prompt enables follow-up questions"
  - "2.3: the framework agent loop (AgentExecutor, now langchain.agents.create_agent) that parses tool calls, runs tools, feeds observations back, and stops on a final answer or a call limit, and its linear-workflow boundary"
prerequisites:
  - "Chapter 2.3 read first; the 1.2 lab (hand-written ReAct loop) helpful, not required"
  - "Comfortable reading Python functions, decorators, and docstrings"
  - "A Google account for Colab (no API key needed), or Python 3.11+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Write tool descriptions that state purpose, when to use the tool, input format, return value, and an example, and show they steer the model's first tool call"
  - "Make a tool fail gracefully: raise ToolException with a corrective message, enable handle_tool_error, and return not-found as a normal result"
  - "Run a create_agent desk as a zero-shot agent and as a conversational agent on one thread_id, and read its message trace for model calls, tools used, tool errors, and stop reason"
  - "Explain what create_agent does that a hand-written loop must do, and name the signals that call for LangGraph instead"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "langchain==1.5.2"
  - "langchain-core==1.9.2"
  - "langgraph==1.2.25"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.3: Permit-Desk Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.3_permit_desk_agent/lab.ipynb)

> **Synthetic data only.** Riverbend City, its handbook, notices, and permits are
> made up. Do not paste agency data into the lab, a prompt, or the notebook. If
> LangSmith tracing is switched on in your shell (`LANGSMITH_TRACING=true`),
> unset it: agent runs would be sent to that service.

## Objectives

By the end of this lab you will be able to:

1. Write tool descriptions that tell a model what a tool does, when to use it,
   what to pass in, and what comes back, and check that they steer its first
   tool call.
2. Make a tool fail helpfully, so the model can retry or ask instead of the run
   crashing.
3. Run the same agent with and without memory, and read from its messages how
   many model calls it made, which tools it used, what failed, and why it
   stopped.
4. Say what `create_agent` does for you, and when to move to LangGraph instead.

## Scenario

You support the fictional Riverbend City permit help desk, where a LangChain
agent answers residents from three tools: the permit handbook, the weekly
notices, and the permit records system. In its trial week it told a resident the
fence-fee waiver still applied (a notice suspended it on 2026-11-01), crashed
when the records system timed out, and forgot which permit "its inspection"
meant. Fix the tools and the conversation handling before the desk opens on
Monday 2026-12-07.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. Google's published Colab package list (2026-12-04) already includes
`langchain` 1.5.2 and `langgraph` 1.2.25. The install moves `langchain-core` from
1.8.5 up to 1.9.2, and the kit's `openai==2.30.0` pin replaces Colab's newer
`openai` 2.54.0 with an older one, in this temporary machine only. If Colab asks
you to restart the session, restart and run the first cell again. The Colab
machine is temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.11+ (`langchain` 1.5 does not install on 3.10) and
one model backend (a free `GEMINI_API_KEY`, or Ollama; see
`labs/_kit/README.md`). Without one, the offline tests and We Do step 1 still
work.

```bash
cd labs/2.3_permit_desk_agent
pip install -r requirements.txt
python3 starter.py     # prints both tool catalogs and your unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your work: TODO 1, 2, and 3 |
| `desk_env.py` | The handbook, notices, records system, trial-week tools, description checker, and printing. Read it; do not edit it |
| `desk_model.py` | Lets a text-only model call tools by prompting for JSON. Read it; do not edit it |
| `solution.py` | Reference answer |

Plain `colab_ai` cannot set temperature (the chapter's Step 2), so the live
checks pass on "k of n" trials. It has no tool-calling interface either, which is
why `desk_model.py` exists.

The chapter uses LangChain's older names. `langchain` 1.5.2 no longer has them:

| In the chapter | In this lab |
|---|---|
| `AgentExecutor`, `initialize_agent`, `AgentType` | `langchain.agents.create_agent` |
| `max_iterations` | `ModelCallLimitMiddleware(run_limit=...)` |
| `ConversationBufferMemory` | a checkpointer (`InMemorySaver`) plus a `thread_id` |
| `chat_history` and `agent_scratchpad` | the thread's list of messages |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder.
The shell needs the model connection first:

```python
import starter
import labkit
llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
```

(`starter` puts `labs/_kit` on the path, so import it first.)

**Step 1: what the model sees.**

```python
import json
import desk_env
from langchain_core.utils.function_calling import convert_to_openai_tool

_ = starter.show_tools(desk_env.poor_tools())
_ = starter.show_tools([starter.search_handbook])
print(json.dumps(convert_to_openai_tool(starter.search_handbook), indent=2))
```

The first call prints the trial week's catalog exactly as it goes into the
prompt, then 15 lint problems. The second prints one tool and `lint OK`. The
third prints the same tool as JSON. *Why this matters:* an API with native
function calling (the chapter's OpenAI Functions agent) receives that JSON.
`colab_ai` has no such API, so `desk_model` writes the same name, description,
and parameters into the prompt. Either way, the model never sees your Python:
the name, the description, and the parameter list are all it knows.

**Step 2: the loop you no longer write.**

```python
import inspect
from desk_model import desk_model
from langchain_core.messages import HumanMessage

print(inspect.getsource(starter.build_desk))
desk = starter.build_desk(desk_model(llm), [starter.search_handbook])
result = desk.invoke(
    {"messages": [HumanMessage("Do I need a permit for a 5-foot backyard fence?")]},
    {"configurable": {"thread_id": "wedo-2"}},
)
starter.print_trace(result["messages"])
```

This makes up to 3 model calls. A typical trace has four lines, though your
model's wording will differ:

```text
HUMAN: Do I need a permit for a 5-foot backyard fence?
AI -> search_handbook {"query": "..."}
TOOL[success]: [HB-2.1] Fences: a permit is required for any fence taller than 4 feet. ...
AI: Yes. ...
```

*Why this matters:* that list is the chapter's agent scratchpad. `create_agent`
parsed the model's reply, ran the tool, fed the result back, and stopped on a
final answer. In the 1.2 lab you wrote all of that yourself.

What it does *not* give you is a flow of your own design: it runs one cycle,
model to tools and back. The chapter's signals to move to LangGraph (the 2.2
lab) are repeating a step until a check passes, state more structured than a
message list, branching on what a tool returned, and debugging step by step.

**Step 3: a tool that kills the run.**

```python
_ = starter.demo_fragile(llm)
```

The trial-week desk is asked "What is the status of permit 977 from this year?"
(up to 2 model calls). Its tool description never mentions the ID format, so a
model usually passes something the records system does not know, and you see:

```text
RUN CRASHED: TypeError: cannot unpack non-iterable NoneType object
```

You may see `TimeoutError` instead, or a trace showing that the model did
something else, such as asking for the full number. *Why this matters:* by
default, `create_agent` 1.5.2 hands the model only argument-validation errors
(and unknown tool names). Any other exception from inside a tool ends the run.
Handling failures gracefully is the tool author's job.

**Checkpoint:** `python3 test_lab.py` shows the seven `TestGuided` tests passing,
the three `TestTodo1Descriptions` tests reported as `FAIL`, nine TODO 2 and
TODO 3 tests reported as `ERROR` with `NotImplementedError`, and three
`TestLive` tests skipped. The failures and errors are your worklist.

## You Do (Independent)

### Task

Edit `starter.py`. Keep the names and signatures: `test_lab.py` calls them
directly. The imports you need are already there.

**TODO 1: the descriptions.** Rewrite the docstrings of `search_notices` and
`get_permit_status`. Each must pass `desk_env.lint_description`: at least 25
words, the phrase "Use this when", every argument named, the word "Returns", and
"e.g." or "example". `search_notices` must say how it relates to the handbook.
`get_permit_status` must state the format `RB-YYYY-NNNNN` with a worked example.
The lint only checks the shape; the live test checks the effect.

**TODO 2: `get_permit_status(permit_id: str) -> str`**, then set
`get_permit_status.handle_tool_error = True` below the function.

- Normalize with `strip().upper()`.
- If the result is not a full match of `RB-\d{4}-\d{5}`, raise `ToolException`
  with a message that contains `RB-YYYY-NNNNN` and an example ID.
- If `RECORDS.lookup(pid)` raises `TimeoutError`, raise `ToolException` with a
  message that contains "Retry".
- If the lookup returns `None`, *return* (do not raise)
  `"No permit found with ID <pid>. Ask the user to check the number."`
- Otherwise the lookup returns `(type, status, date)`; return
  `"<pid>: <type> permit, status <status>, inspection <date>."`

**TODO 3: `ask(agent, question: str, thread_id: str | None = None) -> Turn`**

- A blank question raises `ValueError` before any model call.
- Use `thread_id`, or `"oneshot-" + uuid.uuid4().hex[:8]` when it is `None`
  (a new thread each time: the chapter's zero-shot agent).
- Invoke the agent with `{"messages": [HumanMessage(question)]}` and
  `{"configurable": {"thread_id": tid}}`.
- Look only at the messages after the last `HumanMessage` and fill a `Turn`:

| Field | Value |
|---|---|
| `answer` | content of the last `AIMessage` if it has no tool calls, else `""` |
| `tools_called` | the names of the tool calls, in order |
| `tool_errors` | number of `ToolMessage`s with `status == "error"` |
| `stopped` | `"call_limit"` if `answer` starts with `LIMIT_PREFIX`, else `"final"` |
| `model_calls` | number of `AIMessage`s, minus 1 on `"call_limit"` (the middleware added that message) |
| `thread_id` | the thread you used |
| `thread_messages` | `len(result["messages"])` |

**Then compare the two desks.** In the notebook, or in your shell after
`importlib.reload(starter)`:

```python
rows = starter.compare(llm)
```

It asks both desks three questions (up to 18 model calls) and prints a table
and the answers. The trial-week desk starts a new thread for each question; yours
keeps one thread for all three. Until TODO 3 works, every row says `TODO 3`.

### Hint Ladder

**Hint 1 (Gentle):** The model reads only the catalog line, never your Python.
What would a new clerk need to know to pick this tool and fill in its argument?
When a tool fails, who should hear about it: the resident, the model, or a stack
trace?

**Hint 2 (Moderate):** TODO 1 is five sentences: what, when, input format,
returns, example. Re-run `starter.show_tools(starter.desk_tools())` until it
prints `lint OK`. TODO 2 needs `re.fullmatch`, `raise ToolException(...)`,
`except TimeoutError`, and then the attribute below the function. For TODO 3,
invoke, find the index of the last `HumanMessage`, and slice after it.

**Hint 3 (Strong):** A permit that is not found is an answer, not an error. For
TODO 3:

```python
msgs = result["messages"]
last = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
new = msgs[last + 1 :]
ais = [m for m in new if isinstance(m, AIMessage)]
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

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=3)`: all 19
      Layer 1 tests print `ok` (7 guided, 3 for TODO 1, 5 for TODO 2, 4 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, all three `TestLive` tests pass (at most 19 model calls).
      This counts whenever a model backend exists, which is always the case in
      Colab. Your descriptions pick the right tool and ID format in at least 2 of
      3 trials; the trial-week description cannot produce the full ID; and in at
      least 1 of 2 trials your desk retries after the timeout and then answers
      the follow-up.
- [ ] `starter.compare(llm)` shows no `TODO`; your desk (`yours`) passes at least
      2 of the 3 questions with no `CRASH`; and the call counts that
      `labkit.report()` prints (Layer 2 gets its own line) add up to 60 or fewer
      for one pass through the notebook.

The `compare()` rows depend on your model. When every reply follows the expected
path (the recorded replies in `fixtures/replies.json`), it prints:

```text
| Desk | Question | Result | Model calls | Tools used | Tool errors | Thread messages |
|---|---|---|---|---|---|---|
| poor | Q1 | FAIL | 2 | search_handbook | 0 | 4 |
| poor | Q2 | CRASH TypeError | 1 | - | - | - |
| poor | Q3 | FAIL | 1 | - | 0 | 2 |
| yours | Q1 | PASS | 2 | search_notices | 0 | 4 |
| yours | Q2 | PASS | 3 | get_permit_status x2 | 1 | 10 |
| yours | Q3 | PASS | 1 | - | 0 | 12 |
```

`PASS` and `FAIL` come from a keyword check of each answer, so read the answers
printed under the table too. Failing tests are named after their TODO:
`test_todo1_*` checks TODO 1, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report failures, which is expected: they are the unfinished TODOs. Scroll to the
Analyst path cell near the end, which runs the reference solution's `compare()`.
Read its table and answers, then answer:

1. Which desk answered the waiver question (Q1) correctly, and from which source?
2. What happened on permit 977 (Q2) on each desk?
3. Look at "Thread messages" on your desk's three rows. When does keeping the
   chat history stop being enough?

<details>
<summary>Answers</summary>

1. The `yours` desk, from notice N-2026-047: the waiver has been suspended since
   2026-11-01. Look at "Tools used". The trial-week desk's two search tools have
   the same description, so it has only their names to go on; if it read the
   handbook, it told the resident the fee is still waived. If its row says
   `PASS`, the name alone happened to be enough this time.
2. The trial-week desk usually crashes and the resident gets nothing (its row
   says `CRASH`, or `FAIL` if the model did something else). Yours got a timeout
   message, retried, and answered that the permit is approved with an inspection
   on 2026-12-15: 1 tool error and 3 model calls.
3. The count only grows (4, 10, 12 on the expected path), and every turn sends
   all of it to the model again. History is fine for a short chat. Tracking the
   state of a case, re-checking until something is valid, or routing to a person
   when a condition is met are the chapter's signals to move to LangGraph.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, followed by the table your run printed: "Here is a before/after table for
a city help-desk agent. As my advisor, what tool-documentation and
error-handling standards should we require before any agent goes live, and what
should we monitor?"

## Independent challenge (optional, no solution provided)

1. **Native tool calling.** With a backend that has an OpenAI-style endpoint
   (for example a Gemini key; plain `colab_ai` has none), install
   `pip install "langchain-openai==1.8.7" "openai>=2.45,<3"`. This replaces the
   kit's `openai` pin, so use a throwaway environment. Build `ChatOpenAI` from
   `labkit.openai_compatible(llm)` (`base_url`, `api_key`, `model`; never print
   it), pass it to `build_desk`, and compare model calls and format errors with
   `desk_model`. `labkit.report()` does not count these calls.
2. **Error policy in one place.** Move error handling into
   `ToolErrorMiddleware`: its `on_error` returns the message content, or `None`
   to let the exception propagate. Which exceptions should the model never see?
3. **A decoy.** Add a `search_archive` tool described "Search documents." and
   count how often `probe_selection` still picks `search_notices` for question Q1
   over 5 trials. Set `os.environ["LABKIT_CACHE"] = "0"` first, or the cache will
   repeat one reply five times.

## Key Points

- A description is the model's whole understanding of a tool: what it does, when
  to use it, the input format, what it returns, and an example.
- Raise `ToolException` with a message that says how to fix the problem and set
  `handle_tool_error=True`: the model gets something it can act on, and the trace
  still counts the error. A "not found" answer is a normal result.
- Memory is a thread: reuse the `thread_id` for follow-ups. Every turn sends the
  growing history again.
- `create_agent` owns the parse, run, observe loop and the call limit. Your own
  loops, structured state, or branching on results call for LangGraph.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Descriptions that steer tool selection | 2.3: tool description quality | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1Descriptions` (all 3); `TestLive.test_live_descriptions_steer_selection`; `TestLive.test_live_poor_description_cannot_format_id` |
| Graceful tool failure | 2.3: graceful degradation in tools | We Do, Step 3; You Do, TODO 2 | `test_lab.py::TestTodo2PermitStatus` (all 5); `TestLive.test_live_timeout_retry_and_memory` |
| Zero-shot versus conversational; read the trace | 2.3: zero-shot versus conversational agents | You Do, TODO 3; `compare()` | `test_lab.py::TestTodo3Ask` (all 4); `TestLive.test_live_timeout_retry_and_memory` |
| What `create_agent` does; when to leave it | 2.3: the framework agent loop and its linear-workflow boundary | We Do, Steps 2 and 3; Analyst question 3 | `TestGuided.test_fragile_tool_crashes_agent`; `TestGuided.test_validation_error_returned`; `TestGuided.test_call_limit_ends_run`; the `compare()` table |

## Further reading

Checked 2026-12-07:

- [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1):
  what moved to `langchain-classic`, and `create_agent`.
- [Agents](https://docs.langchain.com/oss/python/langchain/agents): the model and
  tools loop and the parts around it.
- [Tools](https://docs.langchain.com/oss/python/langchain/tools): the `@tool`
  decorator and descriptions. For errors it shows middleware; this lab handles
  them on the tool with `handle_tool_error`.
- [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory):
  checkpointers and `thread_id`.
- [Prebuilt middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in):
  model call limit and tool error middleware.
- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629):
  the reason, act, observe pattern behind the loop.
