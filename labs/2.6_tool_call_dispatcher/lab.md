---
title: "Build a Tool-Call Dispatcher That Works With and Without Native Function Calling"
chapter: "2.6"
knowledge_items:
  - "2.6: function calling round trip: the model only proposes tool calls (ids, names, JSON-string arguments); the application executes them and returns one tool message per tool_call_id before the final answer"
  - "2.6: model tool-call recommendations are untrusted input: validate the tool name, parse the arguments, and check JSON Schema constraints (required, types, enums, ranges) before execution"
  - "2.6: parallel function calling: independent calls from one model turn run concurrently; side-effecting or shared-state calls run sequentially"
  - "2.6: tool chaining with sequential dependencies: state carried in the messages array, success validated before dependent steps, cascading failures prevented"
  - "2.6: tool_choice control (auto, none, required, named function) and OpenAI-compatible endpoint configuration (same code across providers by changing base_url, as with NIM)"
prerequisites:
  - "Chapter 2.6 read first; the 1.2 lab is helpful, not required"
  - "Comfortable reading Python functions, dicts, and JSON"
  - "A Google account for Colab (no API key needed); an optional free Gemini API key in Colab Secrets to see native function calling"
learning_objectives:
  - "Validate a model-proposed tool call (tool name, JSON-string arguments, schema constraints) and turn every problem into an error result instead of a crash"
  - "Execute one model turn's tool calls so every tool_call_id gets exactly one tool message, read-only calls overlap, and side-effecting calls run in order and stop after a failure"
  - "Implement the tool-calling round trip, with tool_choice applied only to the first round, so the same code runs on native function calling and on a prompted-JSON adapter"
  - "Compare native and prompted paths and tool_choice settings by success, model calls, and calls per turn"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit and by the native adapter; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.6: Tool-Call Dispatcher

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.6_tool_call_dispatcher/lab.ipynb)

> **Synthetic data only.** Every permit, address, inspector, and office in this
> lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Check a tool call that a model proposed (tool name, arguments written as JSON
   text, schema limits) and turn every problem into an error result instead of a
   crash.
2. Run all the calls in one model reply so that every call id gets exactly one
   answer, lookups happen at the same time, and changes happen one at a time and
   stop after a failure.
3. Write the tool-calling round trip once and run it both on native function
   calling and on a model that can only write JSON text.
4. Compare the two paths, and the `tool_choice` settings, by success, model calls
   and calls per reply.

## Scenario

You are on the digital services team for *PermitDesk*, the assistant of a
fictional county permit office, which answers applicants and books inspections.
The prototype trusted the model's tool calls: it crashed on a misspelled tool
name, answered only the first of three permit lookups, and once emailed an
applicant about an inspection that was never booked. Write the dispatcher that
sits between any model and the office's tools, so the same code is safe whether
calls arrive through native function calling or from a model that can only write
JSON text.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). The next code cell prints the paths you
can use:

- `paths: prompted (colab_ai/<model>)`: the model writes its tool calls as JSON
  text. This is enough for everything that is graded.
- `paths: native (<backend>/<model>, base_url=<url>)`: real function calling. In
  plain Colab you see a `SKIP: no tools backend` line instead. To add this path,
  save a free `GEMINI_API_KEY` in Colab Secrets (key icon, left sidebar) and
  rerun the cell. Never paste a key into a cell or a file.

The Colab machine is temporary, so download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. For the model steps you also need one backend
(a free `GEMINI_API_KEY`, or Ollama with a model that supports tools; see
`labs/_kit/README.md`). Without one, everything except the model steps and Layer
2 still works.

```bash
cd labs/2.6_tool_call_dispatcher
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other files are provided:

| File | What it holds |
|---|---|
| `permit_office.py` | The made-up permits and inspectors, the five tools, and the answer checkers |
| `toolproto.py` | The message format and two model adapters, native and prompted JSON |
| `toolviews.py` | The printouts and the comparison table |
| `fixtures/` | Hand-written sample model replies, so the tests run without a model |

Both adapters are *turn functions*: `turn_fn(messages, tool_choice)` returns a
`Turn` holding the assistant message to keep, a list of
`ToolCall(id, name, arguments)`, and any text. `arguments` is JSON text. Your
code never sees which adapter produced the turn.

## We Do: from a proposal to an answer

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
import toolproto, toolviews          # import toolproto first
import labkit

llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
paths = toolproto.available_paths(llm, toolproto.connect_tools())
```

**Step 1: read the contract.** Run `toolviews.show_tools()`, then
`toolviews.show_wire()`. The first lists five tools: three only read, two change
something. The second shows a native reply: `finish_reason: 'tool_calls'`, three
ids (`call_a1` to `call_a3`), and `arguments` as **strings**. *Why this
matters:* the model's output is a proposal written as text. Running it is your
decision. Note also that the "parallel safe" flag is kept in `PARALLEL_SAFE`,
outside the tool schemas that are sent to the model, because providers accept
different schema keywords.

**Step 2: one round trip, offline.** Run `toolviews.demo_round_trip()`. It prints
six messages: the user's question, one assistant message with three tool calls,
three `tool` messages matched by id, and the assistant's answer. *Why this
matters:* every call id needs exactly one `role: "tool"` reply before the next
request. The chapter's first code example answers only `tool_calls[0]`, which is
enough only while the model asks for one thing at a time. This demo runs the
calls without checking them, which is safe only because the replies are scripted.
You will fix that.

**Step 3: one live turn per path** (one model call per path; skip steps 3 and 4
if you have no model). Run `toolviews.one_turn_per_path(paths)`. *Why this
matters:* both paths give the same kind of `Turn`. On the prompted path the ids
(`call_1`, `call_2`, ...) are assigned by the lab, because plain text has none.

**Step 4: `tool_choice`** (4 model calls). Run
`toolviews.compare_tool_choice(paths.get("native") or paths["prompted"])`. It
asks a question that needs no tool under `"auto"`, `"none"`, `"required"`, and a
named function (`get_fee_quote`), and prints the calls and their arguments. Look
at what the model puts in the arguments when it is pushed to call a tool.
*Why this matters:* forcing a tool can make the model invent arguments, and
`"required"` kept on every round could never end in an answer. Support differs: on
the prompted path `tool_choice` is only one instruction line that the model may
ignore, and some servers do not support the parameter (Ollama's OpenAI
compatibility page lists `tool_choice` as unsupported). A setting the server
rejects prints `ERROR`.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `check_call(call, specs)`.** `specs` is `index_specs(TOOLS)`: tool name
to its `function` object. Return `(arguments_dict, None)` for a call that may
run, or `(None, error_message)`. Report only the first of these that applies, in
this order:

| Problem | Error message |
|---|---|
| `call.name` is not in `specs` | `unknown tool '{name}'; valid tools: {all tool names, sorted, comma-separated}` |
| `json.loads(call.arguments)` fails | `arguments are not valid JSON: {the exception's message}` |
| The parsed value is not a dict | `arguments must be a JSON object, got {type name}` |
| Keys that are not in `parameters["properties"]` | `unexpected argument '{key}'` for each, sorted, joined with `"; "` |
| `labkit.validate(args, parameters)` returns errors | `invalid arguments: {those errors joined with "; "}` |

**TODO 2, `execute_calls(calls, specs, registry, parallel_safe)`.** `registry`
maps a tool name to the function to run. Return one
`{"role": "tool", "tool_call_id": call.id, "content": ...}` per call, **in the
order of `calls`**. The content is `json.dumps(result)`, or
`json.dumps({"error": message})`.

- Check every call with `check_call`. A refused call is never executed.
- A call is read-only when `parallel_safe.get(call.name, False)` is true. A name
  that is not listed, such as a misspelled tool, counts as side-effecting.
- Run the accepted read-only calls **at the same time**.
- Then handle the side-effecting calls **one at a time, in order**. Once one of
  them fails (refused, or its tool raised), do not run any later side-effecting
  call from this reply. Answer each of those with
  `skipped: earlier side-effecting call {id of the failed call} failed`.
- A tool that raises gives the error `{exception type name}: {message}`.
- Use a plain `def`. Do not use `asyncio` (Colab already runs an event loop).

**TODO 3, `run_tool_loop(turn_fn, question, specs, registry, parallel_safe, *, tool_choice="auto", max_rounds=6)`.**

- Raise `ValueError` if `max_rounds < 1`.
- Start with `messages = [user_message(question)]`.
- Each round, call `turn_fn(messages, choice)`. `choice` is `tool_choice` in the
  first round and `"auto"` after that.
- Append `turn.assistant_message` **unchanged** (the same object, not a rebuilt
  copy). Some providers put fields in it that must be sent back.
- If the turn has no calls, stop: `stopped_reason` is `"final"` and `answer` is
  `turn.text or ""`. Otherwise add the messages from `execute_calls` and go on.
- After `max_rounds` replies, stop with `"max_rounds"` and `answer=None`.
- Return the provided `RunResult`: `answer`, `stopped_reason`, `rounds` (model
  replies used), `tool_calls` (calls proposed, refused ones included), `errors`
  (the content strings that carry an `error`), `max_parallel` (the most calls in
  one reply), and `messages`.

Then run `toolviews.compare_paths(starter, llm, tool_llm)` (the notebook has a
cell for it; `python3 starter.py` also runs it once the TODOs are done). For each
path you have, it books an inspection and looks up three permits, and prints one
row per task.

### Hint Ladder

**Hint 1 (Gentle):** Treat every call as a form filled in by a stranger. Every
id deserves exactly one answer, even "no".

**Hint 2 (Moderate):**
- TODO 1: `json.JSONDecodeError`, a set difference, `labkit.validate`.
- TODO 2: fill a dictionary from the call's *position* in the list to its
  content, handling the read-only calls first and the side-effecting calls
  second. Then read the dictionary in order. `ThreadPoolExecutor` runs the
  read-only batch.
- TODO 3: one `for` loop over the rounds, with an early `return`.

**Hint 3 (Strong):**
- TODO 2: write a small `run(position)` that returns `(succeeded, content)` and
  never raises. Use `pool.map(run, read_positions)` for the reads. For the other
  calls keep `failed_id`; once it is set, write the skip error instead of calling
  `run`.
- TODO 3: with `for number in range(1, max_rounds + 1)`,
  `choice = tool_choice if number == 1 else "auto"`. An error content is one where
  `"error" in json.loads(content)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=2)`: all 23
      Layer 1 tests print `ok` (5 guided, 6 for each TODO), with no edits to
      `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass on the path the output names
      (native if you have a tools backend, otherwise prompted). The booking task
      must end in the right office state in at least 2 of 3 runs; the
      three-permit task runs once. Layer 2 makes at most 18 model calls. A
      skipped test is not a pass.
- [ ] `compare_paths` prints no `TODO`. Its first line reads
      `Tool time for 3 status lookups: sequential ... s, yours ... s` with
      *yours* at 0.45 s or less (sequential is about 0.9 s). On at least one path,
      both tasks show `PASS` with `0` unanswered ids.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. Layer 2 depends on a real model. If it fails while Layer 1 passes, read the
reason it prints: `stopped: max_rounds` on the three-permit task usually means the
model asked for one permit per reply, which leaves no round for the answer. Run
it again, or try the other path. One run of the whole notebook uses at most 59
model calls; rerunning cells adds to that.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The cell under *Analyst path*
runs the reference solution's `analyst_report(llm, tool_llm)`: a scripted round
trip, a scripted booking that fails (both offline), and the comparison table for
one path. Read them and answer:

1. How many model calls did the three-permit question (`parallel`) take, and how
   long did the three lookups take?
2. In the scripted failed write, why was no email sent?
3. If the office moved to an in-house model server, would its business rules
   change?

<details>
<summary>Answers</summary>

1. Read the `Model calls` column of the `parallel` row. Two is usual: one reply
   asking for all three lookups and one with the answer. A model that looks them
   up one at a time takes four. The timing line shows about 0.3 s instead of
   0.9 s, because the lookups ran at the same time.
2. The booking failed because PRM-1042 is still pending review, so the notice in
   the same reply was skipped. Otherwise the applicant would have been told about
   an inspection that does not exist.
3. No. Only the adapter and its `base_url` change. The checks, the rule about
   changes, and the tools stay the same.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Our permit assistant's tool
dispatcher printed this table. As my advisor, which two controls should we require
before an assistant may book appointments?"

## Independent challenge (optional, no solution provided)

1. **Descriptions matter.** Rename `get_permit_status` to `lookup` with the
   description "Get data". Count wrong-tool and invalid-argument calls over 5
   runs of each version.
2. **Schema support.** Add a `"pattern"` to `permit_id`. Does your provider
   accept it? Note that `labkit.validate` ignores `pattern`, so who enforces it?
3. **A precondition in code.** The dispatcher stops later changes only within one
   reply, and only in the order the model listed them: a notice listed first, or
   sent in a later reply, still goes out. Make `send_notice` require the booking
   id of a real booking, and test that an unbooked permit gets no notice.
4. **Generated schemas.** Generate `TOOLS` from an OpenAPI 3 snippet.
5. **Another provider.** With an NVIDIA API key, set `LAB_LLM=nvidia` before
   connecting and rerun `compare_paths`.

## Key Points

- The model proposes; your code decides. Check every call locally, whatever the
  provider claims to enforce.
- Every `tool_call_id` gets exactly one tool message, errors included.
- Independent reads can overlap (about 0.3 s instead of 0.9 s). Changes run in
  order, and a failed change stops the later ones in the same reply: no notice for
  a booking that did not happen. A rule that must hold across replies belongs in
  the tool itself.
- Keep the provider's assistant message unchanged. Gemini 3 and 4 models attach
  thought signatures to function calls and reject the next request if they are
  not sent back.
- `tool_choice` steers the first decision only; after that, let the model answer.
- A new `base_url` (Gemini, Ollama, NIM) or prompted JSON changes the adapter,
  not the dispatcher.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate proposed calls | 2.6: tool-call recommendations are untrusted input | We Do, Steps 1 and 4; You Do, TODO 1 | `test_lab.py::TestTodo1CheckCall` (all 6); `TestTodo3RunToolLoop.test_todo3_bad_calls_recover` |
| Execute one reply safely | 2.6: parallel function calling; tool chaining (success before dependent steps) | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2ExecuteCalls` (all 6); `compare_paths` timing line |
| One round trip on both paths | 2.6: function calling round trip; endpoint configuration | We Do, Steps 2 and 3; You Do, TODO 3 | `test_lab.py::TestTodo3RunToolLoop` (all 6); `TestLive` (both) |
| Compare paths and settings | 2.6: tool_choice control and endpoint configuration; tool chaining | We Do, Steps 3 and 4; `compare_paths` | `compare_tool_choice` and `compare_paths` tables; `TestLive` (both) |

## Further reading

- OpenAI, "Function calling,"
  <https://developers.openai.com/api/docs/guides/function-calling>.
- Google, "OpenAI compatibility" (Gemini API),
  <https://aistudio.google.com/docs/openai>.
- Google, "Thought signatures,"
  <https://aistudio.google.com/docs/thought-signatures?generate-content=true>.
- NVIDIA, "Tool Calling and MCP Integration" (NIM for LLM and VLM),
  <https://docs.nvidia.com/nim/large-language-models/advanced-use-cases/tool-calling-and-mcp>.
- Ollama, "OpenAI compatibility,"
  <https://docs.ollama.com/api/openai-compatibility>.
- Python documentation, "concurrent.futures,"
  <https://docs.python.org/3/library/concurrent.futures.html>.
