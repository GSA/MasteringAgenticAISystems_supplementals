---
title: "Build a Mini Plugin Kernel That Routes Permit Requests to Native and Semantic Functions"
chapter: "2.5"
knowledge_items:
  - "2.5: semantic functions (prompt templates with variable injection) versus native functions (deterministic code), composed inside plugins"
  - "2.5: kernel service registration and dependency injection into plugins, enabling mock-based testing and auditing at invocation points"
  - "2.5: LLM-driven dynamic routing from registered function metadata; description quality drives routing accuracy"
  - "2.5: FunctionChoiceBehavior (Auto, Required, NoneInvoke) and plugin/function filters to constrain routing"
prerequisites:
  - "Chapter 2.5 read first; the 1.2 lab (ReAct and tool schemas) helpful, not required"
  - "Comfortable reading Python classes, dicts, and decorators (managers can use the Analyst path instead)"
  - "A Google account for Colab (no API key needed), or Python 3.11+ locally with one backend from labs/_kit/README.md; optional Semantic Kernel cell: a free Gemini API key"
learning_objectives:
  - "Render a semantic function's prompt template so every declared variable is filled once, missing variables fail loudly, and injected values are never re-rendered"
  - "Compute which functions a kernel advertises under Auto, Required, and NoneInvoke choices with plugin and function filters, rejecting malformed filters"
  - "Route a request through a plugin kernel in which the model proposes a function and the kernel enforces the choice behavior before dispatching to a native or semantic function through injected services"
  - "Measure routing accuracy with clear versus vague function descriptions and decide what to fix before adding plugins"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "semantic-kernel==1.47.0 (optional cell only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 2.5: Mini Plugin Kernel Router

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.5_plugin_kernel_router/lab.ipynb)

> **Synthetic data only.** The county, the people, and the permits in this lab
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Fill a prompt template so that every variable goes in exactly once, a missing
   one stops the call, and text you insert is never treated as template syntax.
2. Work out which functions a model is allowed to see under Auto, Required, and
   NoneInvoke, with plugin and function filters, and reject a filter that is
   written wrongly.
3. Route a request so that the model only *proposes* a function and your code
   decides whether to run it.
4. Measure how much routing depends on function names and descriptions, and
   decide what to fix before adding more plugins.

## Scenario

You support the help-desk copilot for *Riverbend County Permit Services*, a
fictional county office. It started with one permit lookup and now has plugins
for permits, inspections, and applicant messages. Last week it quoted an
inspection date to an applicant who asked about fees. Before any new plugin
ships, show that the kernel routes each request correctly, never runs a function
an agent may not use, and keeps dates and amounts in code, not model text.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.11+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model steps and Layer 2 still works.

```bash
cd labs/2.5_plugin_kernel_router
pip install -r requirements.txt
python3 starter.py     # prints the function catalog, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it holds |
|---|---|
| `starter.py` | Your three TODOs, plus the provided demo and comparison |
| `mini_kernel.py` | The provided kernel, plugins, and routing prompt |
| `permit_desk.py` | The synthetic permits, requests, and descriptions |
| `sk_optional.py` | The optional Semantic Kernel run |

**About Semantic Kernel (checked 2026-12-07).** Microsoft now presents Microsoft
Agent Framework as Semantic Kernel's successor. This lab teaches Semantic
Kernel's plugin ideas with a small kernel you can read in a few minutes, using
its names (`plugin-function`, `Auto`, `Required`, `NoneInvoke`, the `included_`
and `excluded_` filters). Agent Framework keeps described functions as tools,
but it has no plugin concept: you group functions in a class if you want one.

**Optional last cell: real Semantic Kernel.** The notebook ends with an ungraded
cell that is switched off (`RUN_FRAMEWORK = False`). It installs
`semantic-kernel==1.47.0` (a large install of about 90 packages that may require
a runtime restart), registers the same functions, and routes one request with a
plugin filter. It needs native tool calling, which plain Colab AI does not have:
add a free `GEMINI_API_KEY` in Colab Secrets. It makes at most 3 model requests,
which `labkit.report()` does not count. Free-tier prompts may be read by the
provider, so keep to the synthetic data. Locally, after
`pip install semantic-kernel==1.47.0`, run this from the lab folder:

```bash
python3 -c 'import asyncio, sk_optional, labkit; asyncio.run(sk_optional.run_sk(labkit.connect(needs={"text", "tools"}, call_budget=6, required=False)))'
```

**Model calls.** A full run uses about 35 calls and never more than 60 when each
notebook cell runs once.

## We Do: the kernel, its services, and its metadata

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
from starter import *
from permit_desk import PERMITS, RecordsClient
import labkit
llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
```

**Step 1: inspect the catalog.** Run `k = build_kernel(llm)`, then
`print_catalog(k)`. You see five functions: each one's name written as
`plugin-function`, its parameters, whether it is native or semantic, and its
description. *Why this matters:* this list is all the routing model ever sees.
A native function takes its parameters from the Python signature; a semantic
function takes them from the `{{$name}}` variables in its template.

**Step 2: inject a fake records client.**

```python
fake = RecordsClient({"BP-24-0311": PERMITS["BP-24-0311"]})
k2 = build_kernel(None, records=fake)
print(k2.invoke("permits-get_fee_balance", permit_id="BP-24-0311"))  # 240.0
print(fake.calls)  # [('fee', 'BP-24-0311')]
print(k2.audit)    # one native entry with model_calls 0
```

*Why this matters:* a plugin never builds its own client; the kernel's builder
hands one in. So you can test a plugin offline with a fake, and every call is
recorded in one place. (In Semantic Kernel Python 1.47.0, `Kernel.add_service`
accepts only AI services; data clients go through plugin constructors, as here.)

**Step 3: compare descriptions.** Run `compare_descriptions(llm)` (12 model
calls). It routes six requests twice: once with the clear catalog and once with a
vague one, where the same three record lookups are called `get_permit_data`,
`get_permit_data_v2`, and `fetch_permit`. It prints PASS or FAIL per request,
then `Clear: n/6 · Vague: m/6`. *Why this matters:* the code behind the two
catalogs is the same. Metadata, not code, sets routing quality.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

**TODO 1, `render_template(template, args) -> str`**

- Replace each `{{$name}}` with `args["name"]`. Spaces inside the braces are
  allowed (`{{ $name }}`).
- Insert a `str` as it is, a `dict` or `list` as
  `json.dumps(value, sort_keys=True)`, and anything else as `str(value)`.
- Render in a single pass: an inserted value that contains `{{$x}}` stays as
  literal text.
- Ignore extra args.
- If variables are missing, raise `TemplateError` naming all of them, sorted and
  comma-separated. (Semantic Kernel Python 1.47.0 renders a missing variable as
  empty and only logs a warning; this lab is stricter on purpose.)

**TODO 2, `advertise(kernel, choice) -> list[str]`**

Return the sorted function names the model may see. `choice.filters` is `None`
or a dict with any of the keys `included_plugins`, `excluded_plugins`,
`included_functions`, and `excluded_functions`, each holding a list.

- Raise `ValueError` for:
  - an unknown key;
  - an included and an excluded list of the same kind that are both non-empty;
  - an unknown plugin name;
  - an unknown function name. The message must contain `plugin-function`, to
    tell the caller how names are written.
- An empty list has no effect.
- Apply plugin filters first, then function filters.
- `NoneInvoke` (`choice.mode == "none"`) still advertises.
- If `choice.mode == "required"` and nothing is left, raise `ValueError`.

The strictness matters. In Semantic Kernel Python 1.47.0, a function filter
written with a dot, `permits.get_fee_balance`, raises nothing: it matches no
function, so no tool is sent to the model at all, even under Required.

**TODO 3, `route(kernel, request, choice=FunctionChoice.auto()) -> RouteResult`**

Get `names = advertise(kernel, choice)`, then ask the model with
`pick(kernel.get_service("chat"), request, [kernel.functions[n] for n in names], choice.mode)`.
The decision is a dict with `function` (a name or `None`), `arguments`, and
sometimes `answer`.

Apply these rules in order. A violation leaves `invoked=False` and
`output=None`, and sets `violation` to a message with the given start.

| # | Situation | Result |
|---|---|---|
| 1 | `pick` raises `labkit.JSONError` | violation `invalid JSON: ...` |
| 2 | Mode `none` and a function was chosen | violation `none: model chose <name>; not invoked` |
| 3 | Mode `required` and no function | violation `required: no function chosen` |
| 4 | Any other mode with no function | `output = decision.get("answer", "")`, no violation |
| 5 | The function is not in `names` | violation `not advertised: <name>` |
| 6 | Arguments are not a dict, or `kernel.invoke` raises `KeyError`, `TypeError`, or `ValueError` | violation `invoke error: <the error>` |
| 7 | Otherwise | invoke it, store the result in `output`, set `invoked=True` |

Always fill `advertised` and `chosen` (`chosen` stays `None` when there was no
readable decision).

Then run `demo(llm)`. Part A routes one request under three choice behaviors.
Part B looks up a permit, classifies how urgent a message is, and drafts a reply.

### Hint Ladder

**Hint 1 (Gentle):** The model only proposes. Which function decides what it
sees, and which decides what runs?

**Hint 2 (Moderate):**

- TODO 1: use one regular-expression substitution with a replacement *function*
  and the `VARIABLE` pattern. One pass is then enough by construction.
- TODO 2: start from `sorted(kernel.functions)` and use each function's
  `.plugin`.
- TODO 3: check the mode before you check the name, and wrap only
  `kernel.invoke` in the second `try`.

**Hint 3 (Strong):**

- TODO 1: first
  `missing = sorted(set(template_variables(template)) - set(args))` and raise if
  there are any. Then `VARIABLE.sub(fill, template)`, where `fill(match)` looks
  up `args[match.group(1)]` and converts it by type.
- TODO 2: `f = choice.filters or {}`. Reject bad keys and include/exclude pairs,
  then unknown names. Narrow `names` by plugin, then by function. Raise if a
  required choice leaves nothing.
- TODO 3: `try: decision = pick(...)` with `except labkit.JSONError`, then one
  `if` / `elif` chain that follows the rule order in the table.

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
      19 Layer 1 tests print `ok` (4 guided, 4 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, all three `TestLive` tests pass (at most 20 model calls):
      P1, the clear catalog routes at least 5 of 6 requests and at least 2 more
      than the vague one; P2, a Required choice picks the inspection slot in at
      least 2 of 3 tries; P3, under NoneInvoke nothing is executed. A skipped
      test is not a pass, and an unreadable or failed model reply never counts
      in your favor.
- [ ] `demo(llm)` prints no `TODO` line, Part B's audit shows 1 native and 2
      semantic invocations, and the calls on the `labkit.report()` lines add up
      to 60 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell shows
the clear-versus-vague table and runs the reference solution's demo. Read them
and answer:

1. Should the county fund better function descriptions or more plugins first?
2. Under "Auto, comms only", did the agent run a permit lookup?
3. In Part B, how many model calls and native calls were there, and where do the
   facts in the reply come from?

<details>
<summary>Answers</summary>

1. Descriptions. Compare the two scores on your run: the record lookups behind
   both catalogs are the same, so a gap comes from the metadata. A model that is
   only guessing among three lookups gets about 2 of 6. If your two scores are
   close, your model read meaning into the vague names, which is luck you cannot
   plan on.
2. No. The lookup functions were never advertised. If the model names one anyway,
   the row shows `not advertised` and nothing runs. It may run a function in the
   comms plugin, which that scope allows.
3. Three model calls (1 routing decision and 2 inside semantic functions) and 1
   native call. The only permit facts handed to the reply come from that native
   call, and they hold no date or amount. The template *asks* the model not to
   add any, but no code checks the draft, so a person must read it before it is
   sent.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini together with the table your run printed: "Here is a routing accuracy
table for two versions of our assistant's function descriptions. As my advisor,
what review rule should we adopt before any new plugin goes live?"

## Independent challenge (optional, no solution provided)

1. **Re-ask once.** After a `required:` violation, ask the model one more time.
   Count the violations over 5 runs.
2. **Capability explosion.** Add 15 decoy functions and measure routing accuracy
   again (chapter introduction).
3. **Reuse a plugin.** Register `InspectionsPlugin`, unchanged, in a second
   kernel for a different agent (chapter §When to Choose).
4. **Port to the successor.** Rewrite `PermitsPlugin` with Microsoft Agent
   Framework's `@tool` decorator.

## Key Points

- A semantic function is a prompt template plus a model call. Render it
  strictly, and treat inserted values as data.
- A choice behavior means two things: what the model sees, and what the kernel
  runs. When the model only returns text, your code enforces both.
- A filter that matches nothing can fail silently in a framework, so test what
  is actually advertised.
- Injected services make plugins testable offline and auditable in one place.
- Descriptions are routing code. Fix vague ones before adding plugins.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Render templates strictly | 2.5: semantic vs native functions | You Do, TODO 1; `demo` Part B | `test_lab.py::TestTodo1RenderTemplate` (all 4); `TestTodo3Route.test_todo3_semantic_route` |
| Compute advertised functions | 2.5: FunctionChoiceBehavior with filters | You Do, TODO 2 | `test_lab.py::TestTodo2Advertise` (all 5) |
| Route with enforcement through injected services | 2.5: kernel as service container; dynamic routing | We Do, Step 2; You Do, TODO 3 | `test_lab.py::TestTodo3Route` (all 6); `TestLive` P2 and P3 |
| Measure description quality | 2.5: descriptions drive routing | We Do, Step 3 | `TestGuided.test_compare_descriptions_scores_scripted_picks`; `TestLive` P1 |

## Further reading

All links checked 2026-12-07; the pages and the package change over time.

- Microsoft Learn, "Function Choice Behavior" (choose the Python tab),
  <https://learn.microsoft.com/en-us/semantic-kernel/concepts/ai-services/chat-completion/function-calling/function-choice-behaviors?pivots=programming-language-python>.
- Microsoft Learn, "Semantic Kernel to Microsoft Agent Framework Migration Guide",
  <https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-semantic-kernel/>.
- Microsoft Learn, "Migrating from Stepwise Planner to Auto Function Calling",
  <https://learn.microsoft.com/en-us/semantic-kernel/support/migration/stepwise-planner-migration-guide>.
- PyPI, `semantic-kernel`, <https://pypi.org/project/semantic-kernel/>.
