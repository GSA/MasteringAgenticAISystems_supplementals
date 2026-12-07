---
title: "Build a Supervisor That Enforces Handoff Contracts Across a Five-Agent Help Desk"
chapter: "1.3"
knowledge_items:
  - "1.3: communication ambiguity and format incompatibility at agent handoffs (unit, type, and field-name drift; silent defaults) caught by contract validation at integration boundaries"
  - "1.3: hierarchical (supervisor) orchestration with failure isolation and a fallback hierarchy (repair, deterministic fallback, halt) for graceful degradation"
  - "1.3: redundant and circular delegation between peer agents, and explicit termination through per-request call budgets"
  - "1.3: debugging multi-agent systems from explicit communication trails grouped by correlation ID (root-cause agent and downstream blast radius)"
  - "1.3: Anti-Pattern 1, choosing multi-agent when a single capable agent suffices (coordination overhead and compounding error rates)"
prerequisites:
  - "Chapter 1.3 read first; Lab 1.2 (ReAct loop and tool-call validation) helpful, not required"
  - "Comfortable reading Python functions, dicts, and dataclasses"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Validate an inter-agent handoff message against its envelope and content contract, including units, nullability, and cited-source consistency"
  - "Implement a supervisor step that isolates an agent failure with one repair attempt, a deterministic fallback, or a halt, under a per-ticket model-call budget"
  - "Diagnose an interleaved multi-agent message log by correlation ID: name the root-cause agent, the downstream agents it affected, and any circular delegation"
  - "Compare a five-agent pipeline with a single-agent baseline on accuracy, model calls, and tokens, and state when the multi-agent design is justified"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.3: Handoff Contract Supervisor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.3_handoff_contract_supervisor/lab.ipynb)

> **Synthetic data only.** Every resident, permit, article, and message in this
> lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Check a message that one agent hands to another: who sent it, for which
   ticket, and whether its fields, units, empty values, and cited sources are
   what the receiver expects.
2. Write the supervisor step that contains a failing agent (retry once, use a
   plain-code substitute, or stop the ticket) within a limit on model calls per
   ticket.
3. Read a mixed-up message log one ticket at a time and name the agent that
   caused a failure, the agents it affected, and any loop.
4. Compare five agents with one agent on accuracy, model calls, and tokens, and
   say when the five-agent design is worth it.

## Scenario

You support the *Riverton Permit Help Desk*, a fictional city service where five
AI agents (intake, retrieval, classifier, responder, escalation) answer
residents' tickets about permit fees, inspections, and portal logins. Last month
a $1,250 refund went out without the supervisor approval policy requires, and
nobody could say which agent dropped it. Separately, one ticket bounced between
two agents until a watchdog killed it. You will build the supervisor that checks
every handoff, contains failures, and leaves a trail you can debug. Then you
will decide whether five agents were worth it.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish. Google may use what you send to Colab's AI features to improve its
products, which is one more reason to keep to the lab's synthetic data.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/1.3_handoff_contract_supervisor
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

`colab_ai` has no temperature control; this lab relies on contracts and one
repair attempt instead, which work on every backend.

| File | What it is |
|---|---|
| `starter.py` | The file you edit: three TODO functions and the provided supervisor loop |
| `desk_agents.py` | The five agents, their contracts and fallbacks, and the We Do helpers (read it) |
| `desk_runtime.py` | Ticket outcomes, printed reports, and the comparison (no need to read it) |
| `desk_data.py`, `data/incident_log.json` | Tickets, articles, accounts, and last month's log |

A full run makes about 28 model calls, and at most 58. `labkit` keeps a cache, so
running the same cell twice does not spend calls again. The per-ticket call
counts in this lab's tables count a cached reply too, because the design still
asked for it. To ask the model afresh, delete the `.labkit_cache/` folder in the
lab folder.

## We Do: where the handoffs break

In the notebook, run each step's cell. Locally, `python3 starter.py` runs all
four, or import the functions in a Python shell started in the lab folder
(`from desk_agents import ...`, `from desk_data import TICKETS, load_log`).

**Step 1: count the cost of handoffs.** Run `print_chain_table()`.

| p per step | n = 1 | n = 3 | n = 5 |
|---|---|---|---|
| 0.99 | 0.990 | 0.970 | 0.951 |
| 0.95 | 0.950 | 0.857 | 0.774 |
| 0.90 | 0.900 | 0.729 | 0.590 |

*Why this matters:* the chapter's Anti-Pattern 1 warns of "compounding error
rates". Five handoffs that each succeed 95% of the time jointly succeed about 77%
of the time. This is a simple independence model (each step fails on its own),
but it shows why every added agent has to earn its place.

**Step 2: read the topology.** Run `show_topology()`. It prints the five routes,
what each sender must put in its message, and what the supervisor does when that
sender fails:

- `halt`: the ticket goes to an error queue.
- `fallback`: plain code supplies a substitute and the ticket carries on.
- `repair_then_fallback`: the agent gets one more try, with the errors quoted
  back to it, and then the substitute.

*Why this matters:* the chapter's Anti-Pattern 7 asks for clear roles and
input/output contracts. The design is its "orchestrated core + event-driven
periphery": a supervisor drives the chain, and an escalation is published as an
event that any number of consumers could read.

**Step 3: watch an unguarded failure travel.** Run
`run_unguarded(llm, TICKETS[1], retrieval_version="v2")` (2 model calls). Version
2 of the retrieval agent renamed `articles` to `documents`. Nothing crashes: the
classifier and responder call `.get("articles", [])`, silently get an empty list,
and answer anyway. You will see `articles_seen: 0`. `cited_articles` is usually
`[]`; if the model cites something here, it made the citation up, because it was
shown no articles.

*Why this matters:* the chapter says missing fields can get default values rather
than raising errors, so the problem surfaces far from the actual mismatch.

**Step 4: read last month's log.** Run
`print_log(load_log(), conversation_id="corr-T7")` and find the message where the
$1,250 refund went wrong. *Why this matters:* message passing leaves an explicit
trail of who told whom what. TODO 3 automates the search you just did by eye.

**Checkpoint:** `python3 test_lab.py` shows the seven `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions in `starter.py`, in order, without changing their
names or signatures (TODO 2 and TODO 3 call TODO 1). Everything they need is
already imported.

A **message** is `Message(performative, sender, receiver, conversation_id,
content)`. A **contract** is `{"fields": {name: rule}}`, where a rule has a
`type` and optionally `nullable`, `enum`, `min`, `max`, `unit`, `min_len`, and
`subset_of`. `CONTRACTS[agent_name]` holds the contract for what that agent
sends.

**TODO 1:** `check_handoff(msg, contract, expected=None, context=None) -> list[str]`

Return a list of error strings, `[]` if the message is valid. Check in this
order:

1. **Envelope.** The performative must be `"inform"`. If
   `expected=(sender, receiver, conversation_id)` is given, check the route, then
   the conversation ID.
2. If `msg.content` is not a dict, add the `content:` error and return.
3. **Each field in `contract["fields"]`, in contract order:**
   - missing from the content;
   - `None` when the rule is not `nullable` (a `None` needs no further checks);
   - wrong type, using `field_type_ok(value, rule["type"])` (then stop checking
     this field);
   - not in `enum`;
   - outside `min`/`max` (use `-inf` or `inf` for a bound the rule lacks);
   - shorter than `min_len`;
   - for `subset_of`, one error per list item that is not in
     `context[rule["subset_of"]]`. Skip this check when `context` is `None` or
     lacks that key.
4. **Then** one error for each content key that the contract does not name, in
   sorted order.

Use these exact strings (replace the parts in angle brackets):

```text
envelope: performative '<msg performative>' is not 'inform'
envelope: expected route '<sender>-><receiver>', got '<msg sender>-><msg receiver>'
envelope: conversation_id '<msg id>' does not match '<expected id>'
content: expected an object, got <Python type name>
'<field>': missing required field
'<field>': null not allowed
'<field>': expected <rule type>, got <Python type name>
'<field>': <repr of value> not in <the enum list>
'<field>': <value> outside [<min>, <max>] (unit: <unit>)
'<field>': shorter than <min_len> characters
'<field>': '<item>' was not sent by retrieval
'<key>': unexpected field (not in contract)
```

**TODO 2:** `run_step(spec, receiver, llm, state, corr_id, trace, max_llm_calls) -> dict`

Run one agent under supervision and return the content you accept. `spec` is an
`AgentSpec(name, run, uses_llm, policy)`, and `llm.calls` counts this ticket's
model calls so far.

- Allow 2 attempts if `spec.policy` is `"repair_then_fallback"`, otherwise 1.
- Every attempt appends one **span** (a dict) to `trace`, with the keys
  `correlation_id`, `agent`, `attempt` (1 or 2), `status`, `errors`, and
  `llm_calls` (the model calls made by this attempt).
- On each attempt:
  - If `spec.uses_llm` and `llm.calls >= max_llm_calls`, record status `budget`
    with errors `["llm budget exhausted"]` and stop attempting.
  - Otherwise call `spec.run(llm, state, feedback)` (`feedback` is `None` the
    first time). If it raises any exception, record status `exception` with
    errors `[f"exception: {exc}"]`.
  - Otherwise wrap the result as
    `Message("inform", spec.name, receiver, corr_id, content)` and call
    `check_handoff` with `CONTRACTS[spec.name]`,
    `expected=(spec.name, receiver, corr_id)`, and `context=context_for(state)`.
    The status is `ok` or `violation`.
  - On `ok`, store `state[spec.name] = content` and return it.
  - Otherwise set `feedback` to
    `"Your previous output was rejected: " + "; ".join(errors) + ". Reply with corrected JSON only."`
- When no attempt succeeded:
  - policy `"halt"`: raise `Halt(f"{spec.name}: {errors[0]}")`;
  - any other policy: take `FALLBACKS[spec.name](state)`, append `spec.name` to
    `state["degraded"]`, record one more span with status `fallback` (the last
    attempt number, `errors` `[]`, `llm_calls` 0), store the content in `state`,
    and return it.

**TODO 3:** `diagnose(log, contracts=CONTRACTS) -> dict[str, dict]`

Group the entries by `conversation_id`, keeping conversations in the order they
first appear and entries in log order. For each conversation return:

```text
{"messages": <count>, "root_cause": None or {"agent", "hop", "seq", "errors"},
 "affected": [...], "loop_pairs": [...]}
```

- Check only `inform` entries whose sender has a contract, with
  `check_handoff(Message.from_dict(entry), contracts[sender])` (no `expected`, no
  `context`).
- `root_cause` describes the first entry with errors. `hop` is its 0-based
  position within the conversation, and `seq` is the entry's `seq`.
- `affected` lists the senders of all later entries in that conversation, each
  once, in order, leaving out the root-cause agent. It is `[]` when there is no
  root cause.
- `loop_pairs` is the sorted list of `"sender->receiver"` pairs that occur
  `LOOP_THRESHOLD` (3) or more times.
- Do not change `log`.

When all three work, run these (the notebook has a cell for each; locally,
`python3 starter.py` runs them when a model is available):

1. `print_trace(run_supervised(llm, TICKETS[1], retrieval_version="v2"))`: the
   renamed field is now caught at the retrieval boundary.
2. `compare(llm)`: five agents against one agent on six tickets.
3. `print_diagnosis(diagnose(load_log()))`: last month's three tickets.

### Hint Ladder

**Hint 1 (Gentle):** A supervisor trusts nothing it did not check. For each
handoff, ask three questions. Is this the message I expected, from whom, and for
which ticket? Does it mean what the receiver will assume? And if it fails, should
the ticket stop, retry, or degrade?

**Hint 2 (Moderate):**
- TODO 1: check the envelope first, then walk `contract["fields"].items()`, then
  `sorted(set(content) - set(fields))`. A `None` must be handled before the type
  check.
- TODO 2: one `for attempt in range(1, attempts + 1)` loop. Compare `llm.calls`
  before and after the call to fill the span's `llm_calls`.
- TODO 3: build the `dict[str, list]` grouping first, then use
  `collections.Counter` over `f"{sender}->{receiver}"`.

**Hint 3 (Strong):**
- TODO 2 pseudocode:

```text
errors = []; feedback = None
for a in 1..attempts:
    if spec.uses_llm and llm.calls >= max_llm_calls:
        errors = ["llm budget exhausted"]; trace.append(span(a, "budget", errors, 0)); break
    before = llm.calls
    try:    content = spec.run(llm, state, feedback)
    except Exception as exc:  status, errors = "exception", [f"exception: {exc}"]
    else:   errors = check_handoff(...); status = "ok" if not errors else "violation"
    trace.append(span(a, status, errors, llm.calls - before))
    if status == "ok": state[spec.name] = content; return content
    feedback = ...
after the loop: policy "halt" -> raise Halt(...); otherwise fall back
```

- TODO 1: `isinstance(True, int)` is `True`, which `field_type_ok` already
  handles. Use `-math.inf` and `math.inf` when a bound is missing.
- TODO 3: after you find the root cause at position `hop`,
  `dict.fromkeys(e["sender"] for e in entries[hop + 1:])` keeps each later sender
  once, in order.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 27 tests` and `OK (skipped=2)`: all 25
      Layer 1 tests print `ok` (7 guided, 7 for TODO 1, 6 for TODO 2, 5 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass too: T2 and T6 escalate for the
      right reasons, and the version 2 renaming is contained (at most 16 model
      calls). These test your supervisor, so a poorly formed model reply that it
      repairs or replaces is fine; a failed model call is not. This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] `print_diagnosis(diagnose(load_log()))` prints exactly:

  | Conversation | Root cause | Affected | Loop pairs |
  |---|---|---|---|
  | corr-T7 | classifier at hop 2 | responder, escalation | none |
  | corr-T8 | retrieval at hop 1 | classifier, responder, escalation | none |
  | corr-T9 | none | none | classifier->responder, responder->classifier |

- [ ] `compare(llm)` prints its table with no `TODO` error and no `WARNING` line,
      the pipeline's escalation column is `ok` for at least 5 of the 6 tickets,
      and the `calls` figures that `labkit.report()` prints add up to 60 or fewer.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. With `starter.py` unchanged,
the learner cells say `SKIP` and the self-check cells report errors; that is
expected. The Analyst cell near the end runs the reference solution and prints
the comparison table and the diagnosis table. Read them and answer:

1. Is the single agent good enough on category and escalation accuracy?
2. How many model calls does each design need per ticket, and what does the chain
   table in We Do step 1 say about adding agents?
3. Which agent caused ticket corr-T7's failure, and why did nothing stop the
   $1,250 refund?
4. Ticket corr-T9 broke no contract. What would have stopped it?

<details>
<summary>Answers</summary>

1. Read your own counts. If both of the single agent's counts are within 1 of the
   pipeline's, it is good enough on accuracy, and the five-agent design needs a
   different justification: an escalation rule applied by code and not by a
   model, failures that stay contained, and a trace for each agent. That is the
   test Anti-Pattern 1 asks you to run.
2. The pipeline needs at least 2 calls per ticket and the single agent at least
   1. Five handoffs that each succeed 95% of the time jointly succeed about 77%
   of the time. Check the token row separately: the single agent's one prompt
   carries all eight articles, while the pipeline sends only the retrieved ones,
   so more calls does not have to mean more tokens.
3. The classifier sent the amount as the text `"$1,250"`. Last month's escalation
   agent read that text as 0, so it saw nothing over the $500 limit. A contract
   at the classifier's boundary would have rejected the message. (The escalation
   agent in this lab also treats a non-number as a missing amount and escalates.)
4. A limit that the supervisor enforces on calls or hops per ticket. In this lab
   it is `max_llm_calls=4`.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the comparison table your run printed: "Here is a table comparing a
five-agent help-desk pipeline with a single agent on six synthetic tickets. As my
advisor, should we fund the multi-agent design? What would justify it beyond
accuracy, and what one metric should we watch in production?"

## Independent challenge (optional, no solution provided)

1. **At-least-once events.** Deliver every escalation event twice, and
   de-duplicate by event ID (chapter §Event-Driven Architecture, delivery
   guarantees).
2. **Blackboard race.** With two threads, reproduce a lost update on a shared
   confidence value (two agents add 0.07 and 0.05 to 0.75; one addition
   disappears), then fix it with a lock or a version number (chapter §Shared
   Memory).
3. **Decentralized variant.** Let the responder send a `request` back to the
   classifier, enforce a hop limit, and compare the call counts.
4. **Homogeneous pool.** Take a majority vote over three classifier calls and
   report the accuracy gained per extra call.
5. **Competitive check (no model).** For the Prisoner's Dilemma payoffs 3/5/0/1,
   search best responses for the Nash equilibrium and show it is not the outcome
   with the highest total payoff.

## Key Points

- Following the same protocol is not the same as agreeing: contracts with units,
  empty-value rules, and allowed values turn silent misreadings into named errors
  at the boundary.
- A supervisor isolates failures by policy: repair once, fall back to
  deterministic code, or halt. A fallback that weakens judgment (classifier or
  responder) sends the ticket to a human.
- A run can pass every contract and still loop; call budgets and hop limits, not
  schemas, stop circular delegation.
- Correlation IDs turn an interleaved log into one story per ticket; the root
  cause is the first bad handoff, not the place where the symptom appeared.
- Multi-agent designs pay in calls and compounding failure: measure a
  single-agent baseline first, and justify extra agents with what it cannot give
  (deterministic policy, isolation, traceability).

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate a handoff message (envelope, units, nullability, citations) | 1.3: communication ambiguity and format incompatibility at agent handoffs | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1CheckHandoff` (all 7) |
| Supervisor step with repair, fallback, halt, and call budget | 1.3: hierarchical orchestration with failure isolation and a fallback hierarchy; 1.3: circular delegation and call budgets | We Do, Step 2; You Do, TODO 2; the supervised run of T2 | `test_lab.py::TestTodo2RunStep` (all 6); `TestLive.test_live_drift_is_contained` |
| Diagnose a log by correlation ID | 1.3: debugging from communication trails grouped by correlation ID; 1.3: circular delegation | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3Diagnose` (all 5); the diagnosis table |
| Compare the pipeline with a single agent | 1.3: Anti-Pattern 1 | We Do, Step 1; `compare(llm)` | `TestGuided.test_chain_success_values`, `TestGuided.test_single_agent_parses_scripted_reply`, `TestLive.test_live_escalation_rules_hold`; the `compare` table |

## Further reading

- Mert Cemri et al., "Why Do Multi-Agent LLM Systems Fail?",
  [arXiv:2503.13657](https://arxiv.org/abs/2503.13657). A taxonomy of 14 failure
  modes built from annotated traces, grouped into system design issues,
  inter-agent misalignment, and task verification.
- Foundation for Intelligent Physical Agents, "FIPA ACL Message Structure
  Specification," SC00061G,
  [Internet Archive copy of the fipa.org page](https://web.archive.org/web/20250806145403/http://fipa.org/specs/fipa00061/SC00061G.html).
  Defines performatives and `conversation-id`. The fipa.org address itself
  refused automated requests when this lab was written.
