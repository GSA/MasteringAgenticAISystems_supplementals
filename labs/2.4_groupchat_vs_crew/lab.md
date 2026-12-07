---
title: "Run One Public-Notice Job Through a Group Chat and a Crew: Speaker Selection, Termination, and Quality Gates"
chapter: "2.4"
knowledge_items:
  - "2.4: conversation-driven coordination (AutoGen GroupChat): shared message history, LLM-based 'auto' versus round-robin speaker selection, and termination by critic approval or a maximum round limit"
  - "2.4: role-based coordination (CrewAI): agents with role, goal, and backstory; tasks with description, expected output, and context dependencies; sequential process passing each output as context"
  - "2.4: hierarchical process in which a manager reviews each output against quality gates, re-delegates revisions, and validates work before proceeding"
  - "2.4: determinism versus flexibility trade-off and state synchronization (shared transcript versus explicit task context) as criteria for choosing conversation-driven or role-based frameworks"
prerequisites:
  - "Chapter 2.4 read first; Lab 1.3 (handoff-contract supervisor) helpful, not required"
  - "Comfortable reading Python functions, dataclasses, and loops (managers can use the Analyst path)"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Implement LLM-based speaker selection for a group chat that validates the model's choice and falls back to round-robin"
  - "Implement group-chat termination conditions (approval phrase, repeated message, round limit) and measure the calls they save"
  - "Implement a crew runner with a sequential process (explicit context passing) and a hierarchical process (quality gates, re-delegation with feedback, halt)"
  - "Compare the two coordination models on model calls, run-to-run variation, and shipped quality, and choose one for a publish-critical workflow"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
  - "crewai==1.15.50 (optional cell only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 2.4: Group Chat versus Crew

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/2.4_groupchat_vs_crew/lab.ipynb)

> **Synthetic data only.** The city, the department, the pool, the fees, the web
> address and the phone number in this lab are made up. Do not paste agency data
> into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Let a model choose who speaks next in a group chat, check its choice, and
   fall back to taking turns when the choice is unusable.
2. Stop a group chat on approval, on a repeated message, or at a round limit,
   and count the calls that saves.
3. Run a crew of roles and tasks two ways: passing each output on as it is
   (sequential), or checking it first, sending it back with reasons, and halting
   if it still fails (hierarchical).
4. Compare the two designs on model calls, run-to-run variation, and the quality
   of what ships, and choose one for work that must be right before it is
   published.

## Scenario

You are on the communications team of the fictional Harbor City Parks
Department. Starting June 2, 2027, Riverside Community Pool passes renew online
only, and residents need a public notice this week. Two colleagues propose
automating it differently: a group chat in which a Writer, an Editor, and a
FactChecker talk until the FactChecker says APPROVED, and a crew in which an
analyst, a writer, and an editor each deliver one task under a manager who checks
every deliverable. A wrong fee or a leaked internal budget note in a published
notice means corrections, complaints, and lost trust, so you will run both and
decide.

## Setup

**In Colab (recommended):** click the badge above and run the first code cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, the offline
tests and We Do steps 1 and 3 still work.

```bash
cd labs/2.4_groupchat_vs_crew
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your file: three TODOs |
| `team_harness.py` | Provided: data types, prompts, the chat loop, the views, the comparison table |
| `notice_data.py` | Provided: the fact sheet, the agents and tasks, and the three checkers |
| `solution.py`, `test_lab.py` | The reference answer and the self-check |
| `optional_crewai.py` | Optional, ungraded: the same tasks in real CrewAI |

**The model.** Plain Colab AI cannot set a temperature or a system role, so
`labkit` places each agent's persona at the top of the prompt, and any variation
you see comes from the model's default sampling.

**About the frameworks (checked on 2026-12-07).** You build both designs in plain
Python so that selection, stopping, and state passing are visible. The chapter's
AutoGen examples use a project that Microsoft has since archived; its
[repository](https://github.com/microsoft/autogen) says it is no longer
maintained and names Microsoft Agent Framework as the successor. The ideas in
this lab (who speaks, when to stop, what each agent sees, what gets checked)
carry over.

**The optional CrewAI cell** needs a Gemini key or Ollama, because plain Colab AI
has no endpoint that CrewAI can call. It installs `crewai==1.15.50` (Python 3.10
to 3.13), makes about 3 model calls that `labkit` does not count, and is the last
cell before the wrap-up. It was checked on macOS with Python 3.12 against a local
stand-in endpoint, not a real model: the install into an empty environment took
about 70 seconds, `LLM(model="openai/<name>", base_url=...)` worked without the
`litellm` extra, and one run made 3 calls. It has not been run in Colab, where
installing it may change preinstalled packages and need a runtime restart.

## We Do: how the two designs behave

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter, labkit`, then
`llm = labkit.connect(call_budget=60)`).

**Step 1: meet both teams.** Run `starter.show_team()`. The chat lists who is
present. The crew lists what must be delivered, in what order, by whom, and what
each task may see. *Why this matters:* a conversation is defined by its members;
a crew is defined by its deliverables.

**Step 2: let a chat run with no stopping rule (4 model calls).** Run:

```python
starter.print_chat(
    starter.group_chat(llm, "round_robin", max_round=4, terminate=False)
)
```

Each line is one turn, and turns that start with `APPROVED` are marked. Read
`turns after first APPROVED` and the notice check under it. *Why this matters:*
without a termination check, the talk goes on after the approval, and every extra
turn is a call you paid for. TODO 2 removes that waste. If the FactChecker never
approved in your run, that is a result too: nothing but the round limit would
have stopped the chat.

**Step 3: see what each design sends (no model calls).** Run
`starter.show_prompts()`. It prints the chat's turn-2 prompt and the crew's
`draft_notice` prompt, each followed by `internal note visible: YES` or `NO`.
Expect YES for the chat and NO for the crew. *Why this matters:* this is state
synchronization. A shared transcript shows everything to everyone; explicit task
context passes only what the next step needs. The crew is not automatically
safe: its analyst reads the whole fact sheet, so if the analyst copies the
internal note into its output, the note travels on unless something checks it.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
16 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped (`FAILED (errors=16, skipped=2)`). The errors are your
worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The docstring of each function
repeats these rules.

- **TODO 1,
  `select_speaker_auto(llm, transcript, agent_names, cache=None) -> (name, how)`.**
  `last` is the latest speaker who is in `agent_names` (the Coordinator is not an
  agent).
  - If no agent has spoken, return `(agent_names[0], "first")` with no model
    call.
  - Otherwise call
    `llm.generate(build_selector_prompt(transcript, agent_names), cache=cache)`
    once. Strip `*"'.:` and spaces from the reply's first line and match it
    against the names, ignoring case. Failing that, accept a name only if exactly
    one distinct name appears as a whole word anywhere in the reply.
  - An accepted name other than `last` returns `(name, "llm")`.
  - Anything else (no name, two names, an unknown name, or `last`) returns
    `(round_robin_next(transcript, agent_names), "fallback")`.
- **TODO 2,
  `check_termination(transcript, max_round, stop_phrase="APPROVED", approver="FactChecker")`.**
  An empty transcript raises `ValueError`. The turns are the messages after
  `transcript[0]`. Check in this order:
  1. `"approved"` if the last message is from `approver` and its stripped text
     starts with `stop_phrase`. The match is case-sensitive and strict:
     `NOT APPROVED` does not count, and neither does `**APPROVED**`.
  2. `"repeat"` if the last message, with whitespace collapsed and casefolded,
     equals an earlier message from the same speaker.
  3. `"max_round"` if there are `max_round` turns or more.
  4. Otherwise `None`.
- **TODO 3, `run_crew(llm, crew, inputs, cache=None) -> CrewResult`.**
  - Before any model call, raise `ValueError` for an unknown process, a task
    agent that is not in `crew.roles`, a `context` entry that is not an earlier
    task, or a missing input in `task.description.format(**inputs)` (name the
    key).
  - Context: `None` means the previous task's output (nothing for the first
    task); a list means those tasks' outputs, in that order.
  - Each attempt is `llm.generate(prompt, system=system, cache=cache)`, where
    `system, prompt = build_task_prompt(task, role, description,
    context_outputs, feedback, previous)`.
  - **Sequential:** one attempt per task and no gates. Log
    `{"task": ..., "agent": ..., "attempt": 1, "problems": None}`.
  - **Hierarchical:** after each attempt, log `problems = task.gate(output)`.
    While problems remain and revisions are left (`crew.max_revisions`),
    re-delegate with `feedback=problems, previous=output`. If problems survive
    the last revision, return `status=f"halted:{task.name}"` and `final=None`.
  - Return `CrewResult(final, outputs, log, llm_calls, status)`, with status
    `"completed"` and the last output as `final` on success.

In this lab the "manager" is plain code (the checkers in `notice_data.py`), so
the same input is always judged the same way. CrewAI's hierarchical process uses
a model as the manager.

Get the offline tests passing first (they cost nothing), then run
`starter.compare(llm)` (provided). It runs a round-robin chat, two
model-selected ("auto") chats, a sequential crew, and a hierarchical crew, and
prints one row each: the order of speakers or attempts, why it stopped, the
calls it asked for, and the notice check (`PASS`, `FAIL (k problems)`, or
`HALTED at <task>`). Then it prints:

- `auto speaker sequences identical: YES` or `NO`;
- `approved by FactChecker but failed check_notice: n of 3 chat runs`;
- how many speaker choices the fallback made, and the problems behind each
  failed row.

Replies are cached, so most of a re-run costs no quota. The exception is the
second auto chat (up to 7 calls each time): it never uses the cache, because a
replayed reply would make any model look deterministic. The `Calls` column counts what each run asked for;
`labkit.report()` counts what actually reached the model. The two crew rows start
from the same cached replies, so the difference between them is the gate.

### Hint Ladder

**Hint 1 (Gentle):** A model's answer to "who speaks next?" or "is this
approved?" is just text. Where should your orchestrator check it rather than
trust it?

**Hint 2 (Moderate):**
- TODO 1: one `re.findall(rf"\b{re.escape(n)}\b", reply, re.I)` per name,
  collected into a set.
- TODO 2: normalize with `" ".join(s.split()).casefold()`.
- TODO 3: keep `outputs: dict[str, str]`; validate every task in one pass, then
  run them in a second pass.

**Hint 3 (Strong):**
- TODO 3, hierarchical, for each task:
  `attempt = 1; out = call()`; then loop:
  `probs = task.gate(out)`; log it; if there are none, break; if
  `attempt > crew.max_revisions`, return
  `CrewResult(None, outputs, log, calls, f"halted:{task.name}")`; otherwise
  `attempt += 1; out = call(feedback=probs, previous=out)`. Here `call` stands
  for `build_task_prompt` followed by `llm.generate`.
- TODO 2: test approval before the round limit, so an approval on the last
  allowed turn counts as `"approved"`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK (skipped=2)`: all
      20 Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 5 for TODO 2, 6 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass (at most 19 model calls). A
      skipped test is not a pass. This counts whenever a model backend exists,
      which is always the case in Colab.
- [ ] `starter.compare(llm)` prints five rows with no `not finished` line, and:
      each auto-chat row shows calls = 2 × turns − 1; the sequential row shows 3
      calls; the hierarchical row shows `PASS` or `HALTED`, never `FAIL`.
- [ ] The calls on the `labkit.report()` lines add up to 60 or fewer.

If the live hierarchical test fails with `halted` in both trials, your gate did
its job (nothing unchecked shipped) but the model could not meet the rules. Read
the printed problems, then try again or use a stronger model.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Cells that use your unfinished
`starter.py` will say `TODO`, and their tests will show errors; that is expected.
The Analyst cell near the end runs the reference solution's comparison. Read that
table and answer:

1. How many calls does a model-selected chat spend per turn compared with a
   round-robin chat, and why?
2. What does `auto speaker sequences identical` mean for an audit?
3. Which design would you require for a published notice, and which number in
   the table supports it?

<details>
<summary>Answers</summary>

1. About twice as many. A round-robin chat makes one call per turn. A
   model-selected chat also asks who speaks next before every turn after the
   first, so it makes 2 × turns − 1 calls.
2. `NO` means the same input produced a different conversation, which is the
   price of conversational flexibility. `YES` after two runs proves nothing about
   the next run. Check the fallback line too: a choice made by the fallback is
   your code's turn-taking, not the model's decision. The crew's task order is
   fixed by its task list.
3. The hierarchical crew: it ships only a notice that passes every check, or it
   halts for a person. Compare its notice-check cell with the others. A non-zero
   `approved by FactChecker but failed check_notice` count shows that a model's
   approval is not verification. Read the listed problems before blaming the
   FactChecker: it was asked about facts and internal notes, not sentence length.
   A code gate checks every rule you wrote, and only those. These checkers do not
   test that the notice says "online only", and they would miss an internal
   detail that was reworded, so a person should still read it before publishing.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Here is a table comparing an
agent group chat and a role-based agent crew on one task. As my advisor, which
fits publish-critical notices, which fits brainstorming, and what one control
would you add to each?"

## Independent challenge (optional, no solution provided)

1. **A model as manager.** Replace the code gates with a model that plans the
   tasks (`llm.generate_json`) and judges each output. Count the extra calls and
   the times its verdict disagrees with `check_notice`.
2. **Delegation.** Give the Writer a prompted-JSON "Ask question to coworker"
   action, parse and validate it in your code, and count the asks per run.
3. **Hybrid.** Run `edit_notice` as an Editor and FactChecker chat inside the
   crew, then gate the chat's final draft (chapter §Integration Patterns).
4. **Close a gate gap.** Add a rule that fails a notice which never says that
   renewal is online only, and a fixture that proves it.
5. **Port it.** Rebuild the sequential crew with Microsoft Agent Framework's
   `SequentialBuilder` on a key backend.

## Key Points

- Speaker selection is a policy. Letting the model choose costs a call per turn
  and needs validation and a fallback.
- An approval phrase is a model's opinion. Round limits and repeat checks are
  your guarantees.
- A shared transcript exposes everything to every agent; explicit task context
  passes only what is needed.
- Hierarchical gates cost extra calls when work fails, and never ship an output
  that failed them. They cannot catch what they do not test.
- Use conversation to explore; use roles, tasks, and gates for deliverables you
  must be able to audit.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Speaker selection with validation and fallback | 2.4: conversation-driven coordination (selection) | You Do, TODO 1 | `test_lab.py::TestTodo1SelectSpeakerAuto` (all 5); `TestLive.test_live_auto_chat_is_well_formed` |
| Termination conditions and the calls they save | 2.4: conversation-driven coordination (termination) | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2Termination` (all 5) |
| Sequential and hierarchical crew runner | 2.4: role-based coordination; 2.4: hierarchical process | We Do, Step 1; You Do, TODO 3 | `test_lab.py::TestTodo3RunCrew` (all 6); `TestLive.test_live_hierarchical_ships_only_gated_output` |
| Compare the two models and choose | 2.4: determinism versus flexibility and state synchronization | We Do, Step 3; `compare` | Self-Check `compare` conditions; Analyst questions 1 to 3 |

## Further reading

- CrewAI documentation: [Agents](https://docs.crewai.com/en/concepts/agents),
  [Tasks](https://docs.crewai.com/en/concepts/tasks) (see task guardrails, the
  closest relative of this lab's gates), and
  [Processes](https://docs.crewai.com/en/concepts/processes).
- Microsoft,
  [AutoGen to Microsoft Agent Framework Migration Guide](https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/).
- Microsoft,
  [Group chat orchestration](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/group-chat)
  in Agent Framework: speaker selection by a function or by an orchestrator
  agent.
- Qingyun Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via
  Multi-Agent Conversation,"
  [arXiv:2308.08155](https://arxiv.org/abs/2308.08155).
