---
title: "Build an HTN Planner That Checks LLM-Proposed Plans and Repairs Only the Failed Subtree"
chapter: "5.4"
knowledge_items:
  - "5.4: HTN decomposition of abstract tasks into primitive tasks via methods with preconditions, with backtracking over method choices (Core HTN Planning Loop)"
  - "5.4: plan validity against STRIPS-style operator preconditions and effects, a resource shared across subtrees, and goal completeness"
  - "5.4: validating an LLM-proposed decomposition for solvability, completeness, non-redundancy, and dependency specification against the agent's capability model and method library"
  - "5.4: hierarchical (local) repair when a primitive fails, escalating to the abstraction level whose assumption failed, versus replanning from scratch"
  - "5.4: partial versus total ordering and exclusive resource constraints; hierarchical versus flat search-space size"
prerequisites:
  - "Chapter 5.4 read first (1.2 and 5.1 helpful, not required)"
  - "Comfortable reading Python functions, dicts, recursion, and generators (yield)"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Implement HTN decomposition that applies the first applicable method and backtracks across sibling subtasks when a later choice fails"
  - "Validate a proposed plan tree against the capability model, the method library, operator preconditions, a shared budget, and the goal, reporting coded issues"
  - "Repair a plan after a primitive fails by re-decomposing the nearest abstract ancestor that yields a valid remainder, escalating only when needed"
  - "Compare plans by search-space size, partial-order makespan, and work kept under repair versus global replanning, and choose a repair policy"
estimated_lab_time: "65-80 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.4: An HTN Planner That Checks and Repairs Plans

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.4_htn_planner_repair/lab.ipynb)

> **Synthetic data only.** The agency, venues, and prices in this lab are made
> up. Do not paste agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Break a goal into steps with a playbook of methods, and back up to try
   another method when a later step turns out to be impossible.
2. Check a proposed plan, whoever wrote it, against what the agent can do, the
   playbook, each step's preconditions, a budget that all steps share, and the
   goal, and report every problem with a code.
3. When a step fails, rebuild only the smallest part of the plan that makes the
   rest work again, and move up a level only when you have to.
4. Compare plans by how large the search is, how long the work takes, and how
   much finished work survives a failure, then choose a repair policy.

## Scenario

You support the events copilot at the *Riverbend Regional Services Agency*, a
fictional agency planning its 2027 caseworker training summit: 140 attendees and
a $4,500 budget. Last year an assistant produced a confident checklist that
booked a hall the budget could not cover once catering was added. When the
caterer then cancelled, a "start over" replan threw away a booked venue.
Leadership now wants every plan, whoever proposes it, checked against the
agency's approved playbook (its method library) before money is committed, and
failures repaired at the smallest scope that works.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`) is needed only for the model steps and
Layer 2.

```bash
cd labs/5.4_htn_planner_repair
pip install -r requirements.txt
python3 starter.py     # walks through We Do steps 1 to 4, then lists the TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The files:

| File | What it holds |
|---|---|
| `starter.py` | Your three TODOs, plus the provided planner and guard functions |
| `summit_domain.py` | The 14 operators, the method library, the goal, the failure scenarios |
| `htn_core.py` | Plan trees, scheduling, execution, the model prompt and parser |
| `htn_report.py` | Printed tables and the demos that call your code |
| `fixtures/` | Hand-written plan trees and example replies used by the tests |

## We Do: the playbook, its limits, and a failure

The notebook runs these for you. In a Python shell started in the lab folder,
import what you need first:

```python
from htn_core import execute, load_tree, propose_plan, schedule
from htn_report import render, search_space_report, show_domain, show_schedules
from summit_domain import CATERER_CANCELS, DOMAIN, initial_state
```

**Step 1: see what the agent can do.** Run `show_domain()`. It prints the 14
**operators** (what each needs, sets, costs, how long it takes, and who does it)
and the **method library**: the approved ways to break an abstract task into
smaller tasks. *Why this matters:* operators are the agent's capabilities, and
methods are reusable knowledge. Before you go on: which `secure_venue` method
can never apply to this summit? (`M_auditorium`, which seats 120.)

**Step 2: size the search.** Run `search_space_report()`:

- 121,080,960 ordered 8-step sequences over the 14 operators;
- 40,320 orderings of one fixed set of 8 steps;
- only **7** complete decompositions in the playbook (counted before any
  precondition rules one out).

*Why this matters:* methods shrink the space enormously, but only for the tasks
*this* library covers. A plan the library does not describe will never be found,
even if it would be cheaper.

**Step 3: schedule one plan two ways.** Run `show_schedules()`. It schedules the
community-center plan in `fixtures/plan_community_center.json`. Done one step at
a time it takes 18 hours. Under the playbook's partial order it takes **13**,
because the venue and program tracks run side by side. If the coordinator also
confirms the speakers, it takes **15**:

```python
tree = load_tree("fixtures/plan_community_center.json")
rows, makespan, serial = schedule(tree, DOMAIN, {"confirm_speakers": "coordinator"})
```

*Why this matters:* a partial order shortens a schedule, and one shared person
takes part of that gain back.

**Step 4: watch a step fail.** Run
`result = execute(tree, DOMAIN, initial_state(), failures=CATERER_CANCELS)` and
look at `result.done`, `result.reason`, and `result.state["budget"]`. Seven steps
finish, then `FAILED order_catering: caterer_available=False`, with $2,200 left.
*Why this matters:* the preconditions held and the step still failed. The plan
needs repair, and $2,300 is already spent.

**Step 5: ask a model for a plan.** With a model backend (`llm`), run
`node, raw, error = propose_plan(llm, DOMAIN, initial_state(), "library")`, then
print `raw` and `render(node)` (when `node` is not `None`). This is one model
call; without a backend the notebook cell prints SKIP. *Why this matters:* you
cannot yet say whether this plan is safe to run. That is TODO 2.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
19 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. A plan is a tree of
`PlanNode(task, method=None, children=[])`; its leaves are the steps that run,
from left to right. A `TreePath` is a tuple of child indexes from the root, so
`(3, 0)` is the first child of the fourth child. Paths sort in execution order.

**TODO 1, `expansions(task, state, domain, trace=None)`.** A generator that
yields `(subtree, state_afterwards)` once for **every** way to do `task`.

- If `task` is an operator: when `domain.unmet(task, state)` is empty, yield
  `(PlanNode(task), domain.apply(task, state))`. Otherwise add
  `dead end <task>: <unmet>` to `trace`.
- If `task` is abstract: for each method in `domain.methods[task]`, in order,
  - when `domain.unmet_conds(method.pre, state)` is not empty, add
    `skip <task>/<method>: <unmet>`;
  - otherwise add `try <task>/<method>`, then yield
    `(PlanNode(task, method.name, kids), s2)` for each `(kids, s2)` from the
    provided `sequence(method.subtasks, state, domain, trace)`.
- Any other task: raise `UnknownTask`.
- Join several unmet conditions with `"; "`. Never change `state`.

The provided `plan()` returns the first expansion of the root task, or `None`.

**TODO 2, `check_network(node, domain, state)`.** Walk the tree in pre-order,
passing a copy of the state from step to step. Return the problems as strings
(`[]` means the plan is valid).

| Where | Report |
|---|---|
| Operator leaf already seen | `DUPLICATE <op>` |
| Operator leaf, each item of `domain.unmet(op, state)` | `PRECONDITION <op>: <cond>`; then apply the effects anyway |
| Leaf naming an abstract task | `UNEXPANDED <task>` |
| Any other leaf | `NO_CAPABILITY <task>` |
| Node whose method the library lacks | `UNKNOWN_METHOD <task>/<method>` |
| Node whose children differ from the method's subtasks | `METHOD_MISMATCH <task>/<method>` |
| Method condition unmet when the node is reached | `METHOD_PRECONDITION <task>/<method>: <cond>` |
| At the end, each unmet goal condition, in goal order | `GOAL <cond>` |

A node with children and `method=None` is a free grouping: skip the library
checks for it. Never change the inputs.

**TODO 3, `repair(plan, result, domain)`.** `result` is the failed
`ExecResult`. Raise `ValueError` if `result.failed_path` is `None`. For each
ancestor of the failed leaf, from its parent up to the root
(`path = failed_path[:level]`):

1. Append the ancestor's task to `tried`. If it is not in `domain.methods` (a
   name a model invented), move on.
2. The **suffix** is every leaf outside the ancestor's subtree whose path sorts
   after `failed_path`.
3. For each `(sub, s1)` from `expansions(task, result.state, domain)`, run the
   suffix from `s1`, step by step.
4. Accept the first `sub` for which every suffix step can run and the goal is
   met: return
   `RepairResult(replace_at(plan, path, sub), task, level, leaves(sub), tried)`.

If no ancestor works, return `RepairResult(None, None, None, [], tried)`. Suffix
steps stay as planned: they are never re-decomposed.

**Then run your demos.** `repair_demo()` (no model calls) compares your repair
with "start over" replanning. `compare_proposals(llm, n=2)` (4 model calls) asks
for two plans that follow the library and two free-form plans, runs each through
your checker, and adds one row for your own planner.
`compare_from_fixture()` prints the same table for the four example replies in
`fixtures/recorded_proposals.json`. Those replies are **hand-written
placeholders, not model output**; one of the four passes, and the codes seen are
`METHOD_PRECONDITION`, `PRECONDITION`, `GOAL`, and `NO_CAPABILITY`.

**What this design does not do.** Keep these in mind before copying it:

- A free grouping skips the playbook check. A free-form plan is held to the
  operators, preconditions, budget, and goal, not to the approved methods.
- `DUPLICATE` catches the same operator twice, not two different operators that
  do the same job.
- Repair plans from the current facts with no "already done" test. If finished
  steps sit inside the rebuilt subtree, it can plan them again: with a $6,000
  budget, a failure of `schedule_av_crew` makes repair book the community center
  a second time.
- A failure must change a fact that some precondition reads. If it does not,
  repair proposes the same step again, so a real controller needs a retry limit.

### Hint Ladder

**Hint 1 (Gentle):** Committing to the first method that *looks* fine fails this
summit. What should happen when a later sibling has no applicable method? When a
step fails, which part of the plan must change?

**Hint 2 (Moderate):**
- TODO 1: yield once per way to achieve a task. The caller asking for the next
  expansion *is* backtracking.
- TODO 2: write one recursive `walk(node, s)` that returns the state after the
  node.
- TODO 3: `leaf_paths(plan)` plus `p > failed_path` gives the suffix, and
  `failed_path[:level]` gives each ancestor.

**Hint 3 (Strong):**
- TODO 1, abstract case: `for method in domain.methods[task]:` check the
  condition, then
  `for kids, s2 in sequence(method.subtasks, state, domain, trace):`
  `yield PlanNode(task, method.name, kids), s2`.
- TODO 2: start with `final = walk(node, dict(state))`. Inside `walk`, handle
  the leaf cases first; for other nodes check the method, then
  `for child in node.children: s = walk(child, s)`.
- TODO 3: `for level in range(len(failed_path) - 1, -1, -1):`, then for each
  expansion advance a state copy through the suffix with `domain.unmet` and
  `domain.apply`, and check the goal last.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 26 tests` and `OK (skipped=2)`: all 24
      Layer 1 tests print `ok` (5 guided, 7 for TODO 1, 7 for TODO 2, 5 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, both `TestLive` tests pass (6 model calls). They test your
      code, not the model: every model plan your checker accepts must really
      reach the goal, and the guarded planner must always hand back a valid
      plan. At least one of the three library-style replies must be readable as
      a plan. This counts whenever a model backend exists, which is always the
      case in Colab. If none exists anywhere, the two tests are skipped and
      Layer 1 counts alone.
- [ ] `repair_demo()` shows the caterer failure repaired at `arrange_catering`
      (level 1) with one new step, `order_boxed_lunches`, while a global replan
      picks `M_virtual` and repeats 5 finished steps. The closed community
      center shows `tried secure_venue, host_summit` and a repair at
      `host_summit` (level 0).

Failing tests are named after their TODO. TODO 3 uses your TODO 1 code, so
finish TODO 1 first.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution and prints the repair table, both schedules, and the
checker's verdict on the four hand-written example replies. It makes no model
calls. Read the tables and answer:

1. After the caterer cancels, what does local repair change, and what would
   replanning from the top do?
2. Why does the closed community center force a change all the way at the top?
3. How much time does the partial order save, and what does sharing the
   coordinator cost?

<details>
<summary>Answers</summary>

1. Local repair changes one step: boxed lunches for $900. A global replan
   switches to a virtual summit, repeats 5 finished steps, and strands the
   $2,300 already spent on the venue and AV.
2. The other venue, Riverside Hall at $3,000 plus AV at $800, leaves $700, which
   is below both catering options ($1,400 and $900). The assumption that failed
   was strategic: an affordable in-person summit.
3. 13 hours instead of 18. Sharing the coordinator brings it to 15 hours.

</details>

The global replan here is deliberately naive: it never checks what is already
done. Independent challenge 4 asks how much of the gap that explains.

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the repair table and one schedule table from your run: "Here is a
repair table and a schedule table from a planning exercise. As my advisor, when
should an agent repair locally versus re-plan the whole project, and which single
number should we monitor?"

## Independent challenge (optional, no solution provided)

1. **Causal links.** Replace the method-level ordering with links derived from
   the operators' preconditions and schedule again. What is the new total, and
   which business rule is lost?
2. **Least commitment.** Choose which task to expand next by fewest applicable
   methods, and compare trace lengths.
3. **Parameterized methods.** Write one `secure_venue` method that takes the
   venue as a parameter, instead of one method per venue.
4. **Already achieved.** Add "nothing to do" methods for goals that already
   hold. Does local repair still beat global replanning?

## Key Points

- Methods encode domain knowledge, and backtracking across sibling tasks finds
  plans that a greedy choice misses.
- Validity belongs to the whole plan, because a shared budget couples subtrees
  that each look fine alone.
- A model's plan is a hypothesis to check before acting, with a checked
  fallback when it fails.
- Repair at the lowest level that keeps the rest valid, and escalate only when a
  higher-level assumption failed.
- A partial order shortens schedules, and shared people take part of that gain
  back.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| HTN decomposition with backtracking | 5.4: HTN decomposition with backtracking over method choices | You Do, TODO 1 | `test_lab.py::TestTodo1Expansions` (all 7) |
| Validate a proposed plan | 5.4: plan validity; 5.4: validating an LLM-proposed decomposition | We Do, Step 5; You Do, TODO 2 | `test_lab.py::TestTodo2CheckNetwork` (all 7); `TestLive` |
| Repair the failed subtree | 5.4: hierarchical (local) repair | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3Repair` (all 5) |
| Compare plans and choose a repair policy | 5.4: partial versus total ordering and search-space size; 5.4: local repair versus replanning | We Do, Steps 2 and 3; `repair_demo()` | `TestGuided.test_search_space` and `test_schedule`; `test_todo3_local_beats_global`; `TestLive.test_live_guard_always_returns_valid_plan` |

## Further reading

- Dana Nau et al., "SHOP2: An HTN Planning System," *Journal of Artificial
  Intelligence Research* 20 (2003) 379–404,
  [doi:10.1613/jair.1141](https://doi.org/10.1613/jair.1141). The ordered
  decomposition style used here.
- Kutluhan Erol, James Hendler, and Dana Nau, "HTN Planning: Complexity and
  Expressivity," AAAI-94,
  <https://www.cs.umd.edu/~nau/papers/erol1994htn.pdf>. Why HTN search is not
  automatically cheap: in general it is undecidable, and a method library with
  no recursion (like this one) is decidable.
- Microsoft Learn, "What are Planners in Semantic Kernel,"
  <https://learn.microsoft.com/en-us/semantic-kernel/concepts/planning>. It says
  the Stepwise and Handlebars planners were deprecated and removed in favor of
  function calling.
