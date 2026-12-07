---
title: "Route a Field Technician with A*, Audit an LLM Heuristic, and Replan When Roads Close"
chapter: "5.6"
knowledge_items:
  - "5.6: A* evaluation function f(n) = g(n) + h(n) with open and closed lists, and node expansions compared with uninformed Dijkstra search (h = 0)"
  - "5.6: admissibility (h <= h*) as the optimality guarantee, and consistency (h(n) <= c(n,n') + h(n')) as the condition under which closed nodes never reopen"
  - "5.6: weighted A* (f = g + w*h) trading node expansions for bounded suboptimality (cost <= w x optimal)"
  - "5.6: plan-execute-monitor-replan cycle with replanning triggers (action failure, exogenous closure, cost change, goal change) and noise thresholds"
  - "5.6: complete replanning versus plan repair trade-off (search effort versus route quality)"
prerequisites:
  - "Chapter 5.6 read first; Chapter 1.2 (plan-and-execute) helpful, not required"
  - "Comfortable reading Python functions, dicts, loops, and heapq"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional"
learning_objectives:
  - "Implement A* with a heuristic weight and node reopening, and reproduce exact route costs and expansion counts against Dijkstra"
  - "Audit a heuristic, including one proposed by an LLM, for admissibility and consistency against exact costs, and fall back to a safe heuristic when it fails"
  - "Decide whether a news event should trigger replanning, using plan relevance and a noise tolerance"
  - "Implement a plan-execute-monitor-replan loop and compare never, triggered, and every-step policies, and full replanning versus repair, by drive minutes and search effort"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.6: A* Routing and Replanning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.6_astar_replan_router/lab.ipynb)

> **Synthetic data only.** The town, the utility, and every road report in this
> lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Write A* with an adjustable heuristic weight, and show how much less it
   searches than Dijkstra for the same fastest route.
2. Check a travel-time guess, including one a language model made, before you
   let a search rely on it, and switch to a safe guess when it fails.
3. Decide whether a piece of road news is worth replanning for.
4. Run a plan, execute, monitor and replan loop, and compare replanning never,
   when triggered, or at every step, and replanning in full or patching the old
   plan.

## Scenario

You support the dispatch copilot for the *Riverbend Water Utility*, a fictional
county utility. A technician must drive from the depot at A1 to the pump station
at H6 to clear a pressure fault before morning demand. Radio news arrives
mid-drive: a water-main break closes Harbor Ave, a school bus slows one block, a
road crew starts flagging near the station, and a service gate nobody knew was
locked blocks the way. The copilot must find the fastest route, judge whether a
model's travel-time guesses can be trusted, and decide which news warrants
replanning. Mistakes strand the technician, add drive time, or waste search
effort.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`, or the cell prints `SKIP` and the lab runs without a model. The
Colab machine is temporary, so download your `starter.py` before you leave.

**Locally:** you need Python 3.10+. A model backend is optional (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`).

```bash
cd labs/5.6_astar_replan_router
pip install -r requirements.txt
python3 starter.py     # shows the town and the baseline, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The map and the radio news are in `town.py`; the
result types, the model prompt and parser, and the printed reports are in
`dispatch_tools.py`. Without a model, one step and the reports use
`fixtures/llm_heuristic_reply.txt`, a **hand-written placeholder** that imitates
a model reply. No model produced it.

## We Do (Guided)

Words you need, all measured in driving minutes:

| Term | Meaning |
|---|---|
| g(n) | Cost from the start to node n along the best way found so far |
| h(n) | An *estimate* of the cost from n to the goal. h*(n) is the true cost |
| f(n) = g(n) + h(n) | A* always expands the waiting node with the lowest f |
| Open list, closed list | Nodes reached but not yet expanded (a priority queue); nodes expanded |
| Admissible | h(n) <= h*(n) everywhere: A* (with reopening) returns a fastest route |
| Consistent | h(n) <= minutes(n, m) + h(m) on every block: no closed node ever needs reopening |
| Weighted A* | f = g + w*h with w >= 1: less search, and with an admissible h the route is at most w times the fastest |

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, then `from town import TOWN, WORLD`).

**Step 1: meet the town.** Run `show_town()` and `show_events()`. Local streets
take 2 minutes a block, two arterials (Harbor Ave on row 3, Mill Rd on column F)
take 1 minute, and a river between columns C and D has bridges only on rows 1
and 3. Then run `show_town(WORLD)` and find the `XX`. *Why:* the agent plans on
a **belief** map, the **world** can differ (the locked gate), and replanning
starts from that gap.

**Step 2: run the baseline.** `uniform_cost_search(TOWN, "A1", "H6")` finds a
16-minute route after expanding 47 of the 48 intersections. Read its code in
`starter.py` (about 25 lines): the priority queue is the open list, `order` is
the closed list, `parent` rebuilds the path, and the goal is tested when it is
*selected*, not when it is first seen. *Why:* Dijkstra is A* with h = 0, so
TODO 1 is this function plus h.

**Step 3: preview two heuristics.** `heuristic_preview()` prints, at six
intersections, a "fast lane" guess (1 minute a block), a "rule of thumb" guess
(2 minutes a block) and the true h*. From A1 they are 12, 24 and 16. *Why:* the
rule of thumb sounds sensible, because most streets do take 2 minutes, and it
overestimates.

**Step 4: ask the model.** `request_llm_heuristic(llm, "H6")` makes one model
call asking for the drive time from all 48 intersections, then prints how many
usable numbers came back and what was wrong with the rest. With `llm=None` it
parses the placeholder reply. *Why:* model estimates are untrusted data. They
can be missing, written as words, or confidently too high.

**Checkpoint:** `python3 test_lab.py` shows the three `TestGuided` tests passing,
23 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures. A graph is `dict[node, dict[neighbor, minutes]]`, two-way, with both
directions stored. `h` is a function from a node to a number. The result types
(`SearchResult`, `HeuristicAudit`, `Replan`, `TripLog`) are already imported.

**TODO 1, `astar(graph, start, goal, h, w=1.0)`** returns
`SearchResult(path, cost, expanded, reopened, order)`.

- Heap entries are `(g + w*h(n), h(n), seq, g, n)`, where `seq` is an insertion
  counter, so ties go to the lower h, then to the earlier insertion. Visit
  neighbors in dict order. The tests check exact counts, which depend on this.
- Skip stale pops (g greater than the best g known for that node).
- Popping the goal returns without counting an expansion. Every other pop counts
  in `expanded` and is appended to `order`. A pop of a node that was already
  expanded also counts in `reopened`.
- Relax a neighbor whenever the new g is strictly lower than its best g, even if
  it was already expanded (reopening).
- `start == goal` gives `[start]`, cost 0, 0 expansions. An unreachable goal
  gives `path=None`, `cost=math.inf`.
- Raise `ValueError` if `w < 1`, or if `start` or `goal` is not in the graph.

**TODO 2a, `audit_heuristic(h, graph, goal, sample=None)`** returns
`HeuristicAudit(overestimates, inconsistent_edges, admissible_on_sample,
consistent, max_ratio)`.

- h* comes from the provided `dijkstra(graph, goal)`. `sample=None` means every
  node. Skip nodes that cannot reach the goal.
- `overestimates`: sorted `(node, h, h*)` triples where `h > h* + 1e-9`.
- `inconsistent_edges`: sorted directed `(u, v)` pairs, over **all** edges of the
  graph, where `h(u) > minutes(u, v) + h(v) + 1e-9`.
- `admissible_on_sample` is true when there are no overestimates; `consistent`
  is true when there are no inconsistent edges.
- `max_ratio` is the largest h/h* over sampled nodes with h* > 0, else 0.0.

**TODO 2b, `choose_heuristic(candidate, fallback, audit)`** returns `candidate`
itself if `audit.admissible_on_sample`, else `fallback` itself (no wrappers).

**TODO 3, `check_trigger(event, remaining, belief, goal, tolerance=0.25)`**
returns a reason string or `None`. It is called *before* the event is applied and
never changes its inputs. `remaining` is the rest of the plan, starting at the
current node. A block is "on the plan" when its two ends are consecutive in
`remaining`, in either direction.

- A `"goal"` event gives `"goal_changed"` if the new goal differs.
- A `"close"` on the plan gives `"plan_blocked"`.
- A `"cost"` on the plan gives `"cost_change"` when
  `abs(new - old) > tolerance * old`, with `old` taken from `belief`. If
  `belief` already shows that block closed, give `None`.
- Anything else gives `None`. An unknown kind raises `ValueError`.

**TODO 4, `drive(world, belief, start, goal, events, policy="triggered",
strategy="full", tolerance=0.25, per_block=1, max_steps=50)`** returns
`TripLog(status, route, minutes, steps, expansions, replans, failures, news)`.

Raise `ValueError` for a policy outside `POLICIES` or a strategy outside
`STRATEGIES`. Deep-copy both maps. Make the first plan with
`astar(belief, start, goal, manhattan_minutes(goal, per_block))`. Then loop while
the technician is not at the current goal:

1. **Limit.** If `steps == max_steps`, return status `"max_steps"`.
2. **News.** For each not-yet-heard event with `at_step <= steps`, in list order:
   get `reason = check_trigger(...)`; apply the event to both maps with
   `apply_event(graph, event)` (a goal event changes the goal and h); log
   `(steps, event.note, reason or "ignored")` in `news`. Under `"triggered"`, the
   **first** reason and its edge (`bad_edge`) start a replan.
3. **Policy.** `"every_step"` replans whenever `steps > 0` (reason
   `"every_step"`). `"never"` never replans.
4. **Replan.** With strategy `"repair"` and a reason in `REPAIRABLE`, use the
   provided `repair_plan(belief, pos, remaining, goal, bad_edge, per_block)`,
   which returns `(path, expanded)`. Otherwise run a full `astar` from the
   current node. Add the expansions to the total and record
   `Replan(step, at, reason, expanded)`. No path means status `"no_route"`.
5. **Move.** If the next block is not in `world`, the move fails: add one to
   `failures` and delete the block from `belief`. Under `"never"`, return
   `"stuck"`; otherwise go back to 4 with reason `"action_failed"` and that block
   as `bad_edge`, without advancing. If the block exists, add its `world`
   minutes, move, and add one to `steps`. A plan that runs out short of the
   current goal (only possible under `"never"`) returns `"wrong_goal"`.

Arriving gives status `"arrived"`. `expansions` includes the first plan.

Then run the provided `compare_heuristics()`, `audit_report()` (and
`audit_report(table)` with your Step 4 table), `compare_policies()` and
`tolerance_sweep()`. In `audit_report`, the spot-check row samples only A1 to D1,
while its edge check still covers the whole map.

### Hint Ladder

**Hint 1 (Gentle):** Every TODO is about trust. A* trusts h never to
overestimate, and the audit checks that trust. The trigger asks whether news
touches the road you are driving. When a move fails, believe the world, not the
map.

**Hint 2 (Moderate):**

- TODO 1: copy `uniform_cost_search`, change the heap key, and keep a `set` of
  expanded nodes.
- TODO 2: one `dijkstra` from the goal gives every h*; consistency is checked per
  edge.
- TODO 3: build `set(zip(remaining, remaining[1:]))` and check both directions.
- TODO 4: write five labeled blocks: limit, news, policy, replan, move.

**Hint 3 (Strong):**

- TODO 1 core: pop; skip if stale; return on the goal; count a reopening if the
  node is already in `done`; append to `order`; then for each neighbor with a
  strictly lower g, update `best` and `parent` and push
  `(ng + w*h(m), h(m), next(seq), ng, m)`.
- TODO 4: keep `remaining` starting at the current node. Put blocks 4 and 5 in an
  inner `while True`: after a failed move, go round again to the replan block;
  after a successful move, `break`.
- On four-connected grids like this one, Euclidean and Chebyshev distance are
  also admissible but weaker than Manhattan distance. Once diagonal moves are
  allowed, Manhattan distance overestimates.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 27 tests` and `OK (skipped=1)`: all 26
      Layer 1 tests print `ok` (3 guided, 6 for TODO 1, 5 for TODO 2, 5 for
      TODO 3, 7 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, `TestLive` passes 3 of 3 trials (3 model calls). On every
      live reply your audit matches the test's own recount, your guard picks the
      right heuristic, and the guarded route takes 16 minutes. A reply with fewer
      than 24 usable estimates fails its trial, because it would check nothing:
      if that is the only complaint, run it again or use another backend.
      Without a backend this test is skipped, and Layer 1 alone counts.
- [ ] `compare_policies()` shows `triggered / full` arriving in 21.4 minutes with
      74 nodes expanded, and `never / full` stuck at D3.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell near the end
runs the reference solution's `report()`, which prints four tables (heuristics,
audit, policies, tolerance) without calling a model; its model table is the
hand-written placeholder. Read them and answer:

1. Should dispatch adopt the 2-minutes-a-block rule of thumb because it searches
   less?
2. The model table was wrong at only one intersection. Does that matter?
3. Which replanning policy and noise tolerance would you adopt?

<details>
<summary>Answers</summary>

1. No. It expands 12 intersections instead of 27, but its route takes 20 minutes
   instead of 16, and it overestimates at 30 of 48 intersections. If you want a
   faster search, choose `w = 1.5` on the fast lane deliberately: 16 minutes and
   18 expansions here, with a promise of never worse than 1.5 times the fastest.
2. Yes. One overestimate (A3, by 1 minute) made the route 17 minutes. A spot
   check of row 1 found no overestimate: a sample can show that a heuristic is
   inadmissible, never that it is admissible.
3. Triggered, at 0.25: 21.4 minutes and 74 expansions. Replanning at every step
   expands 208 for the same 21.4 minutes. A tolerance of 0.10 spends 32 extra
   expansions reacting to the school bus, and 2.00 ignores the road crew and
   costs 3 extra minutes. On this one morning 0.50 ties with 0.25, so a single
   day of data cannot choose between those two.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini with the policy and tolerance tables your run printed: "Here are tables
comparing replanning policies and tolerances for a field-service dispatch agent.
As my advisor, which policy and tolerance should we adopt, and what should we log
in production to revisit that choice?"

## Independent challenge (optional, no solution provided)

1. **Incremental replanning.** Implement LPA* or D* Lite and compare its node
   updates with A*'s expansions for the closure heard after move 3.
2. **Ask for a bound.** Change the prompt to ask for a "guaranteed lower bound"
   instead of a "best estimate", and count overestimates over 3 trials of each.
3. **Model as a news reader.** Turn radio text into `Event` JSON with
   `llm.generate_json`, validate it, and feed it to `drive`.
4. **Contingency plan.** Prepare a Harbor Ave detour in advance and judge whether
   it is worth it: probability of the closure times the delay it avoids, compared
   with the cost of preparing it.

## Key Points

- With the fast-lane heuristic, which is consistent, A* found the 16-minute route
  in 27 expansions against Dijkstra's 47.
- One overestimate (A3, by 1 minute) made the route 17 minutes. Audit a
  model-made heuristic against exact costs, and fall back to a safe one. A sample
  audit can only prove a heuristic inadmissible.
- Weighted A* buys speed with a stated price: `w = 2` gave a 20-minute route in
  12 expansions, inside its bound of 32. An overestimating heuristic does the
  same thing by accident: if h <= k times h*, the route is at most k times the
  fastest.
- Replan on failed moves and on news that touches the plan by more than noise.
  Replanning at every step cost 2.8 times the search for nothing, and never
  replanning stranded the technician.
- Repair searched less than full replanning (52 against 74 expansions) but drove
  0.6 minutes longer.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Weighted A* with reopening; reproduce costs and expansions | 5.6: f = g + h against Dijkstra; 5.6: weighted A* | We Do, Step 2; You Do, TODO 1; `compare_heuristics()` | `test_lab.py::TestTodo1Astar` (all 6) |
| Audit a heuristic, including a model's, and fall back | 5.6: admissibility and consistency | We Do, Steps 3 and 4; You Do, TODO 2 | `test_lab.py::TestTodo2Audit` (all 5); `TestLive.test_live_guard_keeps_route_optimal` |
| Decide whether news triggers replanning | 5.6: replanning triggers and noise thresholds | You Do, TODO 3; `tolerance_sweep()` | `test_lab.py::TestTodo3Trigger` (all 5) |
| Run the replanning loop; compare policies and strategies | 5.6: plan-execute-monitor-replan cycle; 5.6: replanning versus repair | You Do, TODO 4; `compare_policies()` | `test_lab.py::TestTodo4Drive` (all 7) |

## Further reading

- P. E. Hart, N. J. Nilsson, and B. Raphael, "A Formal Basis for the Heuristic
  Determination of Minimum Cost Paths," *IEEE Transactions on Systems Science and
  Cybernetics* 4(2):100–107, 1968,
  [doi:10.1109/TSSC.1968.300136](https://doi.org/10.1109/TSSC.1968.300136).
- I. Pohl, "Heuristic search viewed as path finding in a graph," *Artificial
  Intelligence* 1(3–4):193–204, 1970,
  [doi:10.1016/0004-3702(70)90007-X](https://doi.org/10.1016/0004-3702%2870%2990007-X).
- S. Koenig, M. Likhachev, and D. Furcy, "Lifelong Planning A*," *Artificial
  Intelligence* 155(1–2):93–146, 2004,
  [doi:10.1016/j.artint.2003.12.001](https://doi.org/10.1016/j.artint.2003.12.001).
- S. Koenig and M. Likhachev, "D* Lite," Proceedings of AAAI-02, pp. 476–483,
  2002, <https://publications.ri.cmu.edu/d-lite/>.
