---
title: "Build a Tree-of-Thought Search Controller and Measure What Exploration Costs"
chapter: "5.2"
knowledge_items:
  - "5.2: ToT search strategies: BFS with beam width b and pruning versus DFS with a value threshold and backtracking"
  - "5.2: thought decomposition at the operation level and proposal-based candidate generation, with every proposed thought validated against the problem rules"
  - "5.2: value-based (sure/maybe/impossible, ensemble) versus vote-based state evaluation, and evaluator calibration measured as false prunes and wasted keeps"
  - "5.2: ToT cost explosion versus accuracy gain: model calls grow with breadth, evaluator samples, and backtracking; duplicate-state caching and per-query call budgets"
prerequisites:
  - "Chapter 5.2 read first; Chapter 5.1 helpful, not required"
  - "Comfortable reading Python functions, lists, dicts, and recursion"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Implement a breadth-first ToT controller with beam width, pruning, duplicate-state merging, and a hard call budget, and reproduce the chapter's worked example call by call"
  - "Implement a depth-first ToT controller with threshold pruning and backtracking, and show how the threshold trades model calls for solutions found"
  - "Measure a state evaluator's calibration against an exact solver as a false-prune rate and a wasted-keep rate"
  - "Compare search strategies and a single-pass baseline by puzzles solved and model calls, and recommend a configuration with a call budget"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.2: Tree-of-Thought Search Controller

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.2_tot_search_controller/lab.ipynb)

> **Synthetic data only.** The agency, the vendor, and the situation in this lab
> are made up, and the puzzles are number games. Do not paste agency data into the
> lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Write a breadth-first Tree-of-Thought search that keeps the best few states at
   each step, merges repeats, stops at a call budget, and reproduces the
   chapter's worked example call by call.
2. Write a depth-first search that follows the most promising state, backs up
   from dead ends, and shows what a stricter or looser pruning threshold costs.
3. Measure how often a state rater is wrong: how many good branches it throws
   away, and how many dead ends it keeps.
4. Compare search settings and a single model call by puzzles solved and calls
   spent, and recommend a setting with a call budget.

## Scenario

You sit on the AI review board of the *Office of Digital Services* for the
fictional State of Westbrook. A vendor wants to switch on a "deep reasoning mode"
(Tree-of-Thought) for every request the agency's assistant handles. Before anyone
signs, the board wants evidence on a task whose answers can be checked exactly:
the Game of 24, the benchmark from the original ToT paper. You will build the
search controller, count every model call it makes, and test what happens when
its internal rater is wrong. Get this wrong and you either pay 40–200 times the
model bill per request or ship a reasoning mode that quietly prunes the right
answer.

**The Game of 24:** combine four numbers with `+ - * /`, using each exactly once,
to make 24. For example, 4, 9, 10, 13 is solved by `13 - 9 = 4`, then
`10 - 4 = 6`, then `4 * 6 = 24`. This lab also forbids negative results.

Four words used throughout:

| Word | Meaning here |
|---|---|
| Thought | One arithmetic step, written `a op b = c` |
| State | The numbers still on the table, plus the steps that led there |
| Proposer | Suggests thoughts from a state (a model, or a stand-in) |
| Evaluator | Scores states so the search can choose and prune (a model, or a stand-in) |

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key) with a budget of 40 calls.
`labkit.doctor()` should report `colab_ai`. The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. The model parts also need one backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the live cells and Layer 2 still works.

```bash
cd labs/5.2_tot_search_controller
pip install -r requirements.txt
python3 starter.py     # We Do, TODO status, comparison; up to 21 live calls if a model is found
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | Your file: three functions to write |
| `game24.py` | The rules, an exact solver, the puzzles, two rule-based raters (provided) |
| `tot_parts.py` | Proposers, evaluators, the call meter, and a finished greedy search (provided) |
| `tot_demo.py` | The We Do steps, live cells, and the comparison table (provided) |
| `fixtures/` | Hand-written example replies that the tests use; not recordings of a model |

## We Do: thoughts, trees, and one greedy path

Run each step in the notebook, or in a Python shell started in the lab folder
(`import starter`, `import game24`). Steps 1 to 3 use no model.

**Step 1: decompose the problem.** Run `starter.show_rules()`. It prints the 30
legal first thoughts for 4, 9, 10, 13, then checks three proposals against the
numbers 4, 4, 10: `10 / 4 = 2.5` is accepted, `10 + 4 = 15` is rejected (wrong
arithmetic), and `9 + 4 = 13` is rejected (there is no 9). *Why this matters:* a
thought is one operation, so ordinary code can check every proposal a model makes
and never has to trust its arithmetic.

**Step 2: size the tree.** Run `starter.show_tree_size()`. The full tree has 30
first moves and 2,232 three-step sequences. Brute force, merging states with the
same numbers, makes 522 states before it finds a path. *Why this matters:* the
chapter's "5³ = 125" counts only five proposals per state; the real space is far
larger. And when code can list and check every move, as here, no model is needed
at all (chapter §The Illusion of Universal Applicability). The puzzle is a test
bench, not a use case.

**Step 3: replay the chapter, greedily.** Open `tot_parts.py` and read
`greedy_search`: propose, check, merge repeats, rate, drop states rated
"impossible", follow the best one. Then run `starter.we_do_replay()`.

- With the chapter's proposals and ratings, it finds the chapter's path in 12
  calls (3 to propose, 9 to rate).
- With the **hasty rater** (a deliberately biased rule: combine the largest
  numbers first, never divide), it gives up on 2, 5, 7, 8 after 42 calls, even
  though that puzzle has a solution.
- The last line checks the chapter's own ratings with the exact solver: it keeps
  seven states and three of them are dead ends.

*Why this matters:* greedy search commits like Chain-of-Thought does, so one
misrated branch is fatal. The offline steps use stand-ins instead of a model so
that every count is repeatable. Their numbers show how the *search* behaves with
a given rater, not how well any model performs.

**Step 4: meet the model (5 calls).** Run `starter.live_peek(llm)` (the notebook
already has `llm`; in a shell, run `import labkit` and `llm = labkit.connect()`
after `import starter`). On the puzzle 2, 4, 6, 9, the model proposes three steps (each printed ACCEPTED or REJECTED),
rates three states (each printed beside the exact solver's answer), and tries the
whole puzzle in one call. *Why this matters:* real proposers make arithmetic
mistakes, real raters are wrong, and a current model may solve the puzzle in a
single call. The paper's 4% (Chain-of-Thought) against 74% (ToT) was measured on
GPT-4 in 2023; it is not a property of every model.

**Checkpoint:** `python3 test_lab.py` shows the eight `TestGuided` tests passing,
15 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: three functions

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

Both searches count into a `SearchResult` (see `tot_parts.py`) and end with
`result.finish(reason, meter, goal)`. You never charge the meter yourself: the
proposers and evaluators do, and they raise `BudgetExhausted` *before* a call
that would not fit.

| Counter | Add 1 when |
|---|---|
| `expanded` | the proposer has answered for one state |
| `illegal` | `apply_thought` raises `IllegalThought` |
| `duplicates` | a legal child has the same `key` as one already seen |
| `generated` | a legal child is new |
| `pruned` | a child is dropped because of its score |
| `backtracks` | (depth-first only) a child you went into returns no solution |

- **TODO 1, `bfs_search(root, proposer, evaluator, breadth, max_depth, meter,
  prune_below=1.0)`.** Work one depth at a time, up to `max_depth`, starting with
  only the root in the frontier.
  - Call `proposer.propose(state, meter)` once for each state in the frontier,
    and check every thought with `apply_thought`.
  - Merge children whose `key` was already seen at this depth, from any parent.
  - Return `"found"` at the first child that is the goal.
  - Drop a child that is terminal (one number left) but not 24, without rating it.
  - Rate the remaining children of the whole depth with **one**
    `evaluator.score(children, meter)` call (skip it if there are none). Drop
    those scoring below `prune_below`; `None` keeps them all.
  - Keep the `breadth` highest scores as the next frontier. Ties keep the order
    in which they were generated.
  - Stop with `"exhausted"` when no child survives, `"max_depth"` when the depths
    run out, and `"budget"` when you catch `BudgetExhausted`.
- **TODO 2, `dfs_search(root, proposer, evaluator, max_depth, meter,
  threshold=1.0)`.** Write it recursively.
  - Expand a state as in TODO 1, merging repeats among that state's children
    only. Rate its non-terminal children with one `score` call.
  - Count every child scoring below `threshold` as `pruned` right then.
  - Visit the others from the highest score down (ties keep generation order).
    Each child that returns no solution adds 1 to `backtracks`.
  - Do not expand a state at `depth == max_depth` (the root is depth 0).
  - Stop with `"found"`, `"exhausted"`, or `"budget"`.
- **TODO 3, `calibration_report(rated)`.** `rated` is a list of `(State, label)`
  pairs; repeats count each time.
  - Strip and lowercase each label. Anything other than `sure`, `maybe`, or
    `impossible` raises `ValueError`.
  - Use `solvable(state)` for the truth.
  - Return a dict with `n` (how many pairs), `counts` and `solvable` (each a dict
    keyed by the three labels: how many got that label, and how many of those can
    really reach 24), `false_prune_rate` (solvable "impossible" states divided by
    all "impossible"), and `wasted_keep_rate` (unsolvable "sure" or "maybe" states
    divided by all "sure" or "maybe").
  - A rate whose denominator is 0 is `None`.

Then run `starter.compare()` (offline, no model) and the live cell,
`starter.live_report(llm)`. The live cell runs `live_tot` (your `bfs_search` with
the model as proposer and rater: breadth 2, three proposals, at most 14 calls),
sets it beside the single call, passes the run's ratings to your
`calibration_report`, and asks for one vote.

### Hint Ladder

**Hint 1 (Gentle):** A search controller only decides three things: which state
to expand next, which children to keep, and when to stop. Which of these do BFS
and DFS answer differently?

**Hint 2 (Moderate):** TODO 1 is `greedy_search` with a beam: replace "take the
best child" with "sort survivors, keep `breadth`". TODO 2 is a recursive
`visit(state, depth)` that returns a goal `State` or `None`. TODO 3 is two
counters per label and two divisions guarded against zero.

**Hint 3 (Strong):**
- Expanding a state is the same in both searches, so you can write it once as a
  helper that returns the goal (or `None`) and the new non-terminal children.
- BFS: loop over the depths; inside, start an empty `seen` set, expand every
  frontier state, then score, filter, `sorted(..., key=lambda pair: -pair[1])`
  (Python's sort is stable), and keep the first `breadth`. Wrap the whole loop in
  `try` / `except BudgetExhausted`.
- DFS: add to `pruned` before you loop over the children, add to `backtracks`
  after each recursive call that returns `None`, and put the `try` around the
  first call only.
- TODO 3: `right[label] += solvable(state)` counts the truths, because `True`
  adds as 1.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 26 tests` and `OK (skipped=3)`: all 23
      Layer 1 tests print `ok` (8 guided, 6 for TODO 1, 5 for TODO 2, 4 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass too: the calls your search
      reports match `labkit`'s own count and stay at 14 or fewer; on real model
      output every thought is checked, any path it claims really makes 24, and
      at most 20% of ratings lack a rating word; and a vote reply can be read.
      Layer 2 makes at most 15 calls. It does **not** require a solution: whether
      one is found depends on the model. This counts whenever a model backend
      exists, which is always the case in Colab.
- [ ] `starter.compare()` prints the table below exactly, and `labkit.report()`
      shows 40 calls or fewer for the notebook's model (Layer 2 is reported on its
      own line).

```text
Strategy                    Solved  Calls  Propose  Evaluate  Cache hits  Calls/solve
Greedy (b=1)                     2    180       16       164           0         90.0
BFS b=3                          4    300       28       272           0         75.0
BFS b=5                          4    411       40       371           0        102.8
BFS b=3, 3 samples               4    844       28       816           0        211.0
BFS b=3, vote, no pruning        4     46       34        12           0         11.5
DFS threshold 1.0                4    282       45       237          17         70.5
DFS threshold 0.0                5    321       90       231          12         64.2
Greedy, calibrated rater         5    194       16       178           0         38.8
Brute force, no model            5      0  (1,365 states in code)
```

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. If a `TestLive` test fails, read its message: a small model that cannot
follow "write one step per line" is a result worth reporting, not a bug in your
search.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. Cells that need your code
print a "not finished" line and the self-check reports errors; both are expected.
The Analyst cell near the end runs the reference solution: the comparison table, then the live comparison. Read
them and answer:

1. What did breadth 5 buy over breadth 3?
2. Did rating each state three times help?
3. Among the strategies that rate states one at a time, which had the best calls
   per solve?
4. Did the live single pass (1 call) solve the puzzle?

<details>
<summary>Answers</summary>

1. Nothing but cost: 111 more calls (411 against 300) and no extra puzzle solved.
2. No: 844 calls against 300, still 4 of 5. The rater makes the same mistake
   every time it is asked.
3. The calibrated rater: 38.8 calls per solve, against 75.0 for breadth 3. It is
   the exact solver, so read it as the most that a better rater could buy, not as
   something on sale. The vote row shows 11.5, but each vote call carries up to 39
   candidates and cannot prune, so its calls are not comparable.
4. Read it from your run. If it did, ToT spent up to 14 times the calls for no
   gain on this task. If it did not, check whether ToT did better within its
   14 calls before arguing for the extra cost. One puzzle is one observation, not
   a success rate.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini with the table your run printed: "Here is a table of search strategies
with puzzles solved and model calls. As my advisor, which configuration and
per-request call budget would you approve, and what one metric would you
monitor?"

## Independent challenge (optional, no solution provided)

1. **Scheduling.** Decompose a small meeting-scheduling puzzle (chapter
   §Constraint Satisfaction with Backtracking), where a thought assigns one
   session to a slot, and run the same depth-first controller on it. You will need
   your own state, rules, proposer, and rater.
2. **Hybrid evaluation.** Build the chapter's §Hybrid Strategies pattern: prune
   by value first, then vote among the survivors. Compare its calls with BFS b=3.
3. **A taste of Graph-of-Thought.** Merge two sorted half-lists with one
   aggregation call to a model, and compare its calls with proposing several
   merges and choosing one.

## Key Points

- A ToT controller is ordinary search code: the model proposes and rates, and
  code validates every proposal.
- Breadth hedges against misrating (from 2 to 4 of 5 solved between breadth 1 and
  3), but past that it buys calls, not solutions (breadth 5: 111 more calls, no
  more solves).
- Ensembles fix noise, not bias: three samples of a consistently wrong rater cost
  2.8 times the calls and solve nothing more.
- A lower depth-first threshold recovers what pruning lost (5 of 5), and
  backtracking pays for it (97 calls on 3, 3, 8, 8).
- A calibrated rater beats more breadth (5 of 5 at 194 calls). Measure false
  prunes first.
- Caching ratings by state helped less than you might expect: in the depth-first
  runs it saved 17 of 299 calls (5.7%) at threshold 1.0 and 12 of 333 (3.6%) at
  0.0, well under the chapter's 20 to 40%. This lab caches ratings, not
  proposals. Measure your own task.
- Budget every query and compare against a single pass. ToT explores reasoning
  paths; it does not plan or allocate resources.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Breadth-first controller with beam, pruning, merging, budget | 5.2: ToT search strategies; 5.2: cost explosion, caching, and budgets | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Bfs` (all 6) |
| Depth-first controller with threshold and backtracking | 5.2: ToT search strategies | You Do, TODO 2 | `test_lab.py::TestTodo2Dfs` (all 5) |
| Measure evaluator calibration | 5.2: value versus vote evaluation and calibration | We Do, Steps 3 and 4; You Do, TODO 3; live cell | `test_lab.py::TestTodo3Calibration` (all 4); `TestLive.test_live_controller_safety`; `TestLive.test_live_vote_parses` |
| Compare strategies and a single pass; recommend | 5.2: decomposition with validated proposals; 5.2: cost explosion versus accuracy gain | We Do, Steps 1, 2 and 4; `compare()`; live cell | `TestGuided` (`test_apply_thought_checks_every_step`, `test_tree_size`); `TestLive.test_live_call_accounting`; the Self-Check table |

## Further reading

- Shunyu Yao et al., "Tree of Thoughts: Deliberate Problem Solving with Large
  Language Models," [arXiv:2305.10601](https://arxiv.org/abs/2305.10601). Source
  of the Game of 24 comparison.
- The authors' code,
  [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm).
  It has the Game of 24 propose and value prompts, and the value weights this lab
  borrows (it calls the middle label "likely" where this lab says "maybe").
- Maciej Besta et al., "Graph of Thoughts: Solving Elaborate Problems with Large
  Language Models," [arXiv:2308.09687](https://arxiv.org/abs/2308.09687).
