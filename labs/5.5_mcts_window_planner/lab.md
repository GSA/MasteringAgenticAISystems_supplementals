---
title: "Build a Seeded MCTS Planner for a Maintenance Window and Tune Its Exploration Constant"
chapter: "5.5"
knowledge_items:
  - "5.5: four-phase MCTS cycle (UCT selection, one-child expansion, rollout simulation, backpropagation of visit counts N and cumulative reward Q)"
  - "5.5: UCT exploitation and exploration terms and the exploration constant C (sqrt 2 in theory, tuned in practice; low C locks in early luck, high C spreads visits)"
  - "5.5: final action chosen by visit count; convergence with simulation budget; insufficient budget and RNG re-seeding pitfalls"
  - "5.5: learned value evaluation replacing random rollouts (value-network guidance), with an LLM as the value estimator"
prerequisites:
  - "Chapter 5.5 read first; Chapter 5.2 (Tree-of-Thought) helpful, not required"
  - "Comfortable reading Python classes, loops, and math.log / math.sqrt"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend from labs/_kit/README.md only for the optional live parts"
learning_objectives:
  - "Compute UCT scores and select a child node, reproducing the chapter's worked-example numbers"
  - "Implement backpropagation and a seeded four-phase MCTS loop with one-child expansion that reproduces exact visit counts"
  - "Choose the final action by visit count and confirm it matches the exhaustively computed optimum"
  - "Sweep the exploration constant and diagnose lock-in or over-exploration from visit shares"
  - "Replace random rollouts with an LLM value estimator and show that its call count is bounded by the number of tree nodes"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.5: MCTS Maintenance-Window Planner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.5_mcts_window_planner/lab.ipynb)

> **Synthetic data only.** The portal, the maintenance window, and every success
> rate in this lab are made up. Do not paste agency data into the lab, a prompt,
> or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Compute UCT scores and pick the child to explore next, matching the chapter's
   worked-example numbers.
2. Write backpropagation and a seeded four-phase Monte Carlo Tree Search (MCTS)
   loop that adds one node per iteration and gives the same visit counts on every
   run.
3. Choose the final action by visit count and check it against the true best
   plan, which you can work out by listing all 24 plans.
4. Try several values of the exploration constant C and tell from the visit
   shares whether the search locked in early or spread itself too thin.
5. Let a language model value unfinished plans in place of random rollouts, and
   show that the number of model calls is capped by the size of the tree.

## Scenario

You support *PermitHub*, a fictional county permit portal. Tonight's maintenance
window has three slots to apply an urgent security patch. Each slot runs one
action: SNAPSHOT, PATCH, RESTART, or VERIFY. The window simulator says only how
often each finished plan succeeded in past windows. An ops agent must pick
tonight's first action by planning through simulated windows, and a wrong pick
either leaves the portal exposed or takes it down with no way back.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). If `labkit.doctor()` reports no backend,
carry on: only the live parts need a model. The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. A model backend (see `labs/_kit/README.md`)
is needed only for the model value estimator and Layer 2.

```bash
cd labs/5.5_mcts_window_planner
pip install -r requirements.txt
python3 starter.py     # walks through We Do 1 to 3, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The files:

| File | What it is |
|---|---|
| `starter.py` | Your five TODOs. This is the only file you edit. |
| `window_env.py` | Provided: the actions, the success rates, rollouts, and the exact answer |
| `planner_parts.py` | Provided: the tree node, `expand`, printing, the model value estimator, the reports |
| `test_lab.py` | The self-check |

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`import window_env`, `import starter`). `python3 starter.py` prints Steps 1 to 3
in one go.

**Step 1: meet the window.** Run `window_env.show_window()`. It prints the four
actions, the success rule, the best six of the 24 plans, and each first action's
average and best plan. No action repeats. *Why this matters:* you now know the
right answer before any search runs. PATCH has the best **average** as a first
action (0.617), but the best **plan** starts with SNAPSHOT
(SNAPSHOT, PATCH, VERIFY at 0.90). The planner never reads the rule. It only
sees one simulated window succeed (1) or fail (0).

**Step 2: sample without a tree.** Run
`window_env.flat_monte_carlo(400, seed=7)`. For each first action it fills the
other two slots at random 400 times. It picks PATCH (0.6675 against SNAPSHOT's
0.5825). *Why this matters:* sampling without a tree estimates what happens if
you carry on **at random**, not what happens if you carry on well. This is the
chapter's tree-less Monte Carlo Planning, and here it picks the wrong action even
after 1,600 simulated windows.

**Step 3: the re-seeding bug.** Run both:

```python
window_env.rollout_values(("SNAPSHOT",), 20, seed=7, reseed=True)    # twenty 1s
window_env.rollout_values(("SNAPSHOT",), 20, seed=7, reseed=False)   # 14 of 20
```

*Why this matters:* building a new generator with the same seed for every rollout
repeats one rollout twenty times, so the extra nineteen tell you nothing (chapter
§Simulation Determinism). One seeded generator that keeps advancing across
rollouts gives different rollouts **and** a run you can reproduce exactly.

**Step 4: read the tree node.** Open `planner_parts.py` and read `Node` and
`expand` (in the notebook: `print(inspect.getsource(starter.expand))`). A node
holds `N`, the number of simulations that passed through it, and `W`, their total
reward (the chapter calls it Q). `expand` adds exactly one child: the first
untried action in `ACTIONS` order. *Why this matters:* one child per iteration
means the tree grows only where the search actually goes.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the five functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1, `uct_score(value_sum: float, visits: int, parent_visits: int, c: float) -> float`.**
  Return `value_sum / visits + c * sqrt(ln(parent_visits) / visits)`. Return
  `math.inf` when `visits == 0`. Raise `ValueError` if `visits < 0`, if `c < 0`,
  or if `visits > 0` and `parent_visits < visits`. The tests use the chapter's
  tic-tac-toe statistics (for the last one, exact arithmetic gives 1.848 where the
  chapter prints 1.849).
- **TODO 2, `select_child(node: Node, c: float) -> Node`.** Return the child in
  `node.children.values()` with the highest
  `uct_score(child.W, child.N, node.N, c)`. On a tie, the first one wins. Raise
  `ValueError` if the node has no children.
- **TODO 3, `backpropagate(path: list[Node], reward: float) -> None`.** Every
  node on the path gets `N += 1` and `W += reward`. There is one agent, so the
  reward is never negated. Raise `ValueError`, changing nothing, if `reward` is
  outside 0 to 1.
- **TODO 4,
  `run_mcts(iterations: int, c: float = SQRT2, seed: int = 0, evaluator=None) -> Node`.**
  Create `rng = random.Random(seed)` **once** and `root = Node(())`. Then, exactly
  `iterations` times:
  1. **Selection:** start with `path = [root]`. While the node has no untried
     actions and is not terminal, move to `select_child(node, c)` and append it.
  2. **Expansion:** if the node is not terminal, replace it with `expand(node)`
     and append the new child.
  3. **Simulation:** for a terminal node, the reward is
     `sample_reward(node.state, rng)`. Otherwise it is `rollout(node.state, rng)`
     when `evaluator is None`, and `evaluator(node.state)` when it is not (the
     evaluator uses no random numbers).
  4. **Backpropagation:** `backpropagate(path, reward)`.

  Return the root. Raise `ValueError` if `iterations < 1` or an evaluator value
  is outside 0 to 1.
- **TODO 5, `recommend(root: Node) -> str`.** Return the action of the
  most-visited child. Break a tie on visits by the higher mean reward, and a full
  tie by the order the children were added. Raise `ValueError` if there are no
  children.

The tests compare exact visit counts, so draw random numbers in the order above.

### Then run your planner

Use the notebook cells, or a shell in the lab folder after
`from starter import *`.

**Budget.** Run `print_root(run_mcts(40, seed=7))` and the same with 400. At 40
iterations the most-visited first action is PATCH; at 400 it is SNAPSHOT. Also
look at the "most-visited plan" line. At 400 the first action is right but the
last slot is not settled yet; at 2,000 the line reads SNAPSHOT, PATCH, VERIFY.
Only the first action is carried out before the agent plans again.

**Exploration constant.** Run `c_sweep()`. For seven values of C it runs 500
iterations on each of 20 seeds and prints how often the pick is right and the
**top share**: the part of all visits that went to the most-visited first action.
The verdict column is this lab's rule of thumb: `LOCK-IN RISK` at a mean share of
80% or more, `OVER-EXPLORING` under 40% (an even split over four actions is 25%).
The chapter's rough guide is a clear winner with a 30 to 60% share. Notice that
C = 3 falls inside that range here and still picks wrong in 5 runs of 20, so
where you can measure accuracy, do not judge by share alone.

**Model value estimator (optional, needs a model).** Run `compare_guided(llm)`,
where `llm` comes from the notebook's setup cell (locally,
`python3 starter.py` does this at the end when a backend exists). It runs your
search twice for 48 iterations: once with random rollouts, and once with the
model estimating each unfinished plan. There are only 16 unfinished plans (4 of
one action, 12 of two), each asked once, so it makes at most 16 model calls. It
prints both picks and a table of the model's values beside the exact ones. The
model is not told the success rule, so its values are guesses: read the Gap
column before you trust them.

### Hint Ladder

**Hint 1 (Gentle):** Every number the planner needs is either a count of visits
or a sum of rewards. Which one tells you how much to trust the other?

**Hint 2 (Moderate):** TODO 1 is one line plus guards. TODO 2 is a `max` over the
children (Python's `max` keeps the first of equal scores; if you write the loop
yourself, replace the best only on a strict `>`). TODO 3 is a loop. TODO 4 is a
`for` loop with four labeled blocks that call TODOs 2 and 3 and the provided
`expand`, `rollout`, and `sample_reward`. TODO 5 is a `max` over a key tuple.

**Hint 3 (Strong):**

```text
for _ in range(iterations):
    node = root; path = [root]
    while not node.untried and not is_terminal(node.state):
        node = select_child(node, c); path.append(node)
    if not is_terminal(node.state):
        node = expand(node); path.append(node)
    reward = terminal ? sample_reward : (evaluator or rollout)
    backpropagate(path, reward)
```

Make one `random.Random(seed)` *before* the loop (re-creating it inside is the
Step 3 bug). TODO 5's key is `(child.N, child.mean)`, over
`root.children.values()`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 25 tests` and `OK (skipped=3)`: all 22
      Layer 1 tests print `ok` (4 guided, 4 for TODO 1, 3 for TODO 2, 2 for
      TODO 3, 6 for TODO 4, 3 for TODO 5), with no edits to `test_lab.py`.
- [ ] `print_root(run_mcts(400, seed=7))` shows SNAPSHOT N=188, PATCH N=113,
      RESTART N=50 and VERIFY N=49, and `recommend` on that tree returns
      `'SNAPSHOT'`.
- [ ] `c_sweep()` shows 20/20 correct at C = 1.414 and 10/20 at C = 0.
- [ ] With `--live`, the three `TestLive` tests pass: at least 14 of the 16 model
      replies can be read; SNAPSHOT then PATCH is valued at or above the median
      of the two-action plans (and those plans do not all get one value); and a
      48-iteration guided search asks nothing new. This is required in Colab. It
      is waived locally when the tests print SKIP because you have no backend: a
      skipped test is not a passed test.
- [ ] After one pass through the notebook, `labkit.report()` shows 40 model
      calls or fewer across its lines (Layer 2 uses at most 16 of them).

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. TODO 4 and TODO 5 tests also depend on the earlier TODOs.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs
the reference solution's `report(llm)`: the window, the tree-less pick, the
search at 40, 400 and 2,000 iterations, the C sweep, and, if a model is
available, the guided comparison. Read it and answer:

1. Which value of C would you deploy?
2. Why is the tree-less pick, PATCH, wrong?
3. 40 iterations said PATCH and 400 said SNAPSHOT. What does that tell you about
   setting a planning budget?

<details>
<summary>Answers</summary>

1. C = 1.414: right in 20 of 20 runs, with a 55% top share. C = 0 was right in
   only 10 of 20 because early luck locks in. C = 3 was right in 15 of 20 because
   the visits stay spread (34% top share). With 20 seeds, 19 and 20 out of 20 are
   not a real difference; the clear failures are the two ends. You can score
   accuracy here only because the right answer is known, so in production keep
   such a known-answer case to tune against.
2. It averaged random continuations (0.6675 for PATCH against 0.5825 for
   SNAPSHOT). The best plan, SNAPSHOT then PATCH then VERIFY at 0.90, starts with
   SNAPSHOT, and the best that can follow PATCH first is 0.70.
3. Too small a budget is wrong without saying so. Set a minimum iteration count
   and watch the top visit share. Compare shares only at the same budget: with
   C = 1.414 and seed 7 the share is 47% at 400 iterations and 80% at 2,000, and
   there the high share means the search has settled, not that it locked in
   early.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the sweep table your run printed: "Here is a table of a planning
algorithm's accuracy and visit concentration for seven settings of its
exploration constant. As my advisor, which setting should we use, and what should
we monitor in production to catch drift?"

## Independent challenge (optional, no solution provided)

1. **Tree reuse.** Commit SNAPSHOT, make that child the new root, and count the
   iterations you did not have to repeat (chapter §Practical Implementation
   Considerations).
2. **Chance outcomes.** Let PATCH fail 20% of the time and give each outcome its
   own node (chapter §Expansion).
3. **Progressive widening.** Add six decoy actions and reveal actions only as a
   node's visit count grows (chapter §Branching Factor).
4. **Policy prior.** Ask the model to rank the next actions and use the ranking
   as a prior in the exploration term (PUCT style).
5. **Two objectives.** Score success and window minutes, and report the plans
   that no other plan beats on both (a Pareto set).

## Key Points

- UCT's exploration bonus lets an under-tried move outrank a proven one until the
  evidence is in.
- Backpropagation counts visits and sums rewards. Keeping N separate lets the
  planner choose by weight of evidence.
- C has two failure modes: at 500 iterations C = 0 locked onto early luck (10 of
  20 correct) and C = 3 spread visits too thin (15 of 20).
- Sampling without a tree picked PATCH; the tree picked SNAPSHOT by concentrating
  on the best continuation.
- Reproducible and independent are compatible: seed one generator once and let it
  advance.
- A model value estimator replaces rollouts at new leaves for one call per
  unfinished plan, so the size of the tree caps the cost (16 here), not the number
  of iterations.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Compute UCT and select a child | 5.5: UCT exploitation and exploration terms and C | You Do, TODO 1 and TODO 2 | `test_lab.py::TestTodo1UctScore` (all 4); `TestTodo2SelectChild` (all 3) |
| Backpropagate; seeded four-phase loop | 5.5: four-phase MCTS cycle | We Do, Steps 3 and 4; TODO 3 and TODO 4 | `TestTodo3Backpropagate` (all 2); `TestTodo4RunMcts` (`test_todo4_exact_counts_seed7_400`, `test_todo4_first_four_expand_root`, `test_todo4_reproducible`) |
| Choose by visits; match the optimum | 5.5: final action by visit count; budget | We Do, Steps 1 and 2; TODO 5; the 40 and 400 runs | `TestTodo5Recommend` (`test_todo5_most_visits_wins`, `test_todo5_tie_breaks_on_mean`); `test_todo4_converges_2000` |
| Sweep C and diagnose | 5.5: the exploration constant C | `c_sweep()` | `TestTodo5Recommend.test_todo5_c_sweep_matches`; the sweep Self-Check item |
| Model value estimator, bounded calls | 5.5: learned value evaluation replacing rollouts | TODO 4 evaluator hook; `compare_guided` | `test_todo4_evaluator_replaces_rollouts`, `test_todo4_llm_evaluator_scripted`; `TestLive` (all 3) |

## Further reading

- Levente Kocsis and Csaba Szepesvári, "Bandit Based Monte-Carlo Planning," ECML
  2006, [doi:10.1007/11871842_29](https://doi.org/10.1007/11871842_29). The UCT
  algorithm.
- Peter Auer, Nicolò Cesa-Bianchi and Paul Fischer, "Finite-time Analysis of the
  Multiarmed Bandit Problem," *Machine Learning* 47, 2002,
  [doi:10.1023/A:1013689704352](https://doi.org/10.1023/A:1013689704352). The
  UCB1 rule that UCT builds on.
- Cameron Browne et al., "A Survey of Monte Carlo Tree Search Methods," *IEEE
  Transactions on Computational Intelligence and AI in Games* 4(1), 2012,
  [doi:10.1109/TCIAIG.2012.2186810](https://doi.org/10.1109/TCIAIG.2012.2186810).
- David Silver et al., "Mastering the game of Go with deep neural networks and
  tree search," *Nature* 529, 2016,
  [doi:10.1038/nature16961](https://doi.org/10.1038/nature16961).
- Beyond the chapter, tree search guided by language models: Andy Zhou et al.,
  "Language Agent Tree Search" ([arXiv:2310.04406](https://arxiv.org/abs/2310.04406)),
  and Shibo Hao et al., "Reasoning with Language Model is Planning with World
  Model" ([arXiv:2305.14992](https://arxiv.org/abs/2305.14992)).
