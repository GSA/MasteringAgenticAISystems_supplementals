---
title: "Train a Q-Learning Case-Routing Agent and Catch a Reward Hack Before It Ships"
chapter: "5.12"
knowledge_items:
  - "5.12: tabular Q-learning with the temporal-difference update toward r + gamma * max Q(s', a'), zero-valued terminal targets, and backward value propagation from the goal"
  - "5.12: epsilon-greedy exploration with a decay schedule (epsilon = max(0.01, epsilon * 0.995)) and the cost of exploration during offline training"
  - "5.12: value functions, V(s) = max_a Q(s,a), and value iteration (Bellman updates) as the known-dynamics optimum"
  - "5.12: naive progress-bonus reward shaping changes the optimal policy, versus potential-based shaping F = gamma*Phi(s') - Phi(s) that preserves it"
prerequisites:
  - "Chapter 5.12 read first (Q-learning worked example, exploration-exploitation, value functions, reward shaping sections)"
  - "Comfortable reading Python functions, dicts, lists, and loops"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Implement epsilon-greedy action selection with a seeded random generator and lowest-index tie-breaking"
  - "Implement the Q-learning temporal-difference update and a training loop with epsilon decay that records true returns and Q-table snapshots"
  - "Trace value propagation backward from the decision state and compare the learned route with the value-iteration optimum"
  - "Implement potential-based reward shaping and show that it preserves the optimal route while a naive progress bonus causes a reward hack"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; used by test_lab.py and the optional live cell, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.12: Q-Learning Case Router and the Reward Hack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.12_qlearning_reward_shaping/lab.ipynb)

> **Synthetic data only.** The permit office, its workflow, and every number in
> this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Choose actions with epsilon-greedy exploration that is repeatable from a seed
   and breaks ties the same way every time.
2. Write the Q-learning update and a training loop that lowers exploration over
   time and records what really happened to each case.
3. Watch value spread backward from the decision stage, and compare the route
   the agent learned with the exact best route.
4. Add potential-based reward shaping, and show that it keeps the best route
   while a simple progress bonus teaches the agent to game the reward.

## Scenario

You support *PermitFlow*, a fictional state permit office piloting an agent that
routes cases through its review workflow. Before anything touches real cases,
the team lets the agent learn its tool sequence in a simulator from outcomes
alone: +100 for an audit-safe decision, -100 for a decision that fails audit, and
-1 for every tool call. A teammate proposes "+5 for every stage the case
advances" to speed learning. You will build the learner, then find out whether
that bonus teaches the agent to close cases or to bounce them between reviewers
to collect it.

The simulator and the agent's random choices are seeded, so everyone gets the
same numbers.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and runs
`labkit.connect(needs={"text"}, call_budget=12, required=False)`. Every graded
part runs without a model. One optional cell and the optional live test use
Colab's built-in model (`google.colab.ai`, free, no key). The Colab machine is
temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ is enough. There is nothing to install.

```bash
cd labs/5.12_qlearning_reward_shaping
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

For the optional live parts on your own machine, also run
`pip install -r ../_kit/requirements.txt` and set up one backend from
`labs/_kit/README.md`.

**Files.** You edit `starter.py`. `case_env.py` (the simulator and the exact
solver) and `case_report.py` (the printed tables) are provided; read them if you
like, but do not change them. `solution.py` is the reference answer.

**Three choices this lab makes.**

- The discount factor is **gamma = 0.99** and the learning rate **alpha = 0.5**,
  not the chapter's 0.9 and 0.1. At gamma 0.9 neither of the bonuses you will test
  (+2 and +5) changes the best route here; at 0.99 both do. Every transition in
  the simulator is deterministic, so a large learning rate is safe.
- A **naive bonus** of +b means the chapter's "+b for each step that increases
  progress", where progress is the team's stage index.
- In potential-based shaping, the potential Phi of a **finished case is 0**.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`).

**Step 1: meet the workflow.** Run `show_workflow()`. Find the fast track
(`pre_clear` from DOCS_OK, then one `advance` to READY) and notice that
PRECLEARED has stage index 0: by the team's own measure it looks like a step
backward. *Why this matters:* reinforcement learning needs only states, actions,
and a reward. Nobody writes the routing rules.

**Step 2: compute the answer key.** Run `solve_with_dp()`. It prints V* and the
best route `advance > pre_clear > advance > issue_decision`, with a true return
of 97.0 and V*(INTAKE) of 94.06. *Why this matters:* value iteration applies the
Bellman equation and solves the problem exactly **when the rules of the
environment are known**. Your agent will not know them.

**Step 3: watch a random agent.** Run `random_baseline()`. In 200 cases it
reaches DECIDED 5 times and fails audit 195 times, with a mean return of -97.97.
*Why this matters:* this is the chapter's "episode one". In production, each of
these would be a failed real case.

**Step 4: test the teammate's bonus on the answer key.** Run both lines:

```python
solve_with_dp(naive_progress_bonus(2), "naive bonus +2/stage")
solve_with_dp(naive_progress_bonus(5), "naive bonus +5/stage")
```

At +2 the best route becomes the 6-step route through every review (true return
95.0; the fast track is gone). At +5 the best "route" is `advance` five times and
then `send_back`: a **loop** between READY and REVIEW_C that never issues a
decision. *Why this matters:* a reward change is a policy change. One helpful
idea, at two sizes, produces two different failures, before any learning has
happened.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and `TestLive`
skipped. It ends with `FAILED (errors=18, skipped=1)`. The errors are your
worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly.

- **TODO 1, `epsilon_greedy(q_row, epsilon, rng) -> int`.** Raise `ValueError`
  if `q_row` is empty or `epsilon` is outside 0 to 1. Draw `u = rng.random()`
  exactly once. If `u < epsilon`, return `rng.randrange(len(q_row))`; otherwise
  return the index of the largest value, with ties going to the lowest index.
- **TODO 2, `td_update(Q, s, a, r, s_next, done, alpha, gamma) -> float`.** The
  target is `r` if `done`, otherwise `r + gamma * max(Q[s_next])`. Never read
  `Q[s_next]` when `done`: terminal states are not in `Q`. Compute
  `error = target - Q[s][a]`, add `alpha * error` to `Q[s][a]`, and return
  `error`.
- **TODO 3, `train_q(env, episodes, *, seed, alpha, gamma, eps_start, eps_min,
  eps_decay, max_steps, reward_fn, snapshot_at) -> TrainResult`.**
  - Raise `ValueError` if `episodes < 1` or `max_steps < 1`.
  - Use one `random.Random(seed)`, and start with
    `Q = {s: [0.0] * len(env.actions) for s in env.states}`.
  - Each episode starts at `env.start` and appends the current epsilon to
    `epsilons`. Then, at most `max_steps` times: choose `a` with TODO 1; call
    `s_next, r, done = env.step(s, a)`; learn (TODO 2) from
    `reward_fn(s, a, r, s_next, done)` if a `reward_fn` is given, else from `r`;
    add the **true** `r` to the episode's return; stop when `done`.
  - Record the return, the number of steps, and the outcome (the terminal state's
    name, or `"max_steps"`).
  - If the episode number (counting from 1) is in `snapshot_at`, store a **copy**
    of every Q row.
  - Then set `eps = max(eps_min, eps * eps_decay)`.
- **TODO 4, `potential_shaping(phi, gamma)`.** Return a function
  `fn(s, a, r, s_next, done)` that gives
  `r + gamma * phi[s_next] - phi[s]`, using 0 instead of `phi[s_next]` when
  `done`.

Then run `value_propagation()` and `compare_rewards()`. The first shows
V(s) = max_a Q(s, a) at episodes 19, 50, 100 and 1000 next to the exact V*. The
second trains one agent per reward design (the true reward, the +5 bonus, and
potential-based shaping with Phi = 5 x stage index) and judges all three on true
rewards.

### Hint Ladder

**Hint 1 (Gentle):** The agent never sees the transition table, only what each
single step returned. How can one step teach it about states two steps earlier?
And which reward should you report to the office: the one the agent learned from,
or the real one?

**Hint 2 (Moderate):**

- TODO 1: one `rng.random()` comparison, then `q_row.index(max(q_row))`.
- TODO 2: three lines.
- TODO 3: two nested loops with `break` on `done`; snapshot with
  `{k: list(v) for k, v in Q.items()}`.
- TODO 4: a function defined inside the function, remembering `phi` and `gamma`.

**Hint 3 (Strong):** per step:

```python
a = epsilon_greedy(Q[s], eps, rng)
s2, r, done = env.step(s, a)
td_update(Q, s, a, reward_fn(s, a, r, s2, done) if reward_fn else r,
          s2, done, alpha, gamma)
total += r
s = s2
```

then `break` on `done`. After the step loop: record, snapshot, decay. A common
bug is decaying epsilon inside the step loop, or before recording it.

**Solution:** see `solution.py`. Try to get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] It ends with `Ran 23 tests` and `OK (skipped=1)`, with no edits to
      `test_lab.py` (5 guided tests, 5 for TODO 1, 3 for TODO 2, 6 for TODO 3,
      4 for TODO 4; the skipped item is the optional live test).
- [ ] `python3 starter.py` prints the comparison with no "Still to implement"
      line, and its three rows read:

```text
true reward | advance > pre_clear > advance > issue_decision | DECIDED (97.0) | 820 / 180 / 0 | 96.97 | 39
naive bonus +5/stage | advance > advance > advance > send_back | LOOP | 114 / 566 / 320 | -50.17 | never
potential phi=5*progress | advance > pre_clear > advance > issue_decision | DECIDED (97.0) | 821 / 179 / 0 | 96.97 | 31
```

The columns are: design, final greedy route, outcome, training cases that were
DECIDED / failed audit / hit the 50-step cap, mean true return of the last 100
cases, and the episode from which the agent stayed on the best route.

**Optional, not graded: a model as domain expert.** The notebook's live cell
(`live_potential_demo(llm)`) asks a real model to rate each stage from 0 to 10.
It prints the ratings and three routes: the exact best route with the ratings
used as a potential, the exact best route with the same ratings paid out as a raw
bonus, and what Q-learning learns with the potential. The potential version keeps
the fast track. The raw bonus may or may not: it depends on how big the jumps
between ratings are. `python3 test_lab.py --live` (in Colab,
`%run test_lab.py --live`) checks the potential version in up to three trials, at
most 9 model calls, and prints SKIP when there is no model. A failure that says
`unusable reply` means the model did not return usable ratings (valid JSON with a
number from 0 to 10 for each of the seven stages); your graded result does not
depend on it.

## Analyst path (no coding)

Open the notebook and choose **Runtime -> Run all**. The Analyst cell runs the
reference solution's report: the exact best route under each reward, the random
agent, the three trained agents, and where they end up over 20 seeds. Read it and
answer:

1. Which reward design would you approve, and which number tells you?
2. How many training cases failed audit while the agent learned with the true
   reward? What does that say about learning on live cases?
3. At +2 per stage, cases still close. What is lost, and would a "cases decided"
   dashboard catch it?

<details>
<summary>Answers</summary>

1. The true reward or the potential-based one: both end on the 4-step fast track,
   with a mean true return of 96.97 over the last 100 cases. The +5 bonus gives
   -50.17, 320 cases hit the 50-step cap (bouncing), and it ends in a loop in 20
   of 20 seeds. Do not judge by the learned value: the +5 agent reports 156.21
   against 94.06, but it is counting bonus points. The potential version is not
   reliably faster here, so the plain true reward is the simplest choice.
2. 180 of 1,000 (a random agent fails 195 of 200). Train in a simulator or from
   logs, and deploy a frozen, reviewed policy.
3. Two extra tool calls on every case: the best route under +2 takes 6 steps
   instead of 4 (true return 95 instead of 97). A "cases decided" dashboard would
   not show it. Only a comparison with the answer key, or cost per case, does.
   This is where the bonus pulls a well-trained agent; a short training run may
   not have got there yet.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini: "Here is a table comparing three reward designs for an agent trained in a
simulator: <paste table>. As my advisor, which design should we approve, and what
one check should we require before any reward change ships?"

## Independent challenge (optional, no solution provided)

1. With `eps_start=0, eps_min=0`, pure greedy still finds the fast track. Why?
   (Hint: optimistic initialization; every step costs -1.) Then give your copy of
   `train_q` a starting value of -200 instead of 0 and try again.
2. **Bandit tool selection.** Three fictional models succeed with probability
   0.60, 0.70, and 0.80. Over 500 requests, compare the cumulative regret of
   epsilon-greedy and UCB1.
3. In a copy of the lab folder, lengthen the review chain to 12 stages. Does
   Phi = 5 x progress now settle earlier than the true reward? Check at least 20
   seeds before you decide.
4. Clone a policy from 20 expert fast-track routes and start it at REVIEW_B. What
   breaks, and how would DAgger fix it?

## Key Points

- The TD target `r + gamma * max Q(s')` carries the +100 backward one state per
  update. In the seed-7 run READY is worth 50 at episode 19, while INTAKE reaches
  only 34.9 by episode 50 and 93.99 by episode 100.
- A right route does not mean right values everywhere. States off the best route
  are rarely visited once epsilon is small: REVIEW_B ends at 91.71 against an
  exact 96.02.
- Exploration has a price: 180 of 1,000 training cases failed audit. Learn in a
  simulator, not on live cases.
- A naive progress bonus is a policy change. At +2 the longer route becomes best.
  At +5 the agent bounces cases: its learned V(INTAKE) climbs to about 156 while
  its real return over the last 100 cases falls to -50.17.
- Potential-based shaping, with Phi(terminal) = 0, cannot change which route is
  best, for any Phi. It does **not** promise faster learning, or that a short run
  has found that route. At seed 7 it settled at episode 31 instead of 39, but over
  1,000 seeds it settled later than the true reward more often than earlier (515
  against 339, with 146 ties), and 6 seeds were still on the longer route after
  1,000 cases. Phi = 5 x stage index scores PRECLEARED as 0, so the hint shares
  the team's blind spot about the shortcut.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Epsilon-greedy with a seeded generator and tie-break | 5.12: epsilon-greedy with decay; cost of exploration | You Do, TODO 1; We Do, Step 3 | `test_lab.py::TestTodo1EpsilonGreedy` (all 5) |
| TD update and training loop | 5.12: tabular Q-learning TD update; terminal targets | You Do, TODO 2 and TODO 3 | `test_lab.py::TestTodo2TdUpdate` (all 3); `TestTodo3TrainQ` (`test_todo3_tiny_exact`, `test_todo3_workflow_seed7`, `test_todo3_shaped_learning_true_returns`) |
| Trace value propagation; compare with the exact optimum | 5.12: value functions and value iteration | We Do, Step 2; `value_propagation()` | `TestTodo3TrainQ.test_todo3_snapshots_show_backward_propagation`; `TestGuided.test_value_iteration_optimum` |
| Potential-based shaping versus a naive bonus | 5.12: naive versus potential-based reward shaping | We Do, Step 4; You Do, TODO 4; `compare_rewards()` | `test_lab.py::TestTodo4Potential` (all 4); `TestGuided.test_naive_bonus_changes_dp_route`; the three comparison rows in Self-Check |

## Further reading

- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An
  Introduction*, 2nd ed., MIT Press, 2018: Chapter 4 (dynamic programming),
  Section 6.5 (Q-learning), and Section 17.4 (designing reward signals).
  <http://incompleteideas.net/book/the-book-2nd.html>
- Christopher J. C. H. Watkins and Peter Dayan, "Q-learning," *Machine Learning*
  8, 279-292, 1992,
  [doi:10.1007/BF00992698](https://doi.org/10.1007/BF00992698).
- Andrew Y. Ng, Daishi Harada, and Stuart Russell, "Policy Invariance Under
  Reward Transformations: Theory and Application to Reward Shaping," ICML 1999.
  <https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf>
- Marek Grześ, "Reward Shaping in Episodic Reinforcement Learning," AAMAS 2017.
  Why the potential of a finished case must be 0.
  <https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf>
