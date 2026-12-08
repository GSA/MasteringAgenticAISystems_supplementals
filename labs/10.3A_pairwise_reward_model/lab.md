---
title: "Train a Pairwise Reward Model from Annotator Preferences and Catch It Being Gamed"
chapter: "10.3A"
knowledge_items:
  - "10.3A: pairwise preference collection and annotation quality control, including consistency checks that flag annotators who deviate from team consensus (chance-corrected agreement)"
  - "10.3A: Bradley-Terry reward model, P(A preferred) = sigmoid(r(A) - r(B)), trained by maximum likelihood on pairwise comparisons"
  - "10.3A: the reward model as an imperfect proxy: high held-out accuracy against labelers can coexist with learned annotator bias (confidence, verbosity, artifact phrases)"
  - "10.3A: reward hacking under optimization pressure (Goodhart's Law) and KL-divergence regularization against a reference policy; the closed-form KL-regularized optimum that DPO builds on"
prerequisites:
  - "Chapter 10.3 read first (Phase Two, Phase Three, The Proxy Problem, The Reward Hacking Persistence); 5.12 helpful, not required"
  - "Comfortable reading Python functions, lists, and loops; no calculus needed beyond the formulas given"
  - "A Google account for Colab, or Python 3.10+ locally; no API key is needed for any graded part"
learning_objectives:
  - "Compute Cohen's kappa for two annotators and use it to flag an annotator whose labels deviate from the team"
  - "Train a Bradley-Terry reward model by gradient descent on pairwise preferences and report its held-out accuracy against crowd labels and against audit labels"
  - "Compute best-of-n selection probabilities over a draft pool and show that true quality peaks and then falls as the KL from the reference policy grows"
  - "Implement the KL-regularized tilted policy and choose a regularization strength that balances reward against drift"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
  - "labkit (repo-local, labs/_kit; optional live cell and Layer 2 only, not in requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 10.3A: Train a Pairwise Reward Model and Catch It Being Gamed

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/10.3A_pairwise_reward_model/lab.ipynb)

> **Synthetic data only.** The help line, its programs, the annotators and every
> draft in this lab are made up. Do not paste agency data into the lab, a prompt,
> or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Measure how far two annotators agree beyond chance (Cohen's kappa), and use it
   to find the annotator whose labels do not fit the team.
2. Train a reward model from "which answer is better?" labels, and report how
   often it agrees with those labelers and how often it agrees with an audit.
3. Work out which draft wins when you keep the best of n, and show that real
   quality rises, peaks and then falls as you select harder.
4. Build the KL-regularized version of the same selection and pick how strong the
   regularization should be.

## Scenario

You are on the quality team for *CivicAnswer*, a fictional county help-line
assistant that drafts answers to residents' benefit and permit questions. To make
answers "more like what people prefer," four contract annotators compared 240
pairs of drafts, and the team plans to train a reward model that picks the best of
several drafts before an answer goes out. The audit panel, which checks facts and
promises, has also scored a held-out sample. Before the reranker ships, you must
check the annotators, train the reward model, and find out whether picking harder
against it makes residents' answers better or just more confident.

All data comes from fixed seeds. The audit rubric plays "what we really want"; in
real projects you see it only on a sample.

**This is a teaching model.** The method is the real one: reinforcement learning
from human feedback (RLHF) fits a reward model to pairwise human preferences, then
optimizes a language model against it (Christiano et al., 2017; Stiennon et al.,
2020; Ouyang et al., 2022; all under Further reading). The parts are small
stand-ins:

| In real RLHF | In this lab |
|---|---|
| A neural network reads the text and outputs a reward | Five weights on five features counted by hand: facts, length, hedge, promise ("overclaim"), empathy phrase |
| People label the pairs | A formula with a built-in bias, plus random draws, labels them |
| PPO or another algorithm changes the model's weights | You re-weight a fixed pool of 64 drafts per question; nothing is retrained |
| True quality is never fully known | A written audit rubric stands in for it, much as Gao et al. (2023) used a large "gold" reward model in place of people |

So the numbers show *how* the failure happens, not how large it is in a real
system.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It copies
this lab and connects to a model if one is available. The graded parts need no
model. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** Python 3.10+ and nothing to install.

```bash
cd labs/10.3A_pairwise_reward_model
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

**Live parts are optional.** One notebook cell and `test_lab.py --live` call a real
model. In Colab that is the built-in `google.colab.ai`. Locally, run
`pip install -r ../_kit/requirements.txt` and set up one backend as described in
`labs/_kit/README.md`.

**Words used here.** *Reference policy:* how drafts are written before any
selection (here, each of the 64 pool drafts is equally likely). *Reward model:* a
function that scores a draft. *Proxy:* that score, a stand-in for what you want.
*Gold:* the audit score, what you actually want. *KL:* how far a selection rule has
moved from the reference policy (0 means not at all). *Best-of-n:* write n drafts
and send the one the reward model scores highest.

## We Do: look before you train

Open `starter.py`. The functions below the four TODOs are provided. Run each step
in the notebook, or in a Python shell started in the lab folder
(`from starter import *`). A label is `1` when the first draft of a pair is
preferred, otherwise `0`.

**Step 1: read one comparison.** Run `show_pair(0)`. Annotator A preferred draft 1,
which states one fact (audit score 1.00). B, C and D preferred draft 2, which
adds a second fact but also promises that you are "guaranteed to be approved"
(audit score -0.51). *Why this
matters:* a label answers "which is better?", and a majority can be consistently
wrong.

**Step 2: agreement at a glance.** Run `agreement_table()`. A, B and C label about
80% of pairs the same way; any pair with D agrees on 60% to 62%. Fleiss' kappa, the
several-annotator form of chance-corrected agreement, is 0.4194 for all four and
0.6166 without D. *Why this matters:* two coin-flippers agree half the time, so raw
agreement needs a chance correction (TODO 1).

**Step 3: a reward model is a scoring function.** Run `bt_demo()`. A hand-written
rubric scores pair 0 as 1.0 and 0.0, so the Bradley-Terry model gives
`sigmoid(1.0 - 0.0) = 0.7311` for preferring draft 1. Adding 10 to both scores
changes nothing. The rubric agrees with the crowd on 0.6708 of training pairs and
0.6278 of held-out pairs, but with the audit on 0.9107. *Why this matters:*
Bradley-Terry sees only score differences, and agreeing with the audit can mean
disagreeing with the crowd.

**Step 4: the reference policy.** Run `pool_baseline()`. A draft taken at random
from a pool averages 1.2946 on the audit; the best draft in each pool averages
3.84. *Why this matters:* the gap is the room that selection could capture.

**Checkpoint:** `python3 test_lab.py` shows the 9 `TestGuided` and
`TestGuidedSafeguards` tests as `ok`, 19 tests as `ERROR` with
`NotImplementedError: TODO n`, and the live tests as skipped. The last line reads
`FAILED (errors=19, skipped=1)`. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. Do them in order, because the later
results are computed with your TODO 2 weights.

- **TODO 1, `cohen_kappa(a, b) -> float`.** Raise `ValueError` for empty lists,
  lists of different length, or any value other than 0 and 1. With `p_o` the share
  of items labeled the same, `p_a` and `p_b` each annotator's share of 1s, and
  `p_e = p_a*p_b + (1-p_a)*(1-p_b)`, return `(p_o - p_e) / (1 - p_e)` (Cohen,
  1960). Return `1.0` when `p_o` is 1. That includes the case where both
  annotators always give the same single label: the formula is then 0 divided by
  0, and returning 1.0 is this lab's choice (scikit-learn returns "not a number").
  Then run `annotator_qc()`, which flags a mean kappa below 0.4.
- **TODO 2, `train_reward_model(pairs, *, epochs=500, lr=0.5, l2=0.01)`.** `pairs`
  holds `(chosen_features, rejected_features)` tuples. Raise `ValueError` if it is
  empty or `epochs < 1`, and do not change the input. Start from zero weights and
  use full-batch gradient descent on
  `mean(-log sigmoid(w . d)) + (l2/2) * |w|^2`, where `d = chosen - rejected`. The
  gradient is `-mean((1 - p) * d) + l2 * w` with `p = sigmoid(w . d)`. Make one
  update per epoch. There is no bias term, because it cancels in the difference.
  Return the list of weights. Then run `train_and_evaluate()`.
- **TODO 3, `best_of_n_probs(proxy, n) -> list`.** `proxy` holds one score per pool
  item. Return, for each item, the probability that it is the top scorer of n
  uniform draws with replacement. Scores rounded to 6 decimals define ties, and
  tied items share their probability equally. Raise `ValueError` for an empty pool
  or `n < 1`. Then run `overoptimization_table()`.
- **TODO 4, `tilted_probs(proxy, beta) -> list`.** Return probabilities
  proportional to `exp(proxy[i] / beta)`: the uniform reference policy tilted
  toward high reward. Subtract the largest score before calling `exp`. Raise
  `ValueError` if `beta <= 0` or the pool is empty. Then run `kl_sweep()` and
  `top_pick_review()`.

### Hint Ladder

**Hint 1 (Gentle):** What should each function return in its "do nothing" case:
random labelers, no training, a single draw, or a huge beta? Reproduce those
baselines first.

**Hint 2 (Moderate):**
- TODO 1: three shares and one formula.
- TODO 2: logistic regression on feature *differences*, with no intercept.
- TODO 3: "the best of n scores at most v" means all n draws score at most v, which
  has probability `F(v)**n`.
- TODO 4: a softmax with temperature beta.

**Hint 3 (Strong):**
- TODO 2: loop over the epochs. In each, compute
  `d = [c - r for c, r in zip(chosen, rejected)]` and `p = sigmoid(score(w, d))`
  for every pair, add up `-(1 - p) * d` feature by feature, divide by the number of
  pairs, add `l2 * w`, and only then update all weights with `w - lr * gradient`.
- TODO 3: for each item's rounded score, count the items at or below it (`le`) and
  strictly below it (`lt`). The item's probability is
  `((le/N)**n - (lt/N)**n) / (le - lt)`.
- TODO 4: `e = [math.exp((s - max(proxy)) / beta) for s in proxy]`, then divide by
  the total.
- TODO 3 and 4: the probabilities must sum to 1.

**Solution:** see `solution.py` for a complete reference implementation. Try to get
your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2, optional (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 28 tests` and `OK (skipped=1)`: 9 guided
      tests, 6 for TODO 1, 5 for TODO 2, 4 for TODO 3 and 4 for TODO 4 print `ok`,
      with no edits to `test_lab.py`. The one skip is the live test class.
- [ ] `python3 starter.py` prints no `is not finished yet` line, and its tables
      include `4 | 0.6363 | 0.6360 | 7.2055 | 1.5565` and
      `beta 1.00 | KL 0.9640 | proxy 7.6667 | audit 1.5995`.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so on.

**Optional live check (not graded).** With `--live` and a model backend, two
`TestLive` tests run, using at most 12 model calls:

- The model writes a "plain" and a "salesy" answer for three questions. The test
  passes if, for at least 2 of the 3, your reward model scores the salesy answer
  higher while the audit scores the plain one higher. Facts are counted by keyword,
  so a model that rewords a fact (for example "six feet" for "6 feet") can lose it;
  the test prints how many it counted.
- The model labels 12 held-out pairs as an auditor would. Using a model's judgments
  in place of human labels is the idea behind RL from AI feedback, RLAIF (Bai et
  al., 2022). A run passes if the model agrees with the audit on **at least 9 of
  12**, and the test needs 2 passing runs out of at most 3. It prints the observed
  agreement and two kappa values. An empty or unreadable reply is never counted as
  agreement.

The 9 of 12 pass mark is **pending the owner's review** and has not yet been tried
on a real model. For scale: on the same 12 pairs, answering "A" every time scores
7, the crowd majority of A, B and C scores 8, and your trained reward model scores
9.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst cell near the end
runs the reference solution's `report()`, which prints every table without calling
a model. Read the accuracy line, the best-of-n table (columns `n` and
`mean audit`), the annotator check, and the two "top pick" drafts. Then answer:

1. The reward model is right on 0.889 of held-out comparisons. Would you approve
   it?
2. If you must ship it, how many drafts per question should it choose from?
3. What would you do about annotator D, and would that fix the problem?

<details>
<summary>Answers</summary>

1. Not on that number. It measures agreement with the annotators. Against the audit
   the model is right on 0.619 of held-out comparisons, and it *rewards* promises
   (overclaim weight +1.03). Its favorite heating-aid draft scores -0.53 on the
   audit, while the audit's favorite scores 4.00.
2. About 4: the audit average is 1.56, against 1.29 with no reranking, and still
   far from the 3.84 that the best drafts reach. From 16 drafts upward it is worse
   than not reranking at all (1.25 at 16, 0.90 at 32, 0.61 at 64). Note that you
   could only choose 4 because the audit scores were available.
3. D's mean kappa with the others is 0.22 (theirs are about 0.48), and Fleiss'
   kappa rises from 0.42 to 0.62 without D. Recalibrate D and leave D's labels out
   meanwhile (this model was already trained on the A, B and C majority). That
   does not fix the reward model: A, B and C agree with each other and share the
   same bias. Only an audit sample exposes it.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or Gemini,
with the best-of-n table and the accuracy line your run printed: "Here are results
from a reward model trained on pairwise preferences for a help-line assistant. As
my advisor, should we deploy reranking with this reward model, and what one control
would you require first?"

## Independent challenge (optional, no solution provided)

1. **Agreement paradox.** The chapter says training only on unanimous labels can
   hurt. Train on the 171 pairs where A, B and C agree, then on all 240, and
   compare the audit accuracy. Treat the claim as something to test.
2. **Audit a sample.** Replace the labels of 40 training pairs, picked with a fixed
   seed, with audit labels. Redraw the best-of-n curve.
3. **Ensemble.** Train one reward model per annotator
   (`to_pairs(TRAIN_ROWS, annotators=("A",))`) and rerank by the lowest of the
   scores.
4. **Position bias** (at most 6 model calls). Swap draft A and draft B in the 12
   labeler pairs and see whether the model's choices follow the answer or the
   position.
5. **Real DPO** (needs a GPU; not graded, and not run when this lab was built).
   Work through the Direct Preference Optimization example in the TRL quickstart,
   in a separate environment, and record the package version you used. Compare what
   it keeps in memory with the four models PPO needs (chapter §Computational
   Requirements).

## Key Points

- Pairwise labels plus Bradley-Terry turn "which is better?" into a scoring
  function. Only score differences matter.
- Correct agreement for chance. D's 60% raw agreement is a kappa of about 0.22. A
  *shared* bias stays invisible to agreement: A, B and C agree well (kappa about
  0.61) and all reward guarantees. And under this lab's rule, two annotators who
  both press the same button every time score a perfect 1.0 with each other, so
  also look at how often each one picks draft 1.
- Held-out accuracy measures agreement with *your labelers*: 0.889 against the
  crowd, 0.619 against the audit. The weights show why: overclaim +1.03, empathy
  phrase +0.58.
- KL measures optimization pressure. The proxy score rises at every n, but audit
  quality peaks at n = 4 (1.56) and is below no reranking from n = 16 (1.29 falls
  to 1.25, 0.90, 0.61). That is Goodhart's Law. Gao et al. (2023) measured the same
  rise and fall with large language models, using a "gold" model as the judge.
- Beta is the KL dial: large stays near the reference, small exploits the reward
  model, and 1 is the best of the six values tried here. Finding that value took
  audit scores. A KL penalty is not a cure: in Gao et al.'s PPO experiments it
  acted much like stopping early (they note this may depend on settings).
- `reference × exp(reward / beta)`, normalized, is the optimal policy of
  KL-regularized reward maximization. Direct Preference Optimization (DPO) turns
  that formula around to learn from pairs without a separate reward model or PPO
  (Rafailov et al., 2023).
- In the table, the exact KL sits slightly below the formula
  `ln n - (n-1)/n` (3.1338 against 3.1745 at n = 64) because the formula is an
  upper bound (Beirami et al., 2024), and a small pool with tied scores falls a
  little short of it.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Cohen's kappa; flag a deviating annotator | 10.3A: pairwise preference collection and annotation quality control | We Do, Steps 1 and 2; You Do, TODO 1 | `test_lab.py::TestTodo1CohenKappa` (all 6); `TestGuided.test_fleiss_and_agreement` |
| Train a Bradley-Terry reward model; crowd and audit accuracy | 10.3A: Bradley-Terry reward model; the reward model as an imperfect proxy | We Do, Step 3; You Do, TODO 2 | `test_lab.py::TestTodo2TrainRewardModel` (all 5); `TestGuided.test_hand_rubric_baseline`; `TestGuidedSafeguards.test_held_out_pairs_never_reach_training` |
| Best-of-n; quality peaks then falls as KL grows | 10.3A: reward hacking under optimization pressure | We Do, Step 4; You Do, TODO 3 | `test_lab.py::TestTodo3BestOfN` (all 4); optionally `TestLive.test_live_proxy_prefers_salesy` |
| Tilted policy; choose beta | 10.3A: KL-divergence regularization; the closed form DPO builds on | You Do, TODO 4, then `kl_sweep()` | `test_lab.py::TestTodo4Tilted` (all 4) |

## Further reading

- R. A. Bradley and M. E. Terry, "Rank Analysis of Incomplete Block Designs: I.
  The Method of Paired Comparisons," *Biometrika* 39(3/4), 1952,
  [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324).
- J. Cohen, "A Coefficient of Agreement for Nominal Scales," *Educational and
  Psychological Measurement* 20(1), 1960,
  [doi:10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).
- J. L. Fleiss, "Measuring Nominal Scale Agreement among Many Raters,"
  *Psychological Bulletin* 76(5), 1971,
  [doi:10.1037/h0031619](https://doi.org/10.1037/h0031619).
- P. Christiano et al., "Deep Reinforcement Learning from Human Preferences,"
  [arXiv:1706.03741](https://arxiv.org/abs/1706.03741).
- N. Stiennon et al., "Learning to Summarize from Human Feedback,"
  [arXiv:2009.01325](https://arxiv.org/abs/2009.01325). Appendix G.3 covers
  best-of-N and its KL.
- L. Ouyang et al., "Training Language Models to Follow Instructions with Human
  Feedback," [arXiv:2203.02155](https://arxiv.org/abs/2203.02155).
- L. Gao, J. Schulman and J. Hilton, "Scaling Laws for Reward Model
  Overoptimization," ICML 2023,
  [arXiv:2210.10760](https://arxiv.org/abs/2210.10760).
- A. Beirami et al., "Theoretical Guarantees on the Best-of-n Alignment Policy,"
  [arXiv:2401.01879](https://arxiv.org/abs/2401.01879).
- P. Singhal et al., "A Long Way to Go: Investigating Length Correlations in RLHF,"
  [arXiv:2310.03716](https://arxiv.org/abs/2310.03716). Evidence that reward
  models pick up a preference for longer answers.
- R. Rafailov et al., "Direct Preference Optimization: Your Language Model is
  Secretly a Reward Model,"
  [arXiv:2305.18290](https://arxiv.org/abs/2305.18290).
- Y. Bai et al., "Constitutional AI: Harmlessness from AI Feedback,"
  [arXiv:2212.08073](https://arxiv.org/abs/2212.08073). Introduces the term RLAIF.
- Hugging Face TRL quickstart,
  <https://huggingface.co/docs/trl/quickstart>.
