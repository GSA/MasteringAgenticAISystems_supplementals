---
title: "Build an Episode Store That Ranks Past Incidents by Relevance, Recency, and Importance"
chapter: "5.7"
knowledge_items:
  - "5.7: significance-based encoding - store an episode only when the outcome differed from the prediction, several attempts were needed, or explicit feedback arrived"
  - "5.7: multi-dimensional retrieval scoring (alpha x similarity + beta x exponential recency decay + gamma x importance) and how the weights change which episodes surface"
  - "5.7: context-dependent retrieval with metadata filters (current system version, environment), a relevance floor, top-k and a token budget against context-window overflow"
  - "5.7: consolidation by deduplication into one representative episode with count, success rate and mean resolution time, as lossy compression"
  - "5.7: memory-augmented ReAct reasoning - retrieved past episodes, including dead ends, change the agent's first diagnostic action"
prerequisites:
  - "Chapter 5.7 read first (1.2 ReAct and 1.4 memory types helpful, not required)"
  - "Comfortable reading Python dataclasses, dicts, sorting with a key, and datetime arithmetic"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Decide which finished debugging sessions become episodes using significance rules, and record the reasons"
  - "Implement a weighted relevance-recency-importance scorer with an injected clock, and show how changing the weights changes the top three"
  - "Implement context-filtered retrieval with a relevance floor, top-k and a token budget that keeps obsolete and unrelated episodes out of the prompt"
  - "Consolidate routine episodes into one representative record and state what information the merge discards"
  - "Measure whether retrieved episodes move the correct diagnostic check to the front of the copilot's plan, compared with no memory and similarity-only memory"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 5.7: Episode Recall Ranker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/5.7_episode_recall_ranker/lab.ipynb)

> **Synthetic data only.** GrantsHub, its services, and every episode in this lab
> are made up. Do not paste agency data into the lab, a prompt, or the notebook.
> Free model services may let the provider read and keep what you send.

## Objectives

By the end of this lab you will be able to:

1. Decide which finished debugging sessions are worth remembering, and say why.
2. Rank past episodes by relevance, age, and importance with a clock you pass in,
   and show how changing the weights changes the top three.
3. Retrieve only episodes that fit today's conditions, with a relevance floor, a
   maximum count, and a token budget.
4. Merge repeated routine episodes into one record, and say what the merge threw
   away.
5. Measure whether recalled episodes move the right check to the front of an
   agent's plan, compared with no memory and with similarity alone.

## Scenario

You are on the platform team for *GrantsHub*, a fictional state grants portal. A
triage copilot suggests which checks to run when integration tests fail after a
deployment. Today `grants-api` tests fail with a connection timeout in the test
environment, and the copilot has fourteen past debugging episodes to draw on.
Two of them, from before last spring's platform migration, blame a database
maintenance window, and two recent ones blame the new test-runner IPs missing
from the firewall allowlist. If the copilot recalls the wrong episodes,
engineers spend half an hour on the database again.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model steps and Layer 2 still works.

```bash
cd labs/5.7_episode_recall_ranker
pip install -r requirements.txt
python3 starter.py     # runs the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Files: you edit only `starter.py`. `incident_data.py` holds the episodes, and
`recall_tools.py` holds the provided code. Everything in `fixtures/` was written
by hand for the tests and the no-model display; none of it is model output.

Three things to know about how this lab measures:

- **Similarity here is word overlap, not meaning.** The lab uses TF-IDF from
  `labkit.text` instead of embeddings. E03 says "timed out" and today's incident
  says "timeout", so E03 gets no credit for that pair.
- **Raw similarities are small** (the highest is about 0.48), while recency runs
  from 0 to 1. The scorer therefore divides each similarity by the highest one
  among the candidates before weighting. A side effect: the best candidate
  always gets relevance 1.0, so a floor on this number cannot tell you that
  nothing in the store is relevant.
- **The clock is fixed** at 2026-12-01 09:00 (`NOW`), so your scores match the
  tests on any day. Recency is `0.5 ** (age_days / 14)`, which is the chapter's
  `exp(-λ × days_since)` with a half-life of 14 days.

## We Do: look before you rank

Open `starter.py` and run each step in the notebook, or in a Python shell started
in the lab folder (`from starter import *`, `from incident_data import *`). Steps
3 and 4 need a model object: the notebook's setup cell creates `llm`; in a shell,
run `import labkit` and then `llm = labkit.connect(needs={"text"})`.

**Step 1: read the store.** Run `show_store(load_store())` to list the 14
episodes. *Why this matters:* an episode is a structured record (what, when,
where, what was tried, how it ended), not a transcript. Note the version column:
`v1` episodes are from before the platform migration.

**Step 2: rank by similarity alone.** Run
`show_relevance(tfidf_relevance(INCIDENT, load_store()), load_store())`.
*Why this matters:* the two obsolete `v1` episodes come first and second, and the
highest raw value is far below 1. Your scorer has to deal with both.

**Step 3: let a model rate importance.** Run `rate_importance(llm, NEW_TRACES)`:
one call rates three sessions that just finished (T1 to T3) from 1 to 10.
Compare with `IMPORTANCE_FIXTURE` (2, 8, 5), which was set by hand. *Why this
matters:* importance is decided when an episode is written, and surprises should
outrank routine work. Your model's numbers will differ; look at their order.

**Step 4: turn episodes into a lesson.** With
`cluster = [e for e in load_store() if e.id in REFLECT_CLUSTER]`, run
`result = reflect(llm, cluster)` and then `check_reflection(result, cluster)`.
*Why this matters:* storing episodes is memorization. A lesson across six
timeouts is a step toward learning, but only if it cites evidence. The check
rejects episode ids that do not exist; it cannot tell whether the lesson is true,
so read it yourself.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
22 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: four TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `Weights` means a tuple
`(relevance, recency, importance)`.

- **TODO 1, `significance(trace: dict) -> list[str]`.** Return the reasons to
  store a finished session, in this order, or an empty list:
  - `"outcome_differs_from_prediction"`: `predicted_cause` is not `None` and
    differs from `root_cause`;
  - `"multiple_attempts"`: `attempts >= 2`;
  - `"explicit_feedback"`: `feedback` is `"positive"` or `"negative"`.

  Raise `ValueError` if `root_cause` is missing or empty, or if `attempts` is not
  an int of 1 or more. The provided `ingest()` then stores the significant
  traces.
- **TODO 2,
  `score_episodes(episodes, rel, now, weights=(0.7, 0.2, 0.1), half_life_days=14.0) -> list[Scored]`.**
  `rel` maps episode id to raw similarity.
  - Relevance is `rel.get(id, 0)` divided by the largest such value among
    `episodes`, or 0 for every episode when that largest value is 0.
  - Recency is `0.5 ** (age_days / half_life_days)`, with
    `age_days = (now - ts).total_seconds() / 86400`.
  - Importance is `episode.importance / 10`.
  - Total is the weighted sum. `Scored(episode, total, relevance, recency,
    importance)` holds the three scaled signals.
  - Sort by total (high first), then newer `ts`, then `id`.
  - Raise `ValueError` for `ts > now`, a negative weight, all-zero weights,
    `half_life_days <= 0`, or an importance outside 1 to 10.
- **TODO 3,
  `retrieve(episodes, query, context, now, *, k=3, token_budget=400, min_rel=0.05, weights=(0.7, 0.2, 0.1), half_life_days=14.0, rel_fn=tfidf_relevance) -> list[Scored]`.**
  - Keep the episodes whose attributes equal every item in `context` (for
    example `{"system_version": "v2", "env": "test"}`).
  - Score them with `rel_fn(query, kept)`, then drop those whose scaled
    `relevance` is below `min_rel`.
  - Walk the ranked list. Add an episode if `used + est_tokens(episode)` fits in
    `token_budget`, otherwise skip it and try the next. Stop at `k`.
  - Raise `ValueError` if `k < 1` or `token_budget < 1`.
- **TODO 4,
  `consolidate(episodes, max_importance=3, min_group=3) -> list[Episode]`.**
  Group the episodes with `importance <= max_importance` by
  `(problem_type, fix)`. Replace each group of `min_group` or more with a copy of
  its most recent member, changing these fields:

  | Field | Value |
  |---|---|
  | `id` | `f"C-{problem_type}-{fix}"` |
  | `count` | group size |
  | `success_rate` | resolved ÷ count, rounded to 2 places |
  | `minutes` | mean, rounded to 1 place |
  | `source_ids` | the group's ids, sorted, as a tuple |
  | `importance` | group maximum |
  | `summary` | that member's summary + `" [occurred {n} times; resolved {rate:.0%}; mean {m:.1f} min]"` |

  All other episodes pass through unchanged. Return the list sorted by
  `(ts, id)`. This expects raw episodes: it counts each input as one occurrence,
  so merging an already merged record again would undercount.

Then run `compare_first_checks(llm)` (provided). It asks the model which checks
to run under three settings and prints one row each: `none` (no memory),
`similarity_only` (top 3 by word overlap, no filter), and `full` (your
`retrieve` with today's context).

### Hint Ladder

**Hint 1 (Gentle):** Each signal answers a different question: is it about this
problem, is it still true, and did it teach us something? Put them on one scale
before you add them. And decide which episodes should not compete at all.

**Hint 2 (Moderate):** TODO 1 is three independent `if`s appending in a fixed
order. TODO 2 is one `max()`, then
`sorted(key=lambda s: (-s.total, -s.episode.ts.timestamp(), s.episode.id))`.
TODO 3 is filter, score, floor, then a greedy budget loop. TODO 4 uses
`defaultdict(list)` and `dataclasses.replace`.

**Hint 3 (Strong):** the heart of TODO 3:

```python
kept = [e for e in episodes
        if all(getattr(e, a) == v for a, v in context.items())]
scored = score_episodes(kept, rel_fn(query, kept), now, weights, half_life_days)
ranked = [s for s in scored if s.relevance >= min_rel]
out, used = [], 0
for s in ranked:
    if len(out) == k:
        break
    t = est_tokens(s.episode)
    if used + t > token_budget:
        continue
    out.append(s)
    used += t
```

In TODO 2, guard a largest value of 0 before you divide. A timestamp after `now`
means the clock was not passed in correctly.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 29 tests` and `OK (skipped=3)`: all 26
      Layer 1 tests print `ok` (4 guided, 5 for TODO 1, 6 for TODO 2, 7 for
      TODO 3, 4 for TODO 4), with no edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass, each in at least 2 of 3
      trials: with full retrieval `check_firewall_allowlist` is the first check;
      T2 is rated above T1; and the model's lesson passes `check_reflection`.
      Layer 2 makes at most 12 model calls and does not repair bad JSON, so a
      reply that does not fit the format counts as a failed trial. This counts
      whenever a model backend exists, which is always the case in Colab.
- [ ] `compare_first_checks(llm)` prints three rows with no `TODO` or `FAILED`,
      the `full` row lists E04 and E03 and no `v1` episode (E01, E02), and the
      lines printed by `labkit.report()` add up to 30 calls or fewer.

The first live test does not prove that memory helped: a model may put the
allowlist check first with no memory at all. It prints the position for both, so
compare them. Failing tests are named after their TODO: `test_todo1_*` checks
TODO 1, and so on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The unfinished steps just say
which TODO is missing. The cell near the end runs the reference solution's
`report(llm)`, which prints three tables: first checks under three memory
settings, the top 5 with and without the filter, and one merged record. Read them
and answer:

1. In Table 1, which settings put `check_firewall_allowlist` first, and what was
   in their memories?
2. In Table 2 without the filter, where does E01 rank and what is its recency?
   What does that say about who decides that old records are not trusted?
3. In Table 3, what did the merge keep and what did it lose?

<details>
<summary>Answers</summary>

1. Which settings get it right is your model's choice, so read your own rows.
   What each setting was given is fixed: `none` had nothing; `similarity_only`
   had E01 and E02 (both blame a database window) and E04 (allowlist); `full` had
   E04 and E03 (both allowlist fixes, E03 including the database dead end) and
   E06. E06 is a routine passing run that teaches nothing, which recency and
   shared words still carry into the prompt. If `none` already shows position 1,
   this incident does not show that memory helped. Rows marked placeholder are
   hand-written and show nothing about any model.
2. E01 ranks first (total 0.760) with recency 0.000: a 250-day-old,
   pre-migration record tops the list on word overlap and importance alone. The
   weights cannot be trusted to bury it, so the filter on system version is a
   policy decision someone has to own. With the filter, E04 leads at 0.926.
3. Kept: 4 occurrences, 75% resolved, a 6.0-minute mean, the newest date, and the
   four source ids. Lost (once the originals are gone): the other three dates,
   which one went unresolved (E10), and that it took longest (9 minutes). Why it
   went unresolved was never written down, so nothing can recover it.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Our incident copilot ranks
past incidents by relevance, recency, and importance. Here is what it retrieved
under three settings. As my advisor, which records should it stop trusting, and
which one weight change would you test first?"

## Independent challenge (optional, no solution provided)

1. **Last-access recency.** Decay from the last time an episode was retrieved, as
   Generative Agents does, instead of from when it happened.
2. **Frequency.** Count similar episodes in the past 7 days and flag an emerging
   pattern (chapter §Temporal Dynamics).
3. **Conflicts.** Resolve E01/E02 against E03/E04 by timestamp, frequency, and
   outcome instead of by a version filter (chapter §Common Pitfalls).
4. **Tiered retention.** Keep only summaries for episodes older than 60 days with
   importance below 7.
5. **Experience replay.** Write a seeded sampler that draws 80% new and 20% old
   episodes. This is plain replay, not Gradient Episodic Memory, which constrains
   the training gradient (see Further reading).
6. **Embeddings.** Pass a sentence-transformers `rel_fn` to `retrieve`. Does E03
   rise?

## Key Points

- Encode selectively: surprises, retries, and feedback carry the lessons.
- Retrieval is ranking: scale relevance, decay by age, and weight by importance.
  The weights are a policy.
- Scoring alone does not remove obsolete records: without the filter the
  250-day-old `v1` episode still ranks first with this lab's text matcher.
- Filters remove records you no longer trust, the floor keeps out unrelated ones,
  and the budget caps the prompt.
- Deduplication keeps counts and loses details, and that loss is deliberate.
- Recalled episodes can change the agent's first action, for better or for worse,
  so measure it against no memory.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Decide which sessions become episodes | 5.7: significance-based encoding | We Do, Step 3; You Do, TODO 1 | `test_lab.py::TestTodo1Significance` (all 5) |
| Weighted scorer with injected clock | 5.7: multi-dimensional retrieval scoring | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2Score` (all 6) |
| Filtered, budgeted retrieval | 5.7: context-dependent retrieval with filters, floor, top-k and token budget | You Do, TODO 3 | `test_lab.py::TestTodo3Retrieve` (all 7) |
| Consolidate routine episodes | 5.7: consolidation by deduplication, as lossy compression | You Do, TODO 4; We Do, Step 4 | `test_lab.py::TestTodo4Consolidate` (all 4); Analyst question 3 |
| Measure memory's effect on the first check | 5.7: memory-augmented ReAct reasoning | `compare_first_checks` | `TestLive.test_live_memory_moves_root_cause_check_first`; the comparison table |

## Further reading

- Joon Sung Park et al., "Generative Agents: Interactive Simulacra of Human
  Behavior," [arXiv:2304.03442](https://arxiv.org/abs/2304.03442), sections 4.1
  and 4.2. The source of the three-signal score. It differs from this lab: it
  decays by 0.995 per simulated hour since a memory was last retrieved, min-max
  scales all three signals, weights them equally, and writes reflections when
  recent importance adds up past 150.
- Noah Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement
  Learning," [arXiv:2303.11366](https://arxiv.org/abs/2303.11366). Agents that
  keep their own written reflections in an episodic memory buffer.
- David Lopez-Paz and Marc'Aurelio Ranzato, "Gradient Episodic Memory for
  Continual Learning," [arXiv:1706.08840](https://arxiv.org/abs/1706.08840). It
  uses stored examples to constrain each gradient step so that loss on earlier
  tasks does not rise.
