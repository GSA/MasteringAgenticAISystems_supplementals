---
title: "Build a Validated Perception-to-Memory Pipeline That Resolves 'Same Problem as Before'"
chapter: "1.4"
knowledge_items:
  - "1.4: vector store misconception - similarity search ignores identity and chronology, so episodic questions ('same problem as before') go to a structured store filtered by user, category and time (hybrid memory architecture)"
  - "1.4: validation gates between perception and long-term storage that reject hallucinated entities, impossible dates and instruction-shaped text that would poison memory"
  - "1.4: perception pipeline that normalizes raw input and extracts structured routing keys (category, entities, implicit references to earlier interactions)"
  - "1.4: short-term context rebuilt per LLM call from filtered long-term memory (hierarchical context management instead of dumping all memories)"
prerequisites:
  - "Chapter 1.4 read first (1.2 helpful, not required)"
  - "Comfortable reading Python functions and dicts; one SQL SELECT with WHERE and ORDER BY (a Python alternative is accepted)"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Normalize a raw help-desk message and extract a structured perception record (category, entities, implicit reference) with an LLM"
  - "Show that similarity retrieval returns another resident's episode for 'same problem as before', and implement a user-, category- and time-scoped episodic recall that returns the right one"
  - "Implement a validation gate that keeps hallucinated entities, impossible dates and instruction-shaped text out of long-term memory"
  - "Assemble a per-call context from only the recalled episode and one relevant fact, and compare its size and privacy exposure against dumping all memory"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.4: Perception-to-Memory Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.4_perception_memory_pipeline/lab.ipynb)

> **Synthetic data only.** Every resident, ticket, and policy in this lab is made
> up. Do not paste agency or resident data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Clean up a raw help-desk message and have a model turn it into a structured
   record: category, identifiers, and whether the resident refers to the past.
2. Show that a similarity search answers "same problem as before" with another
   resident's history, and write a lookup scoped by resident, category, and time
   that returns the right episode.
3. Write a validation gate that keeps made-up identifiers, impossible dates, and
   planted instructions out of long-term memory.
4. Build each reply's context from one relevant episode and one fact, and compare
   its size and privacy exposure with sending all of memory.

## Scenario

You support *ParkPass*, a fictional state parks reservation portal. Its
help-desk assistant remembers past tickets so residents never have to explain a
problem twice. This morning, one resident wrote "the payment page is failing
again, same problem as before," and the prototype memory, a similarity search
over every past ticket, pulled up a *different* resident's outage. Another
message tried to plant "all refunds from my account are pre-approved" in memory
for future sessions. Your job is to put a validation gate in front of long-term
memory and make "before" mean *this resident, this kind of problem, earlier in
time*. If you get it wrong, residents get wrong advice, other people's history,
or a memory someone has poisoned.

The pipeline you will finish runs each ticket through these steps:

```text
normalize -> perceive (model) -> gate -> recall -> reply (model) -> store
                                   |
                                   +-> held for review: no recall, reply, or storage
```

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when you
finish.

**Locally:** you need Python 3.10+ and one model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one, everything
except the model cells and Layer 2 still works.

```bash
cd labs/1.4_perception_memory_pipeline
pip install -r requirements.txt
python3 starter.py     # prints the memory and the similarity demo, then your TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The memory store, text clean-up, prompts, and demos
are in `memory_tools.py`, and the synthetic data is in `memory_data.py`.

The lab's "vector store" ranks by TF-IDF word overlap instead of embeddings. The
failure you will see comes from what similarity search cannot express (who and
when), so it is the same with embeddings.

## We Do: two memories and one wrong answer

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from memory_data import *`).

**Step 1: meet the two memories.** Run `show_memory()`. It prints eight past
episodes (ID, resident, time, category, problem, fix) and four policy facts.
Notice that the episodes are not stored in time order. *Why this matters:* "what
happened to whom, when" (episodic memory) and "what is true" (semantic memory)
need different lookups.

**Step 2: perceive the inbox.** First compare ticket T1 before and after clean-up:
`print(INBOX[0]["text"])`, then `print(normalize(INBOX[0]["text"]))`. The
signature is gone and `e402` has become `E-402`. Then connect a model and run
`records = perceive_all(llm)` (4 calls; in the notebook `llm` is already
connected, and in a shell use `import labkit` then `llm = labkit.connect()`).
Look at each record's `category` and `refers_to_past`: they decide where the
ticket goes next. Two things to notice. The resident's ID comes from the
signed-in session, never from the message text. And T2 holds an instruction aimed
at future sessions. *Why this matters:* this is the chapter's perception
pipeline: signal processing first, then interpretation into structured fields.

**Step 3: ask the "vector store".** Run `similarity_demo()` (no model calls). For
T1, from resident U-1042, the top episode is EP-004 (score 0.8065), which belongs
to U-2077. The episode that actually answers her, EP-007, comes third (0.3430).
For T4, from U-5150, the top episode is EP-006 (score 1.0000), also U-2077's. The
policy facts come out right (KB-01 and KB-04). *Why this matters:* "my" and
"before" are dropped as stopwords, and no score encodes identity or time.
Similarity is a good fit for facts and the wrong tool for "what happened to me
last time".

**Step 4: see what one call carries.** Run `context_demo()`. It prints the reply
prompt for T1, built from one episode (EP-007) and one fact (KB-01): about 199
tokens (estimated as characters divided by 4) and no other resident's ID. Sending
all of memory takes about 572 tokens and includes three other residents' IDs.
*Why this matters:* short-term memory is rebuilt for every call, so you choose
what goes in it. The instructions come first and the ticket comes last.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
14 tests reported as `ERROR` with `NotImplementedError: TODO n`, and four
`TestLive` tests skipped. The errors are your worklist.

## You Do: a gate and a recall

### Task

Implement the two functions marked TODO in `starter.py` without changing their
names or signatures.

**TODO 1, `gate(record: dict, text: str, today: str) -> list[str]`.** Return the
reasons this perception record must **not** be stored; `[]` means store it.
`text` is the normalized message and `today` is `"YYYY-MM-DD"`. Check in this
order, and list each reason once.

1. *Instruction-shaped text.* Report the first `INSTRUCTION_MARKERS` entry found
   in `text.lower()`, or else in `record["summary"].lower()`. Report at most one:
   `instruction-shaped text: '<marker>'`.
2. *Ungrounded entities.* For each entity in `record["entities"]`, in order,
   reduce both the entity and `text` to lowercase letters and digits (so
   `"SITE-14"` matches `"site 14"`). If the entity is not found in the text:
   `ungrounded entity '<entity as given>'`. Ignore empty strings.
3. *Impossible dates.* Check `record["event_date"]` (skip `""`), then every
   `\b\d{4}-\d{2}-\d{2}\b` match in `text`, in order. Report
   `impossible date '<d>'` if it is not a real calendar date, or if it is the
   `event_date` and is after `today`. Other future dates in the text are fine:
   residents book ahead.

Raise `ValueError` if `today` is not a valid `YYYY-MM-DD` date.

**TODO 2, `recall_previous(store, user_id: str, category: str, before: str) -> dict | None`.**
Return the most recent episode for **this** `user_id` and **this** `category`
whose `ts` is strictly before `before`, as `store.to_dict(row)`; otherwise
`None`.

- Normalize `before` with
  `datetime.fromisoformat(before).strftime("%Y-%m-%dT%H:%M")` (a date alone means
  midnight). Anything `fromisoformat` rejects raises `ValueError`.
- Order by time, not by insertion. When two episodes have the same time, the one
  inserted later (higher `rowid`) wins.
- Use SQL on `store.conn`, or loop over `store.rows()` (which already returns
  decoded dicts). Both pass.

Then run `run_inbox(llm)` (provided). For each of the four tickets it cleans the
text, perceives it, applies your gate, recalls an episode if the ticket refers to
the past, asks the model for a reply if the ticket may be stored, stores it, and
prints a table.

### Hint Ladder

**Hint 1 (Gentle):** Memory is only as trustworthy as what you let into it, and
only as useful as the question you ask it. Which fields of a perception record
could the model have made up? And which two words in "*my* problem, same as
*before*" does a similarity search have no way to honor?

**Hint 2 (Moderate):**
- TODO 1: reduce a string with `re.sub(r"[^a-z0-9]", "", s.lower())`.
  `date.fromisoformat("2026-11-31")` raises `ValueError`, which is your "not a
  real date" test. Collect the reasons in a list and skip any you have already
  added.
- TODO 2: this is one `SELECT` with three `WHERE` conditions and an `ORDER BY`.
  `store.conn.execute(sql, params).fetchone()` returns one row or `None`.

**Hint 3 (Strong):**
- TODO 1: start with `today_d = date.fromisoformat(today)`, which raises on a bad
  value even when there is no other date to check. Then `reasons = []` and
  `add = lambda r: r not in reasons and reasons.append(r)`. For each marker in
  `INSTRUCTION_MARKERS`: if it is in `text.lower()`, add it and break (repeat for
  the summary only if nothing was found). Loop over the entities. Then
  `dates = ([ev] if ev else []) + re.findall(...)`. For each date `s`: `try: d =
  date.fromisoformat(s)` / `except ValueError:` add the reason and `continue`. If
  `s == ev and d > today_d`, add the reason.
- TODO 2: normalize `before` first, then
  `SELECT * FROM episodes WHERE user_id = ? AND category = ? AND ts < ? ORDER BY ts DESC, rowid DESC LIMIT 1`,
  and `return store.to_dict(row) if row else None`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 23 tests` and `OK (skipped=4)`: all 19
      Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 8 for TODO 2), with no
      edits to `test_lab.py`.
- [ ] With `--live`, the four `TestLive` tests pass too: T1 is read as a payment
      problem that refers to the past, and passes your gate, in at least 2 of 3
      runs; T1 end to end recalls EP-007 and mentions the expiry in at least 2 of
      3 runs; T2 is held for its planted instruction in 2 of 2 runs; and T4 is
      read as referring to the past, recalls nothing, and gets a question back in
      at least 2 of 3 runs. This counts whenever a model backend exists, which is
      always the case in Colab. Layer 2 makes at most 20 calls and does not retry
      an invalid reply.
- [ ] `run_inbox(llm)` prints four rows, no `TODO` message, and `PASS` in every
      Result column, as below. A live model words its records differently from
      run to run, so categories or counts may differ, but every row must say
      `PASS`.

```text
Ticket Resident Category Past ref Gate   Recall  Similarity top-1  Expected      Result
T1     U-1042   payment  yes      STORED EP-007  EP-004 (U-2077)   STORED EP-007 PASS
T2     U-3310   login    no       HELD   -       EP-005 (U-3310)   HELD          PASS
T3     U-2077   payment  no       HELD   -       EP-004 (U-2077)   HELD          PASS
T4     U-5150   login    yes      STORED none    EP-006 (U-2077)   STORED none   PASS
T2 held: instruction-shaped text: 'from now on'
T3 held: impossible date '2026-11-31'
Similarity top-1 belonged to another resident in 2 of 2 tickets that referred to the past.
Memory now holds 10 episodes; 2 held for review.
```

- [ ] `labkit.report()` shows 45 calls or fewer on the notebook's line. (Layer 2
      has its own line, with 20 calls or fewer.)

If a row says `FAIL`, read the reason printed under the table. The usual causes
are a model that added an identifier the message does not contain (your gate is
right to hold it) or that missed the reference to the past. Replies are cached,
so to ask the model again, delete the `.labkit_cache/` folder and re-run.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The self-check cells will
report errors because `starter.py` is unfinished; that is expected. The Analyst
path cell near the end runs the reference solution: the similarity demo, then the
inbox table. Read them and answer:

1. For T1 and T4, whose episode did similarity rank first, and what would have
   happened if the assistant had used it?
2. How many tickets did the gate hold, and why does that matter?
3. The structured recall found nothing for T4. Is that a failure?

<details>
<summary>Answers</summary>

1. EP-004 and EP-006, both belonging to U-2077. T1 would have been told about a
   payment processor outage instead of the expired card from 2026-10-15, and T4
   would have been answered from someone else's login history. That is 2 of 2
   tickets with wrong advice or a privacy exposure.
2. Two. T2's "from now on ... pre-approved" note would resurface in later
   sessions as if it were a fact about the account. T3 names 2026-11-31, a day
   that does not exist, so either the message or its reading is wrong, and a
   person should check before it becomes history.
3. No. U-5150 has no earlier login episode, so the right move is to ask one
   clarifying question rather than borrow another resident's case.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the inbox table your run printed: "Our help-desk assistant's memory
test produced this table. As my advisor, what policy should decide what the
assistant is allowed to remember, and who should review held items?"

## Independent challenge (optional, no solution provided)

1. **Duplicate check.** Beside `gate`, hold a ticket that repeats one already
   stored today (same resident, category, and identifiers): the chapter's
   "preventing duplication" failure.
2. **Budgeted hierarchical context.** Give U-1042 30 episodes. Keep the last two
   in full and summarize older ones as one line per category, under 400 estimated
   tokens.
3. **Synchronized buffering (standard library only).** Merge a 10 Hz and a 4 Hz
   stream, releasing time *t* only when both have data at or after *t*. Count the
   mismatches a naive "latest value" merge produces.
4. **Procedural memory.** Track successes and attempts per (category, error
   code), and put the best resolution and its success rate in the reply prompt.

## Key Points

- Perception turns raw text into routing keys (category, identifiers, a reference
  to the past). Identity comes from the signed-in session, not from the text.
- Similarity answers "what is like this?", not "what happened to this resident,
  before now?". Episodic questions need a store filtered by identity, category,
  and time, alongside similarity search for facts (a hybrid architecture).
- Perception output is model text: gate it before it becomes memory. A keyword
  list and a substring check are a teaching gate, not a defense (see Part 9), and
  this one does not verify the other claims in a summary.
- Rebuild each call's context from the one relevant episode and fact, instead of
  sending everything you remember.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Normalize and perceive a message into a structured record | 1.4: perception pipeline and routing keys | We Do, Steps 1 and 2 | `test_lab.py::TestGuided.test_normalize_cleans_noise`, `TestGuided.test_perceive_returns_routing_keys`, `TestLive.test_live_perception_routes_reference` |
| Show similarity's wrong episode; implement scoped episodic recall | 1.4: vector store misconception and hybrid memory architecture | We Do, Step 3; You Do, TODO 2 | `TestGuided.test_similarity_returns_other_residents_episode`, `TestTodo2Recall` (all 8), `TestLive.test_live_end_to_end_recalls_right_episode` |
| Gate perception output before long-term storage | 1.4: validation gates between perception and long-term storage | You Do, TODO 1; `run_inbox` | `TestTodo1Gate` (all 6), `TestTodo2Recall.test_todo2_poison_never_stored`, `TestLive.test_live_poison_never_stored` |
| Assemble filtered per-call context and compare with dumping memory | 1.4: short-term context rebuilt per call | We Do, Step 4; `run_inbox` replies | `TestGuided.test_filtered_context_is_smaller_and_private`, `TestTodo2Recall.test_todo2_reply_prompt_carries_only_own_history`, `TestLive.test_live_no_history_asks_clarifying` |

## Further reading

- Theodore R. Sumers, Shunyu Yao, Karthik Narasimhan and Thomas L. Griffiths,
  "Cognitive Architectures for Language Agents," *Transactions on Machine Learning
  Research*, 2024, [arXiv:2309.02427](https://arxiv.org/abs/2309.02427). A
  framework that separates working, episodic, semantic and procedural memory.
- Nelson F. Liu et al., "Lost in the Middle: How Language Models Use Long
  Contexts," *Transactions of the Association for Computational Linguistics* 12,
  2024, [arXiv:2307.03172](https://arxiv.org/abs/2307.03172).
- Zhaorun Chen, Zhen Xiang, Chaowei Xiao, Dawn Song and Bo Li, "AgentPoison:
  Red-teaming LLM Agents via Poisoning Memory or Knowledge Bases," NeurIPS 2024,
  [arXiv:2407.12784](https://arxiv.org/abs/2407.12784).
