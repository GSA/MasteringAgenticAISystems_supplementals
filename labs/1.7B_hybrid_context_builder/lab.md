---
title: "Build a Hybrid RAG+KG Context Builder and Test Which Questions Need the Graph"
chapter: "1.7B"
knowledge_items:
  - "1.7B: query complexity as architectural signal: simple factual queries need text retrieval only, multi-hop relational queries need graph traversal, hybrid queries need both"
  - "1.7B: retrieval-augmented knowledge graph pattern: entity-linking bridge from the question and retrieved documents to canonical graph nodes, with entity type filtering, seeding bounded graph expansion"
  - "1.7B: bounded, typed graph expansion (hop limit and explicit relationship types) instead of unbounded traversal"
  - "1.7B: hybrid context synthesis: documents for policy rules, graph facts for entity connections, with cited relationships; semantic coverage versus relational accuracy and the added context cost"
prerequisites:
  - "Chapter 1.7B read first (1.7A helpful, not required)"
  - "Comfortable reading Python functions, lists, dicts, and regular expressions"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Link entity mentions in a question and in retrieved documents to canonical graph nodes, collapsing aliases and keeping only seed-worthy entity types"
  - "Assemble text-only, graph-only, and hybrid contexts from one question, with a hop limit, a relationship-type filter, and a fact budget"
  - "Measure evidence recall and context size per mode and name the query class each mode serves"
  - "Show that an LLM answers relational and hybrid compliance questions correctly only when the context supplies the missing evidence"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 1.7B: Hybrid RAG+KG Context Builder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.7B_hybrid_context_builder/lab.ipynb)

> **Synthetic data only.** Every fund, company, person, place, and policy in this
> lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn the names mentioned in a question or a document into graph nodes, so
   that different spellings become one node and only useful kinds of node start
   a graph walk.
2. Build a text-only, a graph-only, and a hybrid context for the same question,
   limiting how far the graph walk goes, which relationships it follows, and how
   many facts it keeps.
3. Measure how much of the needed evidence each context holds and how large it
   is, and say which kind of question each mode serves.
4. Show that a model answers relationship and hybrid questions correctly only
   when the context contains the missing evidence.

## Scenario

You support the ethics office of the fictional Tri-County Innovation Fund, which
is about to score applications for its clean-water sensor grants (round
GR-2207). Policy rules live in documents; who is married to whom and who owns
what lives in the fund's financial-disclosure registry, loaded as a small
knowledge graph. An ethics assistant must answer a policy look-up, a
relationship chain, and a disclosure decision that needs both. If its context
misses a link, a conflicted reviewer scores a related applicant, or the
assistant answers with a confident guess.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. For the model answers and Layer 2 you also
need one backend (a free `GEMINI_API_KEY`, or Ollama; see
`labs/_kit/README.md`). Everything else works without one.

```bash
cd labs/1.7B_hybrid_context_builder
pip install -r requirements.txt
python3 starter.py     # runs the three We Do demos and shows your TODO status
python3 test_lab.py    # run the self-check now, before changing anything
```

**About the "vector search":** this lab ranks documents with a small TF-IDF
scorer from the standard library, which matches shared words. Dense embeddings
might rank some links in a chain higher (they can place "family" near
"spouse"), but no single passage holds the whole chain, so retrieval would
still hand the model pieces to join.

**Where this lab differs from the chapter's code:**

- The policy documents in the chapter's usage example name no people or
  companies, so seeding the graph only from retrieved documents would give it
  nowhere to start. Here the graph is seeded **from the question first**, then
  from the documents.
- The chapter's traversal, `-[r*1..{expand_hops}]-`, follows every relationship
  type. Here the walk also filters by relationship type.
- The chapter returns `collect(DISTINCT type(r[0]))`, which does not say which
  relationship joins which pair. Here every fact is a directed triple with an ID
  the answer can cite.
- The chapter seeds from people, organizations, and places. This lab leaves
  places out of the seed types, because its one place is a hub that many
  unrelated companies share.

## We Do: which questions need the graph

`grants_kg.py` holds the data and the provided tools: the retriever
`retrieve()`, the graph walk `expand()`, and the line formatters. Run each step
in the notebook, or in a Python shell started in the lab folder:

```python
from grants_kg import show_data, join_demo, expand_demo
```

**Step 1: meet the data.** Run `show_data()`. You get 17 nodes (8 Person, 6 Org,
2 Grant, 1 Location), 20 facts over 7 relationship types, 8 documents, and three
questions. *Why this matters:* the three questions are the chapter's three query
classes: a simple factual one (Q1), a multi-hop relational one (Q2), and a
hybrid one (Q3). Look for "Jordan Alvarez" or "Brightline Holdings" in the
documents: no document names either.

**Step 2: try to retrieve the chain as text.** Run `join_demo()`. It writes all
20 facts as English sentences, adds them to the documents, and retrieves the top
10 passages for Q2. Only 3 of the 5 facts in the answer's chain come back. F05
(the marriage) and F08 (the stake) score 0.0000. *Why this matters:* the middle
links share no words with the question, so similarity cannot do the join. The
chapter puts it this way: "Vector similarity cannot capture these precise
relational constraints."

**Step 3: walk the graph with a budget.** Run `expand_demo()`. It walks from the
grant GR-2207 four times:

| max_hops | Relationship types | Facts | Nodes | Stake fact F08 | Reaches GR-2231's reviewer |
|---|---|---|---|---|---|
| 2 | compliance only | 10 | 11 | no | no |
| 3 | compliance only | 12 | 11 | yes | no |
| 3 | all | 16 | 14 | yes | no |
| 10 | all | 20 | 17 | yes | yes |

*Why this matters:* the chain from the grant to the reviewer's stake is three
hops long, so the chapter code's default of `expand_hops=2` misses it. (The node
count does not change from 2 to 3 hops: the third hop adds the two stake facts
that connect nodes already reached.) A long walk over every relationship type
passes through the hub "Port Ellis" and returns the whole graph, including
people who have nothing to do with this grant. This is the chapter's Pitfall 3.

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
12 tests reported as `ERROR` with `NotImplementedError: TODO n`, and three
`TestLive` tests skipped. The errors are your worklist.

## You Do: the entity-linking bridge and the context builder

### Task

Implement the two functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The code below the TODOs is
provided and calls your functions.

**TODO 1, `link_entities(text, kg=KG, allowed_types=SEED_TYPES) -> list[str]`.**
Return the IDs of the nodes that `text` mentions.

- Look for the `name` and every entry in `aliases` of every node in `kg.nodes`,
  ignoring case.
- A match must not touch a letter or digit on either side. Use
  `(?<![A-Za-z0-9])` before the alias and `(?![A-Za-z0-9])` after it, not `\b`,
  because some aliases end in ".".
- Resolve overlaps by sorting the matches by start position, longer first.
  Accept a match only if it starts at or after the end of the last accepted
  match, so "Kestrel Water Labs Inc." is one mention.
- Drop nodes whose `type` is not in `allowed_types`. A dropped match still uses
  up its characters.
- Return each ID once, in order of first mention. Return `[]` when nothing
  matches. Never raise.

**TODO 2, `build_context(question, mode, kg=KG, docs=DOCS, k=2, max_hops=3,
rel_types=COMPLIANCE_RELS, max_facts=25) -> HybridContext`.**

- **Mode:** `"text"`, `"graph"`, or `"hybrid"`. Anything else raises
  `ValueError("mode must be one of text, graph, hybrid; got '<mode>'")`.
- **Documents:** in `text` and `hybrid` mode, `doc_ids` come from
  `retrieve(question, docs, k)` in rank order (it returns `(Doc, score)` pairs).
  In `graph` mode there are none.
- **Seeds:** `text` mode has none. `graph` mode uses the question's links.
  `hybrid` mode uses the question's links, then the links of each retrieved
  document in rank order, without duplicates.
- **Facts:** with seeds, call `facts, depth = expand(kg, seeds, max_hops,
  rel_types)`, keep `facts[:max_facts]`, and set `nodes_visited = len(depth)`.
  Without seeds there are no facts and `nodes_visited = 0`.
- **Return:** `HybridContext(mode, doc_ids, seeds, fact_ids, nodes_visited,
  text)`.

**The context text** is what the model will read, so its layout is fixed. In
`hybrid` mode it looks like this (shortened here):

```text
DOCUMENTS:
[D5] Application log for GR-2207: ...
[D1] Grants Ethics Policy section 4.2: ...

GRAPH FACTS:
[F01] Rosa Alvarez -REVIEWS-> GR-2207
[F02] Dev Chen -REVIEWS-> GR-2207
...
```

- The documents block is the line `DOCUMENTS:`, then one `format_doc(doc)` line
  per retrieved document, or the line `(none)`.
- The facts block is the line `GRAPH FACTS:`, then one `format_fact(kg, fact)`
  line per kept fact. With no seeds the one line is
  `(none: no entities linked)`. With seeds but no facts it is
  `(none: no facts within hop limit)`.
- `text` mode has the documents block only, `graph` mode the facts block only,
  and `hybrid` mode both, with one blank line between them.
- Join lines with a newline, with no newline at the end.

**Then compare the three modes.** The first call is offline. The second asks the
model once for each of the 3 questions in each of the 3 modes (9 calls, cached),
using only that context:

```python
import sys; sys.path.insert(0, "../_kit")
import labkit
from starter import compare_answers, compare_contexts

llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
compare_contexts()
rows = compare_answers(llm)
for row in rows:
    print(row["q"], row["mode"], row["check"], "\n", row["answer"], "\n")
```

Read the answers, not only the PASS/FAIL column. The check looks for keywords
(for example "Alvarez" and "4.2"); it cannot tell "must file" from "need not
file".

### Hint Ladder

**Hint 1 (Gentle):** A graph walk starts from a node, not a string. Which node
is "Kestrel Water Labs Inc.", and is that kind of node worth starting from? For
TODO 2: the three modes are one pipeline with parts switched off.

**Hint 2 (Moderate):**
- TODO 1: build `(alias, node_id)` pairs from `kg.nodes`. Collect the hits of
  `re.finditer(pattern, text, re.IGNORECASE)` (escape the alias) as
  `(start, -length, end, node_id)`, sort them, and skip overlaps.
- TODO 2: `list(dict.fromkeys(seq))` removes duplicates and keeps order.
  `expand()` already sorts facts nearest first, so slicing keeps the nearest.

**Hint 3 (Strong):**
- `link_entities`:
  `out = []; end = 0`, then
  `for start, _, stop, nid in sorted(hits):`
  skip when `start < end`; otherwise set `end = stop`, and append `nid` if its
  type is allowed and it is not in `out`.
- `build_context`: check the mode, then get the hits, then the seeds, then
  `facts, depth` (or `[]` and `{}` without seeds), then build a list of blocks
  (documents unless `graph`; facts unless `text`) and return
  `"\n\n".join(blocks)` as the text.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 20 tests` and `OK (skipped=3)`: all 17
      Layer 1 tests print `ok` (5 guided, 5 for TODO 1, 7 for TODO 2), with no
      edits to `test_lab.py`.
- [ ] With `--live`, the three `TestLive` tests pass: in at least 2 of 3 runs,
      hybrid answers to Q1, Q2, and Q3 pass the check, the text-only answer to Q2
      fails it, and the graph-only answer to Q3 fails it. This uses at most 15
      model calls and counts whenever a model backend exists, which is always the
      case in Colab. If one fails, read the replies in the failure message.
- [ ] `compare_contexts()` shows hybrid recall 1.00 on Q1, Q2, and Q3, text
      recall 0.00 on Q2, and graph recall 0.00 on Q1.
- [ ] No line of `labkit.report()` shows more than 40 calls.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The two Self-Check cells
report errors when no code has been written; that is expected. The Analyst path
cell runs the reference solution and prints two tables: evidence and size for
each context (the same for everyone), then the model's PASS/FAIL results. Read
them and answer:

1. Which mode fits a policy look-up such as Q1, and which fits a relationship
   chain such as Q2?
2. On the disclosure question Q3, how much of the needed evidence does each mode
   deliver, and at what size?
3. What did the unlimited walk in We Do step 3 add?

<details>
<summary>Answers</summary>

1. Q1 needs text only: recall 1.00 at 448 characters. The graph finds no name to
   start from and visits 0 nodes, so hybrid adds nothing there (the chapter's
   Pitfall 1). Q2 needs the graph: recall 1.00 at 640 characters. Hybrid
   delivers the same evidence at 1,024 characters.
2. Text delivers 0.09 (the policy and none of the relationships). Graph delivers
   0.91 (every relationship but no rule). Hybrid delivers 1.00 at 1,077
   characters, about 2.5 times the text-only context. Expect hybrid to be the
   only Q3 row that passes the answer check; model output varies, so check your
   own table. So keep a graph beside document search if people ask relationship
   or hybrid questions, not for policy look-ups alone.
3. All 17 nodes and 20 facts, including the unrelated reviewer of GR-2231,
   reached through "Port Ellis". The 8 extra facts are not part of the evidence
   for any of the three questions: the context grew and gained nothing.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, with the first table your run printed in place of the last sentence:
"Here is a table comparing text-only, graph-only, and hybrid retrieval on three
fictional grant-ethics questions. As my advisor, which question types justify
keeping a knowledge graph beside our document search, and which metric would
tell us hybrid is not worth its cost? The table follows."

## Independent challenge (optional, no solution provided)

1. **Graph-enhanced RAG.** Annotate each retrieved document with the one-hop
   facts of the entities it names. Compare recall and characters with the
   two-block layout.
2. **More documents, then parallel querying.** With `max_hops=2`, compare Q3
   recall for graph and hybrid at `k` = 2, 3, and 4. Which added document changes
   the seeds, and why does the one before it not? Then run text retrieval and
   graph expansion independently and merge the results.
3. **Router.** Write `route(question) -> mode` and test it on six new
   questions. Add a check that fails an answer saying Dev Chen must disclose.
4. **Cypher.** Load the facts into a Neo4j AuraDB Free instance (account needed)
   and replace `expand()` with a bounded, typed pattern. Use only this synthetic
   data, and keep the password out of the notebook.

## Key Points

- A simple factual question needs text retrieval. A relationship chain needs the
  graph. A hybrid question needs both: the rule from text and the chain from the
  graph.
- Similarity cannot do the join. Middle links in a chain can score zero against
  the question, even when the facts are written as sentences.
- Linking turns mentions into canonical, seed-worthy nodes. Seed from the
  question too, because policy text may name no entities.
- Bound the walk by hops and by relationship types. An unbounded walk through a
  hub pulls in unrelated people.
- Hybrid costs more: about 2.5 times the characters on Q3, and the chapter's
  table puts its p95 latency 50% above vector RAG alone. Use it when questions
  consistently need both.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Link mentions to canonical, seed-worthy nodes | 1.7B: retrieval-augmented knowledge graph pattern | You Do, TODO 1 | `test_lab.py::TestTodo1LinkEntities` (all 5) |
| Assemble three context modes with bounds | 1.7B: bounded, typed graph expansion | We Do, Step 3; You Do, TODO 2 | `test_lab.py::TestTodo2BuildContext` (all 7); `TestGuided.test_guided_expand_hop_budget` |
| Measure recall and size per mode | 1.7B: query complexity as architectural signal | We Do, Step 2; `compare_contexts()` | `TestTodo2BuildContext.test_todo2_recall_matrix`; `TestGuided.test_guided_join_demo` |
| Show the answer depends on the context | 1.7B: hybrid context synthesis and its context cost | `compare_answers(llm)` | `test_lab.py::TestLive` (all 3) |

## Further reading

- Darren Edge et al., "From Local to Global: A Graph RAG Approach to
  Query-Focused Summarization," [arXiv:2404.16130](https://arxiv.org/abs/2404.16130).
- Bernal Jiménez Gutiérrez et al., "HippoRAG: Neurobiologically Inspired
  Long-Term Memory for Large Language Models,"
  [arXiv:2405.14831](https://arxiv.org/abs/2405.14831).
- Neo4j, "Variable-length paths," *Cypher Manual*,
  <https://neo4j.com/docs/cypher-manual/current/patterns/variable-length-paths/>.
