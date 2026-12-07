---
title: "Build a Schema-Checked Knowledge Graph from Vendor Disclosures and Flag Conflicts of Interest by Four-Hop Traversal"
chapter: "1.7A"
knowledge_items:
  - "1.7A: property graph model: typed, directed relationships with properties, constrained by allowed types and endpoint labels"
  - "1.7A: construction pipeline: relationship extraction, entity type normalization, and entity disambiguation/linking to canonical identifiers"
  - "1.7A: multi-hop traversal as pattern matching: two-hop common-investor and four-hop conflict-of-interest patterns, and direction"
  - "1.7A: MERGE versus CREATE: idempotent writes that merge on immutable identifiers"
prerequisites:
  - "Chapter 1.7A read first (1.5 helpful, not required)"
  - "Comfortable reading Python functions, dicts, sets, and nested loops"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Validate extracted triples against a graph schema and log each rejection with a reason"
  - "Resolve entity mentions to canonical identifiers and flag unknown entities for review"
  - "Implement a four-hop conflict-of-interest traversal that returns distinct, ranked findings"
  - "Explain from printed counts why MERGE is idempotent and why a naive pipeline misses conflicts"
estimated_lab_time: "45-55 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 1.7A: Conflict-of-Interest Graph

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/1.7A_conflict_of_interest_graph/lab.ipynb)

> **Synthetic data only.** Every authority, company, person, and filing in this
> lab is made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Check facts that a model extracted against a graph schema, and log why each
   rejected fact was rejected.
2. Link the different ways a filing writes a name to one identifier, and flag
   names you do not know for a person to review.
3. Write the four-hop traversal that finds conflicts of interest, returning each
   finding once, ranked by money at stake.
4. Explain from printed counts why `MERGE` can safely run twice, and why a
   pipeline that trusts raw model output misses conflicts.

## Scenario

You support the procurement integrity unit of the fictional Riverbend Transit
Authority, which is scoring three bids for a fleet-maintenance contract
(RFP-2026-118). Disclosures arrive as short free-text filings. Each states only
a few narrow facts, so no filing says "conflict" on its own. Your job is to turn
them into a knowledge graph that shows when a bidder's executive has a relative
invested in a competing bidder, and when two bidders share an investor. If the
graph is wrong, a conflict slips through to contract award, or an innocent
vendor is flagged.

`kg_core.py` holds the six filings (`DOCS`), the unit's list of known companies
and people (`REGISTRY`), the graph schema (`SCHEMA`), and a small in-memory
property graph that stands in for Neo4j. The Cypher it prints is for reading
beside the Python; the lab never connects to a database.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. For the model steps you also need one backend
(a free `GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`). Without one,
everything except the model step and Layer 2 still works.

```bash
cd labs/1.7A_conflict_of_interest_graph
pip install -r requirements.txt
python3 starter.py     # prints the schema, CREATE vs MERGE, and your TODO status
python3 test_lab.py    # run the self-check now, before changing anything
```

**About temperature:** the chapter sets `temperature=0` when a model writes
queries. Colab's built-in model does not let you set temperature at all, and a
low temperature would buy repeatability, not schema validity. That is why this
lab checks every extracted fact in code.

## We Do: from scattered filings to a graph

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
from kg_core import *
```

**Step 1: see the facts scattered.** Run `show_schema()`, then `chain_map()`.
The second lists each fact beside the filing that states it, then the filings
each conflict needs: D1, D2 and D3 for one, D3, D4 and D5 for the other. *Why
this matters:* every conflict here is spread over three filings. A retriever
that returns the most similar chunks hands the model pieces and leaves it to
assemble the chain; a graph stores the links, so a query can follow them.

**Step 2: load the same facts twice.** Run `idempotency_demo()`. Two loads with
`CREATE` give 24 nodes, 44 edges, and 2 identical common-investor rows. Two loads
with `MERGE` give 12 nodes, 22 edges, and 1 row. (There are 16 facts; family and
competition links go both ways, so 6 of them are stored twice.) *Why this
matters:* pipelines get re-run. `MERGE` on an identifier that never changes
(here the registry ID, not the name as written), followed by `SET` for what may
change, makes a re-run harmless. This lab keeps one edge per source, type, and
target; a system that must keep two deals between the same pair would add a deal
identifier to the `MERGE` pattern.

**Step 3: ask a two-hop question.** Which investor backs both Cobalt Freight and
Ridgeway Fleet Services?

```python
g = PropertyGraph()
load_gold(g)
print(common_investors(g, "C-COBALT", "C-RIDGEWAY"))
print(CYPHER_COMMON_INVESTORS)
```

You get Northwind Capital, with 12.0 and 7.5 (million dollars). Then try
`g.out(g.find_key("C-COBALT")[0], "INVESTED_IN")`: it is empty, because Cobalt
has invested in nothing, while `g.inc(...)` on the same node finds two investors.
*Why this matters:* the query walks an edge backwards (who put money in?) and
then forwards (where else did they put it?). Direction is part of the fact.

**Step 4: let a model extract one filing.**

```python
import labkit
llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
if llm:
    for triple in extract_triples(llm, DOCS[3]):
        print(triple)
else:
    print("SKIP: no model backend; showing the recorded reply instead")
    print(recorded_extractions()["D4"])
```

Look at the names. The filing writes "Ridgeway Fleet Services Corp." once and
"Ridgeway" once, and the prompt asks the model to copy names as written. *Why
this matters:* an extractor returns **mentions**. Deciding that two mentions are
one company is your pipeline's job. (One model call; the reply is cached. If a
reply cannot be read, pass `cache=False` to ask again.)

**Checkpoint:** `python3 test_lab.py` shows the five `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The errors are your worklist.

## You Do: the gate, the linker, and the traversal

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. The code below the TODOs is
provided and calls your functions.

**TODO 1, `validate_triple(raw, schema=SCHEMA) -> Triple`.** `raw` is one dict
from the model, with `subject`, `subject_label`, `relation`, `object`,
`object_label`, and usually `props`. Apply these checks in order:

1. Each of those five fields (`FIELDS`, in that order) must be non-empty after
   `str().strip()`. A missing key or a null counts as empty. Otherwise raise
   `SchemaError("missing field '<name>'")`.
2. Map each label through `schema["label_aliases"]`, using the label stripped
   and upper-cased, subject first. If it is not there, raise
   `SchemaError("unknown label '<label as written>'")`.
3. Normalize the relation: strip it, upper-case it, and turn spaces and hyphens
   into `_`. If it is in `schema["relations"]`, keep it. If it is in
   `schema["rel_aliases"]`, take `(canonical, swap)` from there, and when `swap`
   is true exchange the two ends **and** their labels. Otherwise raise
   `SchemaError("unknown relation '<normalized>'")`.
4. The pair of labels must be in `schema["relations"][rel]["pairs"]`. Otherwise
   raise, for example,
   `SchemaError("EMPLOYS expects Company->Person, got Person->Company")`,
   joining several allowed pairs with `" or "`.
5. Keep only the properties named in `schema["relations"][rel]["props"]`,
   converted to the declared type: `str` is `str(v).strip()`; `float` is
   `float(...)` after removing `$` and `,`; `int` is `int(str(v).strip())`. Drop
   a property that is null, blank, or cannot be converted, and keep the triple.
   If `props` is not a dict, there are none.

Return a `Triple` with stripped names. Do not link names here.

*Why a gate:* the chapter's sample builder pastes the extracted relationship
name into the query text. Checking it against this fixed list first is what
makes that safe.

**TODO 2, `normalize_name(text)` and
`resolve_entity(name, label, registry=REGISTRY)`.** `normalize_name` does these
steps in order:

1. Strip and lowercase.
2. Turn the curly apostrophe `’` into `'`, and `&` into ` and `.
3. Apply `re.sub(r"'s\b", "", s)` to remove possessives.
4. Delete the characters `.,'"()`.
5. Split into words and drop a leading `the`.
6. Pop trailing words that are in `CORP_SUFFIXES` while more than one word
   remains.
7. Join with single spaces.

`resolve_entity` raises `ValueError` when that key is empty. It compares the key
with the normalized name and aliases of the registry entries **that have the same
label**, and returns the matching ID. Otherwise it returns
`f"NEW:{label}:{key}"`. It never guesses. A registry entry looks like
`{"label": "Company", "name": "Harbor Logistics", "aliases": ["HarborLog"]}`.

**TODO 3, `find_conflicts(g) -> list[dict]`.** Find every match of this pattern,
where `e` and `f` are different people:

```text
(c:Company)-[:EMPLOYS]->(e:Person)-[:FAMILY_OF]->(f:Person)
           -[inv:INVESTED_IN]->(comp:Company)-[:COMPETES_WITH]->(c)
```

Use `g.nodes_with_label(label)`, `g.out(node, rel)` (a list of
`(target, props)`), `g.label(node)`, and `g.name(node)`. Each row has the keys
`employer`, `executive`, `family_member`, `competitor`, and `amount_millions`
(`None` when the investment edge has no amount). Return one row per distinct
combination of the four names, sorted by amount (largest first, `None` last),
then by employer, then by executive.

**Then run the pipeline** and read the report:

```python
from starter import run_pipeline, print_report
result = run_pipeline(llm)      # six filings, one model request each
print_report(result)
```

Without a model, use
`from starter import analyse` and `print_report(analyse(recorded_extractions()))`,
which runs your code on six hand-written replies. On those, 3 of 18 triples are
rejected. Read the second rejection: Cobalt Freight really does employ Priya
Nand, but the reply wrote the fact backwards. The graph is missing it until a
person fixes it, which is why rejections are logged rather than thrown away.
"Theodore Nand" is flagged too: the registry says "Theo Nand".

**Optional experiment:** `build_graph(recorded_extractions(), mode="create")`
writes the same 15 accepted triples without ever matching. You get 30 nodes and
no conflicts, because no two mentions are the same node.

### Hint Ladder

**Hint 1 (Gentle):** A graph connects only what it recognizes as the same thing.
Before a triple enters, ask: is this relationship allowed in this direction, and
is each name a known entity?

**Hint 2 (Moderate):**
- TODO 1 is dictionary lookups in `SCHEMA`.
- TODO 2 compares `(label, normalize_name(n))` keys, for example through a
  dictionary built from the registry's names and aliases.
- TODO 3 is four nested loops, one per hop, plus a set or dict to remove repeats.

**Hint 3 (Strong):**
- TODO 1: keep the two ends together and swap both at once:
  `if swap: s, o, sl, ol = o, s, ol, sl`. Wrap each conversion in
  `try`/`except ValueError`.
- TODO 3: close the cycle with
  `any(x == c for x, _ in g.out(comp, "COMPETES_WITH"))`, and sort with the key
  `(amt is None, -(amt or 0), employer, executive)`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=1)`: all 23
      Layer 1 tests print `ok` (5 guided, 6 for TODO 1, 5 for TODO 2, 4 for
      TODO 3, 3 for the whole pipeline), with no edits to `test_lab.py`.
- [ ] With `--live`, the `TestLive` test passes: in at least 2 of 3 runs, every
      filing is extracted, exactly the two expected conflicts are found, and
      Northwind Capital is the only common investor. It makes at most 18 model
      calls and counts whenever a model backend exists, which is always the case
      in Colab.
- [ ] `print_report(...)` shows both `CHECK` lines as `PASS`. On a live run a
      single `FAIL` can be model variation: read the `rejected` and
      `NOT EXTRACTED` lines to see which fact was lost.
- [ ] No line of `labkit.report()` shows more than 40 calls.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The `test_pipeline_*` tests need all three.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs
the reference solution twice: first on the six hand-written replies (the same
numbers for everyone; answer from this report), then on your model's replies.
Read them and answer:

1. How many conflicts did the validated graph flag, and who is involved?
2. Why did the naive pipeline flag fewer?
3. Should the pipeline merge flagged names such as "Theodore Nand" automatically?

<details>
<summary>Answers</summary>

1. Two. Harbor Logistics' chief operating officer, Dana Okafor, has a sibling,
   Samira, with $2.5M in Cobalt Freight. Ridgeway Fleet Services' chief
   financial officer, Lee Marsh, has a spouse, Jordan, with $0.8M in Harbor
   Logistics. Each is a *potential* conflict for a person to review, not a
   finding of wrongdoing.
2. It built 23 nodes where there should be 12 and found 0 conflicts. Name
   variants such as "Harbor Logistics Inc." and "HarborLog" split one company
   into separate nodes, labels such as "Organization" did not match "Company",
   and verbs such as `WORKS_AT` and `SIBLING_OF` were never mapped to the
   schema's types, so every chain broke. A live model may write cleaner names,
   and then the naive column can look better than this.
3. No. A wrong merge can create a conflict that does not exist, or hide one that
   does. Suggest the match and let a person confirm it.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the naive-versus-validated table your run printed: "This
table is from a lab on conflict-of-interest screening with a knowledge graph.
What review step should come before a contract decision, and who should do it?"

## Independent challenge (optional, no solution provided)

1. **Text to pattern.** Have the model turn a question plus `SCHEMA` into a JSON
   list of hops, and check each relationship type against the schema before you
   run it. Compare this with the chapter's `GraphCypherQAChain`.
2. **Hosted Neo4j.** Load the graph into a Neo4j AuraDB Free instance with
   parameterized `MERGE`, writing family and competition links both ways, and
   check that `CYPHER_CONFLICTS` returns 2 rows. Use only this synthetic data,
   and keep the password out of the notebook.
3. **Review queue.** Use `difflib` to suggest candidate registry matches for each
   `NEW:` entity.
4. **RDF view.** Write the gold facts as subject-predicate-object triples, and
   count the extra triples you need to carry the edge properties.

## Key Points

- The schema is the gate. Rejected triples are logged for review, never silently
  fixed.
- Failed linking fragments the graph, and multi-hop answers vanish.
- A multi-hop question is one adjacency lookup per typed, directed hop.
- `MERGE` on an immutable key is idempotent; `CREATE` duplicates.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate triples and log rejections | 1.7A: property graph model | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1ValidateTriple` (all 6); `TestTodoPipeline.test_pipeline_fixture_counts` |
| Resolve mentions and flag unknown entities | 1.7A: construction pipeline | We Do, Step 4; You Do, TODO 2 | `test_lab.py::TestTodo2ResolveEntity` (all 5); `TestTodoPipeline.test_pipeline_fixture_counts` |
| Four-hop traversal with distinct, ranked findings | 1.7A: multi-hop traversal | We Do, Step 3; You Do, TODO 3 | `test_lab.py::TestTodo3FindConflicts` (all 4); `TestLive` |
| Explain MERGE, and naive against validated | 1.7A: MERGE versus CREATE | We Do, Step 2; `print_report` | `TestGuided.test_merge_twice_is_idempotent`, `TestGuided.test_create_twice_duplicates`, `TestTodoPipeline.test_pipeline_naive_fragments` |

## Further reading

- Neo4j, "MERGE," *Cypher Manual*,
  <https://neo4j.com/docs/cypher-manual/current/clauses/merge/>.
- W3C, "RDF 1.1 Concepts and Abstract Syntax,"
  <https://www.w3.org/TR/rdf11-concepts/>.
- LangChain, "Neo4j integration" (`GraphCypherQAChain`),
  <https://docs.langchain.com/oss/python/integrations/graphs/neo4j_cypher>. Its
  examples pass `allow_dangerous_requests=True`: the chain runs Cypher that a
  model wrote.
