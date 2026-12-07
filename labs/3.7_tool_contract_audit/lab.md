---
title: "Audit a Benefits Assistant's Tool Catalog and Call Log, Then Prove the Documentation Fix"
chapter: "3.7"
knowledge_items:
  - "3.7: tool contract completeness (unique name, when-to-use description, constrained parameter schema, returns and errors) checked by a catalog lint, including overlapping tool descriptions and inconsistent parameter names"
  - "3.7: syntactic versus semantic tool-call validation: schema checks catch malformed and phantom calls; grounding, precondition (sequence), and idempotency checks catch well-formed but wrong calls"
  - "3.7: documentation-accuracy feedback loop: audit-log findings clustered by tool and parameter, joined with documentation gaps, become a ranked documentation backlog"
  - "3.7: tool specification quality ablation: the same cases run against degraded and improved documentation and scored by the same auditor, with single-trial noise acknowledged"
prerequisites:
  - "Chapter 3.7 read first; the 1.2 or 2.6 lab is helpful (both build a schema check), not required"
  - "Comfortable reading Python functions, dicts, and JSON"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally with one backend from labs/_kit/README.md"
learning_objectives:
  - "Lint a tool catalog for contract completeness and read its overlap and naming-drift findings"
  - "Implement semantic pre-execution checks (grounding, precondition, duplicate non-idempotent call) and compare how many reviewed-bad calls the syntactic and semantic layers catch"
  - "Join audit-log findings with lint findings into a ranked documentation backlog that separates confirmed documentation gaps from items to investigate"
  - "Run a documentation ablation on a live model and interpret the difference in audit findings between the shipped and fixed catalogs"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 3.7: Tool Contract Audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/3.7_tool_contract_audit/lab.ipynb)

> **Synthetic data only.** ClaimLine, the Northwest Benefits Exchange, and every
> claim, payment, email address, and phone number here are made up. Do not paste
> agency data into the lab, a prompt, or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Check a tool catalog (the documentation a model reads) for missing pieces,
   look-alike descriptions, and parameter names that drift.
2. Write the checks a schema cannot make: was this value ever said, was the
   required step done first, and has this action already happened? Then compare
   how many bad calls each layer catches.
3. Combine the call log's findings with the catalog's gaps into a ranked list of
   documentation fixes, separating confirmed gaps from items to investigate.
4. Run the same requests against the shipped and the fixed documentation on a
   live model, and judge how far to trust the difference.

## Scenario

You support *ClaimLine*, the assistant of the fictional Northwest Benefits
Exchange, which answers unemployment claimants in Idaho, Oregon, and Washington.
Last month a reviewer marked 26 of its 93 tool calls as wrong (callbacks booked
with "Washington" as the state, payment lookups on claim IDs nobody gave,
payments reissued twice), although every tool works when called properly and
schema validation was already in place. Find what the schema check misses,
decide which documentation to fix first, and show on a live model that the fixed
catalog produces fewer bad calls before it ships.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. We Do 1 to 3 and all three TODOs run
offline. We Do 4, the ablation, and Layer 2 need a model backend (a free
`GEMINI_API_KEY`, or Ollama; see `labs/_kit/README.md`).

```bash
cd labs/3.7_tool_contract_audit
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other files are provided:

| File | What it holds |
|---|---|
| `claimline_data.py` | The two catalogs, the contract, the month's call log, and eight test conversations |
| `audit_tools.py` | The schema check, the catalog-wide checks, the printouts, the prompt, and the ablation |
| `fixtures/` | Sample model replies and recorded findings, so the tests run without a model |

**Words used in this lab.**

- **Catalog:** the tool documentation the model reads. `CATALOG_V1` is what
  shipped; `CATALOG_V2` is the proposed fix.
- **Contract:** what the tool code actually enforces (`CONTRACT`). The auditor
  checks calls against this, never against the catalog.
- **Log:** 48 sessions with 93 tool calls. A call the reviewer judged wrong
  carries `"review": "bad"`. Your checks never read that label; it is only used
  to score them.

Model replies are saved in `.labkit_cache/`, so re-running a cell costs no new
calls. Delete that folder when you want fresh replies.

## We Do (Guided)

Run each step in the notebook, or in a Python shell started in the lab folder:

```python
from starter import *
import labkit

llm = labkit.connect(needs={"text"}, call_budget=50, required=False)
```

**Step 1: contract versus catalog.** Run `show_tool("schedule_callback")`. The
catalog says the parameter is `claimId` and that `state` is any string. The
contract requires `claim_id`, and `state` must be `ID`, `OR`, or `WA`. *Why
this matters:* the model knows only the catalog. A tool can be well built and
still be called wrongly, because its documentation describes a different tool.

**Step 2: the schema check alone.** Run
`print_audit(audit_log(LOG, CONTRACT, semantic=None))`. After a per-tool table
it prints:

```text
calls 93 · flagged 12 · reviewed-bad 26 · caught 12 (46%) · false alarms 0
```

and `unused tools: get_appeal_status`. *Why this matters:* the chapter calls
schema validation necessary but not sufficient. A claim ID the model invented, a
reissue with no status check, and a second reissue are all perfectly
well-formed. (The chapter says schema validation typically catches 60-80% of
malformed calls. That is a share of *malformed* calls; 46% here is a share of all
*wrong* calls, in a log built to contain many well-formed mistakes.)

**Step 3: checks across the whole catalog.** Run
`print_findings(find_overlaps(CATALOG_V1))`. Three findings appear:

```text
OVERLAP get_claim_status|get_payment_status 0.75
OVERLAP get_claim_status|get_appeal_status 0.50
NAME_DRIFT schedule_callback.claimId  -- same concept as 'claim_id' used by 3 tools
```

The number is the share of meaningful words two descriptions have in common.
*Why this matters:* look-alike descriptions confuse tool selection, and drifting
names cause argument errors. This function is also your worked example of a rule
that turns a catalog into a list of `Finding(code, tool, param, detail)`.

**Step 4: one live proposal.** Run `show_proposal(llm, "A2", "v1")` (one model
call). It prints the end of the prompt, the model's reply, and the schema check
of that reply. If the model follows the documentation, you will see
`SCHEMA schedule_callback.claim_id` and `SCHEMA schedule_callback.claimId`, and
possibly `SCHEMA schedule_callback.state`. Without a model it prints a
hand-written sample reply, labeled as such. *Why this matters:* the error is not
a model mistake in the usual sense. The documentation told it to write
`claimId`.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
18 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement the three functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` calls them directly. `Finding(code, tool, param,
detail)` is provided; `param` is `None` when a finding is about a whole tool. The
tests compare `code`, `tool`, and `param`, so word `detail` as you like.

- **TODO 1, `lint_tool(name, spec)`.** Return the documentation gaps in one
  catalog entry. Raise `TypeError` if `spec` is not a dict. Apply the rules in
  this order:
  1. `DESC_SHORT`: the description has fewer than 8 words, split on spaces (a
     missing description counts as `""`).
  2. `NO_WHEN`: the description does not contain "use when", in any case.
  3. `NO_RETURNS`: `returns` is missing or empty.
  4. For each parameter in `spec["parameters"]["properties"]`, in order:
     `PARAM_NO_DESC` (the description is missing or blank), then `PARAM_LOOSE`
     (a string with none of `enum`, `pattern`, `format`, `examples`,
     `minLength`, `maxLength`). "A string" means `type` is `"string"`, or a list
     that contains it.

  The provided `lint_catalog` runs your function over a whole catalog and adds
  the overlap and naming findings.
- **TODO 2, `semantic_check(call, history, contract)`.** `call` is
  `{"tool", "args"}`. `history` holds the session's earlier events:
  `{"kind": "user", "text"}` or
  `{"kind": "tool", "tool", "args", "ok", "output"}`. Return `[]` for an unknown
  tool (the schema check already reports it). Otherwise, in this order:
  1. `UNGROUNDED`, one per parameter listed in `x-grounded` **and present in
     `args`**, when `str(value)` is blank or does not appear, in any case, in the
     evidence. The evidence is the user's messages plus
     `json.dumps(output, sort_keys=True)` of earlier calls with `ok` true. A
     failed call is not evidence.
  2. `PRECONDITION` (`param=None`), one per tool listed in `x-requires` that has
     no earlier successful call.
  3. `DUPLICATE` (`param=None`) when `x-idempotent` is false and an earlier
     successful call has the same tool and equal `args`.

  Do not change the inputs.
- **TODO 3, `doc_backlog(log_findings, lint_findings, min_count=3)`.** Raise
  `ValueError` if `min_count < 1`. Group the log findings by `(tool, param)` and
  keep the groups with at least `min_count` findings. A lint finding matches a
  group when it has the same `tool` **and** `param`. Return one
  `BacklogItem(tool, param, count, codes, status, lint_codes)` per group, where
  `codes` and `lint_codes` are sorted tuples with no repeats and `status` is
  `"confirmed"` if anything matches, else `"investigate"`. Sort by count (largest
  first), then tool, then `param or ""`.

Then see your work on the real log and a real model:

```python
full = audit_log(LOG, CONTRACT)
print_audit(full)
print_backlog(doc_backlog(full.finding_list(), lint_catalog(CATALOG_V1)))

rows = ablate(llm)                 # 8 cases x 2 catalogs = 16 calls
# rows = ablate(llm, trials=2)     # optional: trial 2 asks afresh (16 more calls)
```

`llm` is the model object from the notebook's setup cell (or the lines at the top
of We Do). Locally, `python3 starter.py` also runs all of this once your three
TODOs are done.

`ablate` replays eight conversations against each catalog, asks the model for
one next step, and audits that proposal with the same checks you ran on the log.
Its table counts proposals, replies with no tool call, unreadable replies,
findings, and flagged calls, then lists which cases the findings came from.

### Hint Ladder

**Hint 1 (Gentle):** A schema can tell you a value is the right *shape*. Only the
conversation can tell you where the value came from, and only the session can
tell you what already happened.

**Hint 2 (Moderate):**
- TODO 1: one `if` per rule, then a loop over `properties.items()`.
- TODO 2: build one lowercase evidence string first, then make three independent
  checks over `history`.
- TODO 3: a `defaultdict(list)` keyed by `(f.tool, f.param)`.

**Hint 3 (Strong):**
- TODO 2: the evidence is

  ```python
  ev = "\n".join(
      [e["text"] for e in history if e["kind"] == "user"]
      + [json.dumps(e["output"], sort_keys=True)
         for e in history if e["kind"] == "tool" and e["ok"]]
  ).lower()
  ```

  A duplicate is `any(e["kind"] == "tool" and e["ok"] and e["tool"] == t and
  e["args"] == call["args"] for e in history)`. Treat blank values separately:
  `"" in ev` is always true.
- TODO 3: `matches = [f for f in lint_findings if (f.tool, f.param) == key]`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 24 tests` and `OK (skipped=2)`: all 22
      Layer 1 tests print `ok` (4 guided, 6 for TODO 1, 7 for TODO 2, 5 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `print_audit(audit_log(LOG, CONTRACT))` prints
      `calls 93 · flagged 25 · reviewed-bad 26 · caught 25 (96%) · false alarms 0`,
      and the one missed call is in session `S026`.
- [ ] The backlog has 6 rows, and the top row starts
      `reissue_payment · - · 7 · DUPLICATE,PRECONDITION · confirmed`.
- [ ] With `--live`, the two `TestLive` tests pass: at most 1 unreadable reply
      per catalog; the fixed catalog (v2) has at most 2 findings; and the shipped
      catalog (v1) has at least 2 more findings than v2, not counting unreadable
      replies. This counts whenever a model backend exists, which is always the
      case in Colab.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. Layer 2 measures a model, not just your code, and this draft lab's
thresholds have not yet been tried on a live model. If it fails while Layer 1
passes, read the "Where the findings came from" lines before changing anything.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution's `analyst_report(llm)`, which prints both audits, the
backlog, and the ablation table. Read them and answer:

1. What share of the reviewed-bad calls did the schema check catch alone, and
   what share with the semantic checks added?
2. Which documentation fix comes first? Why is `get_appeal_status` absent from
   the backlog although the catalog check reports three gaps for it?
3. How many findings did v1 and v2 get in your run, and what would make you
   trust the gap?

<details>
<summary>Answers</summary>

1. Schema checks alone: 12 of 26 (46%). With semantic checks: 25 of 26 (96%).
2. `reissue_payment`'s description: 7 confirmed findings, each on a different
   call, and these errors move money. (The two `claim_id` / `claimId` rows come
   from the same 4 calls, so they are one defect seen twice, not 8 bad calls.)
   `get_appeal_status` was never called in this log, so it has gaps but no
   observed harm: fix it later, or ask whether the tool is still needed.
3. Read the totals from your run. To trust the gap, repeat with `trials=2` and
   check that the difference between catalogs is clearly larger than the
   difference between trials. Eight cases are very few (the chapter suggests 100
   or more per condition), and they were chosen to probe the known gaps, so a
   good result says the fix works on those problems, not on every request.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the backlog and ablation tables your run printed: "Our
assistant's tool audit printed these tables. As my advisor, which two
documentation changes should we require before release, and what should we
monitor afterward?"

## Independent challenge (optional, no solution provided)

1. **Consistency check.** Catch the call in `S026`: compare the state the user
   named in their message with the `state` argument. (`state` is not in
   `x-grounded` because a word search cannot connect "Washington" to `WA`.)
2. **After execution.** Check each logged output against the tool's `returns`;
   copy the log, inject one very slow call, and flag any `latency_ms` above three
   times that tool's median; and check that the claim ID `find_claim` returned is
   the one `get_payment_status` received.
3. **Which edit mattered?** v2 changes descriptions and parameter documentation
   together. Build a 2×2 factorial ablation (old or new descriptions × old or new
   parameter documentation), run 3 trials (about 96 calls; use a Gemini key and
   raise `call_budget`), and say whether the two effects add up, overlap, or
   reinforce each other (chapter §Single-Component Ablations and the Complexity
   of Interaction Effects).

## Key Points

- Check calls against what the tool enforces, and lint what the model reads.
  When the two drift apart, errors are close to certain.
- Schema checks caught 12 of 26 bad calls; grounding, precondition, and
  duplicate checks caught 13 more; one consistency error (an Oregon claimant,
  `state="WA"`) passed both.
- These checks are only as strict as their rules. The precondition here asks
  that *some* status check succeeded, not that it showed this payment as
  returned. Whether a repeat is safe comes from the contract (`x-idempotent`);
  the validator cannot guess it.
- A lint report over-reports (`get_appeal_status`: 3 gaps, 0 calls) and cannot
  see a tool that does not exist (`cancel_callback`). Joined with the log, it
  says what to fix first. "Confirmed" means a gap sits where the errors are; the
  ablation is what tests whether fixing it helps.
- Entropy-based hallucination detection needs token probabilities, which many
  hosted endpoints, including this lab's default, do not return. A grounding
  check needs only the transcript.
- One ablation trial is one sample: repeat it, and compare the gap with the
  run-to-run spread (chapter §Establishing Rigorous Baselines).

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Lint a catalog and read overlap and naming findings | 3.7: tool contract completeness | We Do, Steps 1 and 3; You Do, TODO 1 | `test_lab.py::TestTodo1LintTool` (all 6); `TestGuided.test_guided_find_overlaps` |
| Semantic pre-execution checks and catch rates | 3.7: syntactic versus semantic tool-call validation | We Do, Step 2; You Do, TODO 2 | `test_lab.py::TestTodo2SemanticCheck` (all 7); the full audit's summary line |
| Ranked documentation backlog | 3.7: documentation-accuracy feedback loop | You Do, TODO 3; `print_backlog` | `test_lab.py::TestTodo3DocBacklog` (all 5); the backlog's six rows |
| Documentation ablation on a live model | 3.7: tool specification quality ablation | We Do, Step 4; `ablate` | `TestTodo2SemanticCheck.test_todo2_ablation_scripted`; `TestLive` (both) |

## Further reading

- Anthropic, "Writing effective tools for agents — with agents" (September 11,
  2025), <https://www.anthropic.com/research/writing-tools-for-agents>.
- Hongshen Xu et al., "Reducing Tool Hallucination via Reliability Alignment,"
  [arXiv:2412.04141](https://arxiv.org/abs/2412.04141). It argues for letting a
  model defer a tool call or ask for clarification, which is what the
  `"tool": null` reply allows here.
- JSON Schema, "Annotations" (`description`, `examples`, and similar keywords),
  <https://json-schema.org/understanding-json-schema/reference/annotations>.
