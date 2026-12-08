---
title: "Validate, Score, and Crosswalk an AI Risk Register for a Public-Services Agent"
chapter: "9.8"
knowledge_items:
  - "9.8: NIST AI RMF Govern/Map/Measure/Manage functions and subcategory-level mapping of identified risks (the framework is structure, not a risk catalog)"
  - "9.8: likelihood x impact risk assessment, treatment options (avoid, mitigate, transfer, accept), and residual risk that counts only controls whose effectiveness is measured"
  - "9.8: risk tolerance defined by governance (regulatory constraints, affected populations, severity) rather than financial capacity; accountable owners and acceptance authority"
  - "9.8: continuous risk management: stale monitoring evidence and expired acceptances reopen risks"
  - "9.8: integrating frameworks: crosswalking NIST AI RMF to ISO/IEC 42001 clauses and Annex A areas and to EU AI Act high-risk and transparency obligations"
prerequisites:
  - "Chapter 9.8 read first; Chapters 9.1-9.4 helpful, not required"
  - "Comfortable reading Python dicts, lists, and dates"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; a model backend is optional"
learning_objectives:
  - "Validate risk-register entries so that each maps to real NIST AI RMF subcategories and carries an owned, measurable mitigation"
  - "Compute inherent and residual risk, counting only mitigations whose latest reading meets target within the review cadence"
  - "Decide each risk against governance-set appetite, hard limits, and acceptance authority"
  - "Crosswalk a register to ISO/IEC 42001 and EU AI Act obligations and report coverage gaps"
  - "Triage model-proposed risks for a new agent feature with your validator, repairing or rejecting invalid entries"
estimated_lab_time: "75-90 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 9.8: Risk Register Validation and Crosswalk

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.8_risk_register_crosswalk/lab.ipynb)

> **Synthetic data only.** The office, the county, the system, and every reading
> in this lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

> **A teaching map, not a compliance tool.** The crosswalk in this lab is a
> teaching judgement. It is not an official equivalence between the frameworks,
> coverage on it is not proof of compliance, and nothing here is legal advice. For
> real work use the primary texts, the licensed ISO standard, and your counsel.

## Objectives

By the end of this lab you will be able to:

1. Check that each risk-register entry names real NIST AI RMF subcategories and
   has a mitigation that someone owns and can measure.
2. Compute risk before and after controls, counting a control only when a recent
   reading shows it working.
3. Decide each risk against the limits that governance set, including who may
   accept a risk and until when.
4. Crosswalk a register to ISO/IEC 42001 and to EU AI Act obligations, and report
   what is left open.
5. Use your own validator to accept, repair, or reject risks that a model
   proposes for a new feature.

## Scenario

You are on the risk team for *HomeAssist*, a fictional AI agent at the fictional
Lakemont County Housing Assistance Office. It answers public questions,
pre-screens rental-assistance applications for caseworkers, and books
inspections. The team wants a fourth feature that emails applicants for missing
documents and closes applications with no reply in 30 days, and a partner plans
to license HomeAssist to a twinned EU city. Before the AI Governance Board votes,
you must turn the risk register into evidence: real NIST AI RMF subcategories,
owned and measurable mitigations, residual risk from actual readings, and the
ISO/IEC 42001 and EU AI Act obligations left uncovered. A register that cites
nonexistent subcategories or "monitor closely" mitigations gives the board false
comfort.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). The Colab machine is temporary, so
download your `starter.py` when you finish.

**Locally:** you need Python 3.10+. A model backend is optional (see
`labs/_kit/README.md`): without one, only the model steps and Layer 2 are
skipped.

```bash
cd labs/9.8_risk_register_crosswalk
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

| File | What it is |
|---|---|
| `starter.py` | your work: TODO 1 to TODO 4 |
| `register_tools.py` | provided helpers (IDs, scales, EU tiers, printing, model calls) |
| `register_data.py`, `data/` | the profile, policy, register, readings, and crosswalk |
| `data/CROSSWALK_NOTES.md` | where the crosswalk comes from and what was not verified |
| `fixtures/` | hand-written sample proposals (not recorded from a model) |

The review date is fixed at **1 December 2026** (`TODAY`). Nothing reads your
computer's clock, so your results will not change next month.

### What the framework codes mean

- **NIST AI RMF 1.0** has four functions (Govern, Map, Measure, Manage) and 72
  subcategories such as `MEASURE 2.10`. The framework is voluntary. NIST says a
  revision is in progress.
- **ISO/IEC 42001:2023** is a management system standard with Clauses 4 to 10 and
  a set of Annex A controls that an organization selects through risk treatment.
  An open Annex A area is a question to ask, not a finding. The area titles used
  here come from public summaries, not from the licensed text.
- **EU AI Act** codes: `EU-9` means Article 9 of Regulation (EU) 2024/1689.

**EU status as of 7 December 2026.** Regulation (EU) 2026/1744 amended the dates.
For systems that are high-risk under Annex III, the requirements in Articles 9 to
15 and the impact assessment in Article 27 apply from **2 December 2027**.
Article 50 (telling people they are dealing with AI, and marking generated
content) has applied since **2 August 2026**. Systems already in service may have
transitional rules (Article 111).

**What this lab simplifies.** `eu_tier` treats every Annex III use as high-risk;
Article 6(3) allows some exceptions (never for a system that profiles people).
Articles 9 to 15 are mainly the provider's job, while Article 27 falls on certain
deployers, public bodies among them. The lab's short list leaves out other duties,
such as the deployer duties in Article 26, so "no gaps on this list" does not mean
no obligations.

## We Do (guided)

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from register_data import REGISTER`).

**Step 1: meet the system.** Run `show_profile()`. It prints 4 features, 7 roles,
and each feature's EU tier: transparency, high, minimal, high. *Why this matters:*
one agent carries different obligations for different features.

**Step 2: meet the catalog.** Run `show_catalog()` (19 Govern, 18 Map, 22
Measure, 13 Manage, 72 in all), then try `normalize_ref("MS-2.10")` and
`normalize_ref("MP-5.1-001")` (an action ID from the generative AI profile).
`normalize_ref("MAP 6.1")` returns a tidy string, but `"MAP 6.1" in CATALOG` is
false: there is no such subcategory. *Why this matters:* an ID is a fact you can
check.

**Step 3: read the heat map.** Run `heat_map(REGISTER)`. It plots inherent
likelihood x impact for 11 entries and skips R-10, whose likelihood is the word
`high`. *Why this matters:* inherent scores rank attention, but they say nothing
about whether any control works.

**Step 4: see one rule implemented.** Run `check_scale(REGISTER[9])`. The message
is a code, then the detail:
`E_SCALE likelihood='high' must be an integer 1-5`. *Why this matters:* TODO 1
uses the same style.

**Step 5: ask a model (optional).** `show_proposals(propose_risks(llm,
"document_followup"))` prints unchecked proposals. The notebook already has
`llm`; in a shell, run `import labkit` and
`llm = labkit.connect(required=False)` first. Do the IDs exist? Could anyone
measure each mitigation?

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
28 tests reported as `ERROR` with `NotImplementedError: TODO n`, and two
`TestLive` tests skipped. The errors are your worklist.

## You Do (independent)

### Task

Implement TODO 1 to TODO 4 in `starter.py` without changing the signatures. Each
docstring lists the exact rules. One idea runs through all four: **the register
fails closed.** Anything missing, unknown, or out of date never counts as treated
or covered.

- **TODO 1, `validate_risk(risk, ...)`.** Return one message per problem, each
  starting with a code such as `E_REF`, and `[]` for a valid entry. It never
  raises, whatever it is given.
- **TODO 2, `mitigation_status(mitigation, readings, today)`.** Return
  `effective`, `failing`, `stale`, or `no_data`.
- **TODO 3, `assess_risk(risk, readings, ...)`.** Compute inherent and residual
  risk, counting only `effective` mitigations, and decide: `blocked`,
  `within_appetite`, `accepted_exception`, or `action_required`. An invalid entry
  is `invalid` and gets no score.
- **TODO 4, `crosswalk_coverage(risks, ...)`.** Report what the register covers,
  and what it does not. A target is *covered* only when a *backed* entry points
  at it: valid, within appetite or under a live exception, with at least one
  mitigation and every mitigation passing today. A target that entries cite
  without meeting that bar is still a gap (reported as *claimed*). A model's
  draft covers nothing.

Then run `register_report()` (the board report) and
`propose_and_triage(llm, "document_followup")`, which checks a model's proposals
with your validator and asks the model once to repair the failures. The code
renumbers the proposals and removes any "accepted by" claim: a model cannot sign
off a risk or borrow another control's readings. Without a model, pass the
hand-written samples: `propose_and_triage(None, "document_followup",
load_fixture_proposals())`, then `show_triage(...)` on the result.

### Hint Ladder

**Hint 1 (Gentle):** A register entry is a claim. Which parts can a machine check
(does the ID exist, could anyone measure this, did a recent reading meet target),
and which still need a human?

**Hint 2 (Moderate):**
- TODO 1: write one helper per rule, such as `_is_int_in(x, lo, hi)` that rejects
  `bool`, all adding to one `errors` list. Check a value's type before you use it
  as a dictionary key.
- TODO 2: filter, take the latest date with `max`, subtract dates and use
  `.days`, then `OPS[op]`.
- TODO 3: only `effective` mitigations reduce anything, and the hard limit comes
  before appetite.
- TODO 4: `ref.split()[0]` is the function and `ref.rsplit(".", 1)[0]` is the
  category key. Keep two sets for each target kind: mapped and covered.

**Hint 3 (Strong):**
- TODO 1: begin with `if not isinstance(risk, dict): return [...]`, then
  `errors = [f"E_MISSING {key}" for key in RISK_FIELDS if key not in risk]`, and
  guard each later rule with `if key in risk`.
- TODO 3: `authority = policy["acceptance_authority"].get(approver, 0)`. R-02's
  appeal reading is 47 days old against a 30-day review period.
- TODO 4: `row = crosswalk.get(ref, crosswalk.get(category_key, {}))`. An entry
  is backed when `result.decision in TREATED`, and
  `set(result.statuses.values()) == {"effective"}`, and `not is_draft(risk)`.

**Solution:** see `solution.py`. Try to get your own version passing first.

## Self-Check

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 34 tests` and `OK (skipped=2)`: all 32
      Layer 1 tests print `ok` (4 guided, 11 for TODO 1, 5 for TODO 2, 6 for
      TODO 3, 6 for TODO 4), with no edits to `test_lab.py`.
- [ ] `register_report()` prints `within_appetite` 3, `blocked` 1,
      `accepted_exception` 1, `action_required` 4; 3 invalid entries with 7
      problems; `missing_functions: GOVERN`; and, for the eligibility pre-screen,
      `nothing points at: EU-11, EU-12, EU-15`.
- [ ] Optional, with a model backend: both `TestLive` tests pass (at most 12 model
      calls). In at least 2 of 3 runs, at least 3 proposals survive your validator
      and pass an independent check. The lab is complete without this, because
      Layer 1 tests triage with scripted replies.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's board report and checks the sample proposals. Read them and
answer:

1. Which risk is `blocked`, and what evidence would clear it?
2. A finance lead says: "We hold a $2M reserve, so accept R-03." What do you say?
3. What should the board request before it approves the new feature?

<details>
<summary>Answers</summary>

1. R-02. Its appeal reading is 47 days old against a 30-day review period, so that
   control counts for nothing and the residual impact stays 5, with applicants
   affected. A fresh reading of 10 days or less gives a residual of 1 x 3 = 3,
   within the appetite of 4.
2. The reserve plays no part. R-03's residual is 12 against an appetite of 4,
   because its disparity check fails (0.74 against a target of at least 0.8). A
   better reading exists, but it is dated after the review date. An exception would
   mean changing the treatment to `accept`, with an approver whose authority
   reaches 12 (here only the AI Governance Board) and an expiry date.
3. Adopted, owned entries for `document_followup`: the model's drafts cover
   nothing, and wrongful closure (impact 5) stays blocked until a control that
   lowers its impact is measured working. Govern entries with passing controls:
   `GOVERN 2.1` would fill ISO A.3, and A.2 needs a Govern 1 subcategory such as
   `GOVERN 1.3`.
   For the eligibility pre-screen, documentation, logs, and robustness testing
   (EU-11, EU-12, EU-15), plus evidence for the entries that are still open.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the report your run printed: "Here is a risk register
summary for a fictional public-services AI agent. As a governance advisor, what
are the top three actions before launch, and who should own each?"

## Independent challenge (optional, no solution provided)

1. **Adopt the drafts.** Give the accepted `document_followup` proposals real
   owners and readings, remove their `source` field, and compare the feature's EU
   gaps with the eligibility pre-screen's.
2. **Evidence index.** Map each EU gap to a dated, owned document (model card,
   datasheet, impact assessment, or audit-trail extract) and flag stale ones.
3. **Generative AI risks.** Tag each risk with one of the 12 risk categories in
   NIST AI 600-1 and validate the tag.

## Key Points

- A framework ID can be checked, but a valid ID does not make a risk correct or
  complete. Domain experts decide that.
- A mitigation counts only when a recent reading shows it working.
- Appetite comes from governance, not the budget. Severe harm to applicants is
  never accepted, and exceptions need the right authority and an expiry date.
- A register with no Govern mapping is the "guardrails are enough" error in table
  form.
- Crosswalks show where work may count toward other obligations, and where
  nothing does. They do not prove conformity or safety. A gap can also be a
  missing citation: R-01 measures the chat's AI disclosure, yet cites nothing that
  maps to EU-50.
- A model's proposal is a draft. Code checks its form, and a person decides
  whether it is true.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate register entries | 9.8: NIST AI RMF functions and subcategory mapping | We Do, Steps 2 and 4; You Do, TODO 1 | `test_lab.py::TestTodo1Validate` (all 11) |
| Compute residual risk from readings | 9.8: likelihood x impact, treatments, measured controls; 9.8: continuous risk management | You Do, TODO 2 and TODO 3 | `test_lab.py::TestTodo2Status` (all 5); `TestTodo3Assess.test_todo3_residual_uses_only_effective` |
| Decide against appetite and authority | 9.8: risk tolerance beyond financial capacity | You Do, TODO 3 | `test_lab.py::TestTodo3Assess` (hard limit, authority and expiry, reserve ignored) |
| Crosswalk and report gaps | 9.8: integrating frameworks | We Do, Step 1; You Do, TODO 4 | `test_lab.py::TestTodo4Crosswalk` (all 6) |
| Triage model-proposed risks | 9.8: the framework is structure, not a risk catalog | We Do, Step 5; `propose_and_triage` | `TestTodo1Validate.test_todo1_triage_with_scripted_model`; `TestLive` (both) |

## Further reading

Checked on 7 December 2026.

- NIST AI 100-1, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*,
  <https://doi.org/10.6028/NIST.AI.100-1>.
- NIST AI RMF Playbook, <https://airc.nist.gov/airmf-resources/playbook/>.
- NIST AI 600-1, *Generative Artificial Intelligence Profile*,
  <https://doi.org/10.6028/NIST.AI.600-1>.
- AI RMF to ISO/IEC 42001 crosswalk,
  <https://airc.nist.gov/docs/NIST_AI_RMF_to_ISO_IEC_42001_Crosswalk.pdf>.
  It was contributed by Microsoft and built on the final draft of the standard.
  NIST lists it on <https://airc.nist.gov/airmf-resources/crosswalks/> without
  endorsing it.
- ISO/IEC 42001:2023 catalogue page, <https://www.iso.org/standard/81230.html>
  (the site refuses some automated link checkers).
- Regulation (EU) 2024/1689 (AI Act): Articles 6, 9 to 15, 27, 50, and Annex III,
  <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>.
- Regulation (EU) 2026/1744, which amends it,
  <https://eur-lex.europa.eu/eli/reg/2026/1744/oj>.
- Margaret Mitchell et al., "Model Cards for Model Reporting,"
  <https://arxiv.org/abs/1810.03993>.
- Timnit Gebru et al., "Datasheets for Datasets,"
  <https://arxiv.org/abs/1803.09010>.
