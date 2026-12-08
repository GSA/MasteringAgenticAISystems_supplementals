---
title: "Build a Subject-Rights Service for an Agent's Memory: Consent Gates, Access Export, and Verified Erasure"
chapter: "9.7"
knowledge_items:
  - "9.7: lawful basis and purpose recorded per data item; consent that is specific per purpose, given by affirmative action (pre-checked or implied consent is invalid), and withdrawable so related processing stops at once"
  - "9.7: data minimization through retention periods enforced by automated checks"
  - "9.7: data subject rights in practice: a copy of all personal data held, found across every system that stores it"
  - "9.7: right to erasure (Article 17) across distributed systems: delete, notify processors, put backups beyond use, retain data under a legal obligation with justification, and document the request"
  - "9.7: AI-specific erasure: derived data (summaries, search indexes) and data lineage tracking to identify what personal data influenced a generated artifact"
prerequisites:
  - "Chapter 9.7 read first (5.7 and 5.8 helpful, not required)"
  - "Comfortable reading Python dicts, loops, and dataclasses"
  - "A Google account for Colab (no API key needed), or Python 3.10+ locally; the model cells need one backend from labs/_kit/README.md"
learning_objectives:
  - "Gate each memory read on purpose, retention period, and the latest valid consent event, so withdrawn or invalid consent stops processing"
  - "Find every copy of one person's data across primary, derived, and incidental stores, and package it as an access export"
  - "Erase one person's data across an agent's stores: delete, redact mentions in other people's records, invalidate derived summaries, rebuild the index, keep legally required records with a reason, record which backups must be erased again if restored, and issue a receipt with no plaintext identifiers"
  - "Verify an erasure by re-running discovery, separating residues from documented exceptions and catching over-deletion, including after a model regenerates a summary"
estimated_lab_time: "60-75 minutes"
frameworks:
  - "labkit (repo-local, labs/_kit)"
  - "openai==2.30.0 (used inside labkit; pinned in labs/_kit/requirements.txt)"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 9.7: Subject-Rights Service for an Agent's Memory

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/9.7_subject_rights_service/lab.ipynb)

> **Not legal advice.** This lab teaches engineering patterns and simplifies the
> law on purpose. Every simplification is listed in
> [Legal simplifications](#legal-simplifications). Your privacy office and legal
> counsel decide real cases.

> **Synthetic data only.** Every person, company, processor, and record in this
> lab is made up. Do not paste real personal data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Check, each time the agent reads its memory, that the purpose matches, the
   retention period has not ended, and the latest consent is still valid.
2. Find every copy of one person's data, including copies the agent made and
   mentions in other people's records, and package them as an access export.
3. Erase one person across the agent's stores, keep what the law requires you to
   keep, say why, and issue a receipt that does not name the person.
4. Check the erasure by searching again, including after a model rewrites a
   summary.

## Scenario

You are on the privacy engineering team of *HarborPass*, a fictional
visitor-services company established in an EU member state. Its agent books
harbor tours and accessibility support, so the GDPR applies to it. The agent
remembers people in five places: episodes, profile facts, chat logs, a search
index, and weekly staff digests. The company also keeps a consent ledger, an
audit log, and backups.

A visitor, Mara Quinlan (fictional), asked on 16 November 2026 for a copy of
everything held about her (the reply is due by 16 December), and today, 20
November, she asks for erasure. "Today" in the lab is always that Friday. Miss
one copy and her details come back the next time the agent rewrites a digest.
Delete too much and the company loses an accounting record that, in this story,
national law requires it to keep.

The lab gives 20 December as the reply date for the erasure. That is a Sunday,
so the law would allow Monday the 21st; the lab keeps the earlier date.

**Order matters.** Her access request is still open. In real work, send her the
copy first, or confirm with her that she no longer wants it, before you erase: a
controller must not escape an access request by deleting the data (EDPB
Guidelines 01/2022, para. 39). The front door does not enforce this.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab, installs `requirements.txt`, and connects to Colab's built-in
model (`google.colab.ai`, free, no key). `labkit.doctor()` should report
`colab_ai`. The Colab machine is temporary, so download your `starter.py` when
you finish.

**Locally:** you need Python 3.10+. A model backend (a free `GEMINI_API_KEY`, or
Ollama; see `labs/_kit/README.md`) is needed only for the model cells and
Layer 2.

```bash
cd labs/9.7_subject_rights_service
pip install -r requirements.txt
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

You edit only `starter.py`. The other files are provided:

| File | What it holds |
|---|---|
| `harbor_data.py` | the made-up records, the register of purposes, `mentions()`, `redact()`, `subject_ref()`, `hold_reason()`, `retained_entry()`, `origin()`, `rebuild_index()` |
| `harbor_service.py` | the memory read, the access export, the weekly digest, the report |
| `intake.py` | the front door: identity check, request types, reply deadlines |

## We Do: what the first release got wrong

Run each step in the notebook, or in a Python shell started in the lab folder
(`from starter import *`, `from harbor_data import *`, and
`stores = make_stores()`). `python3 starter.py` prints all six steps.

**Step 1: read the record of processing.** Run `show_register()`,
`print(inventory(stores))`, and `print(dpia_screen())`. You see 6 purposes, each
with a lawful basis and a retention period; 8 episodes, 8 facts, 8 chat
messages, 2 digests, 16 index entries, 5 consent events, 3 audit entries, and 1
backup; and 2 signals that a data protection impact assessment is needed.
*Why this matters:* every rule you write reads this register. A record whose
purpose is not in it has no rule, so the code must stop rather than guess.

**Step 2: use data after consent was withdrawn.** Run
`print(recall(stores, "S-017", "marketing", NOW, naive_may_process))`. The first
release still allows `E08` and `F04`, although Mara withdrew marketing consent
on 15 November. *Why this matters:* a basis written down at collection is not a
consent check. The check has to run when the data is used.

**Step 3: erase by user ID, then search the text.** Make a second copy with
`copy_ = make_stores()`, run `naive_erase(copy_, MARA)`, then
`print(grep_stores(copy_, MARA.name))`. Six records still name her, and
`"F05" in copy_["facts"]` is `False`: the accounting record is gone.
*Why this matters:* deleting rows keyed by a user ID misses copies and deletes
too much, both at once.

**Step 4: search the stale index.** Run
`print(index_from(copy_).search("guide dog relief", 3))`. It returns
`chat:C03`, `ep:E05`, and `ep:E04`, all hers, and none of them names her.
*Why this matters:* a name search cannot find these. Only record keys and
lineage (a note of whose data went into a record) can.

**Step 5 (optional, 1 model call): let the agent rewrite a digest.** In a shell,
connect first (`import labkit; llm = labkit.connect(needs={"text"})`); the
notebook has already done it. Run
`record = regenerate_digest(llm, copy_, "2026-W45")`, then print
`record["text"]`, `mentions(record["text"], MARA)`, and
`record["source_subjects"]`. The digest job never takes episodes held under
consent (marketing, accessibility), but the model is told to keep whatever is
still accurate in last week's digest, so her details can come back that way.
Whether her name does depends on the model, but the lineage lists `S-017` either
way. Without a model this step prints `SKIP`. *Why this matters:* a summarizer that builds on its own
earlier output carries erased data forward.

**Step 6: try the front door.** Run
`import starter, harbor_service` and then
`harbor_service.front_door_demo(starter)`. A wrong code gets the same reply whether or not the address
is on file, and a request type the service does not handle goes to a person with
nothing changed. Codes and wrong tries are limited per person. *Why this matters:* a rights request is also a way to steal or
destroy someone else's data. When in doubt, the service discloses nothing and
changes nothing.

**Checkpoint:** `python3 test_lab.py` shows the 21 guided tests passing
(`TestGuided`, `TestGuidedMatching`, `TestGuidedFrontDoor`), 33 tests reported
as `ERROR` with `NotImplementedError: TODO n`, and 3 `TestLive` tests skipped
(`Ran 57 tests`). The errors are your worklist.

## You Do: four TODOs

### Task

Implement the four functions marked TODO in `starter.py`. Keep their names and
signatures: `test_lab.py` and `intake.py` call them.

**TODO 1, `may_process(record, purpose, stores, now, register=REGISTER)`.**
Return `(allowed, reason)`. Raise `ValueError` if `subject_id`, `purpose`, or
`at` is missing from the record. Otherwise return the first failure, in this
order:

1. `purpose` is not in `register`: `"unknown_purpose"`.
2. `record["purpose"]` is a different purpose: `"purpose_mismatch"`.
3. `now >= at + retention_days`: `"retention_expired"`.
4. Only if the purpose's basis is `consent`: take this person's events for this
   purpose with `at <= now`; the latest one (by `at`, then `id`) decides. No
   event: `"no_valid_consent"`. Action `withdraw`: `"consent_withdrawn"`. Any
   other action than `grant`, or a method not in `VALID_GRANT_METHODS`:
   `"no_valid_consent"`.

If nothing fails, return `(True, "ok")`.

**TODO 2, `find_subject_data(stores, subject)`.** Return a sorted list with one
`Hit(store, record_id, how)` per record that holds this person's data. `how` is
the strongest of these three reasons (`key`, then `identifier`, then
`lineage`):

- `key`: `subject_id` matches in episodes, facts, chat, consents, or
  `index_docs`; an audit entry's `subject_ref` matches; a backup lists the
  person in `subject_ids`.
- `identifier`: `mentions()` is true for the store's text field (see
  `TEXT_FIELDS`).
- `lineage`: the person is in a digest's `source_subjects`.

**TODO 3, `erase_subject(stores, subject, now, register=REGISTER)`.** Change
`stores` in place, in this order, and return a `Receipt`:

One rule runs through steps 1 to 3: a record that must not be touched stays
exactly as it is and is reported. `hold_reason(record, subject, register)` tells
you why (`legal_obligation: <purpose>` for a purpose with `legal_hold`, or
`needs_review: shared identifier` when someone else with the same name or contact
details may be meant) and returns `""` otherwise. It raises `KeyError` for a
purpose that is not in `register`; let it. Report such a record with
`retained.append(retained_entry(store, record_id, reason))`.

1. The person's own records in `PRIMARY_STORES` (episodes, facts, chat,
   consents): keep and report a held one. Otherwise delete it and collect the
   purpose's processors for `to_notify`.
2. Other people's episodes, facts, and chat that mention the person: keep and
   report a held one. Otherwise `redact()` the text and list the ID in
   `redacted`.
3. Audit log: if a note mentions the person and the entry is held, report it and
   leave it. Otherwise replace a matching `subject_ref` with `subject_ref(id)`,
   redact a note that mentions the person, and list changed IDs in
   `redacted["audit"]`.
4. Delete every digest with a lineage or identifier hit, add its `week` to
   `stores["regen_queue"]` (once), and list its ID in `invalidated`.
5. Call `rebuild_index(stores)`; record `index_docs_before` and
   `index_docs_after`.
6. If a backup lists the person, add the pseudonym to `stores["suppression"]`
   (once) and list the backups in `backups_beyond_use`.
7. `deleted` has all four primary-store keys; `redacted` only keys that have
   IDs; lists are sorted (`retained` by store, then ID);
   `completed_at = now.isoformat()`.

Running it a second time must delete nothing and must not raise.

**TODO 4, `verify_erasure(stores, subject, receipt, before)`.** `before` is the
`access_export()` taken before the erasure. Run your TODO 2 search again.

- The **held** records are the items in `before` with `legal_hold` or
  `needs_review` set.
- A hit is a documented **exception** if its record (use
  `origin(store, record_id)`, so an index entry counts as its source) is both in
  `receipt.retained` and held, or if it is a backup and `receipt.subject_ref` is
  in `stores["suppression"]`. Every other hit is a **residue**.
- `over_deleted`: `"store:record_id"` for each held record that your search no
  longer finds, because it was deleted or rewritten.
- `receipt_leaks`: the receipt, as JSON
  (`json.dumps(asdict(receipt), ensure_ascii=False)`), mentions the person or
  contains their subject ID.
- `passed`: no residues, nothing over-deleted, and no leak.

Return a `Verdict`. The receipt does not get to excuse itself: only a record
that really was held counts as kept.

Then run `report(llm)` (provided). It compares your gate with the first
release's, prints the export, runs your verifier on both erasures, and prints
your receipt.

### Hint Ladder

**Hint 1 (Gentle):** Where can a person's data live besides the rows keyed by
their ID? Think about what the agent *made* from those rows, and what other
people *said* about them.

**Hint 2 (Moderate):**

- TODO 1 is a chain of early returns.
- TODO 2 is three passes (keys, text fields, lineage) into one dictionary keyed
  by `(store, record_id)`.
- TODO 3 follows the seven steps in order. Loop over `list(store.items())` when
  you delete.
- TODO 4 reuses TODO 2: the access search *is* the verification search.

**Hint 3 (Strong):**

- TODO 1: `max(events, key=lambda e: (datetime.fromisoformat(e["at"]), e["id"]))`.
- TODO 2: `strength = {"key": 0, "identifier": 1, "lineage": 2}`, and your
  `add()` helper keeps the lower number.
- TODO 3: `if reason := hold_reason(record, subject, register):` before you
  delete or redact; collect processors in a set.
- TODO 4: build `held` from `before["items"]`; `kept` is the receipt's retained
  `(store, record_id)` pairs `& held`; `over_deleted` comes from `held` minus the
  pairs your search found.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline
python3 test_lab.py --live   # Layer 2: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 57 tests` and `OK (skipped=3)`, with
      no edits to `test_lab.py`.
- [ ] `report()` shows: your gate allows nothing for marketing; an access export
      of 31 items (27 key, 3 identifier, 1 lineage); the naive erasure `FAIL`
      with 18 residues and `facts:F05` wrongly deleted or changed; and your
      erasure `PASS`
      with 0 residues and 2 documented exceptions (`backups:BK-2026-11-15`,
      `facts:F05`).
- [ ] With a model backend, the three `TestLive` tests pass: after a proper
      erasure both digests rebuild with nothing of hers in them (3 of 3 runs)
      and stay useful (2 of 3), and a digest rebuilt from the old one is flagged
      (3 of 3). `labkit.report()` shows 20 calls or fewer. Without a backend
      they print `SKIP`, and the first two checks are enough.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The TODO 4 tests also need TODOs 2 and 3.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The last cells run the
reference solution's `report(llm)`. Read its tables and answer:

1. What did deleting by user ID miss?
2. How many of Mara's export items did the agent derive, or did someone else
   write?
3. Why are `F05` and the backup kept, and is the receipt safe to file?
4. After her 15 November withdrawal, may a newsletter use her home city?

<details>
<summary>Answers</summary>

1. 18 copies: 9 search-index entries, 3 consent events, 2 digests, 2 audit
   entries, 1 mention in another visitor's chat, and 1 backup. It also deleted
   one record it had to keep.
2. 12 of 31 (39%): 9 index entries and 2 digests the agent made, and 1 chat
   message another visitor wrote.
3. `F05` is an accounting record under a legal retention duty. The backup cannot
   be edited, so the receipt names it and the suppression list records whom to
   erase again if it is restored. Nothing in this lab runs that replay or limits
   access to the backup: those are controls to ask for. The receipt holds record
   IDs and a pseudonym only. It is still personal data, so protect it and give it its own retention
   period. Note what it does not say: the two audit entries were kept under the
   pseudonym, not erased.
4. No: the gate answers `consent_withdrawn`.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini: "Deleting one person by user ID left 18 of 31 copies in an agent's
index, digests, logs, consent ledger, and backup. What two controls should we
require before go-live?"

## Legal simplifications

This section is for a reviewer who wants to check the lab against the law.
Article numbers are from Regulation (EU) 2016/679 (GDPR) unless another source is
named. Each row says what the code does, then what it leaves out.

| # | What the lab does | What it simplifies | Article or source |
|---|---|---|---|
| 1 | Erasure deletes the consent events (`K01` to `K03`) with everything else. | A controller must be able to show that consent was given. Keeping that proof may be justified for a legal obligation or legal claims, for no longer than strictly necessary. **Decide this with counsel before reusing the code.** | 7(1), 5(2), 17(3)(b) and (e); EDPB Guidelines 05/2020, para. 107 |
| 2 | Every erasure request deletes everything not on legal hold. | Erasure applies only on listed grounds (no longer needed, consent withdrawn with no other basis, successful objection, unlawful processing, legal obligation to erase, data collected from a child for an online service). The lab tests none of them. | 17(1) |
| 3 | The only exception is `legal_hold`. | Freedom of expression, public health, archiving and research, and legal claims are not modeled. A legal obligation must come from Union or Member State law, and the same point (b) also covers a task in the public interest or the exercise of official authority, which the lab leaves out. | 17(3), 6(3) |
| 4 | A legal hold never ends, and an expired retention period blocks use but deletes nothing (`C07` and `C08` stay stored). | Data must not be kept longer than necessary. | 5(1)(e) |
| 5 | Withdrawing consent stops the gated memory read, and the digest job takes no consent-based episodes at all. Nothing already stored is deleted until someone asks: the search index and old digests still hold it, and an index search checks nothing. | Data with no other legal ground must be erased without undue delay. Withdrawal does not make earlier processing unlawful. | 7(3), 17(1)(b) |
| 6 | Any purpose other than the recorded one is refused. | The law has a compatibility test for further processing. | 5(1)(b), 6(4) |
| 7 | Only the memory read runs the full gate. The digest job leaves out consent-based episodes but checks neither retention nor purpose for the rest, and the index checks nothing. | Purpose limitation and lawfulness apply to every use, including derived data. A real digest job must go through the gate. | 5(1)(a) and (b), 6(1) |
| 8 | A switch turned on (`toggle_on`) counts as valid consent, including for accessibility data, which can reveal health. | Consent must be freely given, specific, informed, and unambiguous, and for health data explicit. The lab records no consent wording. | 4(11), 4(15), 7, 9(2)(a) |
| 9 | Chat logs, the index built from them, and the first release's digests hold health details under `legitimate_interests`. | Legitimate interests is not one of the conditions for processing special categories of data. A real design would not do this. | 9(1) and 9(2) |
| 10 | Audit entries are pseudonymised, not erased, and the verifier does not count them as left over. The export lists them separately. | Pseudonymised data is still personal data. Keeping it needs its own ground, and the person should be told. | 4(1), 4(5), Recital 26, 17, 12(4) |
| 11 | The receipt and the suppression list hold a pseudonym made with a salt that is in the code, with no end date. | Both are still personal data. Use a keyed hash with a protected key and set a retention period. | 4(5), Recital 26, 5(1)(e), 32 |
| 12 | A backup counts as handled once the receipt names it and the pseudonym is on the suppression list. Nothing restricts access to a backup, expires it, or replays the list after a restore, so the lab does not by itself put anything "beyond use". | The GDPR text has no backup exception. "Beyond use" is the UK regulator's guidance on the UK GDPR. | 17(1); ICO, "Right to erasure" |
| 13 | Processors are listed in `to_notify`; nothing is sent. `ModelHost` stands for the model provider: the real recipient is whichever backend you use (Colab, Gemini, or your own Ollama). Other recipients and published data are not modeled. | Each recipient must be told of an erasure unless that is impossible or disproportionate. | 19, 17(2), 28(3)(e) |
| 14 | The access export gives each record's purpose, basis, recipients, and retention date. | The reply must also give the categories of data, the person's rights, the right to complain, the source of data not collected from them, any automated decision-making, and transfer safeguards. The contents of backups are not exported. | 15(1) to (3) |
| 15 | An export withholds every record that belongs to someone else (such as chat `C05`) and every shared digest until a person reviews it; the review is not built, so as it stands she does not receive what others wrote about her. Erasure still redacts her details in another person's record automatically, without asking them. It leaves the record alone only under legal hold, or when someone else in the directory has a name, email, or phone that contains hers. | Both people's rights must be weighed case by case, and others' rights are no reason to refuse the whole copy. A person the directory does not know cannot be told apart, and replacing names does not hide everyone. | 15(4), 17; EDPB Guidelines 01/2022, paras. 168 to 174 |
| 16 | Every request needs a one-time code sent to the email on file, and that is the only identity check. Codes and wrong tries are limited to three each per hour (so someone who knows an address can lock its owner out for that hour), and two people may not share an address. | Extra identification may be asked for when there are reasonable doubts, and must be proportionate. The controller must help people use their rights. | 12(2) and 12(6), 11(2); EDPB Guidelines 01/2022, paras. 63 to 73 |
| 17 | The due date is one calendar month after the day the front door handles the request (UTC), with no roll past weekends or holidays and no pause while identity is checked. `extended_due` adds two months to that date. | The reply is due without undue delay and within one month of **receipt**, so a request that waited in a mailbox gets a date that is too late here. Extension by two further months needs a reason, told within the first month. Where the last day is a holiday or weekend, the period runs to the next working day, which the lab ignores (its date is then earlier). | 12(3); Regulation (EEC, Euratom) 1182/71, Art. 3; EDPB Guidelines 01/2022, paras. 157 to 161 |
| 18 | Only access and erasure run on their own. Everything else goes to a person. | Rectification, restriction, portability, and objection are not built. Portability covers only data the person provided, processed by automated means on consent or contract. | 16, 18, 20(1), 21 |
| 19 | The directory the front door uses to find a person (`SUBJECTS`), its queue, and its sent codes are outside the stores and are not erased. | They hold personal data too and need the same rules. | 4(1), 17 |
| 20 | Model replies cached in `.labkit_cache/`, and anything the model provider logs, are outside the stores. A cached digest can still name Mara after "erasure". | Copies held by you or your processors are in scope. Delete that folder when you finish. | 17(1), 19, 28 |
| 21 | Search matches the full name (also "Last, First" and with underscores), email (also with a `+tag`), phone (North American format), permit number, and subject ID. **Missed:** phrases such as `C06` ("you are both on the tour"), a first name or surname alone, initials, middle names, nicknames, misspellings, look-alike letters from other alphabets, prefixed mailboxes (`contact-mquinlan@`), spelled-out addresses ("mquinlan at example.org"), other phone formats, a permit typed without its hyphen. **Wrongly matched, and so redacted:** a longer name or a namesake the directory does not know ("Mara Quinlan Okafor"), and a list such as "Tom Quinlan, Mara Jones". **The verifier uses the same search, so it shares every one of these:** `PASS` means the search finds nothing more, not that nothing is left. | Personal data is anything about an identifiable person, by any means reasonably likely to be used. | 4(1), Recital 26 |
| 22 | The register has a basis, retention period, legal hold, processors, and a special-category flag. The periods are invented. | A real record of processing needs more, including categories of data and people, transfers, and security measures. | 30(1) |
| 23 | HarborPass is a private company, and `dpia_screen()` only lists signals. | A public authority cannot rely on legitimate interests for its tasks, and consent to an authority is often not freely given. An impact assessment is required when processing is likely to result in a high risk; the EU working party's rule of thumb is that meeting two of its criteria usually means that. | 6(1) last subparagraph, Recital 43, 35(1) and (3); WP248 rev.01 |
| 24 | The front door runs an erasure even while the same person's access request is open. | A controller must not escape an access request by erasing. Answer access first, or confirm that the person no longer wants the copy. | 15, 12(3); EDPB Guidelines 01/2022, para. 39 |

## Independent challenge (optional, no solution provided)

1. **Retention sweep.** Delete every record whose retention has ended (start
   with `C07` and `C08`) and remove its derived copies too.
2. **Correction.** Change the phone number in `F02` everywhere it was copied.
3. **Restore drill.** Rebuild the stores as the backup `BK-2026-11-15` would,
   write the replay of the suppression list (the lab has none), and verify.
4. **No lineage.** Flag "visitor from Ghent" plus "guide dog" as Mara without
   using lineage or keys, and count the false positives.
5. **Gate the digest job.** It already leaves out consent-based episodes. Make
   `build_digest_prompt` also skip records whose retention has ended, and see
   what the digest loses.
6. **Impact assessment note.** Write a short risk table for the two signals, then
   add what would change if these chat logs were used to fine-tune a model.

## Key Points

- Consent is checked per purpose at the moment of use. A withdrawal stops use
  only where that check runs; copies made earlier (the index, an old digest) and
  jobs that skip the check need their own handling.
- Access and erasure share one search: a store that access misses, erasure
  misses too.
- Derived data is personal data. Keys and lineage find copies that carry no
  name; name matching does not.
- Erasure keeps legally required records unchanged and says why, hands records
  that may be about someone else to a person, notes which backups still hold a
  copy, and documents what happened without naming the person. The pseudonym in
  the receipt and suppression list is still personal data.
- A passing verifier means its search finds nothing more. It cannot see what the
  search cannot match.
- Verify again after anything is regenerated: stale derived context brings
  erased data back.
- A rights request is an attack surface: unconfirmed identity means nothing is
  disclosed or changed.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Gate reads on purpose, retention, and consent | 9.7: lawful basis and purpose per item, valid and withdrawable consent; 9.7: retention periods | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1MayProcess` (all 6) |
| Find every copy and build an access export | 9.7: data subject rights, a copy of all data | We Do, Steps 3 and 4; You Do, TODO 2 | `test_lab.py::TestTodo2Find` (all 5); `TestTodo2Export` (all 4) |
| Erase across stores and issue a receipt | 9.7: right to erasure across distributed systems; 9.7: derived data and lineage | You Do, TODO 3 | `test_lab.py::TestTodo3Erase` (all 8) |
| Verify erasure, including after regeneration | 9.7: derived data and lineage; 9.7: right to erasure | We Do, Step 5; You Do, TODO 4 | `test_lab.py::TestTodo4Verify` (all 5); `TestTodo4Service` (all 5); `TestLive` (all 3) |

## Further reading

- [Regulation (EU) 2016/679 (GDPR), official text](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679):
  Articles 4 to 7, 9, 12, 15 to 21, 30, and 35.
- [Regulation (EEC, Euratom) No 1182/71](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:31971R1182),
  Article 3: how periods in months are counted.
- [EDPB Guidelines 05/2020 on consent](https://www.edpb.europa.eu/system/files/documents/files/file1/edpb_guidelines_202005_consent_en.pdf).
- [EDPB Guidelines 01/2022 on the right of access, version 2.0](https://www.edpb.europa.eu/system/files/2023-04/edpb_guidelines_202201_data_subject_rights_access_v2_en.pdf).
- [Guidelines on Data Protection Impact Assessment (WP248 rev.01)](https://ec.europa.eu/newsroom/article29/items/611236/en).
- [ICO: Right to erasure](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/individual-rights/individual-rights/right-to-erasure/)
  (UK GDPR guidance, including backups; the page says it is under review).
