# Where `crosswalk.json` comes from, and what it is not

Checked on 2026-12-07. Re-check before relying on any of it.

**This is a teaching map made for this lab.** It is a judgement about which
framework items a piece of risk work may contribute to. It is not an official
equivalence between the frameworks, it does not show that anything conforms or
complies, and it is not legal advice.

## NIST AI RMF 1.0 (the keys)

- The 72 subcategory IDs and the 19 / 18 / 22 / 13 split per function match
  Tables 1 to 4 of NIST AI 100-1 and the AI RMF Playbook.
- The short labels in `register_data.py` are this lab's paraphrases, not NIST
  text.
- NIST says AI RMF 1.0 is being revised. Check the IDs again when a revision is
  published.

## ISO/IEC 42001:2023 (the `iso` column)

- Clause numbers and titles were checked against the table of contents in a
  public preview of the standard.
- The preview stops before Annex A. The nine area titles (A.2 to A.10) in
  `register_data.py` come from public secondary summaries and have **not** been
  checked against the licensed text. No control numbers or control wording are
  used here.
- NIST's AI Resource Center lists a crosswalk from the AI RMF to ISO/IEC 42001.
  It was **contributed by Microsoft**, it maps to the final draft (FDIS) of the
  standard, and NIST says that listing it does not imply endorsement. It points
  to Annex B guidance items; B.n was read here as area A.n.

These targets in `crosswalk.json` do **not** appear in that listed crosswalk for
the same category or subcategory. They are this lab's own judgement:

| Key | Targets not in the listed crosswalk |
|---|---|
| GOVERN 5 | ISO 4.2 |
| MAP 1 | ISO 6.1.2 |
| MAP 3 | ISO 6.1.4, ISO A.9 |
| MAP 5 | ISO 6.1.4 |
| MEASURE 1 | ISO 9.1 |
| MEASURE 3 | ISO 9.1 |
| MANAGE 1 | ISO 8.3 |
| MANAGE 2 | ISO 8.1 |
| MANAGE 4 | ISO 10.2 |
| MEASURE 2.8 | ISO A.8 |
| MEASURE 2.11 | ISO A.7 |
| MAP 3.5 | ISO A.9 |

They were kept because each is a defensible reading for teaching. The listed
crosswalk also names many targets that this short map leaves out.

## EU AI Act (the `eu` column)

- There is **no official mapping** from the AI RMF to the final Act that this lab
  relies on. The whole column is the lab's judgement.
- Article titles were checked against Regulation (EU) 2024/1689 as published.
- Application dates follow the amending Regulation (EU) 2026/1744 (published
  24 July 2026): Chapter III, Sections 1 to 3 (which include Articles 9 to 15
  and 27) apply from 2 December 2027 to systems that are high-risk under Annex
  III. Article 50 has applied since 2 August 2026. Systems already in service
  before a date may have transitional rules (Article 111).
- The list is a small part of the Act. It leaves out, among others, the
  deployer duties in Article 26, quality management (Article 17), conformity
  assessment (Article 43) and registration (Article 49).

## A category row is a coarse fallback

A subcategory without its own row inherits its category's row. That can point
at more than the work really touches (for example, any `MEASURE 2.x` without an
override points at data governance). A subcategory row replaces the category
row; the two are never merged.
