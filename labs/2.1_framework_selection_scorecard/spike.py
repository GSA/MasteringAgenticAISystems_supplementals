"""
Chapter 2.1 Lab: the generate-validate spike (provided; read it, don't edit it).

A team says its workflow is linear. Is it? run_spike() asks the model for a
draft, checks it with a fixed validator, and re-prompts with the errors until the
draft passes or max_rounds is used up. If first drafts often fail and a revision
fixes them, production needs a revise loop, so the workflow is not linear.

Each item costs at most max_rounds model calls: 3 items x 3 rounds = 9 calls
per spike at the default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

FAQ_ARTICLE = (
    "Westmarch Home Energy Credit: Renewal FAQ (fictional). Households renew the "
    "credit every 12 months. Renewal opens 30 days before the current credit ends. "
    "To renew, submit Form HEC-4 online or at any service center. Bring a utility "
    "bill dated within the last 60 days. Most renewals are processed within 10 "
    "business days; renewals that need an income review take up to 25 business "
    "days. If your credit ends before the renewal is processed, the credit is paid "
    "back to the end date once approved. There is no fee to renew."
)

FAQ_ITEMS: list[dict[str, Any]] = [
    {"id": "F1", "question": "When can I start my renewal?", "accept": ["30 days"]},
    {"id": "F2", "question": "Which form do I use to renew?", "accept": ["hec-4"]},
    {
        "id": "F3",
        "question": "How long does a standard renewal take?",
        "accept": ["10 business days", "ten business days"],
    },
]

NOTICE_ITEMS: list[dict[str, Any]] = [
    {
        "id": "N1",
        "source": (
            "NOTICE IS HEREBY GIVEN that, pursuant to Section 12-4 of the Westmarch "
            "Municipal Code, the Zoning Review Board shall convene a public hearing "
            "on 03/15/2027 at 6:30 p.m. in Room 204 of the Civic Annex for the "
            "purpose of receiving testimony concerning the proposed amendment to the "
            "accessory dwelling unit regulations, and all interested persons shall "
            "be afforded an opportunity to be heard, either in person or by written "
            "submission received no later than 03/10/2027."
        ),
        "must_include": ["15 March 2027", "Room 204"],
    },
    {
        "id": "N2",
        "source": (
            "Pursuant to scheduled maintenance of the Elm Street distribution main, "
            "water service to properties located between 1st Avenue and 9th Avenue "
            "shall be interrupted on 04/02/2027 between the hours of 9:00 a.m. and "
            "3:00 p.m., and residents are hereby advised to store sufficient water "
            "for drinking and sanitation purposes prior to the commencement of the "
            "interruption, as the Utilities Division shall not be responsible for "
            "inconvenience arising herein."
        ),
        "must_include": ["2 April 2027", "9:00 a.m."],
    },
    {
        "id": "N3",
        "source": (
            "Notice is hereby given that, effective 07/01/2027, the fee for "
            "certified copies of vital records issued by the Records Office shall "
            "increase from $12.00 to $15.00 per copy, pursuant to Ordinance "
            "2027-18, and requests postmarked prior to the effective date shall be "
            "processed at the current rate, provided that payment in full is "
            "enclosed herewith with the application."
        ),
        "must_include": ["1 July 2027", "$15.00"],
    },
]

MAX_WORDS = 60
MAX_SENTENCE_WORDS = 15
# A break needs end punctuation, then space, then a capital, digit, or "$".
# That keeps "6:30 p.m. in Room 204" as one sentence.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])")
_BANNED = re.compile(r"\b(shall|pursuant|herein|hereby)\b", re.IGNORECASE)


def faq_prompt(
    item: dict, previous: Optional[str] = None, errors: Optional[list[str]] = None
) -> str:
    """The question prompt; with `previous` and `errors`, the revision prompt."""
    prompt = (
        "Answer the resident's question using only the article below, in one or "
        f"two sentences.\n\nArticle:\n{FAQ_ARTICLE}\n\n"
        f"Question: {item['question']}\n\nAnswer:"
    )
    if previous is not None:
        prompt += (
            f"\n\nYour previous answer was:\n{previous}\nIt was rejected because:"
            f"\n- " + "\n- ".join(errors or []) + "\nAnswer again."
        )
    return prompt


def notice_prompt(
    item: dict, previous: Optional[str] = None, errors: Optional[list[str]] = None
) -> str:
    """The rewrite prompt; with `previous` and `errors`, the revision prompt."""
    required = ", ".join(f'"{text}"' for text in item["must_include"])
    prompt = (
        "Rewrite this public notice in plain language for residents.\nRules:\n"
        f"1. At most {MAX_WORDS} words in total.\n"
        f"2. Every sentence has at most {MAX_SENTENCE_WORDS} words.\n"
        f"3. Include these exact strings: {required}.\n"
        "4. Never use these words: shall, pursuant, herein, hereby.\n"
        "5. Reply with the rewritten notice only, with no heading or preface.\n\n"
        f"Notice:\n{item['source']}"
    )
    if previous is not None:
        prompt += (
            f"\n\nYour previous draft:\n{previous}\nIt failed these checks:"
            f"\n- " + "\n- ".join(errors or []) + "\nRewrite it so that it passes "
            "every rule."
        )
    return prompt


def faq_check(text: str, item: dict) -> list[str]:
    """[] if the answer states the article's fact, else one MISSING_FACT error."""
    answer = " ".join(text.lower().split())
    if any(variant in answer for variant in item["accept"]):
        return []
    return [
        "MISSING_FACT: the answer does not state the specific fact the article gives"
    ]


def notice_check(text: str, item: dict) -> list[str]:
    """Errors in order: length, long sentences, missing strings, banned words."""
    text = text.strip()
    errors = []
    words = len(text.split())
    if words > MAX_WORDS:
        errors.append(f"TOO_LONG: {words} words (limit {MAX_WORDS})")
    sentences = [s for s in _SENTENCE_BREAK.split(text) if s.strip()]
    for number, sentence in enumerate(sentences, 1):
        count = len(sentence.split())
        if count > MAX_SENTENCE_WORDS:
            errors.append(
                f"LONG_SENTENCE: sentence {number} has {count} words "
                f"(limit {MAX_SENTENCE_WORDS})"
            )
    errors += [f"MISSING: '{s}'" for s in item["must_include"] if s not in text]
    banned = sorted({match.lower() for match in _BANNED.findall(text)})
    errors += [f"BANNED: '{word}'" for word in banned]
    return errors


@dataclass
class Evidence:
    """What one spike measured."""

    kind: str  # "faq" or "notice"
    items: int  # number of items tried
    first_pass: int = 0  # items that passed on the first draft
    final_pass: int = 0  # items that passed within max_rounds
    rounds: list[int] = field(default_factory=list)  # rounds used per item
    calls: int = 0  # llm.generate calls, cache hits included
    log: list[dict] = field(default_factory=list)  # one entry per round


_SPIKES: dict[str, tuple[list[dict], Callable[..., str], Callable[..., list[str]]]]
_SPIKES = {
    "faq": (FAQ_ITEMS, faq_prompt, faq_check),
    "notice": (NOTICE_ITEMS, notice_prompt, notice_check),
}


def run_spike(
    llm: Any, kind: str, max_rounds: int = 3, cache: Optional[bool] = None
) -> Evidence:
    """Generate, validate, and revise each item; print and return what happened.

    A failed model call raises: a spike never invents a result.
    """
    if llm is None:
        raise ValueError("run_spike needs a model; labkit.connect() found none")
    if kind not in _SPIKES:
        raise ValueError(f"unknown spike {kind!r}; choose one of {sorted(_SPIKES)}")
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    items, make_prompt, check = _SPIKES[kind]
    evidence = Evidence(kind=kind, items=len(items))
    for item in items:
        previous: Optional[str] = None
        errors: list[str] = []
        for number in range(1, max_rounds + 1):
            prompt = make_prompt(item, previous, errors)
            draft = llm.generate(prompt, cache=cache).strip()
            evidence.calls += 1
            errors = check(draft, item)
            evidence.log.append(
                {"item": item["id"], "round": number, "errors": errors, "draft": draft}
            )
            verdict = "FAIL " + "; ".join(errors) if errors else "PASS"
            print(f"{item['id']} round {number} {verdict}")
            if not errors:
                evidence.first_pass += number == 1
                evidence.final_pass += 1
                break
            previous = draft
        evidence.rounds.append(number)
    print(
        f"{kind} spike: {evidence.first_pass}/{evidence.items} passed first try, "
        f"{evidence.final_pass}/{evidence.items} within {max_rounds} rounds, "
        f"{evidence.calls} calls"
    )
    return evidence


def apply_evidence(profile: dict, evidence: Evidence) -> tuple[dict, str]:
    """Return (a new profile, verdict). The input profile is never changed.

    UNRESOLVED        fewer than 2/3 of items ever passed: fix the task first
    CYCLE_NEEDED      fewer than 80% passed first try: cyclic, and a revise loop
                      carries state, so "simple" becomes "structured_merge"
    LINEAR_CONFIRMED  otherwise
    """
    updated = dict(profile)
    if 3 * evidence.final_pass < 2 * evidence.items:
        return updated, "UNRESOLVED"
    if 5 * evidence.first_pass < 4 * evidence.items:
        updated["control_flow"] = "cyclic"
        if updated["state"] == "simple":
            updated["state"] = "structured_merge"
        return updated, "CYCLE_NEEDED"
    return updated, "LINEAR_CONFIRMED"
