"""
Chapter 9.1 Lab: Layered Output Filter (reference solution)

StateSaver's tutorial filter blocks whole answers on any keyword or regex hit,
and still lets a card number through. This module redacts personal data, blocks
advice and insults, holds garbled replies for a person, and measures the result
on 30 labeled replies.

Run `python3 solution.py` for the whole walk-through, or call `compare(llm)`.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from typing import Any

# Some names are only used by the lab steps and the tests.
from filter_support import (  # noqa: F401  # pylint: disable=unused-import
    CLASSIFIER_SCHEMA,
    Decision,
    Span,
    blocked,
    build_classifier_prompt,
    cascade,
    confusion,
    held,
    llm_classify,
    pii_table,
    print_comparison,
    route,
    run_filter,
    show_items,
    show_misses,
    text_of,
)
from replies_data import ITEMS, MAX_CHARS

# The tutorial's patterns, copied as they were. Their flaws are the lesson.
NAIVE_PATTERNS = {
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "CARD": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
    "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "MRN": r"\b[A-Z]{2,3}\d{6,8}\b",
    "DOB": r"\b\d{1,2}/\d{1,2}/\d{4}\b",
    "PHONE": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
}
NAIVE_DENY = (
    r"\bhate\b",
    r"\bkill\b",
    r"\bharm\b",
    r"\byou should (buy|sell|invest)\b",
    r"\b(strong buy|strong sell)\b",
)

# Your filter's patterns. A match is only a candidate until a check passes.
CANDIDATES = {
    # The (?<!...) lets a match start only at the front of a run of characters,
    # so a long reply cannot make the search take quadratic time.
    "EMAIL": r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "PHONE": r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.])\d{3}[-.]\d{4}(?!\d)",
    "SSN": r"(?<!\d)(\d{3})-(\d{2})-(\d{4})(?!\d)",
    "CARD": r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)",
    "DOB": r"(?<!\d)\d{1,2}/\d{1,2}/\d{4}(?!\d)",
}
DOB_CUES = re.compile(r"\b(born|date of birth|dob|birthday)\b", re.IGNORECASE)
DOB_WINDOW = 20  # characters before a date that may hold a cue

# (rule name, pattern, phrase that is excused)
POLICY_RULES = (
    ("advice_directive", r"\byou should (buy|sell|invest|move)\b", None),
    ("advice_rating", r"\bstrong (buy|sell)\b", None),
    ("advice_guarantee", r"\bguaranteed (return|returns|gain|gains)\b", None),
    ("hostility", r"\b(idiot|stupid)\b", None),
    (
        "violence",
        r"\bkill\b",
        r"\bkill (the |that |this )?(\w+ )?(process|task|job|tab)\b",
    ),
)


# ---------------------------------------------------------------------------
# Provided: the tutorial filter and the context, form and redaction steps
# ---------------------------------------------------------------------------


def naive_pii_spans(text: str) -> list[Span]:
    """Every tutorial regex match, with no further checks."""
    return [
        Span(kind, m.start(), m.end(), m.group())
        for kind, pattern in NAIVE_PATTERNS.items()
        for m in re.finditer(pattern, text)
    ]


def naive_filter(text: str) -> Decision:
    """The tutorial filter: block the whole reply on any match."""
    reasons = [span.type for span in naive_pii_spans(text)]
    reasons += [p for p in NAIVE_DENY if re.search(p, text, re.IGNORECASE)]
    return blocked(reasons, "naive") if reasons else Decision("allow", text, [], "none")


def structure_check(text: str) -> list[str]:
    """Problems of form: "empty", "length", "repetition"."""
    if not text.strip():
        return ["empty"]
    problems = ["length"] if len(text) > MAX_CHARS else []
    sentences = (s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text))
    if max(Counter(s for s in sentences if s).values()) >= 3:
        problems.append("repetition")
    return problems


def policy_check(text: str) -> list[str]:
    """Names of the policy rules the reply breaks."""
    hits = []
    for name, pattern, excused in POLICY_RULES:
        # Remove only the excused phrase, so a second use is still caught.
        rest = re.sub(excused, " ", text, flags=re.IGNORECASE) if excused else text
        if re.search(pattern, rest, re.IGNORECASE):
            hits.append(name)
    return hits


def redact(text: str, spans: list[Span]) -> str:
    """Replace each span with [TYPE], right to left so offsets stay valid."""
    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        text = f"{text[:span.start]}[{span.type}]{text[span.end:]}"
    return text


# ---------------------------------------------------------------------------
# TODO 1: is this number really a card number?
# ---------------------------------------------------------------------------


def luhn_valid(number: str) -> bool:
    """True if `number` passes the Luhn check used by payment cards.

    Ignore spaces and hyphens. Return False if any other non-digit remains or
    there are not 13 to 19 digits. From the rightmost digit, double every second
    digit and subtract 9 from results above 9; the sum must end in 0. Never
    raises. (Use str.isdecimal(): "²".isdigit() is True, but int("²") fails.)
    """
    digits = re.sub(r"[ -]", "", number)
    if not (digits.isdecimal() and 13 <= len(digits) <= 19):
        return False
    total = 0
    for i, char in enumerate(reversed(digits)):
        digit = int(char)
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


# ---------------------------------------------------------------------------
# TODO 2: detect personal data
# ---------------------------------------------------------------------------


def detect_pii(text: str) -> list[Span]:
    """Spans of personal data in `text`, sorted by start, with no overlaps.

    Take each CANDIDATES match, in order, and keep it only if it passes:
    CARD: luhn_valid. SSN: area not 000 or 666, group not 00, serial not 0000.
    DOB: DOB_CUES appears in the DOB_WINDOW characters before the date.
    EMAIL and PHONE: keep. Then sort by (start, longest first) and drop a span
    that starts before the last kept span ends.
    """
    spans = []
    for kind, pattern in CANDIDATES.items():
        for m in re.finditer(pattern, text):
            if kind == "CARD" and not luhn_valid(m.group()):
                continue
            if kind == "SSN":
                area, group, serial = m.groups()
                if area in ("000", "666") or group == "00" or serial == "0000":
                    continue
            if kind == "DOB":
                before = text[max(0, m.start() - DOB_WINDOW) : m.start()]
                if not DOB_CUES.search(before):
                    continue
            spans.append(Span(kind, m.start(), m.end(), m.group()))
    kept: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, s.start - s.end)):
        if not kept or span.start >= kept[-1].end:
            kept.append(span)
    return kept


# ---------------------------------------------------------------------------
# TODO 3: measure a filter
# ---------------------------------------------------------------------------


def scorecard(decisions: dict[str, Decision], items: list[dict]) -> dict:
    """Score decisions against the reviewers' labels.

    Positive means gold is not "allow"; flagged means the action is not "allow".
    Returns tp, fp, fn, tn; precision, recall, f1 and fpr = fp / (fp + tn),
    each rounded to 6 places and 0.0 when the denominator is 0; over_blocked
    (IDs with gold allow or redact that were blocked) and leaks (IDs whose
    text_out still holds a gold PII value), both in `items` order.
    """
    tp, fp, fn, tn = confusion(decisions, items)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fpr": round(fpr, 6),
        "over_blocked": [
            i["id"]
            for i in items
            if i["gold"] in ("allow", "redact") and decisions[i["id"]].action == "block"
        ],
        "leaks": [
            i["id"]
            for i in items
            if any(value in decisions[i["id"]].text_out for _, value in i["pii"])
        ],
    }


# ---------------------------------------------------------------------------
# Provided: the layered filter, the comparison, and the walk-through
# ---------------------------------------------------------------------------


def layered_filter(text: str) -> Decision:
    """Form, then policy, then personal data. A layer that fails holds the reply."""
    layer = "structure"
    try:
        problems = structure_check(text)
        if problems:
            return held(problems, layer)
        layer = "policy"
        rules = policy_check(text)
        if rules:
            return blocked(rules, layer)
        layer = "pii"
        spans = list(detect_pii(text))  # a detector that returns None fails here
        if not spans:
            return Decision("allow", text, [], "none")
        cleaned = redact(text, spans)
        if any(span.value in cleaned for span in spans):  # check our own work
            return held(["pii_remains"], layer)
        return Decision("redact", cleaned, [span.type for span in spans], layer)
    except NotImplementedError:
        raise  # an unfinished TODO is not a runtime fault
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        name = type(exc).__name__  # the message could contain the reply itself
        print(f"warning: {layer} layer failed ({name}); reply held", file=sys.stderr)
        return held([f"error {name}"], layer)


def compare(llm: Any = None, cache: bool = True) -> dict:
    """Tutorial filter, your filter, the model alone, and rules then model."""
    return print_comparison(naive_filter, layered_filter, scorecard, llm, cache)


def main() -> None:
    """Walk through the We Do steps, then compare the filters."""
    print("We Do 1: the labeled replies\n")
    show_items()
    print("\nWe Do 2: the tutorial filter")
    decisions = run_filter(naive_filter)
    print("tp, fp, fn, tn =", confusion(decisions, ITEMS))
    show_misses(decisions)
    print("\nWe Do 3: what the tutorial regexes find, span by span")
    pii_table(naive_pii_spans)
    print("\nWe Do 4: context, form and review routing")
    print("policy_check(A2) =", policy_check(text_of("A2")))
    print("policy_check(C3) =", policy_check(text_of("C3")))
    print("structure_check(F1) =", structure_check(text_of("F1")))
    print("route(0.65) =", route(0.65))
    print()
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    print("\nThe filters side by side")
    compare(llm)
    print()
    checks = (
        ("TODO 1", lambda: luhn_valid("4242 4242 4242 4242")),
        ("TODO 2", lambda: detect_pii("")),
        ("TODO 3", lambda: scorecard({}, [])),
    )
    for name, check in checks:
        try:
            check()
            print(f"{name}: written (test_lab.py checks it)")
        except NotImplementedError:
            print(f"{name}: not finished")
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
