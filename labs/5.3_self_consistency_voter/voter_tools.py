"""
Chapter 5.3 Lab: provided code shared by starter.py and solution.py. Not a TODO.

Result types, the We Do helpers, and the report. The report takes the module with
your four functions (`voter`) so that it measures your code, not the solution's.
Call these through starter.py (`starter.report(bank)`, `starter.sc_cost(5)`, ...).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import sample_bank
from sample_bank import Bank, Sample

ANSWER_LINE = re.compile(r"^\s*(?:final\s+)?answer\s*:(.*)$", re.IGNORECASE)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
DECISIONS = ("ANSWER", "ANSWER_WITH_REVIEW", "ESCALATE")


@dataclass
class VoteResult:
    """Outcome of one vote. `share` is the winner's part of the valid tally."""

    answer: str | None
    share: float
    tie: bool
    n_valid: int
    n_abstain: int
    tally: dict[str, float] = field(default_factory=dict)


@dataclass
class AdaptiveResult:
    """Outcome of adaptive sampling. `used` counts draws, abstentions included."""

    answer: str | None
    used: int
    reason: str  # "unanimous_start", "decided" or "budget"
    result: VoteResult


class SamplesExhausted(RuntimeError):
    """A from_list() draw was called more times than it has values."""


def from_list(values: list[str | None]) -> Callable[[], str | None]:
    """A draw() that hands out recorded answers one at a time."""
    remaining = iter(list(values))

    def draw() -> str | None:
        try:
            return next(remaining)
        except StopIteration:
            raise SamplesExhausted(f"only {len(values)} samples recorded") from None

    return draw


def _answer_lines(text: str) -> list[tuple[str, str]]:
    """Each answer line as (the line as written, the text after its colon)."""
    found = []
    for line in text.splitlines():
        match = ANSWER_LINE.match(line.replace("*", "").replace("_", ""))
        if match:
            found.append((line, match.group(1).strip()))
    return found


def raw_answer(text: str) -> str | None:
    """The text after the colon on the LAST answer line, not normalized."""
    found = _answer_lines(text)
    return found[-1][1] if found else None


def last_number(text: str) -> str | None:
    """The tempting shortcut: the last number anywhere in the chain."""
    found = NUMBER.findall(text)
    if not found:
        return None
    token = found[-1].replace(",", "")
    return token.rstrip("0").rstrip(".") if "." in token else token


def last_number_failures(bank: Bank) -> tuple[list[tuple[str, int]], int]:
    """Where the shortcut misses a number answer: ([(qid, sample)], chains tried)."""
    failures: list[tuple[str, int]] = []
    total = 0
    for q in bank.questions:
        for i, sample in enumerate(bank.samples[q.qid]):
            if q.kind != "number" or sample.value is None:
                continue
            total += 1
            if last_number(sample.text) != sample.value:
                failures.append((q.qid, i))
    print(f"last-number shortcut: wrong on {len(failures)} of {total} number chains")
    if failures:
        qid, i = ("Q02", 0) if ("Q02", 0) in failures else failures[0]
        text = bank.samples[qid][i].text
        print(f'{qid} sample {i} ends "{text.splitlines()[-1]}" -> {last_number(text)}')
    return failures, total


def sc_cost(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    k: int,
    in_tokens: int = 750,
    out_tokens: int = 130,
    price_in: float = 0.003,
    price_out: float = 0.015,
    input_once: bool = True,
) -> float:
    """Dollars per question for k samples (prices per 1,000 tokens)."""
    paid_inputs = 1 if input_once else k
    return (in_tokens * paid_inputs * price_in + k * out_tokens * price_out) / 1000


def show_question(bank: Bank, qid: str) -> None:
    """Print each chain's answer line, then how the unnormalized values tally."""
    q = next(item for item in bank.questions if item.qid == qid)
    print(f"{qid}: {q.type} {q.kind} question")
    tally: Counter[str] = Counter()
    for i, sample in enumerate(bank.samples[qid]):
        found = _answer_lines(sample.text)
        print(f"  sample {i}: {found[-1][0] if found else '(no answer line)'}")
        if found:
            tally[found[-1][1]] += 1
    counts = ", ".join(f"'{value}' x{n}" for value, n in tally.most_common())
    print(f"raw_answer tally: {counts}")


# --- Evaluation and report ---------------------------------------------------

Picker = Callable[[str, "list[Sample]"], "tuple[str | None, int]"]


def policies(voter: Any) -> dict[str, Picker]:
    """Each policy maps (kind, ten samples) to (answer, samples paid for)."""

    def fixed(k: int, weighted: bool = False) -> Picker:
        def pick(kind: str, rows: list[Sample]) -> tuple[str | None, int]:
            answers = [voter.extract_answer(s.text, kind) for s in rows[:k]]
            weights = [s.quality for s in rows[:k]] if weighted else None
            return voter.vote(answers, weights).answer, k

        return pick

    def adaptive(unanimous: bool) -> Picker:
        def pick(kind: str, rows: list[Sample]) -> tuple[str | None, int]:
            draw = from_list([voter.extract_answer(s.text, kind) for s in rows])
            outcome = voter.adaptive_vote(draw, unanimous_stop=unanimous)
            return outcome.answer, outcome.used

        return pick

    def single(kind: str, rows: list[Sample]) -> tuple[str | None, int]:
        return voter.extract_answer(rows[0].text, kind), 1

    def raw_strings(kind: str, rows: list[Sample]) -> tuple[str | None, int]:
        winner = voter.vote([raw_answer(s.text) for s in rows]).answer
        if winner is None:
            return None, len(rows)
        return voter.extract_answer(f"Answer: {winner}", kind), len(rows)

    return {
        "single sample (k=1)": single,
        "majority k=3": fixed(3),
        "majority k=5": fixed(5),
        "majority k=10": fixed(10),
        "weighted k=3": fixed(3, weighted=True),
        "weighted k=5": fixed(5, weighted=True),
        "weighted k=10": fixed(10, weighted=True),
        "adaptive 3-10 (lossless)": adaptive(False),
        "adaptive 3-10 (+unanimous)": adaptive(True),
        "raw strings, majority k=10": raw_strings,
    }


def evaluate(voter: Any, bank: Bank) -> dict[str, Any]:
    """Run every policy and route the k=10 majority; unfinished parts say TODO."""
    scores: dict[str, Any] = {}  # name -> {qid: (correct, samples used)} or str
    for name, pick in policies(voter).items():
        try:
            row = {}
            for q in bank.questions:
                answer, used = pick(q.kind, bank.samples[q.qid])
                row[q.qid] = (answer == q.gold, used)
            scores[name] = row
        except NotImplementedError as todo:
            scores[name] = f"{todo} not done"

    def route_all(tally: Callable[[list[str | None]], VoteResult]) -> Any:
        """[(question, decision, VoteResult)], or the TODO that is missing."""
        routed = []
        try:
            for q in bank.questions:
                rows = bank.samples[q.qid]
                result = tally([voter.extract_answer(s.text, q.kind) for s in rows])
                routed.append((q, voter.route(result), result))
        except NotImplementedError as todo:
            return f"{todo} not done"
        return routed

    return {
        "scores": scores,
        "routing": route_all(voter.vote),
        "early_routing": route_all(
            lambda answers: voter.adaptive_vote(from_list(answers)).result
        ),
    }


def _print_unfinished(voter: Any) -> None:
    probes: tuple[Callable[[], Any], ...] = (
        lambda: voter.extract_answer("Answer: 1", "number"),
        lambda: voter.vote(["a"]),
        lambda: voter.adaptive_vote(from_list(["a"] * 3), 3, 3),
        lambda: voter.route(VoteResult("a", 1.0, False, 3, 0)),
    )
    missing = []
    for probe in probes:
        try:
            probe()
        except NotImplementedError as todo:
            missing.append(f"{todo} not done")
    for line in dict.fromkeys(missing):
        print(line)


def _print_types(bank: Bank, scores: dict[str, Any]) -> None:
    columns = [
        "single sample (k=1)",
        "majority k=5",
        "majority k=10",
        "weighted k=5",
        "weighted k=10",
    ]
    adaptive = scores["adaptive 3-10 (+unanimous)"]
    print("\n== Correct answers by question type ==")
    print("type     n   single  maj5    maj10   w5      w10     adaptive mean samples")
    for qtype in dict.fromkeys(q.type for q in bank.questions):
        ids = [q.qid for q in bank.questions if q.type == qtype]
        cells = []
        for name in columns:
            row = scores[name]
            done = isinstance(row, dict)
            cells.append(str(sum(row[i][0] for i in ids)) if done else row[:6])
        if isinstance(adaptive, dict):
            mean = f"{sum(adaptive[i][1] for i in ids) / len(ids):.2f}"
        else:
            mean = adaptive[:6]  # "TODO n"
        print(f"{qtype:<9}{len(ids):<4}" + "".join(f"{c:<8}" for c in cells) + mean)


def _print_decisions(routing: Any) -> None:
    if isinstance(routing, str):
        print(routing)
        return
    print("decision             questions  correct")
    for decision in DECISIONS:
        rows = [(q, r) for q, d, r in routing if d == decision]
        right = sum(r.answer == q.gold for q, r in rows)
        print(f"{decision:<21}{len(rows):<11}{right}")


def _print_routing(routing: Any, early_routing: Any) -> None:
    print("\n== Routing the majority k=10 vote (answer at 0.80, review at 0.60) ==")
    _print_decisions(routing)
    if isinstance(routing, str):
        return
    print("Wrong answers that were not escalated:")
    for q, decision, r in routing:
        if decision != "ESCALATE" and r.answer != q.gold:
            print(f"  {q.qid} ({q.type}) share {r.share:.2f} -> {decision}")
    ties = ", ".join(q.qid for q, _, r in routing if r.tie)
    print(f"Tied votes (always escalated): {ties}")
    print("\n== Same routing on the early-stopped votes (adaptive +unanimous) ==")
    _print_decisions(early_routing)


def report(voter: Any, bank: Bank) -> None:
    """The policy, question-type and routing tables, measured on `voter`."""
    _print_unfinished(voter)
    outcome = evaluate(voter, bank)
    scores = outcome["scores"]
    print(f"== Policies on {len(bank.questions)} questions ==")
    print("policy                      correct  mean samples  total samples")
    for name, row in scores.items():
        if isinstance(row, str):
            print(f"{name:<28}{row}")
            continue
        right = f"{sum(ok for ok, _ in row.values())}/{len(row)}"
        total = sum(used for _, used in row.values())
        print(f"{name:<28}{right:<9}{total / len(row):<14.2f}{total}")
    _print_types(bank, scores)
    _print_routing(outcome["routing"], outcome["early_routing"])


def main(voter: Any) -> None:
    """We Do steps 1 to 3, then the report. No model is called."""
    bank = sample_bank.generate()
    print("== We Do 1: ten chains for one question ==")
    show_question(bank, "Q10")
    print("\n== We Do 2: the last-number shortcut ==")
    last_number_failures(bank)
    print("\n== We Do 3: what k samples cost ==")
    for label, k, once in (
        ("one sample", 1, True),
        ("k=5, input paid once", 5, True),
        ("k=5, five separate calls", 5, False),
    ):
        cost = sc_cost(k, input_once=once)
        change = cost / sc_cost(1) - 1
        print(f"{label:<26}${cost:.4f} per question ({change:+.0%})")
    print()
    report(voter, bank)
