"""
Chapter 5.3 Lab: the simulated sample bank. Provided code, not a TODO.

40 fictional benefits-calculation questions, each with 10 "recorded" reasoning
chains. Nothing here came from a model: a seeded generator shapes the chains after
Chapter 5.3 (wrong answers scatter, except on "trap" questions where most samples
share one mistake), so everyone gets the same numbers.

`Sample.label` and `Sample.value` are the answer key for the tests and the report.
Your functions must not read them: a real chain arrives as text only.
`Sample.quality` stands in for the score a reasoning-quality scorer would give.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

TYPES = ("easy",) * 12 + ("medium",) * 12 + ("hard",) * 10 + ("trap",) * 6
P_OK = {"easy": 0.85, "medium": 0.60, "hard": 0.42, "trap": 0.30}
P_TRAP_UP_TO = 0.85  # trap questions: 0.30 correct, then 0.55 the same mistake
P_ABSTAIN = 0.06
P_CHECK_LINE = 0.15
PREFIXES = ("Answer: ", "**Answer:** ", "Final answer: ")
SAMPLES_PER_QUESTION = 10


@dataclass(frozen=True)
class Question:
    """One test question with its known answer (`gold`)."""

    qid: str
    type: str
    kind: str
    gold: str
    trap_answer: str


@dataclass(frozen=True)
class Sample:
    """One recorded reasoning chain. `label` and `value` are the answer key."""

    text: str
    quality: float
    label: str
    value: str | None


@dataclass(frozen=True)
class Bank:
    """The questions in order, and ten samples for each question ID."""

    questions: list[Question]
    samples: dict[str, list[Sample]]


def _surface(value: str, kind: str, form: int) -> str:
    """The same answer written one of four ways."""
    if kind == "number":
        n = int(value)
        return (f"{n}", f"${n:,}", f"${n:,}.00", f"{n:,} dollars")[form]
    return (value, f"({value})", f"**{value}**", f"Option {value}")[form]


def _sample(rs: Random, question: Question, wrong: list[str], g: int, s: int) -> Sample:
    # pylint: disable=too-many-locals
    # Six draws per sample, always in this order.
    u, w, f, a, t, q = [rs.random() for _ in range(6)]
    if u < P_OK[question.type]:
        value, label = question.gold, "correct"
    elif question.type == "trap" and u < P_TRAP_UP_TO:
        value, label = wrong[0], "systematic"
    else:
        scattered = wrong[1:] if question.type == "trap" else wrong
        value, label = scattered[int(w * len(scattered))], "scattered"
    lines = [
        f"Step 1: Start from the reported amount of ${g + 137:,}.",
        f"Step 2: Apply rule {3 + s % 4} of the program manual.",
    ]
    if a < P_ABSTAIN:
        lines.append("I need the household size before I can finish.")
        return Sample("\n".join(lines), 0.20, "abstain", None)
    prefix = PREFIXES[int(f * 12) % 3]
    lines.append(prefix + _surface(value, question.kind, int(f * 4)))
    if t < P_CHECK_LINE:
        lines.append(f"Check: {g + 137} / 2 = {(g + 137) / 2:g}.")
    low, span = {
        "correct": (0.45, 0.45),
        "scattered": (0.30, 0.45),
        "systematic": (0.50, 0.40),
    }[label]
    return Sample("\n".join(lines), round(low + span * q, 2), label, value)


def generate(seed: int = 5300) -> Bank:
    """The same bank on every machine for a given seed."""
    # Seeded simulation data, not a security use of randomness.
    rq, rs = Random(seed), Random(seed + 1)  # nosec B311
    questions: list[Question] = []
    samples: dict[str, list[Sample]] = {}
    for i, qtype in enumerate(TYPES, start=1):
        kind = "choice" if i % 4 == 0 else "number"
        g, letter = rq.randrange(120, 2400), rq.randrange(4)  # always draw both
        if kind == "number":
            gold = str(g)
            wrong = [str(g + 50), str(g - 50), str(g // 2), str(g * 2)]
        else:
            gold = "ABCD"[letter]
            wrong = [c for c in "ABCD" if c != gold]
        question = Question(f"Q{i:02d}", qtype, kind, gold, wrong[0])
        questions.append(question)
        samples[question.qid] = [
            _sample(rs, question, wrong, g, s) for s in range(SAMPLES_PER_QUESTION)
        ]
    return Bank(questions, samples)


# (case id, chain text, kind, expected answer; None means "abstain")
EXTRACTION_CASES: tuple[tuple[str, str, str, str | None], ...] = (
    ("N1", "Step 1: 2,340 - 50 = 2,290.\nAnswer: $1,832", "number", "1832"),
    ("N2", "**Answer:** 1,832.00", "number", "1832"),
    ("N3", "Final answer: 1832 dollars", "number", "1832"),
    ("N4", "Answer: 244.80", "number", "244.8"),
    ("N5", "Answer: $1,832\nCheck: 1832 / 2 = 916.", "number", "1832"),
    (
        "N6",
        "Answer: 1800\nWait, I forgot the deduction.\nAnswer: 1832",
        "number",
        "1832",
    ),
    ("N7", "The countable income is 1832.", "number", None),
    ("N8", "Answer: ", "number", None),
    ("N9", "Answer: one thousand", "number", None),
    ("C1", "Answer: (B)", "choice", "B"),
    ("C2", "**Answer:** Option c", "choice", "C"),
    ("C3", "Answer: B, because A double-counts", "choice", "B"),
    ("C4", "Answer: none of these", "choice", None),
)
