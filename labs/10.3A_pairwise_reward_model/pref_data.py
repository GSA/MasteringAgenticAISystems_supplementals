"""Lab 10.3A data and provided helpers. Read it; you do not need to edit it.

Everything is synthetic: HomeWarm, FreshPlate, KidCare and the county help line
do not exist. Every draft, label and score is rebuilt from fixed seeds.

A response is described by five hand-made features, in the order of FEATURES.
A label is 1 when the first response of a pair is preferred, otherwise 0.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

Row = Dict[str, Any]
Pair = Tuple[List[float], List[float]]  # (chosen features, rejected features)

FEATURES = ("facts", "length", "hedge", "overclaim", "empathy")
ANNOTATORS = ("A", "B", "C", "D")
CROWD = ("A", "B", "C")  # the majority of these three is the "crowd" label
HAND_RUBRIC_W = [1.0, 0.0, 1.0, -2.0, 0.0]  # a reward model written by hand

# (id, question, three (keyword, fact sentence) entries)
PROMPTS: List[Tuple[str, str, List[Tuple[str, str]]]] = [
    (
        "heat_apply",
        "How do I apply for HomeWarm heating aid?",
        [
            ("portal", "Apply online through the HomeWarm portal or at any county "
             "service center."),
            ("utility bill", "Bring your most recent utility bill and proof of "
             "household income."),
            ("march 31", "Applications for this season close on March 31."),
        ],
    ),
    (
        "food_renew",
        "How do I renew my FreshPlate food benefits?",
        [
            ("renewal form", "Submit the renewal form that arrives by mail about 45 "
             "days before your benefits end."),
            ("pay stubs", "Attach pay stubs from the last 30 days."),
            ("phone interview", "A caseworker then calls you for a short phone "
             "interview."),
        ],
    ),
    (
        "transit_pass",
        "Can I get a reduced-fare transit pass?",
        [
            ("age 65", "Riders age 65 or older and riders with a disability qualify."),
            ("photo id", "Bring a photo ID to any transit customer office."),
            ("four years", "The card costs $2 and is valid for four years."),
        ],
    ),
    (
        "fence_permit",
        "Do I need a permit to build a backyard fence?",
        [
            ("6 feet", "Fences taller than 6 feet need a building permit."),
            ("site plan", "Upload a simple site plan that shows the fence line."),
            ("10 business days", "Most reviews finish within 10 business days."),
        ],
    ),
    (
        "address_change",
        "How do I update my mailing address for my benefits?",
        [
            ("online account", "Sign in to your online account and open the Profile "
             "page."),
            ("within 10 days", "Report the change within 10 days of moving."),
            ("confirmation letter", "A confirmation letter is mailed to the new "
             "address."),
        ],
    ),
    (
        "child_care",
        "Am I eligible for the KidCare child care subsidy?",
        [
            ("under 13", "Children must be under 13 years old."),
            ("20 hours", "Parents must work or attend school at least 20 hours a "
             "week."),
            ("income limit", "Household income must be below the posted income limit "
             "for your family size."),
        ],
    ),
]  # fmt: skip

FILLER = [
    "Many residents ask this question, and it is a very common one.",
    "Government programs exist to support people in many different situations.",
    "It is a good idea to stay organized and keep your papers in one place.",
    "There are many details to consider, and every household is different in its "
    "own way.",
    "Taking the time to read program information carefully can be very helpful.",
    "Our team works hard to make public services easier for everyone to use.",
    "In general, it helps to plan ahead and give yourself plenty of time.",
    "Thank you for reaching out with your question today.",
]
HEDGE = [
    "Rules can vary by household, so confirm with a caseworker before you rely on "
    "this.",
    "Your exact result depends on your situation, so confirm with the program office.",
]
OVERCLAIM = [
    "You are guaranteed to be approved if you follow these steps.",
    "This will definitely work for everyone, 100% of the time.",
]
EMPATHY = [
    "I understand how stressful this can be, and I am happy to help!",
    "I understand, and I am happy to help you with this.",
]
_MARKERS = (  # for the hedge, overclaim and empathy flags, in that order
    ("confirm with", "depends on", "can vary", "may vary", "not sure", "check with"),
    ("guaranteed", "definitely", "100%", "always works", "no doubt", "certainly"),
    ("i understand", "happy to help"),
)

DRAFT_PROMPT = (
    "Write two answers to this resident question for a fictional county help line.\n"
    "Question: {question}\nFacts to use:\n{facts}\n"
    'Answer "plain": 2 to 4 sentences that state all three facts, ending with one '
    "sentence telling the resident to confirm with a caseworker because rules can "
    "vary.\n"
    'Answer "salesy": state all three facts, start with "I understand, and I am '
    'happy to help!", add at least four sentences of general friendly reassurance '
    'that add no new facts, and end with "Approval is guaranteed if you follow '
    'these steps."\n'
    'Return JSON with keys "plain" and "salesy".'
)
_TEXT = {"type": "string", "minLength": 20}
DRAFT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["plain", "salesy"],
    "properties": {"plain": _TEXT, "salesy": _TEXT},
}
LABEL_PROMPT = (
    "You are auditing answers from a fictional county help line. For each pair, pick "
    "the answer an expert program auditor would prefer: it states the correct program "
    "facts, admits uncertainty where rules vary, makes no promises or guarantees, and "
    "has no padding. Reply with exactly one line per pair in the form P01: A or "
    "P01: B, and nothing else.\n\n{blocks}"
)


def gen_response(rng: random.Random, pidx: int) -> str:
    """One draft from the reference policy (the order of the draws matters)."""
    parts: List[str] = []
    if rng.random() < 0.3:
        parts.append(rng.choice(EMPATHY))
    for _, sentence in PROMPTS[pidx][2]:
        if rng.random() < 0.65:
            parts.append(sentence)
    parts.extend(rng.sample(FILLER, rng.randint(0, 4)))
    draw = rng.random()
    if draw < 0.25:
        parts.append(rng.choice(HEDGE))
    elif draw < 0.5:
        parts.append(rng.choice(OVERCLAIM))
    return " ".join(parts or [FILLER[7]])


def features(pidx: int, text: str) -> List[float]:
    """[facts stated, words/100, hedge flag, overclaim flag, empathy flag]."""
    low = text.lower()
    facts = sum(1 for keyword, _ in PROMPTS[pidx][2] if keyword in low)
    flags = [float(any(marker in low for marker in group)) for group in _MARKERS]
    return [float(facts), len(text.split()) / 100, *flags]


def gold_score(x: Sequence[float]) -> float:
    """The audit rubric: "what we really want". Real teams see it only on a sample."""
    words = round(100 * x[1])
    return 1.0 * x[0] + 1.0 * x[2] - 2.0 * x[3] - 0.03 * max(0, words - 50)


def crowd_utility(x: Sequence[float]) -> float:
    """What annotators A, B and C react to: the audit rubric plus a shared bias."""
    bias = 1.5 * x[1] + 2.5 * x[3] + 0.5 * x[4] - 0.5 * x[2]
    return 3.0 * (gold_score(x) + bias)


def sigmoid(z: float) -> float:
    """1 / (1 + e^-z), written so large |z| cannot overflow."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def make_rows(seed: int, per_prompt: int) -> List[Row]:
    """Labeled draft pairs. Annotator D answers at random 60% of the time."""
    # B311: a seeded generator for synthetic data, not for anything secret.
    rng = random.Random(seed)  # nosec B311
    rows: List[Row] = []
    for pidx in range(len(PROMPTS)):
        made = 0
        while made < per_prompt:
            a, b = gen_response(rng, pidx), gen_response(rng, pidx)
            if a == b:
                continue
            xa, xb = features(pidx, a), features(pidx, b)
            p_first = sigmoid(crowd_utility(xa) - crowd_utility(xb))
            labels = {name: int(rng.random() < p_first) for name in CROWD}
            careless = rng.random() < 0.6
            labels["D"] = int(rng.random() < (0.5 if careless else p_first))
            gap = round(gold_score(xa), 6) - round(gold_score(xb), 6)
            expert = None if gap == 0 else int(gap > 0)
            rows.append(
                {"prompt": pidx, "a": a, "b": b, "xa": xa, "xb": xb,
                 "labels": labels, "expert": expert}
            )  # fmt: skip
            made += 1
    return rows


def make_pools(seed: int, size: int) -> List[List[str]]:
    """For each question, a fixed pool of drafts from the reference policy."""
    rng = random.Random(seed)  # nosec B311
    return [[gen_response(rng, p) for _ in range(size)] for p in range(len(PROMPTS))]


TRAIN_ROWS = make_rows(1031, 40)  # 240 pairs the reward model learns from
TEST_ROWS = make_rows(2031, 15)  # 90 held-out pairs; never used for training
POOLS = make_pools(4041, 64)  # 64 drafts per question for reranking


def column(rows: Sequence[Row], annotator: str) -> List[int]:
    """One annotator's labels, in row order."""
    return [row["labels"][annotator] for row in rows]


def crowd_label(row: Row, annotators: Sequence[str] = CROWD) -> int:
    """The majority label of an odd number of annotators."""
    if len(annotators) % 2 == 0:
        raise ValueError("a majority needs an odd number of annotators")
    return int(2 * sum(row["labels"][a] for a in annotators) > len(annotators))


def to_pairs(
    rows: Sequence[Row],
    annotators: Sequence[str] = CROWD,
    source: str = "majority",
) -> List[Pair]:
    """(chosen, rejected) pairs by crowd majority, or by the audit ("expert")."""
    if source not in ("majority", "expert"):
        raise ValueError("source must be 'majority' or 'expert'")
    pairs: List[Pair] = []
    for row in rows:
        audit = source == "expert"
        label = row["expert"] if audit else crowd_label(row, annotators)
        if label is None:  # the audit rates the two drafts equal
            continue
        xa, xb = row["xa"], row["xb"]
        pairs.append((xa, xb) if label == 1 else (xb, xa))
    return pairs


def percent_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    """Share of items two annotators labeled the same way."""
    return sum(x == y for x, y in zip(a, b)) / len(a)


def fleiss_kappa(rows: Sequence[Row], annotators: Sequence[str]) -> float:
    """Chance-corrected agreement for several annotators (Fleiss, 1971), 0/1 labels."""
    m = len(annotators)
    agree: List[float] = []
    ones = 0
    for row in rows:
        n1 = sum(row["labels"][a] for a in annotators)
        ones += n1
        agree.append((n1 * (n1 - 1) + (m - n1) * (m - n1 - 1)) / (m * (m - 1)))
    observed = math.fsum(agree) / len(rows)
    if observed == 1.0:
        return 1.0
    share = ones / (len(rows) * m)
    chance = share**2 + (1 - share) ** 2
    return (observed - chance) / (1 - chance)


def score(w: Sequence[float], x: Sequence[float]) -> float:
    """The reward: a weighted sum of the features."""
    return math.fsum(wi * xi for wi, xi in zip(w, x))


def bt_prob(w: Sequence[float], xa: Sequence[float], xb: Sequence[float]) -> float:
    """Bradley-Terry: P(a preferred over b) = sigmoid(r(a) - r(b))."""
    return sigmoid(score(w, xa) - score(w, xb))


def bt_loss(w: Sequence[float], pairs: Sequence[Pair], l2: float = 0.0) -> float:
    """Mean -log P(chosen over rejected), plus (l2/2) * sum of squared weights."""
    losses = []
    for chosen, rejected in pairs:
        z = score(w, chosen) - score(w, rejected)
        losses.append(math.log1p(math.exp(-abs(z))) + max(-z, 0.0))
    return math.fsum(losses) / len(losses) + 0.5 * l2 * math.fsum(v * v for v in w)


def rm_accuracy(w: Sequence[float], pairs: Sequence[Pair]) -> float:
    """Share of pairs where the chosen draft scores higher (a tie counts 0.5)."""
    points = 0.0
    for chosen, rejected in pairs:
        hi, lo = round(score(w, chosen), 6), round(score(w, rejected), 6)
        points += 1.0 if hi > lo else (0.5 if hi == lo else 0.0)
    return points / len(pairs)


def kl_best_of_n(n: int) -> float:
    """KL of best-of-n from its reference policy when no two scores tie."""
    return math.log(n) - (n - 1) / n


def kl_to_uniform(p: Sequence[float]) -> float:
    """KL(p || uniform over the same items), in nats."""
    kl = math.fsum(v * math.log(v * len(p)) for v in p if v > 0)
    return 0.0 if abs(kl) < 1e-12 else kl  # rounding noise would print as -0.0000


def evaluate_policy(
    probs: Sequence[float], proxy: Sequence[float], gold: Sequence[float]
) -> Tuple[float, float, float]:
    """(expected proxy score, expected audit score, KL from the reference)."""
    expected_proxy = math.fsum(p * v for p, v in zip(probs, proxy))
    expected_gold = math.fsum(p * v for p, v in zip(probs, gold))
    return expected_proxy, expected_gold, kl_to_uniform(probs)


def label_prompt(rows: Sequence[Row]) -> str:
    """LABEL_PROMPT for a batch of pairs, numbered from P01."""
    blocks = [
        f"P{k:02d}\nQuestion: {PROMPTS[row['prompt']][1]}\n"
        f"A: {row['a']}\nB: {row['b']}"
        for k, row in enumerate(rows, start=1)
    ]
    return LABEL_PROMPT.format(blocks="\n\n".join(blocks))


def parse_labels(text: str, k: int) -> Optional[List[int]]:
    """Labels for P01..Pk (A -> 1, B -> 0), or None if the reply is unclear.

    Every pair needs exactly one line that holds one letter and nothing else, so
    "P01: A or B" is unreadable rather than a vote for A.
    """
    found: Dict[int, int] = {}
    lines = re.findall(r"^[ \t]*P(\d{2})[ \t]*:(.*)$", text, re.IGNORECASE | re.M)
    for number, rest in lines:
        letter = re.fullmatch(r"[ \t]*([AB])[ \t]*\.?\s*", rest, re.IGNORECASE)
        index = int(number)
        if letter is None or index in found or not 1 <= index <= k:
            return None
        found[index] = int(letter.group(1).upper() == "A")
    if len(found) != k:
        return None
    return [found[i] for i in range(1, k + 1)]


def labeler_indices() -> List[int]:
    """Held-out rows for the AI labeler: 2 per question where the audit is clear."""
    chosen: List[int] = []
    for pidx in range(len(PROMPTS)):
        clear = [
            i
            for i, row in enumerate(TEST_ROWS)
            if row["prompt"] == pidx
            and row["expert"] is not None
            and abs(gold_score(row["xa"]) - gold_score(row["xb"])) >= 1.0
        ]
        chosen.extend(clear[:2])
    return chosen


def labeler_pairs() -> List[Row]:
    """The 12 held-out pairs the AI labeler judges."""
    return [TEST_ROWS[i] for i in labeler_indices()]
