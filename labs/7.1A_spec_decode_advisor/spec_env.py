"""
Chapter 7.1A Lab: provided environment. Read it, do not edit it.

Everything here is fictional and deterministic: the toy next-token
distributions for a target model and two draft models, the batch sizes a
capacity planner might report, the county notice and the four prompts. The
functions are the parts of the lab you do not have to write. starter.py and
solution.py both import them, so `starter.show_drafts()` and friends work.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Toy distributions: one row per context, probabilities in VOCAB order
# ---------------------------------------------------------------------------

VOCAB = ("permit", "fee", "online", "form", "office")


def _dists(*rows: tuple[float, ...]) -> list[dict[str, float]]:
    return [dict(zip(VOCAB, row)) for row in rows]


TARGET = _dists(
    (0.50, 0.20, 0.15, 0.10, 0.05),
    (0.10, 0.55, 0.15, 0.15, 0.05),
    (0.05, 0.10, 0.60, 0.20, 0.05),
    (0.15, 0.05, 0.10, 0.30, 0.40),
)
ALIGNED = _dists(  # the 3B draft distilled from the target
    (0.30, 0.25, 0.20, 0.15, 0.10),
    (0.15, 0.35, 0.20, 0.20, 0.10),
    (0.10, 0.15, 0.40, 0.25, 0.10),
    (0.20, 0.10, 0.15, 0.35, 0.20),
)
GENERIC = _dists(  # the 7B general-purpose draft
    (0.70, 0.05, 0.05, 0.15, 0.05),
    (0.05, 0.25, 0.05, 0.60, 0.05),
    (0.05, 0.05, 0.85, 0.03, 0.02),
    (0.05, 0.05, 0.05, 0.75, 0.10),
)

BATCH_BASE = 16  # requests per batch with the target model alone

# benchmark: a made-up general benchmark score (percent)
# c: cost of drafting one token, in units of one verification step
# batch: batch size left once the draft model takes its share of GPU memory
DRAFTS: dict[str, dict[str, Any]] = {
    "3B distilled": {"benchmark": 60, "c": 0.05, "batch": 12, "q": ALIGNED},
    "7B general": {"benchmark": 72, "c": 0.10, "batch": 8, "q": GENERIC},
}


def sample(dist: dict[str, float], rng: Any) -> str:
    """Draw one token using exactly one rng.random() value."""
    u = rng.random()
    total = 0.0
    tokens = sorted(dist)
    for token in tokens:
        total += dist[token]
        if u < total:
            return token
    return tokens[-1]  # float rounding left u just above the final total


def overlap(p: dict[str, float], q: dict[str, float]) -> float:
    """Sum of min(p, q): the chance a token drawn from q is accepted under p."""
    return sum(min(p.get(t, 0.0), q.get(t, 0.0)) for t in set(p) | set(q))


def acceptance_rate(
    p_dists: list[dict[str, float]], q_dists: list[dict[str, float]]
) -> float:
    """Mean overlap across contexts (alpha = 1 - total variation distance)."""
    pairs = list(zip(p_dists, q_dists))
    return round(sum(overlap(p, q) for p, q in pairs) / len(pairs), 6)


# ---------------------------------------------------------------------------
# Prompt lookup: the draft that needs no draft model
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Words and punctuation marks: a stand-in for a model's real tokens."""
    return re.findall(r"\w+|[^\w\s]", text)


def ngram_draft(context: list[str], k: int, max_ngram: int = 3) -> list[str]:
    """Propose up to k tokens that followed the same ending earlier in context.

    Tries the longest ending first (max_ngram tokens, then shorter) and, for
    each length, the most recent earlier occurrence. Returns [] if none.
    """
    for n in range(max_ngram, 0, -1):
        if len(context) <= n:
            continue
        suffix = context[-n:]
        for j in range(len(context) - n - 1, -1, -1):
            if context[j : j + n] == suffix:
                return context[j + n : j + n + k]
    return []


# ---------------------------------------------------------------------------
# The two kinds of traffic (fictional county)
# ---------------------------------------------------------------------------

NOTICE = (
    "Riverbend County Small Business Permit Renewal Notice. Permits issued in 2026 "
    "expire on March 31, 2027. Renew online through the county permit portal or in "
    "person at the Clerk's Office, 200 Main Street, Room 104. The renewal fee is $85 "
    "for home-based businesses and $140 for storefront businesses. Late renewals "
    "filed after March 31 pay an additional $25 late fee. Bring or upload three "
    "documents: a copy of the current permit, proof of liability insurance dated "
    "within the last 12 months, and a completed Form RB-12 (Business Activity "
    "Statement). Food vendors must also attach a current health inspection "
    "certificate. Questions: call the Permit Desk at 555-0142, Monday through "
    "Friday, 8 a.m. to 4 p.m."
)

PROMPTS = {
    "G1": (
        "Using only the notice below, list the renewal deadline, the fees, and the "
        "required documents. Copy the notice's exact wording for each item.\n\n"
        f"NOTICE:\n{NOTICE}"
    ),
    "G2": (
        "Using only the notice below, answer this resident's question: 'I run a food "
        "truck from my home. What do I need to renew, and what will it cost?' Quote "
        f"the notice's wording where you can.\n\nNOTICE:\n{NOTICE}"
    ),
    "O1": (
        "Write an original 90-word welcome message for new volunteers at a fictional "
        "county library. Use fresh wording and do not repeat phrases from this "
        "request."
    ),
    "O2": (
        "Write an original 90-word note thanking residents for attending a fictional "
        "town-hall meeting about park improvements. Use fresh wording and no lists."
    ),
}

WORKLOAD = {"G1": "grounded", "G2": "grounded", "O1": "open", "O2": "open"}

# A reply shorter than this is treated as no usable answer (empty, cut off, or
# a refusal): there is nothing to measure, so nothing is recommended from it.
MIN_OUTPUT_TOKENS = 30


def usable(text: str) -> bool:
    """Is there enough model output to measure acceptance on?"""
    return len(tokenize(text or "")) >= MIN_OUTPUT_TOKENS


def decide(alpha: float, net: float) -> str:
    """ENABLE, REDUCE K, or DISABLE (thresholds: chapter, Common Misconceptions).

    Anything that is not a sensible number means DISABLE: no evidence, no rollout.
    """
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (alpha, net)):
        return "DISABLE"
    if not 0.3 <= alpha <= 1.0 or net < 1.0:
        return "DISABLE"
    return "ENABLE" if alpha >= 0.5 else "REDUCE K"


# ---------------------------------------------------------------------------
# The We Do steps and the bookkeeping around your three TODOs
# ---------------------------------------------------------------------------

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "targets.json"
PLACEHOLDERS: dict[str, str] = json.loads(_FIXTURE.read_text("utf-8"))["outputs"]


@dataclass
class SpecStats:
    """What one replay (or a pool of replays) measured."""

    steps: int  # verification steps
    proposed: int  # draft tokens proposed
    accepted: int  # draft tokens accepted
    tokens: int  # output tokens produced
    alpha: float  # accepted / proposed
    tokens_per_step: float  # tokens / steps
    emitted: list[int]  # tokens produced by each step


def pool(stats_list: list[SpecStats]) -> SpecStats:
    """Add up the counts of several replays, then recompute the two ratios."""
    names = ("steps", "proposed", "accepted", "tokens")
    steps, proposed, accepted, tokens = (
        sum(getattr(s, name) for s in stats_list) for name in names
    )
    alpha = round(accepted / proposed, 4) if proposed else 0.0
    per_step = round(tokens / steps, 4) if steps else 0.0
    emitted = [n for s in stats_list for n in s.emitted]
    return SpecStats(steps, proposed, accepted, tokens, alpha, per_step, emitted)


def show_drafts() -> None:
    """Benchmark score next to how well each draft overlaps the target."""
    print(f"{'Draft':<14}{'Benchmark':<11}{'Overlap per context':<22}alpha")
    for name, d in DRAFTS.items():
        per = " ".join(f"{overlap(p, q):.2f}" for p, q in zip(TARGET, d["q"]))
        alpha = acceptance_rate(TARGET, d["q"])
        print(f"{name:<14}{str(d['benchmark']) + '%':<11}{per:<22}{alpha:.2f}")


def _speedup_reference(alpha: float, k: int, c: float) -> float:
    # 1 + alpha + ... + alpha^k tokens per step, each step costing k*c + 1
    return sum(alpha**i for i in range(k + 1)) / (k * c + 1)


def k_table(alpha: float, c: float, k_max: int = 8) -> None:
    """How the chance of a full accept and the speedup change with draft length."""
    values = {k: _speedup_reference(alpha, k, c) for k in range(1, k_max + 1)}
    peak = max(values, key=lambda k: values[k])
    print(f"alpha = {alpha}, c = {c}\n{'K':<4}{'all K accepted':<16}speedup")
    for k, value in values.items():
        mark = "  <- peak" if k == peak else ""
        print(f"{k:<4}{alpha**k:<16.2f}{value:.4f}{mark}")


def generate_targets(
    llm: Any, ids: tuple[str, ...] = tuple(PROMPTS), cache: bool = True
) -> dict[str, str]:
    """The model's answers to the prompts (one call each).

    A failed call raises: nothing is quietly swapped in for a real reply. Only
    when there is no model at all does the placeholder text stand in.
    """
    if llm is None:
        print("RECORDED outputs (no backend): hand-written placeholders, no model.")
        return {i: PLACEHOLDERS[i] for i in ids}
    return {i: llm.generate(PROMPTS[i], cache=cache).strip() for i in ids}


def show_proposals(text: str, k: int = 4, prompt_id: str = "G1") -> None:
    """Show prompt lookup at its first two-token hit and its first miss."""
    prompt, out = tokenize(PROMPTS[prompt_id]), tokenize(text)
    found: dict[str, tuple[int, list[str]]] = {}
    for i in range(1, len(out) - k):
        draft = ngram_draft(prompt + out[:i], k)
        if draft[:2] == out[i : i + 2]:
            found.setdefault("hit", (i, draft))
        elif draft and draft[0] != out[i]:
            found.setdefault("miss", (i, draft))
    if not found:
        print(f"{prompt_id}: no proposals to show (is the output empty?)")
    for kind, (i, draft) in sorted(found.items()):
        print(f"{kind} after '{' '.join(out[max(0, i - 3) : i])}'")
        print(f"   proposed: {draft}\n   written:  {out[i : i + k]}")


_ROW = (
    "{option:<15}{workload:<10}{alpha:>7}{k:>4}{per_token:>11}{batch:>7}"
    "{net:>8}  {decision}"
)


def show_row(row: dict) -> None:
    """Print one line of the decision table; a missing value shows as '-'."""
    cells = {k: "-" if v is None else v for k, v in row.items()}
    for key in ("alpha", "per_token", "net"):
        if isinstance(row[key], float):
            cells[key] = f"{row[key]:.4f}"
    print(_ROW.format(**cells))
