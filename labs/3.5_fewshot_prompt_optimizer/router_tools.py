"""
Chapter 3.5 Lab: provided helpers. You do not need to edit this file.

starter.py and solution.py import these names, so `starter.build_prompt` and
friends work in the notebook. Here are the record types, the prompt layout, the
label parser, BM25 scoring, the SFT export, the winner's-curse simulation, and
the call limit that keeps the notebook inside its model-call budget. The printed
reports are in router_reports.py.
"""

from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from router_data import (
    BASE_INSTRUCTION,
    LABELS,
    LOGS,
    QUEUE_LINES,
    REPLY_RULE,
    RULE_SENTENCE,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position,wrong-import-order,import-error
from labkit import usage  # noqa: E402
from labkit.text import TfidfIndex  # noqa: E402

FIELDS = ["id", "text", "label", "resolved", "reassigned_to", "thumbs"]
REASONS = ["leak", "reassigned", "unresolved", "duplicate"]


@dataclass(frozen=True)
class Demo:
    """One verified example that can be placed in a prompt."""

    id: str
    text: str
    label: str


@dataclass(frozen=True)
class Config:
    """One prompt configuration the optimizer can choose."""

    name: str
    rule: bool  # add RULE_SENTENCE to the instruction
    demos: str  # "none", "fixed" or "similar"
    pool: Optional[str]  # "curated", "raw" or None
    k: int = 4


@dataclass
class EvalResult:
    """How one configuration did on one split."""

    name: str
    n: int
    correct: int
    accuracy: float
    mean_prompt_tokens: float
    parse_failures: int
    rows: list  # (item id, gold label, predicted label or None, reply)


@dataclass
class Curation:
    """The verified demonstration pool and why each other record was dropped."""

    pool: list[Demo]
    rejected: dict[str, list[str]]
    label_counts: dict[str, int]


@dataclass
class SearchReport:
    """The outcome of one search: dev results, test results and the verdict."""

    dev: dict[str, EvalResult]
    test: dict[str, EvalResult]
    winner: str
    gain: float
    optimism_gap: float
    overfit_warning: bool


CANDIDATES = [
    Config("zero_shot", rule=False, demos="none", pool=None),
    Config("zero_shot_rule", rule=True, demos="none", pool=None),
    Config("fixed_4", rule=False, demos="fixed", pool="curated"),
    Config("similar_raw", rule=False, demos="similar", pool="raw"),
    Config("similar_curated", rule=False, demos="similar", pool="curated"),
]


# ---------------------------------------------------------------------------
# Text, prompts and labels
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Lowercase, punctuation to spaces, single spaces: used to compare messages."""
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def parse_label(text: str) -> Optional[str]:
    """The first queue name that appears as a whole word, or None."""
    match = re.search(rf"\b({'|'.join(LABELS)})\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def build_prompt(config: Config, query: str, demos: list[Demo]) -> str:
    """Instruction, queue list, optional rule, optional examples, then the message."""
    lines = [BASE_INSTRUCTION, *QUEUE_LINES]
    if config.rule:
        lines.append(RULE_SENTENCE)
    lines.append(REPLY_RULE)
    if demos:
        lines += ["", "Examples:"]
        for demo in demos:
            lines += [f"Message: {demo.text}", f"Queue: {demo.label}", ""]
    lines += [f"Message: {query}", "Queue:"]
    return "\n".join(lines)


def bm25_scorer(query: str, pool: list[Demo]) -> list[tuple[str, float]]:
    """(demo id, BM25 score) for every demo that shares a word with the query."""
    index = TfidfIndex({demo.id: demo.text for demo in pool})
    return index.bm25(query, k=len(pool))


def fixed_demos(pool: list[Demo]) -> list[Demo]:
    """The first demo of each label, in LABELS order (the same for every message)."""
    firsts = [next((d for d in pool if d.label == label), None) for label in LABELS]
    return [demo for demo in firsts if demo is not None]


def build_pools(curation: Curation) -> dict[str, list[Demo]]:
    """The curated pool, and the raw pool: every log with the router's own label."""
    raw = [Demo(r["id"], r["text"], r["label"]) for r in LOGS]
    return {"curated": curation.pool, "raw": raw}


def to_sft_records(pool: list[Demo]) -> list[dict]:
    """The pool as supervised fine-tuning records (chat-message format)."""
    zero_shot = CANDIDATES[0]
    return [
        {
            "messages": [
                {"role": "user", "content": build_prompt(zero_shot, demo.text, [])},
                {"role": "assistant", "content": demo.label},
            ],
            "meta": {"source_id": demo.id},
        }
        for demo in pool
    ]


def write_jsonl(records: list[dict], path: str) -> None:
    """One JSON object per line."""
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# The winner's curse (We Do 3): a seeded simulation, no model calls
# ---------------------------------------------------------------------------


def winners_curse_table(
    n_dev: int,
    n_variants: int = 20,
    true_acc: float = 0.70,
    n_test: int = 200,
    seed: int = 35,
) -> list[tuple[str, float, float]]:
    """(variant, dev accuracy, test accuracy) for variants of identical quality."""
    # A repeatable simulation, not a security use of random numbers.
    rng = random.Random(seed)  # nosec B311
    rows = []
    for v in range(n_variants):
        dev = sum(rng.random() < true_acc for _ in range(n_dev)) / n_dev
        test = sum(rng.random() < true_acc for _ in range(n_test)) / n_test
        rows.append((f"V{v + 1:02d}", round(dev, 4), round(test, 4)))
    return rows


def curse_setup(n_dev: int) -> tuple[list[Config], list[dict], list[dict], Callable]:
    """The simulation as (candidates, dev, test, evaluate), ready for optimize()."""
    table = {name: (dev, test) for name, dev, test in winners_curse_table(n_dev)}
    candidates = [Config(name, False, "none", None) for name in table]

    def items(split: str, prefix: str, count: int) -> list[dict]:
        return [
            {"id": f"{prefix}{i}", "text": f"simulated {split} message {i}"}
            for i in range(1, count + 1)
        ]

    def evaluate(config: Config, split: list[dict]) -> EvalResult:
        accuracy = table[config.name][0 if split[0]["id"].startswith("SD") else 1]
        correct = round(accuracy * len(split))
        return EvalResult(config.name, len(split), correct, accuracy, 100.0, 0, [])

    return candidates, items("dev", "SD", n_dev), items("test", "ST", 200), evaluate


# ---------------------------------------------------------------------------
# Call limits
# ---------------------------------------------------------------------------


class CallCapReached(RuntimeError):
    """A capped model was asked for more calls than it may make."""


class CallCap:
    """A model that refuses to go past `limit` calls. Cache hits are free."""

    def __init__(self, llm: Any, limit: int):
        self.llm = llm
        self.limit = limit
        self.used = 0

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """The wrapped model's generate(), or CallCapReached."""
        if self.used >= self.limit:
            raise CallCapReached(f"the model-call limit ({self.limit}) is used up")
        self.used += 1  # counted before the call, so a failed call still counts
        reply = self.llm.generate(prompt, **kwargs)
        if getattr(self.llm, "last_usage", {}).get("cached"):
            self.used -= 1
        return reply


def capped(llm: Any, up_to: int, floor: int = 0) -> Optional[CallCap]:
    """Let a notebook cell spend until the session reaches `up_to` calls.

    `floor` is the smallest allowance, so that a re-run after a fix still works.
    """
    if llm is None:
        return None
    return CallCap(llm, max(up_to - int(usage["calls"]), floor))
