"""
Chapter 5.1 Lab: Chain-of-Thought Mode Scorecard (reference solution)

The Harbor Point County Permit and Records Desk copilot was told to show its
reasoning for every question. This module measures what that buys: three prompt
modes, one deterministic answer extractor, a scorecard per question family, and a
rule that picks the cheapest mode that is accurate enough.

Run `python3 solution.py` for the We Do steps.
"""

from __future__ import annotations

import re  # noqa: F401  (TODO 2)
import sys
from typing import Any, Optional, Union

import desk_harness as harness
from desk_data import (  # noqa: F401  (most are for the TODOs)
    ANSWER_LINE_RULE,
    DEMOS,
    DIRECT_INSTRUCTION,
    FEW_SHOT_HEADER,
    ITEMS_BY_ID,
    MODES,
    NUMBER_PATTERN,
    ZERO_SHOT_TRIGGER,
)
from desk_harness import (  # noqa: F401  (part of this module's API)
    est_tokens,
    has_study,
    is_correct,
    load_records,
    naive_first_number,
    render_demo,
    show_prompt_anatomy,
)

# ---------------------------------------------------------------------------
# TODO 1: the three prompt modes
# ---------------------------------------------------------------------------


def build_prompt(item: dict, mode: str, demos: list = DEMOS) -> str:
    """The prompt for one question in one mode.

    ValueError for an unknown mode, or for few_shot_cot without demonstrations.
    """
    question = item["question"]
    if mode == "direct":
        return f"{question}\n\n{DIRECT_INSTRUCTION}"
    if mode == "zero_shot_cot":
        return f"{question}\n\n{ZERO_SHOT_TRIGGER} {ANSWER_LINE_RULE}"
    if mode != "few_shot_cot":
        raise ValueError(f"mode must be one of {MODES}")
    if not demos:
        raise ValueError("few_shot_cot needs at least one demonstration")
    shown = "\n\n".join(render_demo(demo) for demo in demos)
    return f"{FEW_SHOT_HEADER}\n\n{shown}\n\nQuestion: {question}\nGiven:"


# ---------------------------------------------------------------------------
# TODO 2: deterministic answer extraction
# ---------------------------------------------------------------------------

_ANSWER_LINE = r"^\s*\**\s*(?:final\s+)?answer\s*\**\s*[:=]\s*\**\s*(.*?)\s*$"


def extract_answer(
    text: str, kind: str, labels: tuple = ()
) -> Optional[Union[float, str]]:
    """The value the reply commits to, or None.

    With an answer line, use the last one and take its first number or label.
    Without one, take the last number or label anywhere in the reply.
    """
    if kind not in ("number", "label"):
        raise ValueError("kind must be 'number' or 'label'")
    if kind == "label" and not labels:
        raise ValueError("kind 'label' needs the allowed labels")
    lines = re.findall(_ANSWER_LINE, text, re.IGNORECASE | re.MULTILINE)
    scope = lines[-1] if lines else text
    if kind == "number":
        found = re.findall(NUMBER_PATTERN, scope)
    else:
        allowed = {label.upper() for label in labels}
        words = re.findall(r"[A-Za-z]+", scope)
        found = [word.upper() for word in words if word.upper() in allowed]
    if not found:
        return None
    value = found[0] if lines else found[-1]
    return float(value.replace(",", "")) if kind == "number" else value


# ---------------------------------------------------------------------------
# TODO 3: the scorecard rows
# ---------------------------------------------------------------------------


def summarize(records: list, items: dict = ITEMS_BY_ID) -> dict:
    """One row per "family/mode": accuracy, failures, tokens, and seconds."""
    groups: dict = {}
    for record in records:
        item = items[record["item_id"]]
        pred = extract_answer(record["reply"], item["kind"], item["labels"])
        groups.setdefault(f"{item['family']}/{record['mode']}", []).append(
            (
                is_correct(pred, item),
                pred is None,
                est_tokens(record["reply"]),
                record["prompt_tokens"],
                record["seconds"],
            )
        )
    summary = {}
    for key, rows in groups.items():
        n = len(rows)
        correct, fails, out, tokens_in, seconds = (sum(col) for col in zip(*rows))
        summary[key] = {
            "n": n,
            "correct": correct,
            "accuracy": correct / n,
            "extract_fail": fails,
            "mean_out_tokens": out / n,
            "mean_in_tokens": tokens_in / n,
            "mean_total_tokens": (out + tokens_in) / n,
            "mean_seconds": seconds / n,
        }
    return summary


# ---------------------------------------------------------------------------
# TODO 4: the routing rule
# ---------------------------------------------------------------------------


def recommend(summary: dict, family: str, tolerance: float = 0.0) -> str:
    """The cheapest mode whose accuracy is within `tolerance` of the family's best."""
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    rows = {
        mode: summary[f"{family}/{mode}"]
        for mode in MODES
        if f"{family}/{mode}" in summary
    }
    if not rows:
        raise KeyError(family)
    best = max(row["accuracy"] for row in rows.values())
    good = [m for m, row in rows.items() if row["accuracy"] >= best - tolerance - 1e-9]
    return min(good, key=lambda m: (rows[m]["mean_total_tokens"], MODES.index(m)))


# ---------------------------------------------------------------------------
# Provided: the same functions as desk_harness, wired to the four above
# ---------------------------------------------------------------------------


def wedo_train(llm: Any) -> None:
    """We Do 2 and 3 (2 model calls, cached)."""
    harness.wedo_train(llm, extract_answer)


def run_condition(llm: Any, items: list, mode: str) -> list:
    """One uncached call per item in one mode."""
    return harness.run_condition(llm, items, mode, build_prompt)


def run_study(llm: Any, path: str = harness.DEFAULT_RUN, fresh: bool = False) -> list:
    """All 8 items in all 3 modes (24 calls; saved replies are reused)."""
    return harness.run_study(llm, build_prompt, path, fresh)


def compare(llm: Any = None, records: Optional[list] = None) -> None:
    """Print the scorecard for `records`, a new study, or the recorded one."""
    if records is None:
        records = run_study(llm) if llm is not None else load_records()
    harness.compare(records, summarize, recommend)


def contrast_models(llm: Any, model: Optional[str] = None) -> None:
    """Optional: direct answers from a smaller model (4 calls)."""
    harness.contrast_models(llm, model, build_prompt, extract_answer)


if __name__ == "__main__":
    harness.main(sys.modules[__name__], sys.argv[1:])
