"""
Chapter 5.1 Lab: Chain-of-Thought Mode Scorecard (starter)

The Harbor Point County Permit and Records Desk copilot was told to show its
reasoning for every question, and the budget office wants to know what that buys.
Read lab.md first: it explains the scenario and walks you through the We Do steps.

Your job: implement the four functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. The data is in
desk_data.py and the provided code is in desk_harness.py.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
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

    With q = item["question"]:
    - "direct":        q, a blank line, DIRECT_INSTRUCTION
    - "zero_shot_cot": q, a blank line, ZERO_SHOT_TRIGGER, a space,
                       ANSWER_LINE_RULE
    - "few_shot_cot":  FEW_SHOT_HEADER, a blank line, every demo through
                       render_demo (blank line between them), a blank line,
                       "Question: {q}", then a last line "Given:"

    ValueError for an unknown mode, or for few_shot_cot without demonstrations.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: deterministic answer extraction
# ---------------------------------------------------------------------------


def extract_answer(
    text: str, kind: str, labels: tuple = ()
) -> Optional[Union[float, str]]:
    """The value the reply commits to, or None.

    An answer line is, ignoring case and one line at a time: optional "**",
    optional "final ", "answer", optional "**", then ":" or "=", optional "**",
    then the value. Use the LAST answer line.

    - kind "number": the FIRST NUMBER_PATTERN match in that value, commas removed,
      as a float. With no answer line, the LAST number anywhere in the text.
    - kind "label": the first word of the value that, upper-cased, is in
      `labels`. With no answer line, the last such word in the text. Return it
      upper-cased.

    None if nothing qualifies. ValueError for any other kind, or for "label"
    with empty `labels`.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: the scorecard rows
# ---------------------------------------------------------------------------


def summarize(records: list, items: dict = ITEMS_BY_ID) -> dict:
    """One row per "family/mode": accuracy, failures, tokens, and seconds.

    A record has "item_id", "mode", "reply", "prompt_tokens" and "seconds". The
    family comes from items[record["item_id"]] (an unknown id raises KeyError).
    Each row is a dict with:

        n, correct (your extract_answer judged by is_correct), accuracy,
        extract_fail (how many extractions were None),
        mean_out_tokens (mean est_tokens of the reply),
        mean_in_tokens (mean prompt_tokens),
        mean_total_tokens (the sum of those two means), mean_seconds

    No records gives {}.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4: the routing rule
# ---------------------------------------------------------------------------


def recommend(summary: dict, family: str, tolerance: float = 0.0) -> str:
    """The cheapest mode whose accuracy is within `tolerance` of the family's best.

    Keep the modes with accuracy >= best - tolerance - 1e-9, then return the one
    with the lowest mean_total_tokens; break a tie by the order of MODES.
    KeyError if the family has no rows; ValueError if tolerance is negative.
    """
    raise NotImplementedError("TODO 4")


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
