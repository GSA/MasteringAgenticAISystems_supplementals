"""Provided input checks for Lab 7.5. There is nothing to edit here.

A scorecard built on missing or impossible data can look better than the truth,
so every check below raises ``ValueError`` instead of guessing or skipping.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

from voice_data import LLM_MS, TTS_FIRST_MS


def require_number(name: str, value: Any, minimum: Optional[float] = 0.0) -> float:
    """Return `value` if it is a finite number (and not below `minimum`)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return value


def require_text(name: str, value: Any) -> str:
    """Return `value` if it is a string with something in it."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text, got {value!r}")
    return value


def check_scores(nbest: Sequence[Mapping[str, Any]], boost: Any) -> None:
    """Check the boost and every hypothesis. Log-scores may be negative."""
    require_number("boost", boost, minimum=None)
    for rank, hyp in enumerate(nbest, 1):
        require_text(f"hypothesis {rank} text", hyp.get("text"))
        for key in ("acoustic", "lm"):
            require_number(f"hypothesis {rank} {key}", hyp.get(key), minimum=None)


def check_timing(
    events: Sequence[Mapping[str, Any]],
    speech_end_ms: Any,
    min_stability: Any,
    llm_ms: Any,
    tts_first_ms: Any,
) -> None:
    """Check every number and field that a latency calculation reads."""
    require_number("speech_end_ms", speech_end_ms)
    require_number("llm_ms", llm_ms)
    require_number("tts_first_ms", tts_first_ms)
    if not 0 < require_number("min_stability", min_stability) <= 1:
        raise ValueError("min_stability must be above 0 and at most 1")
    for number, event in enumerate(events, 1):
        require_number(f"event {number} t_ms", event.get("t_ms"))
        require_text(f"event {number} transcript", event.get("transcript"))
        if not isinstance(event.get("is_final"), bool):
            raise ValueError(f"event {number} is_final must be True or False")
        stability = event.get("stability")
        if stability is not None:
            if require_number(f"event {number} stability", stability) > 1:
                raise ValueError(f"event {number} stability must be at most 1")


def check_utterances(utterances: Mapping[str, Dict[str, Any]]) -> None:
    """Refuse to score an empty or incomplete set of recorded calls."""
    if not utterances:
        raise ValueError("no turns to score")
    for uid, utt in utterances.items():
        require_text(f"{uid} reference", utt.get("reference"))
        require_text(f"{uid} offline", utt.get("offline"))
        nbest, events = utt.get("nbest"), utt.get("events")
        if not nbest or not events:
            raise ValueError(f"{uid}: needs both an N-best list and stream events")
        check_scores(nbest, 0)
        end = utt.get("speech_end_ms")
        check_timing(events, end, 1.0, LLM_MS, TTS_FIRST_MS)
        times = [event["t_ms"] for event in events]
        if times != sorted(times):
            raise ValueError(f"{uid}: event times go backwards")
        finals = [event for event in events if event["is_final"]]
        if len(finals) != 1:
            raise ValueError(f"{uid}: needs exactly one final result")
        if finals[0]["t_ms"] < require_number(f"{uid} speech_end_ms", end):
            raise ValueError(f"{uid}: the final result is before the end of speech")
