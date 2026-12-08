"""
Chapter 7.5 Lab: score a voice agent's speech front end (reference solution).

Same public API as starter.py. Everything runs offline on the synthetic
recordings in voice_data.py; only slot_demo() can call a model, and only if you
pass it one.

    python3 solution.py
"""

from __future__ import annotations

import string
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence

from voice_checks import check_scores, check_timing
from voice_data import EQUIV, LLM_MS, TTS_FIRST_MS
from voice_reports import (
    BANDS,
    POLICIES,
    Alignment,
    Op,
    Reports,
    TurnTiming,
    band,
    compare_slots,
    count_phrase,
    edit_distance,
    extract_slots,
    latency_budget,
    naive_wer_report,
    p50,
    read_slots,
    show_turn,
)


def normalize(text: str) -> List[str]:
    """Turn a transcript into the list of words that WER compares."""
    words: List[str] = []
    for raw in unicodedata.normalize("NFKC", text).lower().split():
        token = raw.strip(string.punctuation)
        if token:
            words.extend(EQUIV.get(token, token).split())
    return words


def align(ref: Sequence[str], hyp: Sequence[str]) -> Alignment:
    """Align two word lists with unit costs and count S, D and I."""
    if not ref:
        raise ValueError("the reference is empty, so WER is undefined")
    rows, cols = len(ref), len(hyp)
    table = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        table[i][0] = i
    for j in range(cols + 1):
        table[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    ops: List[Op] = []
    i, j = rows, cols
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and table[i][j] == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1])
        ):
            kind = "=" if ref[i - 1] == hyp[j - 1] else "S"
            ops.append((kind, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and table[i][j] == table[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    kinds = [op[0] for op in ops]
    return Alignment(kinds.count("S"), kinds.count("D"), kinds.count("I"), rows, ops)


def rescore_nbest(
    nbest: Sequence[Mapping[str, Any]], boosted_terms: Sequence[str], boost: float
) -> Dict[str, Any]:
    """Add `boost` per boosted-term hit and return the best hypothesis."""
    if not nbest:
        raise ValueError("the N-best list is empty")
    check_scores(nbest, boost)
    phrases = [normalize(term) for term in boosted_terms]
    best: Dict[str, Any] = {}
    for hyp in nbest:
        words = normalize(hyp["text"])
        hits = sum(count_phrase(words, phrase) for phrase in phrases)
        score = round(hyp["acoustic"] + hyp["lm"] + boost * hits, 6)
        if not best or score > best["score"]:
            best = {**hyp, "score": score, "boost_hits": hits}
    return best


def turn_latency(
    events: Sequence[Mapping[str, Any]],
    speech_end_ms: float,
    policy: str = "final",
    min_stability: float = 0.9,
    llm_ms: float = LLM_MS,
    tts_first_ms: float = TTS_FIRST_MS,
) -> TurnTiming:
    """Response latency of one turn under the "final" or "early" policy."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; use one of {POLICIES}")
    check_timing(events, speech_end_ms, min_stability, llm_ms, tts_first_ms)
    if not events:
        raise ValueError("no stream events")
    if any(b["t_ms"] < a["t_ms"] for a, b in zip(events, events[1:])):
        raise ValueError("event times go backwards")
    final = next((event for event in events if event["is_final"]), None)
    if final is None:
        raise ValueError("no final result")

    start = final["t_ms"]
    first_audio = start + llm_ms + tts_first_ms
    restarted, wasted = False, 0
    if policy == "early":
        early = next(
            (
                event
                for event in events
                if not event["is_final"]
                and event["t_ms"] < final["t_ms"]
                and (event.get("stability") or 0) >= min_stability
            ),
            None,
        )
        if early is not None:
            if normalize(early["transcript"]) == normalize(final["transcript"]):
                start = early["t_ms"]
                first_audio = max(start + llm_ms, final["t_ms"]) + tts_first_ms
            else:
                restarted, wasted = True, 1
    latency = first_audio - speech_end_ms
    return TurnTiming(
        start,
        first_audio,
        latency,
        band(latency),
        restarted,
        wasted,
        " ".join(normalize(final["transcript"])),
    )


# Provided: the reports run on the four functions above.
_REPORTS = Reports(normalize, align, rescore_nbest, turn_latency)
term_counts = _REPORTS.term_counts
corpus_score = _REPORTS.corpus_score
sweep_rows = _REPORTS.sweep_rows
boost_sweep = _REPORTS.boost_sweep
latency_summary = _REPORTS.latency_summary
scorecard_rows = _REPORTS.scorecard_rows
remaining_errors = _REPORTS.remaining_errors
scorecard = _REPORTS.scorecard
slot_demo = _REPORTS.slot_demo
main = _REPORTS.main

__all__ = [
    "BANDS",
    "Alignment",
    "TurnTiming",
    "align",
    "band",
    "boost_sweep",
    "compare_slots",
    "corpus_score",
    "count_phrase",
    "edit_distance",
    "extract_slots",
    "latency_budget",
    "latency_summary",
    "main",
    "naive_wer_report",
    "normalize",
    "p50",
    "read_slots",
    "remaining_errors",
    "rescore_nbest",
    "scorecard",
    "scorecard_rows",
    "show_turn",
    "slot_demo",
    "sweep_rows",
    "term_counts",
    "turn_latency",
]

if __name__ == "__main__":
    main()
