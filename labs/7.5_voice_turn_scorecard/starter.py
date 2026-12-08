"""
Chapter 7.5 Lab: score a voice agent's speech front end.

Edit the four functions marked TODO. The helpers and reports are provided in
voice_reports.py, the input checks in voice_checks.py and the synthetic
recordings in voice_data.py. Everything runs offline; only slot_demo() can call
a model, and only if you pass it one.

    python3 starter.py     # the We Do steps, then the state of your TODOs
    python3 test_lab.py    # the self-check
"""

from __future__ import annotations

# Some imports below are unused until you write your TODOs.
# pylint: disable=unused-import
import string  # noqa: F401  (TODO 1)
import unicodedata  # noqa: F401  (TODO 1)
from typing import Any, Dict, List, Mapping, Sequence

from voice_checks import check_scores, check_timing  # noqa: F401  (TODO 3 and 4)
from voice_data import EQUIV, LLM_MS, TTS_FIRST_MS  # noqa: F401  (TODO 1 and 4)
from voice_reports import (  # noqa: F401  (Op and POLICIES: TODO 2 and 4)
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
    """Turn a transcript into the list of words that WER compares.

    TODO 1, in this order:
    apply unicodedata.normalize("NFKC", ...) and then lower(); split on
    whitespace; strip leading and trailing string.punctuation from each word and
    drop the empty ones; replace a word found in EQUIV with its value split on
    spaces. Never turn digits into words or words into digits.
    """
    raise NotImplementedError("TODO 1")


def align(ref: Sequence[str], hyp: Sequence[str]) -> Alignment:
    """Align two word lists with unit costs and count S, D and I.

    TODO 2: raise ValueError when ref is empty. Build the full Levenshtein
    table, then walk back from the bottom-right corner, preferring the diagonal
    step whenever the table allows it, then deletion, then insertion. Return an
    Alignment(subs, dels, ins, n_ref, ops) whose ops run from first word to last
    as (op, ref_word, hyp_word), with op one of "=", "S", "D", "I" and None for
    the missing side.
    """
    raise NotImplementedError("TODO 2")


def rescore_nbest(
    nbest: Sequence[Mapping[str, Any]], boosted_terms: Sequence[str], boost: float
) -> Dict[str, Any]:
    """Add `boost` per boosted-term hit and return the best hypothesis.

    TODO 3: raise ValueError on an empty list, then call
    check_scores(nbest, boost). For each hypothesis, hits is the sum over the
    terms of count_phrase(normalize(text), normalize(term)), and
    score = round(acoustic + lm + boost * hits, 6). Return a copy of the best
    hypothesis with "score" and "boost_hits" added. A later hypothesis wins only
    with a strictly greater score. A negative boost is allowed.
    """
    raise NotImplementedError("TODO 3")


def turn_latency(
    events: Sequence[Mapping[str, Any]],
    speech_end_ms: float,
    policy: str = "final",
    min_stability: float = 0.9,
    llm_ms: float = LLM_MS,
    tts_first_ms: float = TTS_FIRST_MS,
) -> TurnTiming:
    """Response latency of one turn under the "final" or "early" policy.

    TODO 4: raise ValueError for a policy not in POLICIES. Call
    check_timing(events, speech_end_ms, min_stability, llm_ms, tts_first_ms),
    then raise ValueError if there are no events, if t_ms ever decreases, or if
    there is no final result. Call the first final result F.

    * "final": the agent starts at F["t_ms"].
    * "early": take the first interim with t_ms before F["t_ms"] and stability
      at least min_stability (a stability of None or 0.0 means "not set").
        - no such interim: behave like "final";
        - normalize() of its text equals normalize() of F's: start at the
          interim's t_ms, and first audio is
          max(start + llm_ms, F["t_ms"]) + tts_first_ms;
        - otherwise: restarted=True, wasted_llm_calls=1, start at F["t_ms"].

    In every other case first audio is start + llm_ms + tts_first_ms.
    latency_ms is first audio minus speech_end_ms, band is band(latency_ms), and
    committed_text is " ".join(normalize(F["transcript"])).
    Return TurnTiming(agent_start_ms, first_audio_ms, latency_ms, band,
    restarted, wasted_llm_calls, committed_text).
    """
    raise NotImplementedError("TODO 4")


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
