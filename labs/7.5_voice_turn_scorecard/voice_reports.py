"""Provided code for Lab 7.5: types, helpers, reports and the optional model step.

There is nothing to edit here. starter.py and solution.py both use this file and
hand it their own four functions, so the reports score your work, not ours.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from voice_checks import check_utterances, require_number
from voice_data import (
    ASR_OFFLINE_MS,
    BOOSTED_TERMS,
    LLM_MS,
    PRODUCER,
    TTS_FIRST_MS,
    UTTERANCES,
    VERBATIM_U5,
)

NATURAL_MAX_MS = 400
ACCEPTABLE_MAX_MS = 1000
BANDS = ("natural", "acceptable", "sluggish")
POLICIES = ("final", "early")
DEFAULT_BOOSTS = (0, 5, 10, 20, 40)

Calls = Mapping[str, Dict[str, Any]]
ALL_CALLS: Calls = MappingProxyType(UTTERANCES)  # read-only default

SLOT_SCHEMA = {
    "type": "object",
    "properties": {
        "item": {"type": ["string", "null"]},
        "issue": {"type": ["string", "null"]},
        "distance_ft": {"type": ["number", "null"]},
    },
    "required": ["item", "issue", "distance_ft"],
}
SLOT_PROMPT = (
    "A caller to a water utility service line said: «{text}». Extract exactly what "
    "was said; do not correct it. item is the thing the caller names, issue is the "
    "problem reported, and distance_ft is a distance in feet. Use null for anything "
    "that was not said."
)

Op = Tuple[str, Optional[str], Optional[str]]


@dataclass(frozen=True)
class Alignment:
    """Word-level alignment of a hypothesis against a reference."""

    subs: int
    dels: int
    ins: int
    n_ref: int
    ops: List[Op]

    @property
    def errors(self) -> int:
        """Substitutions + deletions + insertions."""
        return self.subs + self.dels + self.ins

    @property
    def wer(self) -> float:
        """Word error rate. It can be above 1.0."""
        return self.errors / self.n_ref


@dataclass(frozen=True)
class TurnTiming:
    """When the agent started working and when the caller first heard audio."""

    agent_start_ms: float
    first_audio_ms: float
    latency_ms: float
    band: str
    restarted: bool
    wasted_llm_calls: int
    committed_text: str


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Fewest word substitutions, deletions and insertions (the total only)."""
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def count_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> int:
    """How many positions in `tokens` start a copy of `phrase`."""
    size = len(phrase)
    if size == 0:
        return 0
    return sum(
        list(tokens[i : i + size]) == list(phrase)
        for i in range(len(tokens) - size + 1)
    )


def band(ms: float) -> str:
    """Turn-taking band for one response latency in milliseconds."""
    require_number("latency_ms", ms)
    if ms <= NATURAL_MAX_MS:
        return "natural"
    return "acceptable" if ms <= ACCEPTABLE_MAX_MS else "sluggish"


def p50(values: Sequence[float]) -> float:
    """Nearest-rank median: the sorted value at index ceil(0.5 * n) - 1."""
    if not values:
        raise ValueError("no values to summarize")
    ordered = sorted(require_number("value", value) for value in values)
    return ordered[math.ceil(0.5 * len(ordered)) - 1]


def _term_hits(text: str, terms: Sequence[str]) -> List[str]:
    """Each copy of a term in `text`, matched on whole words (display only)."""
    found: List[str] = []
    for term in terms:
        pattern = rf"(?<!\w){re.escape(term.lower())}(?!\w)"
        found.extend([term] * len(re.findall(pattern, text.lower())))
    return found


# ----------------------------------------------------------------------------
# We Do views (these work before you write anything)
# ----------------------------------------------------------------------------


def show_turn(
    uid: str,
    boosted_terms: Sequence[str] = (),
    boost: Optional[float] = None,
    utterances: Calls = ALL_CALLS,
) -> None:
    """Print one call: reference, scored N-best list and stream events."""
    utt = utterances[uid]
    check_utterances({uid: utt})
    print(f"\n{uid} (synthetic recording)")
    print(f"  said: {utt['reference']}")
    extra = "" if boost is None else f"  with boost {boost:g}"
    print(f"  rank  acoustic      LM   total{extra}  text")
    for rank, hyp in enumerate(utt["nbest"], 1):
        total = hyp["acoustic"] + hyp["lm"]
        hits = _term_hits(hyp["text"], boosted_terms)
        column = ""
        if boost is not None:
            column = f"  {total + boost * len(hits):>{len(extra) - 2}.1f}"
        print(
            f"  {rank:>4}  {hyp['acoustic']:>8.1f}  {hyp['lm']:>6.1f}  "
            f"{total:>6.1f}{column}  {hyp['text']}"
        )
        if boosted_terms:
            print(f"        boosted terms in it: {', '.join(hits) or 'none'}")
    print(f"  stream events (the caller stopped at {utt['speech_end_ms']} ms):")
    for event in utt["events"]:
        kind = "FINAL" if event["is_final"] else "interim"
        stability = event["stability"]
        shown = "-" if stability is None else f"{stability:.2f}"
        print(
            f"  {event['t_ms']:>6} ms  {kind:<7}  stability {shown:<4}  "
            f"{event['transcript']}"
        )


def naive_wer_report(utterances: Calls = ALL_CALLS) -> Dict[str, Any]:
    """Count errors with no normalization: split on spaces and compare."""
    check_utterances(utterances)
    errors: Dict[str, int] = {}
    words = 0
    print("\nNaive count (split on spaces; capitals and punctuation kept):")
    for uid, utt in utterances.items():
        ref = utt["reference"].split()
        errors[uid] = edit_distance(ref, utt["nbest"][0]["text"].split())
        words += len(ref)
        print(f"  {uid}  {errors[uid]} errors in {len(ref)} words")
    total = sum(errors.values())
    print(f"  all calls: {total}/{words} = {total / words:.1%}")
    written = UTTERANCES["U5"]["reference"].split()
    verbatim = edit_distance(written, VERBATIM_U5.split())
    print(
        f"  U5 typed word for word ('{VERBATIM_U5}') against the written "
        f"reference: {verbatim}/{len(written)}"
    )
    return {
        "per_utterance": errors,
        "errors": total,
        "n_ref": words,
        "verbatim_u5": verbatim,
    }


def latency_budget() -> int:
    """Print the chapter's stage ranges beside this lab's constants."""
    waits = [
        event["t_ms"] - utt["speech_end_ms"]
        for utt in UTTERANCES.values()
        for event in utt["events"]
        if event["is_final"]
    ]
    offline = ASR_OFFLINE_MS + LLM_MS + TTS_FIRST_MS
    print("\nStage             Chapter's range    This lab (synthetic)")
    print(
        f"Streaming ASR     80-160 ms chunks   final result {min(waits)}-"
        f"{max(waits)} ms after speech ends"
    )
    print(f"LLM               100-500 ms         {LLM_MS} ms")
    print(f"TTS first audio   100-200 ms         {TTS_FIRST_MS} ms")
    print(f"Offline ASR       not given          {ASR_OFFLINE_MS} ms")
    print(
        f"Bands: natural <= {NATURAL_MAX_MS} ms, acceptable <= "
        f"{ACCEPTABLE_MAX_MS} ms, sluggish above."
    )
    print(
        f"An offline turn: {ASR_OFFLINE_MS} + {LLM_MS} + {TTS_FIRST_MS} = "
        f"{offline} ms -> {band(offline).upper()}"
    )
    return offline


# ----------------------------------------------------------------------------
# Optional model step (the only code that can call a model)
# ----------------------------------------------------------------------------


def extract_slots(llm: Any, transcript: str) -> Any:
    """Ask the model for the work-order fields. At most 2 calls."""
    prompt = SLOT_PROMPT.format(text=transcript)
    return llm.generate_json(prompt, SLOT_SCHEMA, retries=1)


def read_slots(llm: Any, transcript: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """(fields, "") or (None, reason) when the call or the reply is unusable."""
    # Imported here so that the offline parts of the lab never need labkit.
    from labkit.errors import LabkitError  # pylint: disable=import-outside-toplevel

    try:
        return extract_slots(llm, transcript), ""
    except LabkitError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def compare_slots(
    expected: Mapping[str, Any], got: Optional[Mapping[str, Any]]
) -> Dict[str, str]:
    """MATCH or DIFF per field. A missing or unreadable value is always DIFF."""
    marks = {}
    for key, want in expected.items():
        matched = False
        if got is not None and key in got:
            have = got[key]
            if want is None:
                matched = have is None
            elif isinstance(want, str):
                matched = isinstance(have, str) and bool(_term_hits(have, [want]))
            else:
                matched = not isinstance(have, bool) and have == want
        marks[key] = "MATCH" if matched else "DIFF"
    return marks


def _fill_order(llm: Any, text: str, expected: Mapping[str, Any]) -> Dict[str, Any]:
    """Read one transcript with the model and print each field's verdict."""
    got, reason = read_slots(llm, text)
    marks = compare_slots(expected, got)
    if got is None:
        print(f"  NO READING, counted as DIFF ({reason})")
    else:
        for key, mark in marks.items():
            print(
                f"  {key:<12} model {got.get(key)!r}, caller said "
                f"{expected[key]!r}: {mark}"
            )
    return {"got": got, "marks": marks}


# ----------------------------------------------------------------------------
# Reports built on your four functions
# ----------------------------------------------------------------------------


class Reports:
    """The boost sweep and scorecard, computed with the functions you pass in."""

    def __init__(
        self,
        normalize: Callable[..., List[str]],
        align: Callable[..., Alignment],
        rescore_nbest: Callable[..., Dict[str, Any]],
        turn_latency: Callable[..., TurnTiming],
    ) -> None:
        self.normalize = normalize
        self.align = align
        self.rescore_nbest = rescore_nbest
        self.turn_latency = turn_latency

    def term_counts(
        self, ref_text: str, hyp_text: str, terms: Sequence[str]
    ) -> Tuple[int, int, int]:
        """(domain terms in the reference, terms missed, false terms inserted)."""
        ref, hyp = self.normalize(ref_text), self.normalize(hyp_text)
        ref_terms = misses = false_alarms = 0
        for term in terms:
            phrase = self.normalize(term)
            said, heard = count_phrase(ref, phrase), count_phrase(hyp, phrase)
            ref_terms += said
            misses += said - min(said, heard)
            false_alarms += max(0, heard - said)
        return ref_terms, misses, false_alarms

    def corpus_score(
        self, texts: Mapping[str, str], utterances: Calls
    ) -> Dict[str, int]:
        """Corpus totals for one recognizer output per call."""
        totals = dict.fromkeys(
            ("errors", "n_ref", "ref_terms", "misses", "false_alarms"), 0
        )
        for uid, utt in utterances.items():
            result = self.align(
                self.normalize(utt["reference"]), self.normalize(texts[uid])
            )
            ref_terms, misses, false_alarms = self.term_counts(
                utt["reference"], texts[uid], BOOSTED_TERMS
            )
            totals["errors"] += result.errors
            totals["n_ref"] += result.n_ref
            totals["ref_terms"] += ref_terms
            totals["misses"] += misses
            totals["false_alarms"] += false_alarms
        return totals

    def chosen_texts(self, boost: float, utterances: Calls) -> Dict[str, str]:
        """The text the rescored recognizer returns for each call."""
        return {
            uid: self.rescore_nbest(utt["nbest"], BOOSTED_TERMS, boost)["text"]
            for uid, utt in utterances.items()
        }

    def _change_note(self, boost: float, utterances: Calls) -> str:
        """What `boost` changed compared with no boost."""
        notes = []
        for uid, utt in utterances.items():
            reference = self.normalize(utt["reference"])
            before = self.rescore_nbest(utt["nbest"], BOOSTED_TERMS, 0)
            after = self.rescore_nbest(utt["nbest"], BOOSTED_TERMS, boost)
            top = [
                hyp
                for hyp in utt["nbest"]
                if self.rescore_nbest([hyp], BOOSTED_TERMS, boost)["score"]
                == after["score"]
            ]
            if len(top) > 1:
                notes.append(f"{uid} tie at {after['score']:.1f}, earlier rank kept")
            elif after["text"] != before["text"]:
                old = self.align(reference, self.normalize(before["text"]))
                new = self.align(reference, self.normalize(after["text"]))
                if new.errors == 0:
                    notes.append(f"{uid} fixed")
                elif new.errors > old.errors:
                    notes.append(f"{uid} broken (S{new.subs} D{new.dels} I{new.ins})")
                else:
                    notes.append(f"{uid} changed")
        return "; ".join(notes) or "none"

    def sweep_rows(
        self,
        boosts: Sequence[float] = DEFAULT_BOOSTS,
        utterances: Calls = ALL_CALLS,
    ) -> List[Dict[str, Any]]:
        """One row of corpus totals per boost value."""
        check_utterances(utterances)
        if not boosts:
            raise ValueError("no boost values to sweep")
        return [
            {
                "boost": boost,
                **self.corpus_score(self.chosen_texts(boost, utterances), utterances),
                "change": self._change_note(boost, utterances),
            }
            for boost in boosts
        ]

    def boost_sweep(
        self,
        boosts: Sequence[float] = DEFAULT_BOOSTS,
        utterances: Calls = ALL_CALLS,
    ) -> List[Dict[str, Any]]:
        """Print the sweep table. WER is total errors over total reference words."""
        try:
            rows = self.sweep_rows(boosts, utterances)
        except NotImplementedError as exc:
            print(f"boost_sweep waits for {exc}")
            return []
        print("\n| Boost | WER (errors/words) | Term misses | False terms | Change |")
        print("|---|---|---|---|---|")
        for row in rows:
            print(
                f"| {row['boost']:g} | {row['errors'] / row['n_ref']:.1%} "
                f"({row['errors']}/{row['n_ref']}) "
                f"| {row['misses']}/{row['ref_terms']} "
                f"| {row['false_alarms']} | {row['change']} |"
            )
        return rows

    def latency_summary(
        self,
        policy: str,
        min_stability: float = 0.9,
        utterances: Calls = ALL_CALLS,
    ) -> Dict[str, Any]:
        """Latency of every call under one policy: "final", "early" or "offline"."""
        check_utterances(utterances)
        latencies: Dict[str, float] = {}
        wasted = 0
        for uid, utt in utterances.items():
            if policy == "offline":
                latencies[uid] = ASR_OFFLINE_MS + LLM_MS + TTS_FIRST_MS
                continue
            timing = self.turn_latency(
                utt["events"], utt["speech_end_ms"], policy, min_stability
            )
            latencies[uid] = timing.latency_ms
            wasted += timing.wasted_llm_calls
        bands = [band(value) for value in latencies.values()]
        return {
            "latencies": latencies,
            "p50": p50(list(latencies.values())),
            "max": max(latencies.values()),
            **{name: bands.count(name) for name in BANDS},
            "wasted": wasted,
        }

    def scorecard_rows(
        self, boost: float = 20, utterances: Calls = ALL_CALLS
    ) -> List[Dict[str, Any]]:
        """Accuracy and latency for five speech configurations."""
        check_utterances(utterances)
        require_number("boost", boost, minimum=None)
        streaming = f"streaming, boost {boost:g}"
        configs = [
            ("streaming, no boost, wait for final", 0, "final", 0.9),
            (f"{streaming}, wait for final", boost, "final", 0.9),
            (f"{streaming}, early commit >= 0.90", boost, "early", 0.9),
            (f"{streaming}, early commit >= 0.60", boost, "early", 0.6),
            ("offline batch, no boost", None, "offline", 0.9),
        ]
        rows = []
        for name, used_boost, policy, min_stability in configs:
            if used_boost is None:
                texts = {uid: utt["offline"] for uid, utt in utterances.items()}
            else:
                texts = self.chosen_texts(used_boost, utterances)
            timing = self.latency_summary(policy, min_stability, utterances)
            rows.append(
                {"name": name, **self.corpus_score(texts, utterances), **timing}
            )
        return rows

    def remaining_errors(
        self, boost: float = 20, utterances: Calls = ALL_CALLS
    ) -> List[str]:
        """The words that are still wrong, call by call, at one boost value."""
        check_utterances(utterances)
        lines = []
        for uid, text in self.chosen_texts(boost, utterances).items():
            result = self.align(
                self.normalize(utterances[uid]["reference"]), self.normalize(text)
            )
            said: List[str] = []
            heard: List[str] = []
            for kind, ref_word, hyp_word in [*result.ops, ("=", None, None)]:
                if kind != "=":
                    said += [ref_word] if ref_word else []
                    heard += [hyp_word] if hyp_word else []
                elif said or heard:
                    lines.append(
                        f"{uid}: said '{' '.join(said)}', recognizer wrote "
                        f"'{' '.join(heard)}' (this turn's WER {result.wer:.0%})"
                    )
                    said, heard = [], []
        return lines

    def scorecard(
        self, boost: float = 20, utterances: Calls = ALL_CALLS
    ) -> List[Dict[str, Any]]:
        """Print the scorecard, its assumptions and what is still wrong."""
        try:
            rows = self.scorecard_rows(boost, utterances)
            still_wrong = self.remaining_errors(boost, utterances)
        except NotImplementedError as exc:
            print(f"scorecard waits for {exc}")
            return []
        print(f"\nScorecard: {len(utterances)} calls, {PRODUCER}")
        print(
            "| Configuration | WER | Term misses | False terms | p50 ms | max ms "
            "| natural/acceptable/sluggish | wasted LLM calls |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for row in rows:
            print(
                f"| {row['name']} | {row['errors'] / row['n_ref']:.1%} "
                f"({row['errors']}/{row['n_ref']}) "
                f"| {row['misses']}/{row['ref_terms']} "
                f"| {row['false_alarms']} | {row['p50']} | {row['max']} "
                f"| {row['natural']}/{row['acceptable']}/{row['sluggish']} "
                f"| {row['wasted']} |"
            )
        print(
            "Notes: latency is first audio minus end of speech. The stream events "
            "were recorded without boost; the table assumes boost changes words, not "
            "timing or whether a stable interim matched the final. The offline row "
            "has no boost, so compare its WER with the no-boost row."
        )
        print(f"Still wrong with boost {boost:g}:")
        for line in still_wrong or ["nothing"]:
            print(f"  {line}")
        return rows

    def slot_demo(
        self, llm: Any, utterances: Calls = ALL_CALLS
    ) -> List[Dict[str, Any]]:
        """Fill work-order fields from three transcripts (3 calls, 6 with retries)."""
        if llm is None:
            print("SKIP: no model backend. This optional step needs one.")
            return []
        check_utterances(utterances)
        u2, u5 = utterances["U2"], utterances["U5"]
        try:
            boosted = self.rescore_nbest(u2["nbest"], BOOSTED_TERMS, 20)["text"]
        except NotImplementedError as exc:
            print(f"slot_demo waits for {exc}")
            return []
        cases = [
            ("U2", "rank 1, no boost", u2["nbest"][0]["text"]),
            ("U2", "boost 20", boosted),
            ("U5", "rank 1", u5["nbest"][0]["text"]),
        ]
        rows = []
        for uid, label, text in cases:
            print(f'\n{uid} ({label}): "{text}"')
            reading = _fill_order(llm, text, utterances[uid]["slots"])
            rows.append({"case": f"{uid} {label}", **reading})
        return rows

    def main(self) -> None:
        """Run the We Do steps, then whatever your TODOs allow."""
        show_turn("U2")
        naive_wer_report()
        latency_budget()
        show_turn("U1", BOOSTED_TERMS)
        final = {"t_ms": 1, "is_final": True, "stability": None, "transcript": "ok"}
        one = [{"text": "ok", "acoustic": -1.0, "lm": -1.0}]
        probes = (
            lambda: self.normalize("ok"),
            lambda: self.align(["ok"], ["ok"]),
            lambda: self.rescore_nbest(one, [], 0),
            lambda: self.turn_latency([final], 0),
        )
        print()
        for number, probe in enumerate(probes, 1):
            try:
                probe()
            except NotImplementedError as exc:
                if str(exc) == f"TODO {number}":
                    print(f"TODO {number} not done")
                else:
                    print(f"TODO {number} cannot run until {exc} is done")
            else:
                print(f"TODO {number} runs (python3 test_lab.py checks the answers)")
        self.boost_sweep()
        self.scorecard()
