"""Synthetic recordings for Lab 7.5: six calls to a fictional water utility line.

Everything here is written by hand. No audio was recorded and no speech service
was called: the transcripts, scores, stability values and timestamps are
synthetic. Field names follow NVIDIA Riva's ``riva_asr.proto`` where it has an
equivalent (transcript, is_final, stability), simplified. The separate
"acoustic" and "lm" log-scores are teaching values: the proto reports one
confidence per alternative, not these two.
"""

from __future__ import annotations

from typing import Any, Dict, List

PRODUCER = "authored synthetic, Riva-shaped (riva_asr.proto field names, simplified)"

# The last two terms appear in no call. They are distractors.
BOOSTED_TERMS = [
    "chloramine",
    "backflow preventer",
    "hydrant",
    "turbidity",
    "curb stop",
]

# Written forms that mean the same word. On a utility line "Dr." is a street.
EQUIV = {"dr": "drive", "ft": "feet", "mr": "mister", "ok": "okay"}

LLM_MS = 300
TTS_FIRST_MS = 100
ASR_OFFLINE_MS = 800

# What the caller in U5 actually says, word for word.
VERBATIM_U5 = "the water main break is fifty feet from our gate"


def _hyp(text: str, acoustic: float, lm: float) -> Dict[str, Any]:
    return {"text": text, "acoustic": acoustic, "lm": lm}


def _interim(t_ms: int, stability: float, transcript: str) -> Dict[str, Any]:
    return {
        "t_ms": t_ms,
        "is_final": False,
        "stability": stability,
        "transcript": transcript,
    }


def _call(
    reference: str,
    nbest: List[Dict[str, Any]],
    speech_end_ms: int,
    interims: List[Dict[str, Any]],
    final_ms: int,
    slots: Dict[str, Any],
    offline: str = "",
) -> Dict[str, Any]:
    """One recorded call. The final streaming transcript is always N-best rank 1."""
    final = {
        "t_ms": final_ms,
        "is_final": True,
        "stability": None,
        "transcript": nbest[0]["text"],
    }
    return {
        "reference": reference,
        "nbest": nbest,
        "offline": offline or nbest[0]["text"],
        "speech_end_ms": speech_end_ms,
        "events": [*interims, final],
        "slots": slots,
    }


def _slots(item: Any, issue: Any, distance_ft: Any) -> Dict[str, Any]:
    return {"item": item, "issue": issue, "distance_ft": distance_ft}


UTTERANCES: Dict[str, Dict[str, Any]] = {
    "U1": _call(
        "The city added chloramine last week and now our water smells.",
        [
            _hyp(
                "The city added chlorine mean last week and now our water smells.",
                -12.0,
                -20.0,
            ),
            _hyp(
                "The city added chloramine last week and now our water smells.",
                -12.5,
                -26.0,
            ),
            _hyp(
                "The city added chlorine mean last weak and now our water smells.",
                -13.0,
                -24.0,
            ),
        ],
        2600,
        [
            _interim(900, 0.40, "the city added"),
            _interim(1800, 0.70, "the city added chlorine mean last week"),
            _interim(
                2450,
                0.92,
                "the city added chlorine mean last week and now our water smells",
            ),
        ],
        2900,
        _slots("chloramine", "water smells", None),
    ),
    "U2": _call(
        "Our landlord installed a backflow preventer in 2019.",
        [
            _hyp("Our landlord installed a backlog prevent her in 2019.", -15.0, -18.0),
            _hyp("Our landlord installed a backflow preventer in 2019.", -16.0, -27.0),
            _hyp("Our landlord installed a back flow preventer in 2019.", -16.5, -30.0),
        ],
        2400,
        [
            _interim(700, 0.35, "our landlord"),
            _interim(1500, 0.65, "our landlord installed a backlog"),
            _interim(
                2300, 0.80, "our landlord installed a backlog prevent her in 2019"
            ),
        ],
        2680,
        _slots("backflow preventer", None, None),
    ),
    "U3": _call(
        "The hydrant leaks near our front door.",
        [
            _hyp("The high rant leaks near our front door.", -14.0, -19.0),
            _hyp("The high rent leaks near our front door.", -14.5, -23.0),
            _hyp("The hi rant leaks near our front door.", -15.0, -22.0),
        ],
        2200,
        [
            _interim(800, 0.50, "the high"),
            _interim(1900, 0.95, "the high rant leaks near our front door"),
        ],
        2460,
        _slots("hydrant", "leak", None),
    ),
    "U4": _call(
        "We moved here despite the high rent last year.",
        [
            _hyp("We moved here despite the high rent last year.", -10.0, -15.0),
            _hyp("We moved here despite the hydrant last year.", -14.0, -36.0),
        ],
        2300,
        [
            _interim(900, 0.60, "we moved here despite the high rent"),
            _interim(2100, 0.93, "we moved here despite the high rent last year"),
        ],
        2560,
        _slots(None, None, None),
    ),
    # The stable interim here was right, and the final result changed it.
    "U5": _call(
        "The water main break is 50 ft from our gate.",
        [
            _hyp("The water main break is 15 ft from our gate.", -11.0, -17.0),
            _hyp("The water main break is 50 ft from our gate.", -11.5, -17.2),
        ],
        2500,
        [
            _interim(1000, 0.55, "the water main break"),
            _interim(2200, 0.91, "the water main break is 50 ft from our gate"),
        ],
        2780,
        _slots("water main", "break", 50),
        offline="The water main break is 50 ft from our gate.",
    ),
    "U6": _call(
        "Mr. Okafor said to call if the meter spins.",
        [
            _hyp("Mister Okafor said to call if the meter spins.", -9.0, -14.0),
            _hyp("Mister O'Kafor said to call if the meter spins.", -9.5, -19.0),
        ],
        2800,
        [
            _interim(1000, 0.45, "mister okafor said"),
            _interim(2650, 0.97, "mister okafor said to call if the meter spins"),
        ],
        3040,
        _slots("meter", "meter spins", None),
    ),
}
