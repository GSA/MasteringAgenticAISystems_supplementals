"""
Chapter 4.2 Lab: the simulated ParkPass Help traffic (provided, read-only).

Everything here is synthetic and deterministic. The clock is simulated (one
window is 30 minutes) and every conversation's outcome depends only on the seed
and the conversation ID, so every learner gets the same numbers and every release
and policy is compared on the same random draws. Standard library only.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, replace

SEED = 42
WINDOW_MIN = 30
CONV_PER_WINDOW = 1000
JUDGE_RATE = 0.10


@dataclass(frozen=True)
class Version:
    """One prompt release and the behavior the simulator gives it."""

    name: str
    p_success: float
    lat_lo: float
    lat_hi: float
    tail_p: float
    tail_s: float
    q_mean: float
    note: str


@dataclass(frozen=True)
class Record:
    """One conversation. `version` is "stable" or "canary"."""

    cid: str
    minute: float
    version: str
    success: bool
    latency_s: float
    judged: bool
    quality: float | None


@dataclass(frozen=True)
class Policy:
    """A rollout policy: rollback limits, evidence gates, and traffic stages."""

    name: str
    max_success_drop: float = 0.03
    max_p95_increase_s: float = 2.0
    max_quality_drop: float | None = 0.10
    min_requests: int = 100
    min_judged: int = 20
    z_crit: float | None = 1.645
    stages: tuple[int, ...] = (5, 25, 50)
    max_windows_per_stage: int = 6


STABLE = Version("v2.3-stable", 0.78, 1.5, 4.5, 0.03, 4.0, 0.85, note="current prompt")
RELEASES = {
    v.name: v
    for v in (
        Version(
            "v2.4-concise",
            0.80,
            1.3,
            4.3,
            0.03,
            4.0,
            0.87,
            note="shorter answers, same rules",
        ),
        Version(
            "v2.4-toolfirst",
            0.72,
            1.5,
            4.5,
            0.15,
            4.0,
            0.85,
            note="calls the booking tool before answering",
        ),
        Version(
            "v2.4-shortcut",
            0.81,
            1.5,
            4.5,
            0.03,
            4.0,
            0.70,
            note="answers without checking the fee table",
        ),
    )
}

GATED = Policy("gated")
OPS_ONLY = replace(GATED, name="ops-only", max_quality_drop=None)
NAIVE = replace(GATED, name="naive", min_requests=1, min_judged=1, z_crit=None)


def bucket(cid: str) -> int:
    """A stable 0-99 bucket for a conversation ID."""
    return int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16) % 100


def is_canary(cid: str, pct: int) -> bool:
    """Sticky split: the same conversation stays canary as `pct` grows."""
    return bucket(cid) < pct


def draws(cid: str, seed: int) -> list[float]:
    """Five random numbers that depend only on (seed, conversation ID)."""
    digest = hashlib.sha256(f"{seed}|{cid}".encode()).hexdigest()[:16]
    # A seeded simulation, not a security use of randomness.
    rng = random.Random(int(digest, 16))  # nosec B311
    return [rng.random() for _ in range(5)]


def outcome(cid: str, minute: float, version: Version, arm: str, seed: int) -> Record:
    """What happens when `version` serves conversation `cid`."""
    u = draws(cid, seed)
    tail = version.tail_s if u[2] < version.tail_p else 0
    latency = round(version.lat_lo + (version.lat_hi - version.lat_lo) * u[1] + tail, 2)
    judged = u[3] < JUDGE_RATE
    quality = None
    if judged:
        quality = round(min(1.0, max(0.0, version.q_mean + (u[4] - 0.5) * 0.30)), 3)
    return Record(cid, minute, arm, u[0] < version.p_success, latency, judged, quality)


def serve_window(w: int, pct: int, release: Version, seed: int = SEED) -> list[Record]:
    """Window `w` (30 simulated minutes) with `pct` percent sent to `release`."""
    records = []
    for j in range(CONV_PER_WINDOW):
        cid = f"PP-{w * CONV_PER_WINDOW + j:06d}"
        minute = round(w * WINDOW_MIN + j * WINDOW_MIN / CONV_PER_WINDOW, 2)
        if is_canary(cid, pct):
            records.append(outcome(cid, minute, release, "canary", seed))
        else:
            records.append(outcome(cid, minute, STABLE, "stable", seed))
    return records


def two_proportion_z(s_stable: int, n_stable: int, s_canary: int, n_canary: int):
    """Pooled two-proportion z score; positive when the canary is worse."""
    if n_stable == 0 or n_canary == 0:
        return 0.0
    pooled = (s_stable + s_canary) / (n_stable + n_canary)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_stable + 1 / n_canary))
    if se == 0:
        return 0.0
    return (s_stable / n_stable - s_canary / n_canary) / se


def minutes_to_evidence(
    daily_volume: int,
    pct: int,
    judge_rate: float,
    min_judged: int,
    min_requests: int,
    window_min: int = WINDOW_MIN,
) -> int:
    """Whole windows (in minutes) one stage needs to collect enough canary data."""
    per_min = daily_volume / 1440 * pct / 100
    need = max(min_requests / per_min, min_judged / (per_min * judge_rate))
    # round() first, so 3.9999999999999996 and 4.000000000000001 both mean 4.
    return math.ceil(round(need / window_min, 9)) * window_min


# -- The paired sample for the optional live cell ----------------------------

_PROMPT = (
    "You are the ParkPass Help assistant for a fictional state park system. "
    "Use only the policy below. {instruction}\n\n"
    "Policy:\n{{context}}\n\nQuestion: {{question}}\nAnswer:"
)
PROMPT_V23 = _PROMPT.format(
    instruction="Answer the visitor's question thoroughly, explaining every rule "
    "that applies."
)
PROMPT_V24 = _PROMPT.format(
    instruction="Answer in at most 40 words. Include every number and condition "
    "from the policy that applies."
)

# "facts" is a list of fact groups; a group is met if any of its phrases appears.
PAIRED_QUESTIONS: tuple[dict, ...] = (
    {
        "qid": "Q1",
        "question": "Can I cancel my campsite reservation and get a refund?",
        "context": "Cancellations made 3 or more days before arrival receive a full "
        "refund minus a $10 processing fee. Cancellations within 3 days of arrival "
        "forfeit the first night's fee.",
        "facts": [
            ["$10", "10 dollar", "ten dollar"],
            ["3 days", "three days", "72 hours"],
            ["first night"],
        ],
    },
    {
        "qid": "Q2",
        "question": "How many people can stay on one standard campsite?",
        "context": "Standard campsites allow up to 6 people and 2 vehicles. Extra "
        "vehicles pay $8 per night at the gate.",
        "facts": [
            ["6 people", "six people", "up to 6", "up to six"],
            ["2 vehicles", "two vehicles"],
            ["$8"],
        ],
    },
    {
        "qid": "Q3",
        "question": "Are dogs allowed on park trails?",
        "context": "Dogs are allowed on trails on a leash no longer than 6 feet. "
        "Dogs are not allowed on beaches or in park buildings.",
        "facts": [
            ["leash"],
            ["6 feet", "six feet", "6-foot", "six-foot"],
            ["beach"],
        ],
    },
    {
        "qid": "Q4",
        "question": "When can I book a summer campsite?",
        "context": "Reservations open 6 months before the arrival date at 8:00 a.m. "
        "Eastern. Holiday weekends require a 2-night minimum stay.",
        "facts": [
            ["6 months", "six months"],
            ["8:00", "8 a.m.", "8am", "8 am"],
            ["2-night", "two-night", "2 night", "two night"],
        ],
    },
)


def fact_coverage(reply: str, facts: list[list[str]]) -> float:
    """Share of fact groups with any phrase in the reply, rounded to 3 places."""
    text = reply.lower()
    met = sum(1 for group in facts if any(phrase in text for phrase in group))
    return round(met / len(facts), 3)


def word_count(text: str) -> int:
    """Words as split on whitespace."""
    return len(text.split())
