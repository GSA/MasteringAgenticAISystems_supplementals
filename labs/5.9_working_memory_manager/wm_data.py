"""
Chapter 5.9 lab data. Provided: read it, you do not need to edit it.

The types, constants, prompts, the 40-turn Larch County session, and the small
text rules (token count, identifiers, importance). All data is synthetic.
Your code gets these names through wm_env.py.

Token counts are word-tokens, len(text.split()): a fixed, offline stand-in for a
real tokenizer, so every eviction can be checked by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

BLOCK = 5  # turns summarized together
TURN_TOKENS = 60
PIN_AT = 3  # a sentence with this importance score or more is pinned
MAX_RATIO = 0.35  # a summary may be at most this fraction of its source
TIER_SPLIT = {"ledger": 10, "summaries": 10, "page_in": 10}  # percent of history
STRATEGIES = {
    "truncation": "truncation",
    "importance": "importance-weighted",
    "running": "running summary",
    "hierarchical": "hierarchical (yours)",
}
SECTIONS = {  # in prompt order: key facts first, the current turn last
    "pinned": "Pinned facts",
    "summaries": "Earlier (summarized)",
    "recalled": "Recalled from archive",
    "recent": "Recent turns",
}
SUMMARY_PROMPT = (
    "Summarize these help-desk turns for an agent's working memory in at most "
    "{max_words} words. Copy every identifier, code, and time exactly as written. "
    "Do not add anything that is not in the turns.\n\nTurns:\n{source}\n\nSummary:"
)
RETRY_SUFFIX = (
    "\n\nYour previous summary had problems. Missing: {missing}. Not in the turns: "
    "{unsupported}. Length ratio {ratio} (limit 0.35). Write a corrected summary."
)
HANDOFF_PROMPT = (
    "You are a service-desk copilot. Use only the working memory below.\n\n"
    "{memory}\n\nWrite the handoff note in at most 120 words. End with one line: "
    "ORIGINAL ERROR CODE: <code>"
)


@dataclass
class Turn:
    """One exchange; `text` is what it costs in the prompt."""

    t: int
    user: str
    assistant: str
    text: str


@dataclass
class Probe:
    """A fact the handoff should still hold."""

    id: str
    needle: str  # the fact is "kept" if the context contains this text
    origin: int


@dataclass
class Budget:
    """How one context window is divided, in word-tokens."""

    window: int
    system: int
    task: int
    output: int
    safety: int
    history: int
    ledger: int  # cap for pinned sentences
    summaries: int
    page_in: int  # cap for turns recalled from the archive
    recent: int


@dataclass
class LedgerEntry:
    """One pinned sentence."""

    turn: int
    text: str
    score: int


@dataclass
class Summary:
    """The stored summary of one block of turns."""

    block_id: str
    text: str
    status: str


@dataclass
class MemoryState:
    """Everything the agent keeps between turns."""

    ledger: list = field(default_factory=list)  # LedgerEntry, oldest first
    summaries: list = field(default_factory=list)  # Summary, oldest first
    recent: list = field(default_factory=list)  # Turn; the current turn is last
    archive: dict = field(default_factory=dict)  # turn number -> Turn


@dataclass
class Context:
    """What goes into the prompt this turn, and what was left out."""

    sections: dict  # the four SECTIONS keys -> list of (key, text)
    tokens: int
    evicted: list  # e.g. "ledger:T03", "summary:B1", "recall:T07", "recent:T31"


@dataclass
class SummaryCheck:
    """The result of validating one summary against its source."""

    coverage: float
    missing: list
    unsupported: list
    ratio: float
    ok: bool


@dataclass
class CompactResult:
    """What was stored for one block, and how it got there."""

    text: str
    status: str  # accepted, regenerated, patched, or replaced
    check: SummaryCheck
    calls: int  # summarizer requests this block needed


@dataclass
class SessionResult:
    """A replayed session: the last context and the history of each turn."""

    context: Context
    text: str
    events: list  # (turn, block_id) for each compaction
    statuses: dict  # block_id -> status
    trace: list  # (turn, tokens, evicted) for every turn


class BudgetError(ValueError):
    """The current turn does not fit its tier."""


DEFAULT_BUDGET = Budget(2000, 150, 50, 400, 300, 1100, 110, 110, 110, 770)

_FILLER = (
    "the sync log shows another routine retry and the upload queue is unchanged"
).split()
_SCRIPT = {
    1: (
        "Hi, my field tablet stopped syncing inspection forms this morning.",
        "Sorry to hear that. I will help you work through it step by step.",
    ),
    2: ("Remember this: my asset tag is TAB-40917.", "Got it, I have the asset tag."),
    3: (
        "Write this down: I am on a contractor account with read-only access.",
        "Understood, that limits which settings you can change.",
    ),
    5: (
        "Important: do not factory reset the tablet because it holds 23 unsynced "
        "inspection forms.",
        "Agreed, a factory reset is off the table.",
    ),
    7: (
        "The screen shows error code SYNC-E214 every time the upload starts.",
        "That code usually points to a connection problem.",
    ),
    12: (
        "Clearing the cache sounds safer than reinstalling.",
        "Then we agreed to clear the app cache before any reinstall.",
    ),
    16: (
        "The forms must reach the county server by Friday 17:00, that is a hard "
        "deadline.",
        "Noted, I will keep the deadline in mind.",
    ),
    21: (
        "My supervisor says field tablets route through gateway GW-3.",
        "Good to know, I will check the gateway logs.",
    ),
    27: (
        "I compared the tablet clock with my phone.",
        "The tablet clock was 9 minutes fast, which makes the server reject the "
        "upload token.",
    ),
    28: ("I set the clock to automatic time.", "Great, please retry the upload."),
    36: (
        "The upload went through and the forms are on the server.",
        "Excellent, the sync is working again.",
    ),
    37: (
        "Should I keep the clock on automatic time?",
        "Yes, keep automatic time on for all field tablets.",
    ),
}
_LAST_ASK = "Draft the handoff note now, and remind me of the original error code."


def _make_turn(t: int) -> Turn:
    if t == 40:
        return Turn(t, _LAST_ASK, "", f"[T40] User: {_LAST_ASK}")
    user, assistant = _SCRIPT.get(t) or (
        f"Step {t} is finished and the tablet still shows the spinning sync icon.",
        "Thanks, let us try the next routine check on the list.",
    )
    words = f"[T{t:02d}] User: {user} Assistant: {assistant} Tool log:".split()
    words += [_FILLER[i % len(_FILLER)] for i in range(TURN_TOKENS - len(words))]
    return Turn(t, user, assistant, " ".join(words))


TURNS = [_make_turn(t) for t in range(1, 41)]
PROBES = [
    Probe("F1", "TAB-40917", 2),
    Probe("F2", "contractor account", 3),
    Probe("F3", "factory reset", 5),
    Probe("F4", "SYNC-E214", 7),
    Probe("F5", "app cache", 12),
    Probe("F6", "Friday 17:00", 16),
    Probe("F7", "GW-3", 21),
    Probe("F8", "9 minutes fast", 27),
]


def count_tokens(text: str) -> int:
    """Word-tokens: the lab's deterministic token estimator."""
    return len(text.split())


def critical_terms(text: str) -> list[str]:
    """Identifiers and clock times, each once, in order of first appearance."""
    found = re.findall(r"\b[A-Z]{2,}-[A-Z]?\d+\b|\b\d{1,2}:\d{2}\b", text)
    return list(dict.fromkeys(found))


SOURCE_TERMS = critical_terms("\n".join(turn.text for turn in TURNS))


def sentences(turn: Turn) -> list[str]:
    """The user's sentences, then the assistant's."""
    parts = (turn.user.strip(), turn.assistant.strip())
    return [s for part in parts if part for s in re.split(r"(?<=[.!?])\s+", part)]


def importance(sentence: str) -> int:
    """Marker count: emphasis +3, each commitment word +2, an identifier +1."""
    low = sentence.lower()
    score = 3 if re.search(r"\b(remember this|important:|write this down)", low) else 0
    for marker in ("we agreed", "do not", "must", "deadline"):
        score += 2 if re.search(rf"\b{marker}\b", low) else 0
    return score + (1 if re.search(r"\b[A-Z]{2,}-[A-Z]?\d+\b", sentence) else 0)


def wants_recall(query: str) -> bool:
    """True when the user points back at something said earlier."""
    cues = ("earlier", "original", "at the start", "you said", "remind me")
    return any(cue in query.lower() for cue in cues)
