"""
Chapter 5.9 lab engine. Provided: read it, you do not need to edit it.

Archive search, the two summarizers, the validate-and-route step, the turn by
turn session driver, and the three baseline strategies. Your code gets these
names through wm_env.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
_KIT = HERE.parent / "_kit"
if str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position
from labkit.text import TfidfIndex  # noqa: E402
from wm_data import (  # noqa: E402
    BLOCK,
    DEFAULT_BUDGET,
    MAX_RATIO,
    PIN_AT,
    PROBES,
    RETRY_SUFFIX,
    SECTIONS,
    SOURCE_TERMS,
    STRATEGIES,
    SUMMARY_PROMPT,
    TURNS,
    Budget,
    CompactResult,
    Context,
    LedgerEntry,
    MemoryState,
    SessionResult,
    Summary,
    SummaryCheck,
    Turn,
    count_tokens,
    critical_terms,
    importance,
    sentences,
)


def search_archive(archive: dict, query: str, k: int = 3) -> list[int]:
    """Turn numbers of the best BM25 matches in the archive, best first."""
    index = TfidfIndex({f"T{t:02d}": turn.text for t, turn in archive.items()})
    return [int(doc_id[1:]) for doc_id, _score in index.bm25(query, k)]


def _load_fixture(name: str) -> dict:
    return json.loads((HERE / "fixtures" / name).read_text(encoding="utf-8"))


class FixtureSummarizer:
    """Hand-written summaries (not model output), for offline runs and tests."""

    can_retry = False

    def __init__(self) -> None:
        self.summaries = _load_fixture("summaries_fixture.json")["summaries"]

    def __call__(self, block_id: str, source: str) -> str:
        return self.summaries[block_id]


class LiveSummarizer:
    """Model summaries: at most one first try and one retry per block."""

    can_retry = True

    def __init__(self, llm: Any, max_words: int = 30):
        self.llm = llm
        self.max_words = max_words
        self.first: dict[str, str] = {}
        self.second: dict[str, str] = {}

    def _prompt(self, source: str) -> str:
        return SUMMARY_PROMPT.format(max_words=self.max_words, source=source)

    def _ask(self, prompt: str) -> str:
        reply = self.llm.generate(prompt).strip()
        if not reply:
            raise RuntimeError("empty summary; delete .labkit_cache/ and try again")
        return reply

    def __call__(self, block_id: str, source: str) -> str:
        if block_id not in self.first:
            self.first[block_id] = self._ask(self._prompt(source))
        return self.first[block_id]

    def retry(self, block_id: str, source: str, check: SummaryCheck) -> str:
        """Ask once more, naming what was wrong."""
        if block_id not in self.second:
            problems = RETRY_SUFFIX.format(
                missing=", ".join(check.missing) or "none",
                unsupported=", ".join(check.unsupported) or "none",
                ratio=check.ratio,
            )
            self.second[block_id] = self._ask(self._prompt(source) + problems)
        return self.second[block_id]


def block_turns(block_id: str) -> list[Turn]:
    """B1 is turns 1-5, B2 is turns 6-10, and so on."""
    number = int(block_id[1:])
    return TURNS[(number - 1) * BLOCK : number * BLOCK]


def block_source(block: list[Turn]) -> str:
    """The text a summary of this block must be faithful to."""
    return "\n".join(turn.text for turn in block)


def _quotes(block: list[Turn], terms: list[str]) -> list[str]:
    return [
        f"[T{turn.t:02d}] {sentence}"
        for turn in block
        for sentence in sentences(turn)
        if any(term in sentence for term in terms)
    ]


def compact(
    block_id: str, block: list[Turn], summarizer: Any, validate: Callable
) -> CompactResult:
    """Summarize a block, validate it, and route a failure.

    accepted / regenerated: the first try / one retry passes. replaced: it adds
    a term or is too long, so quote the source instead. patched: it only drops
    terms, so append the source sentences that hold them.
    """
    source = block_source(block)
    text = summarizer(block_id, source)
    check = validate(source, text)
    if check.ok:
        return CompactResult(text, "accepted", check, 1)
    calls = 1
    if summarizer.can_retry:
        text = summarizer.retry(block_id, source, check)
        check = validate(source, text)
        calls = 2
        if check.ok:
            return CompactResult(text, "regenerated", check, calls)
    if check.unsupported or check.ratio > MAX_RATIO:
        quotes = " ".join(_quotes(block, critical_terms(source)))
        text = quotes or f"({block_id} compacted; details in archive)"
        return CompactResult(text, "replaced", check, calls)
    text = " ".join([text, *_quotes(block, check.missing)])
    return CompactResult(text, "patched", check, calls)


def _advance(
    mem: MemoryState,
    turn: Turn,
    budget: Budget,
    summarize: Optional[Callable],
    pin: bool,
) -> list:
    """Add one turn; while recent overflows, move the oldest block to the archive."""
    mem.recent.append(turn)
    for sentence in sentences(turn) if pin else []:
        score = importance(sentence)
        if score >= PIN_AT:
            entry = LedgerEntry(turn.t, f"[T{turn.t:02d}] {sentence}", score)
            mem.ledger.append(entry)
    events = []
    while (
        summarize
        and len(mem.recent) > BLOCK
        and sum(count_tokens(x.text) for x in mem.recent) > budget.recent
    ):
        block, mem.recent = mem.recent[:BLOCK], mem.recent[BLOCK:]
        block_id = f"B{(block[0].t - 1) // BLOCK + 1}"
        mem.archive.update({x.t: x for x in block})
        mem.summaries.append(summarize(block_id, block))
        events.append((turn.t, block_id))
    return events


def replay_memory(upto: int = 40) -> MemoryState:
    """The hierarchical memory at turn `upto`, with fixture summaries (no checks)."""
    blocks = _load_fixture("compacted_fixture.json")["blocks"]

    def stored(block_id: str, _block: list) -> Summary:
        return Summary(block_id, blocks[block_id]["text"], blocks[block_id]["status"])

    mem = MemoryState()
    for turn in TURNS[:upto]:
        _advance(mem, turn, DEFAULT_BUDGET, stored, pin=True)
    return mem


def _newest_fit(items: list, cap: int) -> tuple[list, list]:
    """Split (key, text) items into (dropped, newest run that fits cap)."""
    used, start = 0, len(items)
    while start and used + count_tokens(items[start - 1][1]) <= cap:
        start -= 1
        used += count_tokens(items[start][1])
    return items[:start], items[start:]


def _baseline(strategy: str, mem: MemoryState, budget: Budget) -> Context:
    """The three provided strategies: truncation, importance, running summary."""
    head: dict = {"pinned": [], "summaries": []}
    pool = mem.recent  # truncation and importance never archive: every turn so far
    room = budget.history
    if strategy == "importance":
        old = [
            x for x in pool[:-1] if any(importance(s) >= PIN_AT for s in sentences(x))
        ]
        head["pinned"] = [(f"T{x.t:02d}", x.text) for x in old]
        pool = [x for x in pool if x not in old]
        room -= sum(count_tokens(x.text) for x in old)
    recent = [(f"T{x.t:02d}", x.text) for x in pool]
    if strategy == "running":
        notes = [(s.block_id, s.text) for s in mem.summaries]
        dropped, head["summaries"] = _newest_fit(notes, budget.history - budget.recent)
        evicted = [f"summary:{key}" for key, _ in dropped]
    else:
        dropped, recent = _newest_fit(recent, room)
        evicted = [f"recent:{key}" for key, _ in dropped]
    sections = {**head, "recalled": [], "recent": recent}
    tokens = sum(count_tokens(t) for items in sections.values() for _, t in items)
    return Context(sections, tokens, evicted)


def run_session(
    strategy: str,
    summarizer: Any,
    impl: Any = None,
    budget: Budget = DEFAULT_BUDGET,
    upto: int = 40,
) -> SessionResult:
    """Replay the session turn by turn; `impl` is needed for "hierarchical"."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {list(STRATEGIES)}")
    mem, events, trace = MemoryState(), [], []
    statuses: dict[str, str] = {}

    def summarize(block_id: str, block: list) -> Summary:
        if strategy == "running":  # stored as written, never checked
            text, status = summarizer(block_id, block_source(block)), "raw"
        else:
            done = compact(block_id, block, summarizer, impl.validate_summary)
            text, status = done.text, done.status
        statuses[block_id] = status
        return Summary(block_id, text, status)

    compacting = summarize if strategy in ("running", "hierarchical") else None
    for turn in TURNS[:upto]:
        events += _advance(mem, turn, budget, compacting, strategy == "hierarchical")
        if strategy == "hierarchical":
            context = impl.assemble_hierarchical(mem, budget)
        else:
            context = _baseline(strategy, mem, budget)
        trace.append((turn.t, context.tokens, list(context.evicted)))
    return SessionResult(context, render(context), events, statuses, trace)


def render(context: Context) -> str:
    """The prompt text of a context. Section headers are not counted as tokens."""
    lines = []
    for name, title in SECTIONS.items():
        if context.sections.get(name):
            lines.append(f"## {title}")
            lines += [text for _, text in context.sections[name]]
    return "\n".join(lines)


def retention(text: str) -> dict:
    """Which of the eight facts the text still holds."""
    found = {p.id: p.needle.lower() in text.lower() for p in PROBES}
    return {
        "kept": [key for key, hit in found.items() if hit],
        "lost": [key for key, hit in found.items() if not hit],
    }


def invented_ids(text: str) -> list[str]:
    """Identifiers and times in the text that nobody in the session ever said."""
    return [term for term in critical_terms(text) if term not in SOURCE_TERMS]
