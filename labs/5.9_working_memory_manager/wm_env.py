"""
Chapter 5.9 lab environment. Provided: read it, you do not need to edit it.

This is the one module your code, the notebook, and the tests import. It has the
printers for the We Do steps and the comparisons, and passes on the data and
types from wm_data.py and the engine from wm_session.py.
"""

from __future__ import annotations

from typing import Any

from wm_data import (
    DEFAULT_BUDGET,
    HANDOFF_PROMPT,
    MAX_RATIO,
    PIN_AT,
    PROBES,
    SECTIONS,
    SOURCE_TERMS,
    STRATEGIES,
    TIER_SPLIT,
    TURNS,
    Budget,
    BudgetError,
    CompactResult,
    Context,
    LedgerEntry,
    MemoryState,
    Probe,
    SessionResult,
    Summary,
    SummaryCheck,
    Turn,
    count_tokens,
    critical_terms,
    importance,
    sentences,
    wants_recall,
)
from wm_session import (
    FixtureSummarizer,
    LiveSummarizer,
    block_source,
    block_turns,
    compact,
    invented_ids,
    render,
    replay_memory,
    retention,
    run_session,
    search_archive,
)

__all__ = [
    "DEFAULT_BUDGET",
    "HANDOFF_PROMPT",
    "MAX_RATIO",
    "PIN_AT",
    "PROBES",
    "SECTIONS",
    "SOURCE_TERMS",
    "STRATEGIES",
    "TIER_SPLIT",
    "TURNS",
    "Budget",
    "BudgetError",
    "CompactResult",
    "Context",
    "FixtureSummarizer",
    "LedgerEntry",
    "LiveSummarizer",
    "MemoryState",
    "Probe",
    "SessionResult",
    "Summary",
    "SummaryCheck",
    "Turn",
    "block_source",
    "block_turns",
    "budget_table",
    "compact",
    "compare",
    "count_tokens",
    "critical_terms",
    "handoff",
    "handoff_demo",
    "importance",
    "invented_ids",
    "live_summary_demo",
    "render",
    "replay_memory",
    "retention",
    "run_session",
    "search_archive",
    "sentences",
    "show_pins",
    "show_session",
    "show_trace",
    "walkthrough",
    "wants_recall",
]


def _spans(ids: list[str]) -> str:
    """F1, F2, F3 -> "F1–F3"; shorter runs stay listed."""
    runs: list[list[int]] = []
    for number in (int(i[1:]) for i in ids):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = [
        f"F{r[0]}–F{r[-1]}" if len(r) > 2 else ", ".join(f"F{n}" for n in r)
        for r in runs
    ]
    return ", ".join(parts) or "none"


def _row(strategy: str, result: SessionResult) -> str:
    facts, extra = retention(result.text), invented_ids(result.text)
    tokens = result.context.tokens
    notes = "-"
    if strategy == "running":
        notes = f"{len(result.statuses)} raw"
    if strategy == "hierarchical":
        kinds = ("accepted", "regenerated", "patched", "replaced")
        notes = "/".join(str(list(result.statuses.values()).count(k)) for k in kinds)
    good = not facts["lost"] and not extra and tokens <= DEFAULT_BUDGET.history
    cells = [
        STRATEGIES[strategy],
        f"{tokens:,}",
        str(len(facts["kept"])),
        _spans(facts["lost"]),
        f"{len(extra)} ({', '.join(extra)})" if extra else "0",
        ", ".join(key for key, _ in result.context.sections["recalled"]) or "-",
        notes,
        "PASS" if good else "FAIL",
    ]
    return "| " + " | ".join(cells) + " |"


def compare(impl: Any, live: Any = None) -> None:
    """The strategy table at turn 40. PASS: all 8 facts, no invented ID, in budget."""
    summarizer: Any = FixtureSummarizer()
    if live is not None:
        try:  # find unfinished TODOs before spending any model call
            run_session("hierarchical", summarizer, impl)
        except NotImplementedError as exc:
            print(f"{exc} not finished: live comparison skipped (no model calls made)")
            return
        summarizer = LiveSummarizer(live)
    source = "hand-written fixtures" if live is None else "your live model"
    print(f"Summaries from {source}")
    print(
        "| Strategy | Tokens at T40 | Facts kept (of 8) | Lost | Invented IDs "
        "| Recalled | Summaries acc/regen/patch/repl | Result |"
    )
    print("|---" * 8 + "|")
    stored: dict = {}
    for strategy, label in STRATEGIES.items():
        try:
            result = run_session(strategy, summarizer, impl)
        except NotImplementedError as exc:
            print(f"| {label} | {exc} not finished |" + " - |" * 6)
            continue
        stored = result.statuses  # the hierarchical row runs last
        print(_row(strategy, result))
    if live is not None:
        print("First-try length ratios (limit 0.35) and what was stored:")
        for block_id, text in summarizer.first.items():
            whole = block_source(block_turns(block_id))
            ratio = count_tokens(text) / count_tokens(whole)
            print(f"  {block_id}: {ratio:.3f}, {stored[block_id]}")


def show_session() -> None:
    """The first eight turns and the last, the token counts, and the budget."""
    for turn in TURNS[:8] + TURNS[-1:]:
        shown = turn.text.split(" Tool log:")[0]
        print(shown + (" Tool log: …" if turn.assistant else ""))
    sizes = [count_tokens(turn.text) for turn in TURNS]
    print(
        f"\nWord-tokens: T01-T39 are {sizes[0]} each, T40 is {sizes[-1]}; "
        f"the whole session is {sum(sizes):,}."
    )
    b = DEFAULT_BUDGET
    print(
        f"Budget: {b.window:,} window = {b.system} system + {b.task} task + "
        f"{b.output} output + {b.safety} reserve + {b.history:,} history"
    )
    print(
        f"History tiers: {b.ledger} pinned / {b.summaries} summaries / "
        f"{b.page_in} recall / {b.recent} recent"
    )


def show_trace(strategy: str, turns: Any = range(17, 24), impl: Any = None) -> None:
    """Context size and newly dropped items, turn by turn."""
    result = run_session(strategy, FixtureSummarizer(), impl, upto=max(turns))
    history = DEFAULT_BUDGET.history
    print(f"{strategy}: history budget {history:,} word-tokens")
    print("Turn  Tokens   Used  Newly dropped")
    before: set = set()
    for turn, tokens, evicted in result.trace:
        new = [key.split(":")[1] for key in evicted if key not in before]
        before = set(evicted)
        if turn in turns:
            dropped = ", ".join(new) or "-"
            print(f"{turn:>4}  {tokens:>6,}  {tokens / history:>5.1%}  {dropped}")


def show_pins() -> None:
    """Every sentence with an importance score above zero."""
    print("Turn  Score  Pinned?  Sentence")
    for turn in TURNS:
        for sentence in sentences(turn):
            score = importance(sentence)
            if score:
                mark = "yes" if score >= PIN_AT else "no"
                print(f"T{turn.t:02d}   {score:>5}  {mark:<7}  {sentence}")


def budget_table(impl: Any) -> None:
    """Your plan_budget at the lab window and at two illustrative larger ones."""
    cases = [(2000, 150, 50, 400)]
    cases += [(window, 1000, 500, 20000) for window in (100_000, 200_000)]
    try:
        rows = [impl.plan_budget(*case) for case in cases]
    except NotImplementedError as exc:
        print(f"{exc} not finished: no budget table yet")
        return
    print("| Window | System | Task | Output | Reserve 15% | History | Recent tier |")
    print("|---" * 7 + "|")
    for b in rows:
        cells = (b.window, b.system, b.task, b.output, b.safety, b.history, b.recent)
        print("| " + " | ".join(f"{n:,}" for n in cells) + " |")


def live_summary_demo(llm: Any, block_id: str = "B2") -> None:
    """One real summary of one block, and which exact terms survived."""
    if llm is None:
        print("SKIP: no model backend, so there is no live summary")
        return
    block = block_turns(block_id)
    source = block_source(block)
    text = LiveSummarizer(llm)(block_id, source)
    print(f"Model summary of T{block[0].t:02d}-T{block[-1].t:02d}:\n{text}\n")
    print(f"Size: {count_tokens(text)} of {count_tokens(source)} word-tokens")
    for term in critical_terms(source):
        print(f"{term} kept: {'yes' if term in text else 'no'}")


def handoff(llm: Any, context: Context) -> str:
    """The last non-empty line of the model's handoff note for this context."""
    reply = llm.generate(HANDOFF_PROMPT.format(memory=render(context)))
    lines = [line.strip(" *`") for line in reply.splitlines() if line.strip(" *`")]
    return lines[-1] if lines else ""


def handoff_demo(llm: Any, impl: Any) -> None:
    """One handoff note per strategy (fixture summaries), last line only."""
    if llm is None:
        print("SKIP: no model backend, so there are no handoff notes")
        return
    for strategy, label in STRATEGIES.items():
        try:
            context = run_session(strategy, FixtureSummarizer(), impl).context
        except NotImplementedError as exc:
            print(f"{label}: {exc} not finished (no model call made)")
            continue
        line = handoff(llm, context)
        right = "yes" if "SYNC-E214" in line else "no"
        print(f"{label}: {line}\n  names SYNC-E214: {right}")


def walkthrough(impl: Any) -> None:
    """What `python3 starter.py` runs: We Do 1-5 and a TODO checklist."""
    print("We Do 1: the session and the budget\n")
    show_session()
    print("\nWe Do 2: truncation forgets\n")
    show_trace("truncation")
    print("\nWe Do 3: what matters\n")
    show_pins()
    print("\nWe Do 4: the strategies at turn 40\n")
    compare(impl)
    print()
    checks = {
        "TODO 1": lambda: impl.plan_budget(2000, 150, 50, 400),
        "TODO 2": lambda: impl.assemble_hierarchical(replay_memory(), DEFAULT_BUDGET),
        "TODO 3": lambda: impl.validate_summary("a b c", "a"),
    }
    for name, check in checks.items():
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            print(f"{name}: not finished")
    print("\nWe Do 5: one real summary\n")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    if llm is not None:
        live_summary_demo(llm, "B2")
        labkit.report()
