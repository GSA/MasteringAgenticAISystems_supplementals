"""
TransitDesk research environment (provided: read it, you do not need to edit it).

Everything here is deterministic and made up: the transit office, the district,
and every figure. Tool output is filler text of a fixed length so token counts
are exact, a rule-based extractor stands in for a production LLM summarizer, and
the latency formula is a toy model, not a benchmark.
"""

from __future__ import annotations

import asyncio
import math
import selectors
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Awaitable, Callable, Coroutine, Optional, TypeVar

T = TypeVar("T")

GOAL = (
    "Prepare a one-page brief on late-night bus service options "
    "for the Riverside district."
)
TOPICS = ["ridership", "cost", "safety", "equity", "operations"]
USER_CHARS, TOOL_CHARS, ASSISTANT_CHARS = 200, 1600, 400
FILLER = "synthetic filler text. "
CONTEXT_LIMIT = 32000  # tokens; an invented limit for this lab
WINDOW = 15  # messages kept in short-term state
SEARCH_LATENCY_S = {
    "ridership": 0.20,
    "cost": 0.10,
    "safety": 0.15,
    "equity": 0.25,
    "operations": 0.30,
}

F1 = "FACT: annual operating budget cap is $1.2M"
F2 = "FACT: Route 14 averages 310 riders per night after 10 pm"
D1 = "DECISION: exclude on-demand microtransit from the brief"
F3 = "FACT: council hearing date is 2027-03-04"
CRITICAL_NOTES = [F1, F2, D1, F3]
# (turn, message slot) -> the critical note that message carries
NOTE_PLACEMENT = {(2, "U"): F1, (5, "S3"): F2, (9, "A"): D1, (39, "U"): F3}

BARE_PROMPT = "Continue the task."
NEXT_STEP_DEMO = "In one sentence, state the annual budget cap for this brief."
NEXT_STEP_LIVE = (
    "In one sentence, state the annual budget cap and the council hearing date "
    "for this brief."
)


# -- messages and state -------------------------------------------------------


def est_tokens(text: str) -> int:
    """A fixed estimate: four characters per token."""
    return math.ceil(len(text) / 4)


def pad(head: str, n: int) -> str:
    """`head` on its own line(s), then filler, exactly n characters long."""
    if len(head) >= n:
        raise ValueError(f"head has {len(head)} characters; it must be under {n}")
    return (head + "\n" + FILLER * (n // len(FILLER) + 1))[:n]


def _message(turn: int, slot: str, role: str, head: str, size: int) -> dict:
    note = NOTE_PLACEMENT.get((turn, slot))
    text = pad(f"{head}\n{note}" if note else head, size)
    return {
        "id": f"T{turn:02d}-{slot}",
        "turn": turn,
        "role": role,
        "text": text,
        "tokens": est_tokens(text),
    }


def make_turn(t: int) -> list[dict]:
    """The 7 messages of turn t: one user, five search results, one assistant."""
    user = f"User turn {t}: please continue the Riverside late-night brief."
    messages = [_message(t, "U", "user", user, USER_CHARS)]
    for k, topic in enumerate(TOPICS, start=1):
        head = f"Search result {k} for turn {t} ({topic})."
        messages.append(_message(t, f"S{k}", "tool", head, TOOL_CHARS))
    reply = f"Assistant turn {t}: noted; continuing."
    messages.append(_message(t, "A", "assistant", reply, ASSISTANT_CHARS))
    return messages


def new_state() -> dict:
    """An empty session: short-term messages, long-term memory, pruned count."""
    return {"goal": GOAL, "messages": [], "memory": [], "pruned": 0}


def extract_notes(text: str) -> list[str]:
    """The FACT: and DECISION: lines of a message (stands in for a summarizer)."""
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line.startswith(("FACT:", "DECISION:"))]


def add_reducer(existing: list, new: list) -> list:
    """Append-only: the baseline that grows without bound."""
    return existing + new


def replace_reducer(existing: list, new: list) -> list:
    """Last writer wins, like a hand-rolled state.update(result)."""
    del existing  # ignored on purpose: that is the bug this shows
    return list(new)


def merge_branches(
    existing: list, updates: list[list], reducer: Callable[[list, list], list]
) -> list:
    """Merge the updates of parallel branches, one reducer call per update."""
    for update in updates:
        existing = reducer(existing, update)
    return existing


def branch_updates(t: int) -> list[list]:
    """What five parallel searches of turn t write back: one message each."""
    return [[msg] for msg in make_turn(t) if msg["role"] == "tool"]


def state_tokens(state: dict) -> int:
    """Tokens the next call would re-send: messages plus memory notes."""
    messages = sum(msg["tokens"] for msg in state["messages"])
    return messages + sum(est_tokens(note) for note in state["memory"])


def sim_latency_s(tokens: int) -> float:
    """Toy model, not a benchmark: a fixed cost plus a cost per token."""
    return round(0.5 + tokens / 7000, 2)


def build_context(state: dict, next_step: str) -> str:
    """Rebuild the whole prompt from state. The model sees only this string."""
    lines = [
        f"Goal: {state['goal']}",
        f"Long-term memory (notes from {state['pruned']} pruned messages):",
    ]
    lines += [f"- {note}" for note in state["memory"]] or ["- (none)"]
    lines.append(f"Recent messages ({len(state['messages'])}):")
    lines += [f"[{m['id']} {m['role']}] {m['text']}" for m in state["messages"]]
    lines.append(f"Next step: {next_step}")
    return "\n".join(lines)


def run_session(strategy: str, impl: Any = None, turns: int = 40) -> dict:
    """Run a session under one state strategy and measure it.

    strategy is "append_only", "window" (uses impl.keep_last_n), or
    "window_memory" (uses impl.compact after each turn). impl is a module such
    as starter or solution.
    """
    if strategy not in ("append_only", "window", "window_memory"):
        raise ValueError(f"unknown strategy {strategy!r}")
    if strategy != "append_only" and impl is None:
        raise ValueError(f"strategy {strategy!r} needs impl, for example starter")
    reducer = impl.keep_last_n(WINDOW) if strategy == "window" else add_reducer
    state = new_state()
    tokens_by_turn = []
    for t in range(1, turns + 1):
        for msg in make_turn(t):
            state = {**state, "messages": reducer(state["messages"], [msg])}
        if strategy == "window_memory":
            state = impl.compact(state, WINDOW)
        tokens_by_turn.append(state_tokens(state))
    first_over = next(
        (t for t, n in enumerate(tokens_by_turn, start=1) if n > CONTEXT_LIMIT), None
    )
    kept = sum(
        note in state["memory"] or any(note in m["text"] for m in state["messages"])
        for note in CRITICAL_NOTES
    )
    return {
        "state": state,
        "tokens_by_turn": tokens_by_turn,
        "peak": max(tokens_by_turn, default=0),
        "first_over": first_over,
        "latency_t30": sim_latency_s(tokens_by_turn[29]) if turns >= 30 else None,
        "notes_kept": kept,
        "pass": first_over is None and kept == len(CRITICAL_NOTES),
    }


# -- searches and the event loop ----------------------------------------------


class SearchError(Exception):
    """A search that failed."""


def questions_for_turn(t: int) -> list[str]:
    """Five independent questions, one per topic."""
    return [
        f"T{t:02d}-Q{k}: {topic} for late-night service"
        for k, topic in enumerate(TOPICS, start=1)
    ]


class FakeSearch:
    """An async search stub that records how many calls overlap.

    blocking=True waits with a blocking call (time.sleep by default), the way a
    synchronous client library inside `async def` would.
    """

    def __init__(
        self,
        latencies: Optional[dict[str, float]] = None,
        blocking: bool = False,
        block: Callable[[float], None] = time.sleep,
    ) -> None:
        self.latencies = dict(SEARCH_LATENCY_S if latencies is None else latencies)
        self.blocking = blocking
        self.block = block
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def __call__(self, question: str) -> dict:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if "[fail]" in question:
                raise SearchError("index unavailable")
            _, found, rest = question.partition(": ")
            topic = rest.split()[0] if found and rest else ""
            latency = self.latencies.get(topic, 0.05)
            if self.blocking:
                self.block(latency)  # never yields to the event loop
            else:
                await asyncio.sleep(latency)  # yields while "waiting for I/O"
            return {
                "question": question,
                "topic": topic,
                "text": pad("Search result for " + question, TOOL_CHARS),
            }
        finally:
            self.in_flight -= 1


async def sequential_searches(
    questions: list[str], search: Callable[[str], Awaitable[dict]]
) -> list[dict]:
    """The for-loop from the chapter: each search waits for the one before."""
    results = []
    for question in questions:
        results.append(await search(question))
    return results


def _off_running_loop(job: Callable[[], T]) -> T:
    """Call job here, or on a worker thread if this thread already runs a loop.

    Notebooks (Colab, Jupyter) already run an event loop, and a second loop
    cannot be started on the same thread.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        busy = False
    else:
        busy = True
    if not busy:
        return job()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(job).result()


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion, from a script or from a notebook."""
    return _off_running_loop(lambda: asyncio.run(coro))


class _SimSelector(selectors.SelectSelector):
    """Instead of waiting for the next timer, jump the clock forward to it."""

    def __init__(self, clock: "SimClock") -> None:
        super().__init__()
        self._clock = clock

    def select(self, timeout: Optional[float] = None) -> list:
        if timeout is not None and timeout > 0:
            self._clock.now += timeout
            timeout = 0
        return super().select(timeout)


class _SimLoop(asyncio.SelectorEventLoop):
    def __init__(self, clock: "SimClock") -> None:
        super().__init__(_SimSelector(clock))
        self._clock = clock

    def time(self) -> float:
        return self._clock.now


class SimClock:
    """Simulated time for the tests: exact timings, and nothing really waits."""

    def __init__(self) -> None:
        self.now = 0.0

    def block(self, seconds: float) -> None:
        """The simulated stand-in for time.sleep."""
        self.now += seconds

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        """Like run_async, but asyncio.sleep advances this clock instantly."""

        def job() -> T:
            loop = _SimLoop(self)
            try:
                return loop.run_until_complete(coro)
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
                loop.close()

        return _off_running_loop(job)


# -- demos and reports --------------------------------------------------------


def show_session(turns: int = 3) -> None:
    """Print the first turns, the critical notes, and the lab's limits."""
    print(f"Goal: {GOAL}\n")
    print(f"{'Message':<10}{'Role':<11}Tokens")
    for t in range(1, turns + 1):
        for msg in make_turn(t):
            print(f"{msg['id']:<10}{msg['role']:<11}{msg['tokens']:>6,}")
    per_turn = sum(msg["tokens"] for msg in make_turn(1))
    print(f"\n{len(make_turn(1))} messages and {per_turn:,} tokens per turn.")
    print(f"\nCritical notes ({len(CRITICAL_NOTES)}):")
    for (turn, slot), note in NOTE_PLACEMENT.items():
        print(f"  turn {turn:>2}, message T{turn:02d}-{slot:<3}{note}")
    print(f"\nContext limit: {CONTEXT_LIMIT:,} tokens (invented for this lab).")
    print("Latency (toy model, not a benchmark): 0.5 + tokens / 7,000 seconds.")


def demo_amnesia(llm: Any, state: dict) -> None:
    """Ungraded: a bare prompt versus the rebuilt context (2 model calls)."""
    if llm is None:
        print("SKIP: no model backend, so there are no replies to show")
        return
    prompts = (
        (f"Reply to {BARE_PROMPT!r}", BARE_PROMPT),
        ("Reply to the rebuilt context", build_context(state, NEXT_STEP_DEMO)),
    )
    for title, prompt in prompts:
        print(f"--- {title} ({est_tokens(prompt):,} tokens sent) ---")
        print(llm.generate(prompt, cache=False).strip() or "(empty reply)")
        print()


def print_growth_table(impl: Any) -> None:
    """The three state strategies over 40 turns, as a Markdown table."""
    print(
        f"| Strategy | Peak state tokens | First turn over {CONTEXT_LIMIT:,} "
        "| Sim. latency at turn 30 (s) | Critical notes kept (of 4) | Result |"
    )
    print("|---|---|---|---|---|---|")
    rows = (
        ("append-only (add)", "append_only"),
        (f"keep_last_n({WINDOW})", "window"),
        (f"keep_last_n({WINDOW}) + memory", "window_memory"),
    )
    for label, strategy in rows:
        try:
            r = run_session(strategy, impl)
        except NotImplementedError as exc:
            print(f"| {label} | {exc} not done yet | | | | |")
            continue
        over = "none" if r["first_over"] is None else r["first_over"]
        print(
            f"| {label} | {r['peak']:,} | {over} | {r['latency_t30']:.2f} "
            f"| {r['notes_kept']} | {'PASS' if r['pass'] else 'FAIL'} |"
        )


def print_search_table(impl: Any) -> None:
    """Sequential versus gather versus gather over a blocking tool (real time)."""
    questions = questions_for_turn(1)
    print("| Mode | Wall time (s) | Max in flight | Results | Speedup | Verdict |")
    print("|---|---|---|---|---|---|")
    rows = (
        ("sequential", sequential_searches, False),
        ("asyncio.gather", impl.gather_searches, False),
        ("gather with a blocking tool", impl.gather_searches, True),
    )
    baseline = 0.0
    for label, runner, blocking in rows:
        search = FakeSearch(blocking=blocking)
        start = time.perf_counter()
        try:
            results = run_async(runner(questions, search))
        except NotImplementedError as exc:
            print(f"| {label} | {exc} not done yet | | | | |")
            continue
        wall = time.perf_counter() - start
        if runner is sequential_searches:
            baseline, verdict = wall, "baseline"
        elif search.max_in_flight == len(questions):
            verdict = "overlapped"
        else:
            verdict = "NOT overlapped"
        print(
            f"| {label} | {wall:.2f} | {search.max_in_flight} | {len(results)} "
            f"| {baseline / wall:.1f}x | {verdict} |"
        )
