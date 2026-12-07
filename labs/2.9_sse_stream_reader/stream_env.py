"""
Chapter 2.9 Lab: the provided streaming environment (read it, don't edit it).

Everything a FastAPI `StreamingResponse` would put on the wire, in one process and
with no web server:

    serve_sse -> rechunk -> client_events (your SSEParser) -> your consume

It also holds the replay tools the offline tests use: a fake clock and recorded
byte streams with arrival times (fixtures/streams.json). All data is made up.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STATUSES = ("Searching fare policy", "Drafting answer")
PROMPT = (
    "You are the rider-help assistant for Lumen City Transit, a fictional transit "
    "authority. In about 250 words, explain how a rider requests a refund for a "
    "delayed Línea Verde trip: who is eligible, that processing takes 5–7 business "
    "days, and where to apply. Use two short paragraphs."
)


# ---------------------------------------------------------------------------
# Server-Sent Events framing
# ---------------------------------------------------------------------------


@dataclass
class Event:
    """One dispatched Server-Sent Event."""

    type: str = "message"
    data: str = ""
    id: Optional[str] = None


class LineInterpreter:
    """The field rules of the WHATWG event stream, applied to one complete line."""

    def __init__(self) -> None:
        self.last_event_id: Optional[str] = None
        self._type = ""
        self._data = ""

    def line(self, line: str) -> Optional[Event]:
        """Take a line without its ending; return an Event if a blank line ends one."""
        if line == "":
            event = None
            if self._data:
                event = Event(
                    self._type or "message", self._data[:-1], self.last_event_id
                )
            self._type, self._data = "", ""
            return event
        if line.startswith(":"):  # a comment, often used as a heartbeat
            return None
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]  # exactly one leading space belongs to the framing
        if name == "event":
            self._type = value
        elif name == "data":
            self._data += value + "\n"
        elif name == "id" and "\0" not in value:
            self.last_event_id = value
        return None


def parse_complete(wire: str) -> list[Event]:
    """Parse a whole wire held in one string (an unterminated last line is dropped)."""
    interpreter = LineInterpreter()
    events = [interpreter.line(line) for line in re.split(r"\r\n|\r|\n", wire)[:-1]]
    return [event for event in events if event is not None]


def normalize_newlines(text: str) -> str:
    """Turn CRLF and lone CR into LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def encode_event(
    data: str,
    *,
    event: Optional[str] = None,
    id: Optional[str] = None,  # pylint: disable=redefined-builtin
) -> bytes:
    """Frame one event: every line of `data` gets its own `data:` prefix."""
    fields = []
    for name, value in (("event", event), ("id", id)):
        if value is None:
            continue
        if "\r" in value or "\n" in value:
            raise ValueError(f"{name} must not contain a line break")
        fields.append(f"{name}: {value}")
    fields += [f"data: {line}" for line in normalize_newlines(data).split("\n")]
    return ("\n".join(fields) + "\n\n").encode("utf-8")


def naive_encode(data: str) -> str:
    """The shortcut from the chapter's example: breaks on text with newlines."""
    return f"data: {data}\n\n"


# ---------------------------------------------------------------------------
# Replay: recorded streams on a fake clock (no network, no waiting)
# ---------------------------------------------------------------------------


class FakeClock:
    """A clock that moves only when told to."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def set(self, t: float) -> None:
        """Move to time t; time never runs backwards."""
        if t < self.now:
            raise ValueError(f"clock cannot go back from {self.now} to {t}")
        self.now = t


def load_fixtures() -> dict:
    """The recorded byte streams ("recordings") and event scripts ("scripts")."""
    return json.loads((FIXTURES / "streams.json").read_text(encoding="utf-8"))


def load_live_sample() -> dict:
    """The batch-versus-stream rows shown when there is no model backend."""
    return json.loads((FIXTURES / "live_sample.json").read_text(encoding="utf-8"))


def segments(rec: dict) -> list[tuple[float, bytes]]:
    """Cut a recording into (arrival time, bytes) network segments."""
    wire = rec["wire"].encode("utf-8")
    pieces, start = [], 0
    for after, plus, t in rec["cuts"]:
        marker = after.encode("utf-8")
        end = wire.index(marker, start) + len(marker) + plus
        pieces.append((t, wire[start:end]))
        start = end
    if start < len(wire):
        pieces.append((rec["eof"], wire[start:]))
    return pieces


class _TimedSource:
    """An iterator that sets the clock to each item's arrival time."""

    def __init__(self, items: list, eof: float, clock: FakeClock) -> None:
        self._items = items
        self._eof = eof
        self._clock = clock
        self.closed = False
        self.delivered = 0
        self.first_byte_t: Optional[float] = None

    def __iter__(self) -> "_TimedSource":
        return self

    def __next__(self) -> Any:
        if self.closed:
            raise StopIteration
        if self.delivered == len(self._items):
            self._clock.set(self._eof)  # the connection ends here
            raise StopIteration
        t, item = self._items[self.delivered]
        self._clock.set(t)
        self.delivered += 1
        if self.first_byte_t is None:
            self.first_byte_t = t
        return item

    def close(self) -> None:
        """Stop the source, as a client closing the connection would."""
        self.closed = True


class ReplaySource(_TimedSource):
    """The bytes of one recording, segment by segment."""

    def __init__(self, rec: dict, clock: FakeClock) -> None:
        super().__init__(segments(rec), rec["eof"], clock)


class TimedEvents(_TimedSource):
    """Already-parsed events from [time, type, data] rows."""

    def __init__(self, rows: list, clock: FakeClock, eof: float) -> None:
        super().__init__([(t, Event(kind, data)) for t, kind, data in rows], eof, clock)


# ---------------------------------------------------------------------------
# The pipeline: server, network, client
# ---------------------------------------------------------------------------


def _close(source: Any) -> None:
    close = getattr(source, "close", None)
    if close is not None:
        close()


def client_events(byte_iter: Iterable[bytes], parser: Any) -> Iterator[Event]:
    """Feed network bytes to a parser and yield events; close the bytes when done."""
    try:
        for chunk in byte_iter:
            yield from parser.feed(chunk)
    finally:
        _close(byte_iter)


def rechunk(
    byte_iter: Iterable[bytes], *, seed: int = 29, max_size: int = 7
) -> Iterator[bytes]:
    """Split each piece into 1 to max_size bytes, like an unlucky network."""
    # Seeded so the splits repeat from run to run; this is not a security use.
    rng = random.Random(seed)  # nosec B311
    try:
        for piece in byte_iter:
            start = 0
            while start < len(piece):
                size = rng.randint(1, max_size)
                yield piece[start : start + size]
                start += size
    finally:
        _close(byte_iter)


def serve_sse(
    start_stream: Callable[[], Iterable[Optional[str]]],
    *,
    statuses: tuple[str, str] = STATUSES,
    retrieval_s: float = 0.8,
    sleep: Callable[[float], None] = time.sleep,
    stats: Optional[dict] = None,
) -> Iterator[bytes]:
    """The server side: status, simulated search, status, model chunks, [DONE].

    Closing this generator is the in-process version of a client disconnecting:
    Python raises GeneratorExit at the `yield` where the server is paused.
    `stats` is the server's log: model_started, raw, completed, closed_by_client,
    error.
    """
    log = {} if stats is None else stats
    log["raw"] = []
    stream: Optional[Iterable[Optional[str]]] = None
    try:
        yield encode_event(statuses[0], event="status")
        sleep(retrieval_s)  # stands in for the document search
        yield encode_event(statuses[1], event="status")
        stream = start_stream()
        log["model_started"] = True
        for number, chunk in enumerate(stream, 1):
            text = normalize_newlines(chunk or "")
            log["raw"].append(text)
            yield encode_event(text, id=str(number))
        log["completed"] = True  # the model finished, whatever the client does next
        yield encode_event("[DONE]")
    except GeneratorExit:
        if not log.get("completed"):
            log["closed_by_client"] = True
        raise
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        log["error"] = f"{type(exc).__name__}: {exc}"  # for the server's log only
        yield encode_event("generation failed; please retry", event="error")
    finally:
        _close(stream)  # no zombie generation


# ---------------------------------------------------------------------------
# Tables and the analyst report (starter.py and solution.py call these)
# ---------------------------------------------------------------------------


def _secs(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}"


def print_result(result: Any, stats: Optional[dict] = None) -> None:
    """One run: outcome, timings, the text, and what the server logged."""
    print(
        f"{result.outcome.upper()}: first feedback {_secs(result.first_feedback_s)} s, "
        f"TTFT {_secs(result.ttft_s)} s, total {_secs(result.total_s)} s, "
        f"tokens {result.n_tokens}"
    )
    print(f"text: {result.text!r}")
    if result.error:
        print(f"error shown to the rider: {result.error}")
    if stats is not None:
        log = {key: value for key, value in stats.items() if key != "raw"}
        print(f"server log: {log}")


def compare_batch_stream(llm: Any, prompt: str = PROMPT) -> list[dict]:
    """The same question as one batch reply and as a stream (2 model calls)."""
    if llm is None:
        sample = load_live_sample()
        rows = sample["rows"]
        if sample["recorded"]:
            print(f"RECORDED {sample['recorded']} on {sample['model']}")
        else:
            print("EXAMPLE: made-up numbers, not a measurement (no model backend)")
    else:
        started = time.perf_counter()
        reply = llm.generate(prompt, cache=False)
        done = time.perf_counter() - started
        batch = (done if reply else None, done, int(bool(reply)))
        started, first, count = time.perf_counter(), None, 0
        for chunk in llm.stream(prompt):
            if chunk:
                count += 1
                first = time.perf_counter() - started if first is None else first
        stream = (first, time.perf_counter() - started, count)
        keys = ("first_text_s", "complete_s", "chunks")
        rows = [
            {"mode": "batch", **dict(zip(keys, batch))},
            {"mode": "stream", **dict(zip(keys, stream))},
        ]
    print("| mode | first text visible (s) | complete (s) | chunks |")
    print("|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['mode']} | {_secs(row['first_text_s'])} | "
            f"{_secs(row['complete_s'])} | {row['chunks']} |"
        )
    return rows


def replay_streams(parser_factory: Callable, consume: Callable) -> dict:
    """Run the four recorded streams through your code on a fake clock."""
    results, lines = {}, []
    try:
        for name, rec in load_fixtures()["recordings"].items():
            clock = FakeClock()
            source = ReplaySource(rec, clock)
            run = consume(client_events(source, parser_factory()), clock=clock)
            results[name] = run
            lines.append(
                f"| {name} | {run.outcome.upper()} | {_secs(source.first_byte_t)} | "
                f"{_secs(run.first_feedback_s)} | {_secs(run.ttft_s)} | "
                f"{_secs(run.total_s)} | {run.n_tokens} | {run.last_event_id} |"
            )
    except NotImplementedError:
        print("TODO 1/2 not done: replay_table needs SSEParser.feed and consume")
        return {}
    print(
        "| stream | outcome | first byte | first feedback | TTFT | total | tokens "
        "| last id |"
    )
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(lines))
    return results


def analyst_report(llm: Any, replay: Callable, run_pipeline: Callable) -> None:
    """The analyst summary (4 model calls when a backend is available)."""
    print("Recorded streams (times in seconds)")
    results = replay()
    for name, run in results.items():
        print(f"{name}: the rider saw {run.text!r}")
    print("\nBatch versus stream")
    compare_batch_stream(llm)
    if llm is None or not results:
        print("SKIP: the live rows need a model backend and finished TODOs")
        return
    print("\nLive pipeline (0.80 s simulated search)")
    run, stats = run_pipeline(llm)
    share = f"{0.8 / run.ttft_s:.0%}" if run.ttft_s else "-"
    print(
        f"{run.outcome.upper()}: first feedback {_secs(run.first_feedback_s)} s, "
        f"TTFT {_secs(run.ttft_s)} s, retrieval share of TTFT {share}, "
        f"total {_secs(run.total_s)} s"
    )
    if "error" in stats:
        print(f"server log error: {stats['error']}")
    print("\nCancel after 0.85 s")
    run, stats = run_pipeline(llm, stop_after_s=0.85)
    print(
        f"{run.outcome.upper()}: stopped at {_secs(run.total_s)} s, "
        f"tokens shown {run.n_tokens}, model started "
        f"{'yes' if stats.get('model_started') else 'no'}, server saw the close "
        f"{'yes' if stats.get('closed_by_client') else 'no'}"
    )
    if "error" in stats:
        print(f"server log error: {stats['error']}")


# ---------------------------------------------------------------------------
# We Do helpers
# ---------------------------------------------------------------------------


def show_wire(name: str = "clean") -> None:
    """Print a recording the way the client receives it."""
    rec = load_fixtures()["recordings"][name]
    pieces = segments(rec)
    print(f"Recording '{name}': {len(pieces)} network segments")
    print(" #  arrives (s)  bytes  content")
    for number, (t, piece) in enumerate(pieces, 1):
        try:
            piece.decode("utf-8")
            note = ""
        except UnicodeDecodeError:
            note = "  (splits a character)"
        print(f"{number:>2}  {t:>11.2f}  {len(piece):>5}  {piece!r}{note}")
    print(f"The connection closes at {rec['eof']:.2f} s.")


def demo_framing() -> None:
    """Parse four small wires to show the framing rules."""
    answer = "Refunds take 5–7 business days.\n\nApply at any ticket office."
    cases = [
        ("One space after the colon is removed, no more", "data:  delays\n\n"),
        ("Several data lines make one event", "data: line one\ndata: line two\n\n"),
        ("A line starting with ':' is a comment", ": connected\n\ndata: hi\n\n"),
        ('f"data: {text}\\n\\n" on a two-paragraph answer', naive_encode(answer)),
        (
            "encode_event on the same answer",
            encode_event(answer).decode("utf-8"),
        ),
    ]
    for title, wire in cases:
        print(f"{title}\n  wire:   {wire!r}")
        for event in parse_complete(wire):
            print(f"  event:  {event.type} {event.data!r}")
