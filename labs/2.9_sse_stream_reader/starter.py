"""
Chapter 2.9 Lab: Streaming Answer Reader (your file)

The reader a Lumen City Transit chat client needs: parse Server-Sent Events from
network chunks split anywhere, time what the rider sees, and say how the stream
ended. Finish TODO 1 and TODO 2 (see lab.md). `python3 starter.py` replays
recorded streams offline; `python3 test_lab.py` checks your work.
"""

from __future__ import annotations

import codecs  # noqa: F401  # pylint: disable=unused-import
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from stream_env import (
    PROMPT,
    Event,
    LineInterpreter,
    analyst_report,
    client_events,
    compare_batch_stream,
    print_result,
    rechunk,
    replay_streams,
    serve_sse,
)

__all__ = [
    "SSEParser",
    "StreamResult",
    "compare_batch_stream",
    "consume",
    "print_result",
    "replay_table",
    "report",
    "run_pipeline",
]

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


@dataclass
class StreamResult:  # pylint: disable=too-many-instance-attributes
    """What the rider saw, when, and how the stream ended."""

    text: str = ""
    outcome: str = "disconnected"  # complete, error, disconnected, cancelled
    ttft_s: Optional[float] = None
    first_feedback_s: Optional[float] = None
    total_s: float = 0.0
    n_tokens: int = 0
    statuses: list[str] = field(default_factory=list)
    error: Optional[str] = None
    last_event_id: Optional[str] = None


class SSEParser:  # pylint: disable=too-few-public-methods
    """Incremental parser: network bytes in, complete events out."""

    def __init__(self) -> None:
        self._interp = LineInterpreter()
        # TODO 1: add your state

    def feed(self, chunk: bytes) -> list[Event]:
        """Take the next network chunk; return the events it completes (or []).

        TODO 1. A chunk can end anywhere: inside an event, a line, a CRLF, or a
        UTF-8 character. Pass each complete line, without its ending, to
        self._interp.line(). Raise TypeError for anything but bytes or bytearray.
        Full rules: lab.md, You Do.
        """
        raise NotImplementedError("TODO 1")


def consume(
    events: Iterable[Event],
    *,
    clock: Callable[[], float] = time.perf_counter,
    t0: Optional[float] = None,
    stop_after_s: Optional[float] = None,
) -> StreamResult:
    """Read events until the stream ends or you stop it; close the source.

    TODO 2. Time everything from t0 (clock() now if None), reading clock() once
    per event. outcome is "complete", "error", "disconnected" or "cancelled".
    Full rules: lab.md, You Do.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# Provided: the pipeline and the tables (the printing code is in stream_env.py)
# ---------------------------------------------------------------------------


def run_pipeline(
    llm: Any,
    prompt: str = PROMPT,
    *,
    retrieval_s: float = 0.8,
    stop_after_s: Optional[float] = None,
    seed: int = 29,
) -> tuple[StreamResult, dict]:
    """Server -> network -> your parser -> your consumer, on a live model."""
    stats: dict = {}
    server = serve_sse(lambda: llm.stream(prompt), retrieval_s=retrieval_s, stats=stats)
    events = client_events(rechunk(server, seed=seed), SSEParser())
    started = time.perf_counter()  # the rider presses Send
    return consume(events, t0=started, stop_after_s=stop_after_s), stats


def replay_table() -> dict:
    """Run the four recorded streams through your code on a fake clock."""
    return replay_streams(SSEParser, consume)


def report(llm: Any = None) -> None:
    """The analyst summary (4 model calls when a backend is available)."""
    analyst_report(llm, replay_table, run_pipeline)


def main() -> None:
    """Offline: replay the recorded streams."""
    replay_table()
    print("SKIP: live cells need a backend (run in Colab)")


if __name__ == "__main__":
    main()
