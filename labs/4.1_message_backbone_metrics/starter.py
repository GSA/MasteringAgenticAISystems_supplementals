"""
Chapter 4.1 Lab: build a lossless message backbone and read its latency histogram.

Implement the three TODOs in this file; keep the names and signatures:

    TODO 1  WorkQueue.get, ack, reject, crash   (at-least-once delivery)
    TODO 2  EventLog.poll, commit, seek         (consumer offsets and replay)
    TODO 3  histogram_quantile                  (percentiles from buckets)

Run `python3 starter.py` for the walkthrough and `python3 test_lab.py` to check
your work. The simulated fleet that drives your classes is in `intake_runner.py`.
See lab.md for the full instructions.
"""

from __future__ import annotations

# Some imports are used only by the TODOs, or re-exported for the notebook and tests.
# pylint: disable=unused-import
import math  # noqa: F401  (TODO 3 needs math.inf)
import sys
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import intake_data as data
import intake_runner as runner
from backbone import (  # noqa: F401  (the TODOs need all four)
    Delivery,
    DeliveryError,
    Message,
    OffsetOutOfRange,
)
from intake_runner import (  # noqa: F401  (part of this module's API)
    IntakeResult,
    LiveResult,
    demo_metrics,
    drain,
    live_handler,
    show_alerts,
    stub_handler,
)


class WorkQueue:
    """A RabbitMQ-style work queue: acks, a delivery limit, and dead letters."""

    def __init__(self, name: str, delivery_limit: int = data.DELIVERY_LIMIT):
        self.name = name
        self.delivery_limit = delivery_limit
        self.ready: Deque[Message] = deque()
        self.unacked: Dict[int, Delivery] = {}  # delivery tag -> Delivery
        self.dead_letters: List[Tuple[Message, str]] = []  # (message, reason)
        self.counts = dict.fromkeys(
            ("enqueued", "acked", "dead_lettered", "deliveries", "redelivered"), 0
        )
        self._next_tag = 1

    def put(self, message: Message) -> None:
        """Add a message at the back of the queue."""
        self.ready.append(message)
        self.counts["enqueued"] += 1

    def stats(self) -> Dict[str, int]:
        """The counters plus how many messages are waiting or out."""
        return dict(self.counts, ready=len(self.ready), unacked=len(self.unacked))

    def conserved(self) -> bool:
        """Every message is waiting, out with a consumer, done, or parked."""
        s = self.stats()
        accounted = s["acked"] + s["dead_lettered"] + s["ready"] + s["unacked"]
        return s["enqueued"] == accounted

    # --- TODO 1 -------------------------------------------------------------

    def get(self, consumer: str) -> Optional[Delivery]:
        """Hand the next message to `consumer`; None if nothing is waiting."""
        raise NotImplementedError("TODO 1")

    def ack(self, tag: int) -> None:
        """The work is done: forget the message."""
        raise NotImplementedError("TODO 1")

    def reject(self, tag: int, requeue: bool = True) -> None:
        """The work failed: retry from the front, or dead-letter."""
        raise NotImplementedError("TODO 1")

    def crash(self, consumer: str) -> int:
        """The consumer died: take back everything it had not acknowledged."""
        raise NotImplementedError("TODO 1")


class EventLog:
    """A Kafka-style topic with one partition: an append-only log plus offsets."""

    def __init__(self, topic: str):
        self.topic = topic
        self._records: List[Dict[str, Any]] = []
        self._log_start = 0
        self._position: Dict[str, int] = {}  # group -> next offset to read
        self._committed: Dict[str, int] = {}  # group -> where a restart resumes

    def append(self, event: Dict[str, Any]) -> int:
        """Add an event and return its offset."""
        self._records.append(event)
        return self.end_offset - 1

    @property
    def log_start(self) -> int:
        """The oldest offset still retained."""
        return self._log_start

    @property
    def end_offset(self) -> int:
        """The offset the next event will get."""
        return self._log_start + len(self._records)

    def committed(self, group: str) -> int:
        """The group's committed offset (KeyError for an unknown group)."""
        return self._committed[group]

    def restart(self, group: str) -> None:
        """The consumer restarts: reading resumes at the committed offset."""
        self._position[group] = self._committed[group]

    def lag(self, group: str) -> int:
        """Events not yet committed by the group."""
        return self.end_offset - self._committed[group]

    def apply_retention(self, keep_last: int) -> None:
        """Delete all but the newest `keep_last` events."""
        if keep_last < 0:
            raise ValueError("keep_last cannot be negative")
        drop = max(0, len(self._records) - keep_last)
        del self._records[:drop]
        self._log_start += drop

    # --- TODO 2 -------------------------------------------------------------

    def poll(
        self, group: str, max_records: int = 10, auto_offset_reset: str = "earliest"
    ) -> List[Tuple[int, Dict[str, Any]]]:
        """Read `(offset, event)` pairs and advance; nothing is committed."""
        raise NotImplementedError("TODO 2")

    def commit(self, group: str) -> int:
        """Record that everything read so far is done."""
        raise NotImplementedError("TODO 2")

    def seek(self, group: str, offset: int) -> None:
        """Move the group's read position (to replay or to skip)."""
        raise NotImplementedError("TODO 2")


# --- TODO 3 -----------------------------------------------------------------


def histogram_quantile(
    q: float, buckets: Sequence[Tuple[float, int]]
) -> Optional[float]:
    """Estimate a quantile from `(le, cumulative count)` pairs, as Prometheus does."""
    raise NotImplementedError("TODO 3")


# --- Provided: these run intake_runner.py with the classes above. ------------


def show_routing() -> None:
    """We Do 1: which queues receive each sample routing key."""
    runner.show_routing(WorkQueue)


def run_intake_day(
    delivery_limit: int = data.DELIVERY_LIMIT,
    crash_plan: Optional[Dict[str, int]] = None,
) -> IntakeResult:
    """Publish 24 documents, log them all, drain every queue, record metrics."""
    return runner.run_intake_day(WorkQueue, EventLog, delivery_limit, crash_plan)


def replay_demo(log: Optional[EventLog] = None) -> Dict[str, Any]:
    """Restart a consumer, replay the day through v3, then apply retention."""
    return runner.replay_demo(runner.day_log(EventLog) if log is None else log)


def print_dashboard(result: IntakeResult) -> None:
    """Four plain-text tables: delivery, latency, cost, and alerting."""
    runner.print_dashboard(result, histogram_quantile)


def run_live_sample(llm: Any, doc_ids: Sequence[str] = data.LIVE_DOCS) -> LiveResult:
    """Optional: send a few documents through your queues to a real model."""
    return runner.run_live_sample(WorkQueue, llm, doc_ids)


def main() -> None:
    """The We Do output, then whatever the TODOs can already do."""
    runner.run_main(sys.modules[__name__])


if __name__ == "__main__":
    main()
