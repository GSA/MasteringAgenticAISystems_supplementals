"""
Provided building blocks for Lab 4.1. You read this file; you do not edit it.

Messages and deliveries, a RabbitMQ-style topic exchange, a small Prometheus-style
metrics registry, and a for-duration alert rule. Everything is held in memory and
is deterministic: no broker, no server, and no clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class DeliveryError(Exception):
    """An ack or reject named a delivery tag that is not outstanding."""


class OffsetOutOfRange(Exception):
    """A log offset is older than retention keeps, or past the end of the log."""


@dataclass
class Message:
    """One queued message and its two counters.

    acquired_count: how many times a consumer was handed the message.
    delivery_count: how many attempts failed (a reject or a consumer crash).
    """

    msg_id: str
    routing_key: str
    body: Dict[str, Any]
    delivery_count: int = 0
    acquired_count: int = 0

    def copy(self) -> "Message":
        """A fresh copy for another queue: same content, counters reset."""
        return Message(self.msg_id, self.routing_key, dict(self.body))


@dataclass(frozen=True)
class Delivery:
    """One hand-over of a message to a consumer, identified by its tag."""

    tag: int
    consumer: str
    message: Message
    redelivered: bool


def topic_matches(pattern: str, key: str) -> bool:
    """RabbitMQ topic rule: `*` is exactly one word, `#` is zero or more words."""
    parts = pattern.split(".")
    words = key.split(".")

    def match(p: int, w: int) -> bool:
        if p == len(parts):
            return w == len(words)
        if parts[p] == "#":
            return any(match(p + 1, rest) for rest in range(w, len(words) + 1))
        if w == len(words) or parts[p] not in ("*", words[w]):
            return False
        return match(p + 1, w + 1)

    return match(0, 0)


class TopicExchange:
    """Copy each message to every queue whose binding pattern matches its key."""

    def __init__(self, bindings: Sequence[Tuple[str, str]]):
        self.bindings = list(bindings)  # (queue name, binding pattern)
        self.unroutable: List[str] = []

    def publish(self, message: Message, queues: Mapping[str, Any]) -> List[str]:
        """Put a copy in each matching queue; remember messages that match none."""
        names = list(
            dict.fromkeys(
                name
                for name, pattern in self.bindings
                if topic_matches(pattern, message.routing_key)
            )
        )
        if not names:
            self.unroutable.append(message.msg_id)
        for name in names:
            queues[name].put(message.copy())
        return names


def format_number(value: float) -> str:
    """A number the way the exposition text writes it (`+Inf`, `1`, `0.5`)."""
    if math.isinf(value):
        return "+Inf"
    rounded = round(float(value), 6)
    return str(int(rounded)) if rounded.is_integer() else repr(rounded)


class Counter:
    """A value that only goes up (read it as a rate or a ratio)."""

    def __init__(self) -> None:
        self.value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        """Add a non-negative amount."""
        if amount < 0:
            raise ValueError("a counter only goes up")
        self.value += amount


class Gauge:
    """A point-in-time value that can go up or down."""

    def __init__(self) -> None:
        self.value = 0.0

    def set(self, value: float) -> None:
        """Replace the value."""
        self.value = value


class Histogram:
    """Counts of observations per bucket; each bucket has an upper bound `le`."""

    def __init__(self, buckets: Sequence[float]):
        les = [float(le) for le in buckets]
        if len(les) < 2 or not math.isinf(les[-1]):
            raise ValueError("need at least two buckets, the last one +Inf")
        if any(low >= high for low, high in zip(les, les[1:])):
            raise ValueError("bucket bounds must increase")
        self.les = les
        self.values: List[float] = []  # raw values, kept only for comparison

    def observe(self, value: float) -> None:
        """Record one observation."""
        self.values.append(value)

    def cumulative(self) -> List[Tuple[float, int]]:
        """`(le, observations <= le)` pairs, ending with `+Inf`."""
        return [(le, sum(1 for v in self.values if v <= le)) for le in self.les]

    @property
    def sum(self) -> float:
        """Total of all observations."""
        return math.fsum(self.values)

    @property
    def count(self) -> int:
        """Number of observations."""
        return len(self.values)


Labels = Tuple[Tuple[str, str], ...]


def _series(name: str, labels: Labels) -> str:
    inner = ",".join(f'{key}="{value}"' for key, value in labels)
    return f"{name}{{{inner}}}" if labels else name


class MetricsRegistry:
    """The metrics one process exposes; a name plus its labels is one series."""

    def __init__(self) -> None:
        self._kinds: Dict[str, str] = {}
        self._series: Dict[Tuple[str, Labels], Any] = {}

    def _get(
        self,
        kind: str,
        name: str,
        labels: Mapping[str, str],
        make: Callable[[], Any],
    ) -> Any:
        if self._kinds.setdefault(name, kind) != kind:
            raise ValueError(f"{name} is already a {self._kinds[name]}")
        key = (name, tuple(sorted(labels.items())))
        if key not in self._series:
            self._series[key] = make()
        return self._series[key]

    def counter(self, name: str, **labels: str) -> Counter:
        """The counter for this name and label set (created on first use)."""
        return self._get("counter", name, labels, Counter)

    def gauge(self, name: str, **labels: str) -> Gauge:
        """The gauge for this name and label set."""
        return self._get("gauge", name, labels, Gauge)

    def histogram(
        self, name: str, buckets: Sequence[float], **labels: str
    ) -> Histogram:
        """The histogram for this name and label set."""
        return self._get("histogram", name, labels, lambda: Histogram(buckets))

    def exposition(self) -> str:
        """The Prometheus text format, sorted so the output is stable."""
        lines: List[str] = []
        last: Optional[str] = None
        for (name, labels), metric in sorted(self._series.items()):
            if name != last:
                lines.append(f"# TYPE {name} {self._kinds[name]}")
                last = name
            if isinstance(metric, Histogram):
                for le, count in metric.cumulative():
                    bucket = labels + (("le", format_number(le)),)
                    lines.append(f"{_series(name + '_bucket', bucket)} {count}")
                total = format_number(metric.sum)
                lines.append(f"{_series(name + '_sum', labels)} {total}")
                lines.append(f"{_series(name + '_count', labels)} {metric.count}")
            else:
                value = format_number(metric.value)
                lines.append(f"{_series(name, labels)} {value}")
        return "\n".join(lines)


def alert_states(
    samples: Sequence[Tuple[float, float]], threshold: float, for_seconds: float
) -> List[str]:
    """`inactive`, `pending`, or `firing` for each `(time, value)` sample.

    A value above the threshold is active. The alert fires once it has stayed
    active for `for_seconds`; one sample at or below the threshold resets it.
    """
    states: List[str] = []
    active_since: Optional[float] = None
    for now, value in samples:
        if value > threshold:
            if active_since is None:
                active_since = now
            states.append("firing" if now - active_since >= for_seconds else "pending")
        else:
            active_since = None
            states.append("inactive")
    return states


def pages(states: Sequence[str]) -> int:
    """Notifications sent: each change into `firing` pages someone once."""
    before = ["inactive", *states]
    return sum(
        1 for old, new in zip(before, states) if new == "firing" and old != "firing"
    )


def raw_percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of the raw values (it needs every value kept)."""
    if not values or not 0 < q <= 1:
        raise ValueError("need at least one value and 0 < q <= 1")
    ordered = sorted(values)
    return ordered[math.ceil(round(q * len(ordered), 9)) - 1]


def print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """A plain-text table with left-aligned columns."""
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for row in cells:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
