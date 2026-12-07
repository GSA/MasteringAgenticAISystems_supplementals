"""
Provided: a tiny tracer that records spans in an OpenTelemetry-like shape.

It keeps spans in memory only. A span is a dict with `trace_id`, `span_id`,
`parent_id`, `name`, `start_ms`, `end_ms`, `status`, `attributes`, and `events`.
"""

from __future__ import annotations

import copy
import json
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

Clock = Callable[[], int]


class StepClock:
    """A fake clock for tests: every reading is `step_ms` later than the last."""

    def __init__(self, step_ms: int = 10) -> None:
        self.step_ms = step_ms
        self.now = 0

    def __call__(self) -> int:
        self.now += self.step_ms
        return self.now


def _monotonic_ms() -> int:
    return int(time.monotonic() * 1000)


class SpanHandle:
    """What the `with tracer.span(...)` block gets, to annotate its span."""

    def __init__(self, record: dict[str, Any], now: Clock) -> None:
        self._record = record
        self._now = now

    @property
    def span_id(self) -> str:
        return str(self._record["span_id"])

    def set(self, key: str, value: Any) -> None:
        """Add an attribute. Dicts and lists are stored as JSON strings."""
        if isinstance(value, (dict, list)):
            value = json.dumps(value)
        self._record["attributes"][key] = value

    def event(self, name: str, attributes: Optional[dict[str, Any]] = None) -> None:
        self._record["events"].append(
            {"name": name, "time_ms": self._now(), "attributes": attributes or {}}
        )

    def status(self, code: str, error_type: Optional[str] = None) -> None:
        self._record["status"] = {"code": code}
        if error_type:
            self.set("error.type", error_type)


class Tracer:
    """Records one trace. IDs run s01, s02, ... in the order spans start."""

    def __init__(self, trace_id: str, clock: Optional[Clock] = None) -> None:
        self.trace_id = trace_id
        self._clock = clock or _monotonic_ms
        self._zero = self._clock()
        self._stack: list[str] = []
        self._finished: list[dict[str, Any]] = []
        self._count = 0

    def _now(self) -> int:
        return self._clock() - self._zero

    @contextmanager
    def span(
        self, name: str, attributes: Optional[dict[str, Any]] = None
    ) -> Iterator[SpanHandle]:
        """Open a child of the innermost open span; close it when the block ends."""
        self._count += 1
        record: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": f"s{self._count:02d}",
            "parent_id": self._stack[-1] if self._stack else None,
            "name": name,
            "start_ms": self._now(),
            "end_ms": None,
            "status": {"code": "OK"},
            "attributes": {},
            "events": [],
        }
        handle = SpanHandle(record, self._now)
        for key, value in (attributes or {}).items():
            handle.set(key, value)
        self._stack.append(record["span_id"])
        try:
            yield handle
        except Exception as exc:
            handle.status("ERROR", getattr(exc, "kind", type(exc).__name__))
            handle.event(
                "exception",
                {
                    "exception.type": type(exc).__name__,
                    "exception.message": str(exc),
                },
            )
            raise
        finally:
            record["end_ms"] = self._now()
            self._stack.pop()
            self._finished.append(record)

    def export(self) -> list[dict[str, Any]]:
        """Finished spans in the order they ended, as an exporter would send them."""
        return copy.deepcopy(self._finished)
