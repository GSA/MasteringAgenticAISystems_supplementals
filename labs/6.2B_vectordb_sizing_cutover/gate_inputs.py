"""
Provided: the fail-closed input check for the cutover gate. You do not edit it.

A gate that only asks "is this number over the limit?" passes whenever it cannot
read the number: `float("nan") > 200` is False, and a missing-ID list that came
back as None looks empty. So the gate must first prove it can read every input,
and stop if it cannot.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

REQUIRED = {
    "baseline": ("collection", "recall"),
    "candidate": (
        "collection",
        "collection_model",
        "query_model",
        "recall",
        "missing_ids",
        "extra_ids",
        "p95_ms",
    ),
    "capacity": ("dual_run_node_bytes", "node_limit_bytes"),
}


def _number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _readable(key: str, value: Any) -> bool:
    if key in ("collection", "collection_model", "query_model"):
        return isinstance(value, str) and bool(value)
    if key in ("missing_ids", "extra_ids"):
        return isinstance(value, (list, tuple, set, frozenset)) and all(
            isinstance(item, str) for item in value
        )
    if key == "recall":
        return _number(value) and 0 <= value <= 1
    return _number(value) and value > 0  # latency and byte counts


def require_readable(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    capacity: Mapping[str, Any],
    **limits: Any,
) -> None:
    """Raise ValueError unless every metric and limit is present and readable.

    Pass the gate's numeric limits as keywords, so that a limit that is NaN or
    None cannot switch a check off.
    """
    sections = {"baseline": baseline, "candidate": candidate, "capacity": capacity}
    for section, keys in REQUIRED.items():
        metrics = sections[section]
        for key in keys:
            if not isinstance(metrics, Mapping) or key not in metrics:
                raise ValueError(f"missing key: {section}['{key}']")
            if not _readable(key, metrics[key]):
                raise ValueError(
                    f"unreadable value: {section}['{key}'] = {metrics[key]!r}"
                )
    for name, value in limits.items():
        if not (_number(value) and value >= 0):
            raise ValueError(f"unreadable limit: {name} = {value!r}")
