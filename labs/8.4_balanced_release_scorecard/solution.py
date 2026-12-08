"""Lab 8.4 reference solution: a balanced release scorecard.

Same public API as starter.py. The rules, the report, the ship verdict and the
summary checker are provided in scorecard_tools.py.
"""

from __future__ import annotations

import math
import operator
import sys
from typing import Any

import scorecard_tools
from helpline_logs import SEGMENTS
from scorecard_tools import (
    PATTERNS,
    SCORECARD,
    SURVEY_SCALES,
    Card,
    Row,
    executive_summary,
    facts_from,
    operational,
    operational_table,
    print_rules,
    segment_counts,
    show_dashboard,
    summary_problems,
    unsupported_numbers,
    usable,
    verdict,
)

__all__ = [
    "PATTERNS",
    "SCORECARD",
    "Card",
    "Row",
    "executive_summary",
    "facts_from",
    "main",
    "metrics",
    "operational",
    "operational_table",
    "print_rules",
    "release_facts",
    "report",
    "satisfaction",
    "scorecard",
    "segment_counts",
    "segment_readout",
    "show_dashboard",
    "summary_problems",
    "unsupported_numbers",
    "verdict",
]


# --- TODO 1 ------------------------------------------------------------------


def _answers(records: list[dict], field: str) -> list[int]:
    """The valid answers to one survey question; non-responses are skipped."""
    low, high = SURVEY_SCALES[field]
    values = []
    for record in records:
        value = record[field]
        if value is None:
            continue
        whole = isinstance(value, int) and not isinstance(value, bool)
        if not whole or not low <= value <= high:
            raise ValueError(
                f"{field} out of scale in record {record['id']}: {value!r}"
            )
        values.append(value)
    return values


def satisfaction(records: list[dict]) -> dict:
    """CSAT (top-2-box %), NPS and mean CES, each with its number of answers."""
    csat = _answers(records, "csat")
    nps = _answers(records, "nps")
    ces = _answers(records, "ces")
    promoters = sum(v >= 9 for v in nps)
    detractors = sum(v <= 6 for v in nps)
    return {
        "csat": round(100 * sum(v >= 4 for v in csat) / len(csat), 2) if csat else None,
        "nps": round(100 * (promoters - detractors) / len(nps), 2) if nps else None,
        "ces": round(sum(ces) / len(ces), 2) if ces else None,
        "n_csat": len(csat),
        "n_nps": len(nps),
        "n_ces": len(ces),
    }


# --- TODO 2 ------------------------------------------------------------------

OPERATORS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def scorecard(  # pylint: disable=dangerous-default-value,redefined-outer-name
    metrics: dict, targets: dict = SCORECARD, patterns: list = PATTERNS
) -> Card:
    """Score one release against the ranges and look for divergence patterns."""
    rows = []
    for name, (low, high) in targets.items():
        value = metrics.get(name)
        if not usable(name, value):
            status = "NO DATA"
        elif (low is None or value >= low) and (high is None or value <= high):
            status = "PASS"
        else:
            status = "FAIL"
        rows.append(Row(name, value, low, high, status))

    for pattern in patterns:
        for _, op, _ in pattern["when"]:
            if op not in OPERATORS:
                raise ValueError(f"unknown operator {op!r} in {pattern['name']}")
    flags = [
        pattern["name"]
        for pattern in patterns
        if all(
            usable(name, metrics.get(name)) and OPERATORS[op](metrics[name], limit)
            for name, op, limit in pattern["when"]
        )
    ]
    return Card(rows, flags)


# --- TODO 3 ------------------------------------------------------------------


def _tally(records: list[dict]) -> dict[str, tuple[int, int]]:
    """{segment: (conversations, successes)}."""
    tally: dict[str, tuple[int, int]] = {}
    for record in records:
        count, successes = tally.get(record["segment"], (0, 0))
        done = record["status"] == "success"
        tally[record["segment"]] = (count + 1, successes + done)
    return tally


def _rate(successes: int, count: int) -> float:
    return round(100 * successes / count, 2)


def segment_readout(base: list[dict], cand: list[dict]) -> dict:
    """Compare completion by segment, in total, and at the baseline's mix."""
    if not base or not cand:
        raise ValueError("both releases need at least one record")
    old, new = _tally(base), _tally(cand)
    one_sided = sorted(set(old) ^ set(new), key=str)
    if one_sided:
        raise ValueError(f"segment in only one release: {', '.join(one_sided)}")
    unknown = sorted(set(old) - set(SEGMENTS), key=str)
    if unknown:
        raise ValueError(f"unknown segment: {', '.join(map(str, unknown))}")

    rows: list[dict[str, Any]] = []
    for segment in (s for s in SEGMENTS if s in old):
        base_rate = _rate(old[segment][1], old[segment][0])
        cand_rate = _rate(new[segment][1], new[segment][0])
        rows.append(
            {
                "segment": segment,
                "base_n": old[segment][0],
                "base_rate": base_rate,
                "cand_n": new[segment][0],
                "cand_rate": cand_rate,
                "delta": round(cand_rate - base_rate, 2),
            }
        )

    base_rate = _rate(sum(s for _, s in old.values()), len(base))
    cand_rate = _rate(sum(s for _, s in new.values()), len(cand))
    # The candidate's segment rates, weighted by the baseline's conversation counts.
    weighted = math.fsum(n * new[s][1] / new[s][0] for s, (n, _) in old.items())
    adjusted = round(100 * weighted / len(base), 2)
    delta = round(cand_rate - base_rate, 2)
    deltas = [row["delta"] for row in rows]
    return {
        "segments": rows,
        "base_rate": base_rate,
        "cand_rate": cand_rate,
        "delta": delta,
        "adjusted_cand_rate": adjusted,
        "adjusted_delta": round(adjusted - base_rate, 2),
        "reversal": (all(d > 0 for d in deltas) and delta < 0)
        or (all(d < 0 for d in deltas) and delta > 0),
    }


# --- Provided: identical in starter.py and solution.py -----------------------


def metrics(records: list[dict]) -> dict:
    """Operational and survey metrics for one release."""
    return {**operational(records), **satisfaction(records)}


def release_facts() -> dict[str, float]:
    """Every number in the report, for the model-drafted summary."""
    return scorecard_tools.release_facts(sys.modules[__name__])


def report() -> None:
    """Print the release report."""
    scorecard_tools.print_report(sys.modules[__name__])


def main() -> None:
    """We Do 1 to 4, then the report."""
    scorecard_tools.run_lab(sys.modules[__name__])


if __name__ == "__main__":
    main()
