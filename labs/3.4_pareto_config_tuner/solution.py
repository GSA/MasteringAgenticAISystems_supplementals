"""
Chapter 3.4 Lab: reference solution for the Pareto configuration tuner.

A "row" is a dict with at least config_id, accuracy, p95_s and cost_usd.
No model is called anywhere in this file.

Run it: python3 solution.py
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import report_view
import sweep_data

Row = Dict[str, Any]
Priority = Sequence[Tuple[str, str]]

SENSES = {"accuracy": "max", "p95_s": "min", "cost_usd": "min"}
ACCURACY_FIRST = [("accuracy", "max"), ("cost_usd", "min"), ("p95_s", "min")]
COST_FIRST = [("cost_usd", "min"), ("accuracy", "max"), ("p95_s", "min")]
SLA = {"max_p95_s": 4.5, "max_cost_usd": 0.0015, "min_accuracy": 0.80}
QUALITY = {"max_p95_s": 10.0, "max_cost_usd": 0.05, "min_accuracy": 0.80}
PRESETS = [
    ("SLA accuracy-first", SLA, ACCURACY_FIRST),
    ("SLA cost-first", SLA, COST_FIRST),
    ("quality-first", QUALITY, ACCURACY_FIRST),
]
PARAMS = ("model", "temperature", "retrieval_k", "max_iterations")
BASELINE = "small-t0.0-k5-i6"


class NoFeasibleConfig(ValueError):
    """No configuration meets every hard limit."""


@dataclass
class TuneResult:
    """The configuration chosen on tuning data, and how it did on the holdout."""

    config_id: str
    tune: Row
    holdout: Row
    gap: float
    reasons: List[str]
    verdict: str
    front_size: int


# --- Provided: used in the We Do steps ---------------------------------------


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with q% of values at or below."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty list")
    rank = int(-(-q * len(ordered) // 100))
    return ordered[max(rank, 1) - 1]


def summarize(records: Sequence[Row], ids: Iterable[str]) -> Dict[str, Row]:
    """One row per configuration, computed only over the question IDs given."""
    wanted = set(ids)
    runs: Dict[str, List[Row]] = {}
    for record in records:
        if record["qid"] in wanted:
            runs.setdefault(record["config_id"], []).append(record)
    return {
        cid: {
            "config_id": cid,
            **{name: group[0][name] for name in PARAMS},
            "accuracy": sum(r["correct"] for r in group) / len(group),
            "p95_s": percentile((r["latency_s"] for r in group), 95),
            "cost_usd": sum(r["cost_usd"] for r in group) / len(group),
        }
        for cid, group in runs.items()
    }


def show_sweep(sweep: sweep_data.Sweep) -> None:
    """Print the size of the sweep and the tuning / holdout split."""
    timeouts = sum(r["outcome"] == "timeout" for r in sweep.records)
    print(
        f"{len(sweep.records):,} records ({timeouts:,} iteration timeouts), "
        f"{len(sweep.config_ids)} configurations"
    )
    for name, ids in (("tuning", sweep.tune_ids), ("holdout", sweep.holdout_ids)):
        chosen = set(ids)
        kinds = Counter(q["type"] for q in sweep.queries if q["qid"] in chosen)
        print(
            f"{name:<8}{ids[0]}-{ids[-1]}: {kinds['simple']} simple, "
            f"{kinds['moderate']} moderate, {kinds['complex']} complex"
        )


def naive_best(metrics: Mapping[str, Row]) -> Row:
    """The single most accurate row, ignoring latency and cost."""
    return max(metrics.values(), key=lambda row: row["accuracy"])


def one_at_a_time(
    metrics: Mapping[str, Row], base: str, param: str
) -> List[Tuple[Any, Row]]:
    """Vary one parameter from the baseline row and hold the other three fixed."""
    if param not in PARAMS:
        raise ValueError(f"param must be one of {PARAMS}")
    fixed = [name for name in PARAMS if name != param]
    same = [
        row
        for row in metrics.values()
        if all(row[name] == metrics[base][name] for name in fixed)
    ]
    return sorted(((row[param], row) for row in same), key=lambda pair: pair[0])


def temperature_slice(
    sweep: sweep_data.Sweep, model: str, k: int, iters: int
) -> List[Tuple[float, Row, Row]]:
    """Print accuracy by temperature on the tuning and the holdout questions."""
    tune = summarize(sweep.records, sweep.tune_ids)
    holdout = summarize(sweep.records, sweep.holdout_ids)
    n = len(sweep.tune_ids)
    out, errors = [], []
    print(f"{model}, k={k}, {iters} iterations")
    print("temperature  tuning  std. error  holdout")
    for temp in sweep_data.TEMPS:
        cid = sweep_data.config_id(model, temp, k, iters)
        p = tune[cid]["accuracy"]
        errors.append(math.sqrt(p * (1 - p) / n))
        h = holdout[cid]["accuracy"]
        print(f"{temp:>11.1f}  {p:.3f}   +/-{errors[-1]:.3f}    {h:.3f}")
        out.append((temp, tune[cid], holdout[cid]))
    print(
        f"One standard error at n = {n} is about +/-{min(errors):.2f} to "
        f"+/-{max(errors):.2f}; a gap between two rows is noisier still."
    )
    return out


# --- You Do: TODO 1 to TODO 4 ------------------------------------------------


def elbow(curve: List[Tuple[float, float]], min_gain: float) -> float:
    """TODO 1: first setting whose next step gains less than min_gain, else last.

    `curve` is (setting, accuracy) pairs. Round each gain to 9 decimals before
    comparing. ValueError: fewer than 2 points, or settings not increasing.
    """
    if len(curve) < 2:
        raise ValueError("elbow needs at least two points")
    if any(b[0] <= a[0] for a, b in zip(curve, curve[1:])):
        raise ValueError("settings must be strictly increasing")
    for (setting, accuracy), (_, following) in zip(curve, curve[1:]):
        if round(following - accuracy, 9) < min_gain:
            return setting
    return curve[-1][0]


def _dominates(a: Row, b: Row, senses: Mapping[str, str]) -> bool:
    """a is at least as good as b everywhere and strictly better somewhere."""
    better = False
    for metric, sense in senses.items():
        edge = a[metric] - b[metric] if sense == "max" else b[metric] - a[metric]
        if edge < 0:
            return False
        better = better or edge > 0
    return better


def pareto_front(  # pylint: disable=dangerous-default-value
    rows: List[Row],
    senses: Mapping[str, str] = SENSES,
) -> List[Row]:
    """TODO 2: the rows that no other row dominates, in input order.

    A dominates B if it is at least as good on every metric in `senses` and
    strictly better on one. ValueError: a sense other than 'max' or 'min'.
    """
    if any(sense not in ("max", "min") for sense in senses.values()):
        raise ValueError(f"every sense must be 'max' or 'min': {dict(senses)}")
    return [
        row
        for row in rows
        if not any(_dominates(other, row, senses) for other in rows if other is not row)
    ]


def _broken_limits(row: Row, constraints: Mapping[str, float]) -> List[str]:
    """The SLA reasons for one row, in the order accuracy, latency, cost."""
    broken = []
    if "min_accuracy" in constraints and row["accuracy"] < constraints["min_accuracy"]:
        broken.append("SLA:accuracy")
    if "max_p95_s" in constraints and row["p95_s"] > constraints["max_p95_s"]:
        broken.append("SLA:p95_s")
    if "max_cost_usd" in constraints and row["cost_usd"] > constraints["max_cost_usd"]:
        broken.append("SLA:cost_usd")
    return broken


def choose(
    rows: List[Row], constraints: Mapping[str, float], priority: Priority
) -> Row:
    """TODO 3: the best row, by priority, among those that meet every limit.

    Limits (inclusive; a missing one means no limit): min_accuracy, max_p95_s,
    max_cost_usd. Order by `priority`, then config_id ascending. Do not change
    `rows`. NoFeasibleConfig, with '0 of <len(rows)>' in it: nothing fits.
    """
    feasible = [row for row in rows if not _broken_limits(row, constraints)]
    if not feasible:
        raise NoFeasibleConfig(
            f"0 of {len(rows)} configurations meet every limit: {dict(constraints)}"
        )

    def key(row: Row) -> tuple:
        ranked = tuple(-row[m] if s == "max" else row[m] for m, s in priority)
        return ranked + (row["config_id"],)

    return min(feasible, key=key)


def tune_then_validate(
    records: Sequence[Row],
    tune_ids: Sequence[str],
    holdout_ids: Sequence[str],
    constraints: Mapping[str, float],
    priority: Priority,
    max_gap: float = 0.05,
) -> TuneResult:
    """TODO 4: choose on the tuning IDs only, then check that choice on the holdout.

    reasons: 'OVERFIT' if tuning minus holdout accuracy, rounded to 9
    decimals, is above max_gap; then 'SLA:accuracy', 'SLA:p95_s',
    'SLA:cost_usd' for each limit the holdout breaks. verdict: 'PASS' or
    'FAIL'. ValueError('tuning and holdout overlap') if the ID sets overlap.
    """
    if set(tune_ids) & set(holdout_ids):
        raise ValueError("tuning and holdout overlap")
    front = pareto_front(list(summarize(records, tune_ids).values()))
    chosen = choose(front, constraints, priority)
    cid = chosen["config_id"]
    held = summarize([r for r in records if r["config_id"] == cid], holdout_ids)[cid]
    gap = chosen["accuracy"] - held["accuracy"]
    reasons = ["OVERFIT"] if round(gap, 9) > max_gap else []
    reasons += _broken_limits(held, constraints)
    verdict = "FAIL" if reasons else "PASS"
    return TuneResult(cid, chosen, held, gap, reasons, verdict, len(front))


# --- Provided: the report ----------------------------------------------------


def report(sweep: sweep_data.Sweep) -> None:
    """Print the full tuning report; an unfinished TODO is named, not hidden."""
    report_view.print_report(sys.modules[__name__], sweep)


def main() -> None:
    """Generate the sweep, describe it, and print the report."""
    sweep = sweep_data.generate()
    show_sweep(sweep)
    print()
    report(sweep)


if __name__ == "__main__":
    main()
