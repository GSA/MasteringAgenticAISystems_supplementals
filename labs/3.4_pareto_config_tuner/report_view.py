"""
Provided printing code behind `report(sweep)` in starter.py and solution.py.

You do not need to change this file. `tuner` is the module that calls it, so the
report always runs your functions.
"""

from __future__ import annotations

from typing import Any


def _naive(tuner: Any, sweep: Any) -> None:
    best = tuner.naive_best(tuner.summarize(sweep.records, sweep.tune_ids))
    print(
        f"Most accurate on tuning: {best['config_id']} accuracy "
        f"{best['accuracy']:.3f}, P95 {best['p95_s']:.2f} s, "
        f"${best['cost_usd']:.5f} per question"
    )


def _elbow(tuner: Any, sweep: Any) -> None:
    tune = tuner.summarize(sweep.records, sweep.tune_ids)
    iters, depth = (
        [
            (setting, row["accuracy"])
            for setting, row in tuner.one_at_a_time(tune, tuner.BASELINE, name)
        ]
        for name in ("max_iterations", "retrieval_k")
    )
    print(
        f"Iteration budget elbow: {tuner.elbow(iters, 0.05)} at min gain 0.05, "
        f"{tuner.elbow(iters, 0.10)} at min gain 0.10"
    )
    print(f"Retrieval depth elbow: k={tuner.elbow(depth, 0.02)} at min gain 0.02")


def _front(tuner: Any, sweep: Any) -> None:
    rows = list(tuner.summarize(sweep.records, sweep.tune_ids).values())
    front = tuner.pareto_front(rows)
    print(f"front {len(front)} of {len(rows)}")
    for row in sorted(front, key=lambda r: r["cost_usd"]):
        print(
            f"    {row['config_id']:<19} accuracy {row['accuracy']:.3f}  "
            f"P95 {row['p95_s']:.2f} s  ${row['cost_usd']:.5f}"
        )


def _limits(tuner: Any, sweep: Any) -> None:
    rows = list(tuner.summarize(sweep.records, sweep.tune_ids).values())
    try:
        picked = tuner.choose(rows, tuner.SLA, tuner.ACCURACY_FIRST)["config_id"]
    except tuner.NoFeasibleConfig as exc:
        picked = f"no feasible configuration ({exc})"
    print(f"Best tuning row inside the SLA, accuracy first: {picked}")


def _presets(tuner: Any, sweep: Any) -> None:
    for name, limits, priority in tuner.PRESETS:
        try:
            result = tuner.tune_then_validate(
                sweep.records, sweep.tune_ids, sweep.holdout_ids, limits, priority
            )
        except tuner.NoFeasibleConfig as exc:
            print(f"{name}: no feasible configuration ({exc})")
            continue
        tune, held = result.tune, result.holdout
        # Taken from the two rows, so rounding result.gap cannot change a digit.
        gap = tune["accuracy"] - held["accuracy"]
        print(
            f"{name}: {result.config_id} tune {tune['accuracy']:.3f} "
            f"holdout {held['accuracy']:.3f} gap {gap:+.3f} "
            f"{' '.join([result.verdict, *result.reasons])}"
        )
        print(
            f"    P95 tune {tune['p95_s']:.2f} s, holdout {held['p95_s']:.2f} s; "
            f"cost tune ${tune['cost_usd']:.5f}, holdout ${held['cost_usd']:.5f}"
        )


def _bias(tuner: Any, sweep: Any) -> None:
    tune = tuner.summarize(sweep.records, sweep.tune_ids)
    holdout = tuner.summarize(sweep.records, sweep.holdout_ids)
    gaps = {cid: tune[cid]["accuracy"] - holdout[cid]["accuracy"] for cid in tune}
    front = [row["config_id"] for row in tuner.pareto_front(list(tune.values()))]
    print(
        "Selection bias, mean tuning minus holdout accuracy: "
        f"{sum(gaps[c] for c in front) / len(front):+.3f} on the {len(front)} front "
        f"configurations, {sum(gaps.values()) / len(gaps):+.3f} across all {len(gaps)}"
    )


SECTIONS = (
    ("naive pick", _naive),
    ("elbow", _elbow),
    ("front", _front),
    ("limits", _limits),
    ("presets", _presets),
    ("selection bias", _bias),
)


def print_report(tuner: Any, sweep: Any) -> None:
    """Print each section; an unfinished TODO is named instead of its section."""
    for label, section in SECTIONS:
        try:
            section(tuner, sweep)
        except NotImplementedError as exc:
            print(f"{label}: {exc} not done")
