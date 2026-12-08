"""Chapter 7.3 Lab: Workflow Profile Advisor (reference solution).

Profile GrantDesk's workflow, rank the fixes, and check each by re-profiling.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Callable

import desk_env as desk
from desk_env import (  # noqa: F401  # pylint: disable=unused-import
    Check,
    Rec,
    Recorder,
    compare_runs,
    format_rec,
    load_config,
    load_profiles,
    parallel_groups,
    show_config,
    summarize,
    workflow_latency_ms,
)

PROFILES = load_profiles()


def track(name: str, fn: Callable, recorder: Recorder) -> Callable:
    """Wrap any callable so each call leaves one record, without changing it."""

    def wrapped(**kwargs: Any) -> Any:
        args_key = json.dumps(kwargs, sort_keys=True, default=str)
        t0 = recorder.clock()

        def record(tokens: int, cost: float, status: str) -> None:
            t1 = recorder.clock()
            recorder.records.append(
                {
                    "request": recorder.request_id,
                    "step": recorder.step_id,
                    "function": name,
                    "start_ms": t0,
                    "end_ms": t1,
                    "latency_ms": round(t1 - t0, 3),
                    "tokens": tokens,
                    "cost_usd": cost,
                    "args_key": args_key,
                    "status": status,
                }
            )

        try:
            result = fn(**kwargs)
        except Exception as exc:
            record(0, 0.0, f"error:{type(exc).__name__}")
            raise
        usage = result.get("usage") if isinstance(result, dict) else None
        tokens = 0
        if isinstance(usage, dict):
            tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        price = recorder.prices.get(name, {})
        cost = tokens / 1000 * price.get("usd_per_1k_tokens", 0)
        record(tokens, round(cost + price.get("usd_per_call", 0), 6), "ok")
        return result

    return wrapped


def recommend(  # pylint: disable=too-many-locals
    records: list[dict], config: dict, min_parallel_gain: float = 0.30
) -> list[Rec]:
    """Rank caching and parallelization by the latency each one would remove."""
    ok = [r for r in records if r["status"] == "ok"]
    total = workflow_latency_ms(ok)
    recs: list[Rec] = []

    def add(kind: str, names: tuple, n: int, ms: float, usd: float, why: str) -> None:
        pct = round(ms / total, 6) if total else 0.0
        if not why:
            why = "RECOMMEND" if pct > min_parallel_gain else "BELOW_THRESHOLD"
        recs.append(Rec(kind, names, n, round(ms, 3), pct, round(usd, 6), why))

    seen: set[tuple[str, str]] = set()
    repeats: dict[str, list[dict]] = {}
    for r in ok:
        key = (r["function"], r["args_key"])
        if key in seen:
            repeats.setdefault(r["function"], []).append(r)
        seen.add(key)
    for name, calls in repeats.items():
        volatile = config["functions"][name].get("volatile") is True
        add(
            "cache",
            (name,),
            len(calls),
            sum(r["latency_ms"] for r in calls),
            sum(r["cost_usd"] for r in calls),
            "SKIP_VOLATILE" if volatile else "RECOMMEND",
        )

    steps = config["workflow"]["steps"]
    function_of = {s["id"]: s["function"] for s in steps}
    for group in parallel_groups(steps):
        count, saving = 0, 0.0
        for request in dict.fromkeys(r["request"] for r in ok):
            rows = sorted(
                (r for r in ok if r["request"] == request and r["step"] in group),
                key=lambda r: r["start_ms"],
            )
            back_to_back = all(
                b["start_ms"] >= a["end_ms"] for a, b in zip(rows, rows[1:])
            )
            if {r["step"] for r in rows} == set(group) and back_to_back:
                times = [r["latency_ms"] for r in rows]
                count, saving = count + 1, saving + sum(times) - max(times)
        if count:
            names = tuple(function_of[step] for step in group)
            add("parallel", names, count, saving, 0.0, "")
    return sorted(recs, key=lambda r: (-r.latency_saving_ms, r.kind, r.functions))


def validate(
    rec: Rec, before: list[dict], after: list[dict], tolerance: float = 0.20
) -> Check:
    """Compare the predicted saving with what a re-profile actually measured."""
    predicted = rec.latency_saving_ms
    if not (math.isfinite(predicted) and predicted > 0):
        raise ValueError("the recommendation predicts no saving to validate")
    if {r["request"] for r in before} != {r["request"] for r in after}:
        raise ValueError("before and after must replay the same requests")
    measured = round(workflow_latency_ms(before) - workflow_latency_ms(after), 3)
    ratio = round(measured / predicted, 4)
    if abs(ratio - 1) <= tolerance:
        verdict = "CONFIRMED"
    else:
        verdict = "UNDERDELIVERED" if ratio < 1 - tolerance else "OVERDELIVERED"
    return Check(rec.kind, predicted, measured, ratio, verdict)


def run_live(llm: Any, ids: tuple[str, ...] = desk.LIVE_IDS) -> list[dict]:
    """Replay 3 requests on a real clock, a real model writing replies (3 calls)."""
    return desk.run_live(llm, track, ids)


def report() -> None:
    """Rank, re-rank after caching, and validate three re-profiles."""
    desk.print_report(sys.modules[__name__])


def main() -> None:
    """Walk through the whole lab."""
    desk.run_main(sys.modules[__name__])


if __name__ == "__main__":
    main()
