"""Printed views for Lab 7.2 (provided). Plain text; words, never colour alone."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import fleet_data
import promlite
from promlite import GPU_UTIL, LATENCY, REQUESTS, Episode, Replay, Rule

_NO_DATA = "no data"


def clock(t: Optional[int]) -> str:
    """Seconds into the hour as MM:SS."""
    return "-" if t is None else f"{t // 60:02d}:{t % 60:02d}"


def show_scrape(target: str, t: int) -> None:
    """Print the raw text one target returned."""
    print(f"--- scrape of {target} at {clock(t)} ---")
    print(fleet_data.generate_scrape(target, t), end="")


# (chapter's illustrative name, [(when, name, where, unit)])
_METRIC_MAP = (
    (
        "nim_inference_requests_total",
        (
            ("now", REQUESTS, "NIM :8000/v1/metrics", "count, all finish reasons"),
            ("NIM 1.x", "request_success_total + request_failure_total", "", "count"),
            ("Triton", "nv_inference_request_success + _failure", ":8002", "count"),
        ),
    ),
    (
        "nim_inference_errors_total",
        (
            ("now", REQUESTS + '{finished_reason="error"}', "NIM", "count"),
            ("NIM 1.x", "request_failure_total", "NIM", "count"),
        ),
    ),
    (
        "nim_inference_duration_seconds",
        (
            ("now", LATENCY + " (histogram)", "NIM", "seconds"),
            ("NIM 1.x", "e2e_request_latency_seconds", "NIM", "seconds"),
        ),
    ),
    (
        "nim_inference_tokens_generated_total",
        (
            ("now", "vllm:generation_tokens_total", "NIM", "tokens"),
            ("NIM 1.x", "generation_tokens_total", "NIM", "tokens"),
        ),
    ),
    (
        "nim_gpu_utilization_percent",
        (
            ("now", GPU_UTIL, "DCGM exporter 4.9+ :9400", "ratio 0-1"),
            ("older", "DCGM_FI_DEV_GPU_UTIL", "DCGM exporter <4.9", "percent 0-100"),
            ("Triton", "nv_gpu_utilization", ":8002", "ratio 0-1"),
        ),
    ),
    (
        "(not in the chapter: KV cache and queue)",
        (
            ("now", "vllm:kv_cache_usage_perc", "NIM", "ratio 0-1 despite 'perc'"),
            ("now", "vllm:num_requests_waiting", "NIM", "count"),
            ("NIM 1.x", "gpu_cache_usage_perc, num_requests_waiting", "NIM", ""),
        ),
    ),
)


def show_metric_map() -> None:
    """Chapter names mapped to real sources (docs read 2026-12-07)."""
    print("Chapter names are illustrative. Real names, by source and version:")
    for chapter_name, rows in _METRIC_MAP:
        print(f"\n{chapter_name}")
        for when, name, where, unit in rows:
            details = ", ".join(part for part in (where, unit) if part)
            print(f"  {when:<8} {name}  [{details}]")
    print("\nThe engine metrics NIM passes through have no GPU utilization series:")
    print("scrape DCGM for it.")


def naive_rate_demo(replay: Replay) -> None:
    """Subtract first from last across nim-0's restart and watch it fail."""
    series = replay.window(REQUESTS, 3030, 300, pod="nim-0", finished_reason="stop")
    points = next(iter(series.values()))
    print(f'nim-0 {REQUESTS}{{finished_reason="stop"}}, last 5 m at 50:30:')
    for t, value in points[-4:]:
        print(f"  {clock(t)}  {value:>10.0f}")
    print(f"naive: {promlite.naive_rate(points):.2f} req/s")
    print(f"decreases (counter resets) in the window: {promlite.count_resets(points)}")


def show_profiles() -> None:
    """P95 of the three latency shapes hidden in the data."""
    for name, percents in fleet_data.PROFILES.items():
        buckets = [
            (float(bound), float(count))
            for bound, count in zip(fleet_data.BUCKET_BOUNDS, percents)
        ]
        p95 = promlite.bucket_quantile(0.95, buckets)
        shares = ", ".join(
            f"<={bound}s {count}%"
            for bound, count in zip(("0.5", "2.0"), percents[1::3])
        )
        print(f"{name:<9} P95 = {p95:.3f} s   ({shares})")


def show_rules(rules: Sequence[Rule]) -> None:
    """The four rules as they would be written for Prometheus (read-only text)."""
    for rule in rules:
        print(
            f"{rule.name}  severity={rule.severity}  for={rule.for_s}s  "
            f"keep_firing_for={rule.keep_firing_for_s}s"
        )
        print(f"  expr: {rule.promql}")


def show_stale_rule(replay: Replay) -> None:
    """What a rule written before the DCGM rename does today: nothing, quietly."""
    total = len(replay.times)
    print("The chapter-style GPU rule (> 95), tried two ways:")
    for metric in ("DCGM_FI_DEV_GPU_UTIL", GPU_UTIL):
        values: List[float] = []
        evaluated = 0
        for t in replay.times:
            found = replay.instant(metric, t)
            evaluated += bool(found)
            values += found.values()
        above = sum(value > 95 for value in values)
        largest = f"largest value {max(values):.2f}" if values else "NO SERIES"
        print(
            f"  {metric} > 95: data at {evaluated} of {total} evaluations, "
            f"{largest}, samples above threshold {above}"
        )
    print("Neither can ever fire, and an alert that never fires looks healthy.")


def _fmt(value: Optional[float], spec: str = ".3f") -> str:
    return _NO_DATA if value is None else format(value, spec)


def _fleet_rate(
    replay: Replay, t: int, counter_rate: Callable, window_s: int = 60
) -> Optional[float]:
    rates = [counter_rate(p) for p in replay.window(REQUESTS, t, window_s).values()]
    if not rates or any(rate is None for rate in rates):
        return None
    return sum(rates)


def _share_over_2s(replay: Replay, t: int, counter_rate: Callable) -> Optional[float]:
    totals = {}
    for bound in ("2.0", "+Inf"):
        series = replay.window(LATENCY + "_bucket", t, 300, le=bound)
        rates = [counter_rate(points) for points in series.values()]
        if not rates or any(rate is None for rate in rates):
            return None
        totals[bound] = sum(rates)
    return 1 - totals["2.0"] / totals["+Inf"] if totals["+Inf"] else None


def _missed_in(replay: Replay, t: int, window_s: int) -> List[str]:
    return [
        target
        for target, gaps in replay.missed_scrapes().items()
        if any(t - window_s < gap <= t for gap in gaps)
    ]


def _by_pod(replay: Replay, metric: str, t: int) -> Dict[str, float]:
    return {dict(key)["pod"]: value for key, value in replay.instant(metric, t).items()}


def _percent(share: Optional[float], spec: str) -> str:
    return _fmt(None if share is None else 100 * share, spec)


def _dashboard_row(
    replay: Replay, t: int, counter_rate: Callable, quantile_by: Callable
) -> str:
    p50 = quantile_by(replay, LATENCY, 0.50, t, 300).get(())
    p95 = quantile_by(replay, LATENCY, 0.95, t, 300).get(())
    by_pod = quantile_by(replay, LATENCY, 0.95, t, 300, by=("pod",))
    pods = [by_pod.get((pod,)) for pod in fleet_data.PODS]
    average = None if None in pods else sum(pods) / len(pods)
    gpus = _by_pod(replay, GPU_UTIL, t)
    gpu = "/".join(_fmt(gpus.get(pod), ".2f") for pod in fleet_data.PODS)
    cache = _by_pod(replay, "vllm:kv_cache_usage_perc", t).get("nim-1")
    waiting = _by_pod(replay, "vllm:num_requests_waiting", t).get("nim-1")
    missed = _missed_in(replay, t, 300)
    return (
        f"{clock(t):<6}{_fmt(_fleet_rate(replay, t, counter_rate), '.1f'):>8}"
        f"{_fmt(p50):>8}{_fmt(p95):>8}{_fmt(average):>9}{_fmt(pods[1]):>8}"
        f"{_percent(promlite.error_ratio(replay, t, counter_rate), '.2f'):>8}"
        f"{gpu:>11}{_fmt(cache, '.2f'):>7}{_fmt(waiting, '.0f'):>8}"
        + (f"  MISSED SCRAPES: {', '.join(missed)}" if missed else "")
    )


def dashboard(
    replay: Replay,
    counter_rate: Callable,
    quantile_by: Callable,
    every_s: int = 300,
) -> None:
    """One row every `every_s` seconds, like reading the Grafana panels."""
    print("Dashboard (synthetic fleet). Latency in seconds; GPU and KV are ratios 0-1.")
    print(
        f"{'time':<6}{'req/s':>8}{'P50':>8}{'P95':>8}{'avg-pod':>9}{'nim-1':>8}"
        f"{'err %':>8}{'GPU 0/1':>11}{'KV 1':>7}{'wait 1':>8}"
    )
    print(f"{'':<6}{'1 m':>8}{'5 m':>8}{'5 m':>8}{'P95':>9}{'P95':>8}{'5 m':>8}")
    for t in range(every_s, replay.times[-1] + 1, every_s):
        print(_dashboard_row(replay, t, counter_rate, quantile_by))
    spike = range(600, 1081, 30)
    for window_s, label in ((60, "1 m"), (300, "5 m")):
        peaks = [quantile_by(replay, LATENCY, 0.95, t, window_s).get(()) for t in spike]
        known = [value for value in peaks if value is not None]
        print(
            f"Early spike (10:00-18:00), highest fleet P95 with a {label} window: "
            f"{_fmt(max(known) if known else None)} s"
        )
    print(
        "Share of fleet requests slower than 2 s in the 5 m to 25:00: "
        f"{_percent(_share_over_2s(replay, 1500, counter_rate), '.1f')} %"
    )


def _episode_row(episode: Episode) -> str:
    fired = "PENDING ONLY" if episode.fired_at is None else clock(episode.fired_at)
    if episode.resolved_at is None:
        resolved = "STILL PENDING" if episode.fired_at is None else "STILL FIRING"
    elif episode.no_data_at_end:
        resolved = f"{clock(episode.resolved_at)} NO DATA"
    else:
        resolved = clock(episode.resolved_at)
    return (
        f"{episode.alert:<18}{episode.instance:<11}{episode.severity:<10}"
        f"{clock(episode.pending_at):<9}{fired:<14}{resolved:<15}{episode.peak:>7.3f}"
    )


def _span(first: int, last: int) -> str:
    return clock(first) if first == last else f"{clock(first)}-{clock(last)}"


def coverage_report(replay: Replay, rules: Sequence[Rule]) -> None:
    """Say where the evidence is missing, so silence is not read as health."""
    print("\nData coverage")
    missed = replay.missed_scrapes()
    if not missed:
        print("  Missed scrapes: none")
    for target, gaps in missed.items():
        print(
            f"  Missed scrapes: {target} missed {len(gaps)} of {len(replay.times)} "
            f"(between {clock(gaps[0])} and {clock(gaps[-1])}). Figures covering "
            "that time are incomplete."
        )
    lines = [
        f"    {rule.name} {instance}: {_span(first, last)}"
        for rule in rules
        for instance, first, last in promlite.no_value_spans(rule, replay)
    ]
    if lines:
        print("  Not evaluated (no value, which is NOT the same as healthy):")
        print("\n".join(lines))
    else:
        print("  Every rule had a value at every evaluation.")


def alert_report(
    episodes: Sequence[Episode],
    replay: Optional[Replay] = None,
    rules: Sequence[Rule] = (),
) -> None:
    """The alert timeline, the annotations, and the data-coverage check."""
    print("Alert timeline (synthetic hour; times are MM:SS)")
    print(
        f"{'alert':<18}{'instance':<11}{'severity':<10}{'pending':<9}{'fired':<14}"
        f"{'resolved':<15}{'peak':>7}"
    )
    for episode in episodes:
        print(_episode_row(episode))
    fired = sum(episode.fired_at is not None for episode in episodes)
    print(f"{len(episodes)} episodes: {fired} fired, {len(episodes) - fired} did not.")
    print("\nAnnotations on the alerts that fired")
    paged = sorted(
        (episode.fired_at, episode.summary)
        for episode in episodes
        if episode.fired_at is not None
    )
    for fired_at, summary in paged:
        print(f"  {clock(fired_at)}  {summary}")
    if replay is None:
        print("\nData coverage: NOT CHECKED (pass the replay to alert_report).")
    else:
        coverage_report(replay, rules)
