"""
SYNTHETIC scrapes for Lab 7.2 (provided; read it, don't edit it).

Nothing here was recorded from a real system. The generator writes one invented
hour of Prometheus exposition text for two NIM pods (nim-0, nim-1) and the DCGM
GPU exporter next to each, scraped every 30 seconds. It uses no random numbers,
so every run prints the same text.

Metric names and units follow the public docs read on 2026-12-07: NIM 2.x passes
its vLLM engine's `vllm:` metrics through, and DCGM exporter 4.9+ reports GPU
utilization as a 0-1 ratio. The values, label values, histogram bucket bounds and
model name are the lab's own.

The hour hides five events:
  10:00-13:00  a short latency spike on both pods
  20:00-45:00  a busy period; nim-1 is slow with a full KV cache,
               except for a calm stretch at 30:00-35:00
  20:00-45:00  nim-1's GPU stays at 0.97
  40:00-44:00  nim-1 returns errors
  49:30-50:00  nim-0 restarts, so its counters start again from zero
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

SCRAPE_INTERVAL_S = 30
TIMES = list(range(0, 3601, SCRAPE_INTERVAL_S))
PODS = ("nim-0", "nim-1")
TARGET_LABELS: Dict[str, Dict[str, str]] = {
    "nim-0": {"pod": "nim-0"},
    "nim-1": {"pod": "nim-1"},
    "dcgm-nim-0": {"pod": "nim-0"},
    "dcgm-nim-1": {"pod": "nim-1"},
}

BUCKET_BOUNDS = ("0.25", "0.5", "1.0", "1.5", "2.0", "3.0", "5.0", "+Inf")
# Cumulative percent of requests at or under each bound, per latency profile.
PROFILES: Dict[str, tuple] = {
    "healthy": (70, 96, 99, 100, 100, 100, 100, 100),
    "spike": (40, 70, 85, 90, 92, 99, 100, 100),
    "degraded": (20, 45, 70, 80, 86, 97, 100, 100),
}
_MEAN_SECONDS = {"healthy": 0.3, "spike": 0.8, "degraded": 1.2}

_RESTART_POD, _RESTART_AT = "nim-0", 3000
_TOKENS_PER_REPLY = 120
_FB_USED_BYTES = 71000 * 1024 * 1024  # flat: KV-cache memory is reserved at start
_HEADER = "# SYNTHETIC scrape made by fleet_data.py for Lab 7.2; not a real system."


def _minute(t: int) -> int:
    """The minute of the hour that the interval ending at `t` belongs to."""
    return 0 if t == 0 else (t - SCRAPE_INTERVAL_S) // 60


def _busy(minute: int) -> bool:
    return 20 <= minute <= 44


def _profile(pod: str, minute: int) -> str:
    if 10 <= minute <= 12:
        return "spike"
    if pod == "nim-1" and (20 <= minute <= 29 or 35 <= minute <= 44):
        return "degraded"
    return "healthy"


def _add(totals: dict, requests: int, errors: int, profile: str) -> None:
    """Add one scrape interval's traffic to a pod's cumulative counters."""
    totals["stop"] += requests - errors
    totals["error"] += errors
    totals["tokens"] += (requests - errors) * _TOKENS_PER_REPLY
    totals["count"] += requests
    totals["sum"] += requests * _MEAN_SECONDS[profile]
    for index, percent in enumerate(PROFILES[profile]):
        totals["buckets"][index] += percent * requests // 100


def _zero() -> dict:
    return {
        "stop": 0,
        "error": 0,
        "tokens": 0,
        "count": 0,
        "sum": 0.0,
        "buckets": [0] * len(BUCKET_BOUNDS),
    }


@lru_cache(maxsize=None)
def _counters(pod: str) -> Dict[int, dict]:
    totals = _zero()
    for _ in range(50):  # the process had been up for a while before 00:00
        _add(totals, 600, 1, "healthy")
    history = {}
    for t in TIMES:
        if t > 0:
            minute = _minute(t)
            requests = (30 if _busy(minute) else 20) * SCRAPE_INTERVAL_S
            errors = 135 if pod == "nim-1" and 40 <= minute <= 43 else 1
            if pod == _RESTART_POD and t == _RESTART_AT:
                totals, requests, errors = _zero(), 300, 0  # half an interval up
            _add(totals, requests, errors, _profile(pod, minute))
        history[t] = dict(totals, buckets=list(totals["buckets"]))
    return history


def _queue_and_cache(pod: str, minute: int) -> tuple:
    if 10 <= minute <= 12:
        return 3, 0.50
    if _busy(minute):
        if _profile(pod, minute) == "degraded":
            return 12, 0.98
        return 1, 0.62
    return 0, 0.35


def _gpu_ratio(pod: str, t: int) -> float:
    minute = _minute(t)
    if pod == _RESTART_POD and t == _RESTART_AT:
        return 0.05
    if 10 <= minute <= 12:
        return 0.70
    if _busy(minute):
        return 0.80 if pod == "nim-0" else 0.97
    return 0.55


def _family(name: str, kind: str, help_text: str) -> List[str]:
    return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]


def _nim_text(pod: str, t: int) -> str:
    totals = _counters(pod)[t]
    waiting, cache = _queue_and_cache(pod, _minute(t))
    labels = 'model_name="synthetic-8b-instruct",engine="0"'
    lines = [_HEADER]
    # A real engine exports one series per finish reason (stop, length, abort,
    # error, repetition). Only the two that occur in this hour are written.
    name = "vllm:request_success_total"
    lines += _family(name, "counter", "Finished requests, by finish reason.")
    for reason in ("stop", "error"):
        lines.append(
            f'{name}{{{labels},finished_reason="{reason}"}} {totals[reason]:.1f}'
        )
    name = "vllm:generation_tokens_total"
    lines += _family(name, "counter", "Number of generation tokens processed.")
    lines.append(f"{name}{{{labels}}} {totals['tokens']:.1f}")
    name = "vllm:num_requests_waiting"
    lines += _family(name, "gauge", "Number of requests waiting to be processed.")
    lines.append(f"{name}{{{labels}}} {waiting:.1f}")
    name = "vllm:kv_cache_usage_perc"
    lines += _family(name, "gauge", "KV-cache usage. 1 means 100 percent usage.")
    lines.append(f"{name}{{{labels}}} {cache:.2f}")
    name = "vllm:e2e_request_latency_seconds"
    lines += _family(name, "histogram", "Histogram of e2e request latency in seconds.")
    for bound, value in zip(BUCKET_BOUNDS, totals["buckets"]):
        lines.append(f'{name}_bucket{{{labels},le="{bound}"}} {value:.1f}')
    lines.append(f"{name}_sum{{{labels}}} {totals['sum']:.3f}")
    lines.append(f"{name}_count{{{labels}}} {totals['count']:.1f}")
    return "\n".join(lines) + "\n"


def _dcgm_text(pod: str, t: int) -> str:
    labels = (
        f'gpu="0",UUID="GPU-SYNTH-{pod}",pci_bus_id="00000000:00:00.0",'
        f'device="nvidia0",modelName="SYNTHETIC-GPU",Hostname="node-{pod}"'
    )
    lines = [_HEADER]
    name = "DCGM_FI_DEV_GPU_UTIL_RATIO"
    lines += _family(name, "gauge", "GPU utilization as a ratio.")
    lines.append(f"{name}{{{labels}}} {_gpu_ratio(pod, t):.2f}")
    name = "DCGM_FI_DEV_FB_USED_BYTES"
    lines += _family(name, "gauge", "Used framebuffer memory in bytes.")
    lines.append(f"{name}{{{labels}}} {_FB_USED_BYTES}")
    return "\n".join(lines) + "\n"


def generate_scrape(target: str, t: int) -> str:
    """The exposition text `target` returned at `t` seconds into the hour."""
    if target not in TARGET_LABELS:
        raise ValueError(f"unknown target {target!r}: {sorted(TARGET_LABELS)}")
    if t not in TIMES:
        raise ValueError(f"no scrape at t={t}: scrapes run every 30 s from 0 to 3600")
    pod = TARGET_LABELS[target]["pod"]
    return _dcgm_text(pod, t) if target.startswith("dcgm-") else _nim_text(pod, t)
