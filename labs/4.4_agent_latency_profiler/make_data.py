"""
Chapter 4.4 Lab: generator for the synthetic recorded data in data/ (provided).

    python3 make_data.py    # rewrites data/ with byte-identical files

Nothing here was measured. Durations come from fixed formulas plus seeded
random numbers, and the GPU samples and nsys excerpts are hand-built to show
the patterns the chapter describes.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any, Optional

from profkit import DATA_DIR, active_category, latency

BASE = {"parallel_tools": False, "history_render": "naive", "model": "llm-8b"}
SETS = {
    "baseline": BASE,
    "parallel_tools": {**BASE, "parallel_tools": True},
    "incremental_history": {**BASE, "history_render": "incremental"},
    "parallel_plus_int8": {**BASE, "parallel_tools": True, "model": "llm-8b-int8"},
}
RUNS = 3
REQUESTS = 40
TRACED = ("baseline", "parallel_tools")  # sets whose first run keeps its ranges

NSYS_KERN = (
    "Time (%)  Total Time (ns)  Instances  Avg (ns)  Med (ns)  Min (ns)"
    "  Max (ns)  StdDev (ns)  Name"
)
NSYS_MEM = (
    "Time (%)  Total Time (ns)  Count  Avg (ns)  Med (ns)  Min (ns)"
    "  Max (ns)  StdDev (ns)  Operation"
)
NSYS_A = f"""\
# Synthetic excerpt laid out like `nsys stats` output. Not a real profile.
# Run A: a 2.0 s window of one model-serving process.

# cuda_gpu_kern_sum
{NSYS_KERN}
    45.9         76000000       8000      9500      9100      4200     31000\
         2600  gather_rows
    30.9         51200000       6400      8000      7800      3900     27000\
         2100  add_residual
    23.2         38400000       4000      9600      9300      4500     33000\
         2800  layer_norm

# cuda_gpu_mem_time_sum
{NSYS_MEM}
   100.0         50000000     40   1250000   1240000   1180000   1390000\
        41000  [CUDA memcpy Host-to-Device]
"""
NSYS_B = f"""\
# Synthetic excerpt laid out like `nsys stats` output. Not a real profile.
# Run B: a 2.0 s window of one model-serving process.
# From the GPU trace: each copy moves 2 MB out of pageable host memory.

# cuda_gpu_kern_sum
{NSYS_KERN}
    63.2        504000000        140   3600000   3580000   3310000   4020000\
       120000  fused_attention
    36.8        294000000        280   1050000   1040000    960000   1210000\
        47000  matmul

# cuda_gpu_mem_time_sum
{NSYS_MEM}
   100.0        950000000   2100    452381    448000    401000    610000\
        28000  [CUDA memcpy Host-to-Device]
"""


def _range(
    name: str, cat: str, start: float, end: float, parent: Optional[str]
) -> dict:
    return {
        "name": name,
        "cat": cat,
        "start": round(start, 6),
        "end": round(end, 6),
        "parent": parent,
    }


def make_request(rng: random.Random, config: dict, rid: int) -> list[dict]:
    """One recorded trace. Each request draws exactly seven random numbers."""
    u = [rng.random() for _ in range(7)]
    k = 0.70 if config["model"] == "llm-8b-int8" else 1.0
    if config["history_render"] == "naive":
        render = 0.040 + 0.010 * u[0]
    else:
        render = 0.008 + 0.004 * u[0]
    search = 0.120 + 0.080 * u[1]
    plan = (0.45 + 0.15 * u[2]) * k + (1.50 if rid == 0 else 0.0)  # warmup
    status = 0.32 + 0.20 * u[3]
    if u[4] < 0.05:  # now and then the permit back end is slow
        status += 0.90
    slots = 0.38 + 0.27 * u[5]
    reply = (0.35 + 0.15 * u[6]) * k

    t = render + search + 0.020
    leaves = [
        _range("render_history", "preprocess", 0.0, render, "step-1"),
        _range("search_faq", "retrieval", render, render + search, "step-1"),
        _range("llm_plan", "llm", t, t + plan, "step-1"),
    ]
    t += plan
    leaves.append(_range("permit_status", "tool", t, t + status, "step-1"))
    if config["parallel_tools"]:
        leaves.append(_range("inspection_slots", "tool", t, t + slots, "step-1"))
        t += max(status, slots)
    else:
        t += status
        t += 0.010
        leaves.append(_range("inspection_slots", "tool", t, t + slots, "step-1"))
        t += slots
    t += 0.010
    first_end = t
    t += 0.020
    answer = _range("llm_answer", "llm", t, t + reply, "step-2")
    t += reply
    t += 0.030

    root = f"request-{rid}"
    return [
        _range(root, "request", 0.0, t, None),
        _range("step-1", "step", 0.0, first_end, root),
        *leaves,
        _range("step-2", "step", first_end, t, root),
        answer,
    ]


def make_sets() -> tuple[dict, dict]:
    """Latencies for every set and run, and the traces of the traced runs."""
    sets: dict[str, dict] = {}
    traces: dict[str, list] = {}
    for index, (name, config) in enumerate(SETS.items()):
        runs = []
        for run in range(RUNS):
            # Seeded synthetic data, not a security use of randomness.
            rng = random.Random(4400 + 10 * index + run)  # nosec B311
            requests = [make_request(rng, config, i) for i in range(REQUESTS)]
            runs.append([latency(trace) for trace in requests])
            if run == 0 and name in TRACED:
                traces[name] = requests
        sets[name] = {"config": config, "runs": runs}
    return sets, traces


def make_gpu_window(baseline: list) -> tuple[str, list]:
    """Four baseline requests back to back, sampled every 0.1 s."""
    ranges: list[dict] = []
    offset = 0.0
    for trace in baseline[1:5]:
        shifted = [
            {
                **r,
                "start": round(r["start"] + offset, 6),
                "end": round(r["end"] + offset, 6),
            }
            for r in trace
        ]
        ranges += shifted
        offset = round(max(r["end"] for r in shifted) + 0.30, 6)
    rng = random.Random(4499)  # nosec B311
    lines = [
        "# Synthetic samples in the style of nvidia-smi / DCGM exports.",
        "# gpu_util_pct: DCGM field 203 (DCGM_FI_DEV_GPU_UTIL, which newer",
        "# DCGM references list as DCGM_FI_DEV_GPU_UTIL_RATIO).",
        "# fb_used_mib: DCGM field 252 (DCGM_FI_DEV_FB_USED).",
        "# Idealized: real counters average over 1/6 s to 1 s, not 0.1 s.",
        "timestamp_s,gpu_util_pct,fb_used_mib",
    ]
    for k in range(math.ceil(max(r["end"] for r in ranges) / 0.1)):
        t = round(0.1 * k, 6)
        u = rng.random()
        busy = active_category(ranges, t + 0.05) == "llm"
        util = 85 + int(10 * u) if busy else int(3 * u)
        started = sum(
            1 for r in ranges if r["cat"] == "request" and r["start"] <= t + 0.05
        )
        lines.append(f"{t:.1f},{util},{15360 + 256 * (started - 1)}")
    return "\n".join(lines) + "\n", ranges


def _block(items: list[Any]) -> str:
    """A JSON list with one item per line, so diffs stay readable."""
    return "[\n" + ",\n".join(json.dumps(item) for item in items) + "\n]"


def build_files() -> dict[str, str]:
    """File name -> exact content for everything in data/."""
    sets, traces = make_sets()
    set_text = ",\n".join(
        f'"{name}": {{"config": {json.dumps(m["config"])}, '
        f'"runs": {_block(m["runs"])}}}'
        for name, m in sets.items()
    )
    trace_text = ",\n".join(
        f'"{name}": {_block(items)}' for name, items in traces.items()
    )
    csv_text, ranges = make_gpu_window(traces["baseline"])
    return {
        "recorded_runs.json": (
            f'{{\n"sets": {{\n{set_text}\n}},\n"traces": {{\n{trace_text}\n}}\n}}\n'
        ),
        "gpu_window.csv": csv_text,
        "gpu_window_ranges.json": _block(ranges) + "\n",
        "nsys_stats_A.txt": NSYS_A,
        "nsys_stats_B.txt": NSYS_B,
    }


def main() -> None:
    """Write data/."""
    DATA_DIR.mkdir(exist_ok=True)
    for name, text in build_files().items():
        (DATA_DIR / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote data/{name}")


if __name__ == "__main__":
    main()
