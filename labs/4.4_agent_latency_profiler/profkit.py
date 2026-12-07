"""
Chapter 4.4 Lab: provided helpers. Read this file; you do not need to edit it.

It holds the profiler (NVTX-style named ranges), PermitPal (the agent you
profile), the recorded-data loaders and text viewers, a CPU hotspot helper, and
the report and live-measurement code that call your three functions. Standard
library plus labkit. Every record is synthetic.
"""

from __future__ import annotations

import contextlib
import cProfile
import csv
import json
import math
import pstats
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
_KIT = HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
from labkit.text import TfidfIndex  # noqa: E402

# Leaf categories. The order is also the priority when two ranges overlap.
CATEGORIES = ("llm", "tool", "retrieval", "preprocess")

# Verdicts for an idle GPU. The order is also the tie-break order.
IDLE_VERDICTS = (
    "WAITING_ON_IO",
    "CPU_PREPROCESSING",
    "ORCHESTRATION_GAPS",
    "STARVED_FOR_WORK",
    "IDLE_INSIDE_LLM",
)

BASE_LIVE = {"parallel_tools": False, "history_render": "naive"}

PERMITS = {
    "BP-1042": {
        "status": "approved",
        "fee": "paid",
        "slots": "Tuesday 09:00 or Thursday 13:30",
    },
    "BP-1107": {
        "status": "in plan review",
        "fee": "$120 due",
        "slots": "none until the plans are approved",
    },
    "BP-1213": {
        "status": "waiting for payment",
        "fee": "$85 due",
        "slots": "Friday 10:00 after payment",
    },
    "BP-1388": {
        "status": "approved",
        "fee": "paid",
        "slots": "Monday 08:30 or Wednesday 15:00",
    },
}

FAQ = {
    "inspections": "Inspections are booked after a permit is approved. "
    "An inspector arrives within the two hour window shown on the booking.",
    "fees": "A permit fee is due before the first inspection. "
    "The amount due appears on the permit record.",
    "approvals": "Plan review decides whether a permit is approved. "
    "The status changes to approved when every reviewer has signed off.",
    "rescheduling": "You can reschedule an inspection until the day before. "
    "Pick a new slot from the open times for the permit.",
    "holidays": "The building desk is closed on city holidays. "
    "No inspections are booked on those days.",
    "documents": "A site plan and a scope of work are needed to apply. "
    "Missing documents pause the review.",
    "appeals": "A denied permit can be appealed within thirty days. "
    "The appeals board meets once a month.",
    "contacts": "The Riverton building desk answers questions at the counter "
    "on weekdays. Use PermitPal for status questions after hours.",
}

LIVE_QUESTIONS = (
    "When is the inspection for BP-1042?",
    "Is BP-1107 approved yet?",
    "What fee is due on BP-1213?",
    "Can I reschedule BP-1388's inspection?",
)

PLAN_PROMPT = (
    "You route questions for a city permit desk. FAQ: {top_doc}\n"
    "Question: {q}\n"
    'Reply with JSON only: {{"permit_id": "BP-####", "need_slots": true or false}}'
)

HISTORY = [
    f"turn {i}: applicant asks about permit BP-{1000 + i} inspection window "
    "and fee status"
    for i in range(40)
]


# ---------------------------------------------------------------------------
# The profiler
# ---------------------------------------------------------------------------


class FakeClock:
    """A clock that moves only when told to, for deterministic tests."""

    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        """Move the clock forward by dt seconds."""
        self.t += dt


class Profiler:
    """Records named, nested ranges (the NVTX idea). One trace per request.

    A range is {"name", "cat", "start", "end", "parent"}, with times in seconds
    since its request began. A range is added to the trace when it closes.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.traces: list[list[dict]] = []
        self._current: Optional[list[dict]] = None
        self._root = ""
        self._t0 = 0.0
        self._lock = threading.Lock()
        self._local = threading.local()

    def _stack(self) -> list[str]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    @contextlib.contextmanager
    def request(self, rid: Any) -> Iterator[list[dict]]:
        """Open the root range request-<rid> and yield its trace."""
        if self._current is not None:
            raise RuntimeError("one request at a time per Profiler")
        self._current = []
        self._root = f"request-{rid}"
        self._t0 = self.clock()
        self.traces.append(self._current)
        try:
            with self._record(self._root, "request", None):
                yield self._current
        finally:
            self._current = None

    @contextlib.contextmanager
    def range(
        self, name: str, cat: str, parent: Optional[str] = None
    ) -> Iterator[None]:
        """Time the enclosed block. Pass `parent` from a worker thread."""
        if self._current is None:
            raise RuntimeError("open a request before opening a range")
        stack = self._stack()
        parent = parent or (stack[-1] if stack else self._root)
        with self._record(name, cat, parent):
            yield

    @contextlib.contextmanager
    def _record(self, name: str, cat: str, parent: Optional[str]) -> Iterator[None]:
        trace = self._current
        if trace is None:
            raise RuntimeError("open a request before opening a range")
        stack = self._stack()
        stack.append(name)
        start = round(self.clock() - self._t0, 6)
        try:
            yield
        finally:
            stack.pop()
            item = {
                "name": name,
                "cat": cat,
                "start": start,
                "end": round(self.clock() - self._t0, 6),
                "parent": parent,
            }
            with self._lock:
                trace.append(item)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (Lab 3.1A builds this; here it is provided)."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered) / 100)) - 1]


def latency(trace: list[dict]) -> float:
    """End-to-end seconds of one request: the length of its root range."""
    root = next(r for r in trace if r["cat"] == "request")
    return round(root["end"] - root["start"], 6)


def active_category(ranges: list[dict], t: float) -> str:
    """What was running at time t.

    The highest-priority leaf category, else "overhead" inside a request, else
    "between_requests".
    """
    for cat in CATEGORIES:
        if any(r["cat"] == cat and r["start"] <= t < r["end"] for r in ranges):
            return cat
    if any(r["cat"] == "request" and r["start"] <= t < r["end"] for r in ranges):
        return "overhead"
    return "between_requests"


def naive_sum(trace: list[dict]) -> dict[str, float]:
    """Add up range durations per category, ignoring that they can overlap."""
    return {
        cat: round(sum(r["end"] - r["start"] for r in trace if r["cat"] == cat), 6)
        for cat in CATEGORIES
    }


def print_timeline(trace: list[dict], width: int = 60) -> None:
    """A text Gantt chart with the start, end and duration of every range."""
    total = latency(trace)
    scale = width / total if total else 0.0
    parents = {r["name"]: r["parent"] for r in trace}
    print(
        f"{'range':<22}{'category':<11}{'start':>7}{'end':>7}{'dur':>7}"
        f"  timeline ({total:.3f} s)"
    )
    for item in sorted(trace, key=lambda r: (r["start"], -r["end"])):
        depth, up = 0, item["parent"]
        while up is not None:
            depth, up = depth + 1, parents.get(up)
        seconds = item["end"] - item["start"]
        mark = "=" if item["cat"] in ("request", "step") else "#"
        offset = min(round(item["start"] * scale), width - 1)
        length = max(1, min(round(seconds * scale), width - offset))
        print(
            f"{'  ' * depth + item['name']:<22}{item['cat']:<11}"
            f"{item['start']:>7.3f}{item['end']:>7.3f}{seconds:>7.3f}"
            f"  |{' ' * offset}{mark * length}"
        )


# ---------------------------------------------------------------------------
# Recorded data
# ---------------------------------------------------------------------------


def load_recorded() -> tuple[dict, dict]:
    """Return (DATA, TRACES).

    DATA[set] = {"config": dict, "runs": [[latency_s, ...], ...]}.
    TRACES[set] = the 40 traces of that set's first run (two sets only).
    """
    raw = json.loads((DATA_DIR / "recorded_runs.json").read_text(encoding="utf-8"))
    return raw["sets"], raw["traces"]


def load_gpu_window() -> tuple[list, list, list]:
    """Return (samples [(t, util_pct)], ranges, fb [(t, fb_used_mib)])."""
    text = (DATA_DIR / "gpu_window.csv").read_text(encoding="utf-8")
    rows = list(
        csv.DictReader(line for line in text.splitlines() if not line.startswith("#"))
    )
    samples = [(float(r["timestamp_s"]), float(r["gpu_util_pct"])) for r in rows]
    fb = [(float(r["timestamp_s"]), int(r["fb_used_mib"])) for r in rows]
    ranges = json.loads(
        (DATA_DIR / "gpu_window_ranges.json").read_text(encoding="utf-8")
    )
    return samples, ranges, fb


def show_gpu_window() -> None:
    """The average the infrastructure lead quoted, then a per-second strip."""
    samples, _, fb = load_gpu_window()
    mean = sum(u for _, u in samples) / len(samples)
    print("GPU window: synthetic nvidia-smi style samples, one every 0.1 s")
    print(f"mean util {mean:.1f}%")
    print("second  samples (# busy, . idle)  mean util")
    for first in range(0, len(samples), 10):
        chunk = samples[first : first + 10]
        marks = "".join("#" if u >= 50 else "." for _, u in chunk)
        average = sum(u for _, u in chunk) / len(chunk)
        print(f"{first // 10:>4} s  {marks:<24}  {average:>8.1f}%")
    print(
        f"GPU memory used: {fb[0][1]:,} MiB at the start, "
        f"{fb[-1][1]:,} MiB at the end"
    )


# ---------------------------------------------------------------------------
# Preprocessing code with a hotspot, and the CPU sampling idea
# ---------------------------------------------------------------------------


def _count_tokens(text: str) -> int:
    return len(re.findall(r"\w+", text))


def render_history_naive(history: list[str], budget: int = 2000) -> str:
    """Keep the newest messages that fit the budget, recounting every time."""
    keep = 0
    for k in range(1, len(history) + 1):
        cost = sum(_count_tokens(m) for m in history[-k:])
        if cost > budget:
            break
        keep = k
    return "\n".join(history[len(history) - keep :])


def render_history_incremental(history: list[str], budget: int = 2000) -> str:
    """The same output with a running total: each message is counted once."""
    total = keep = 0
    for message in reversed(history):
        total += _count_tokens(message)
        if total > budget:
            break
        keep += 1
    return "\n".join(history[len(history) - keep :])


RENDERERS = {
    "naive": render_history_naive,
    "incremental": render_history_incremental,
}


def cpu_hotspots(
    fn: Callable[..., Any], *args: Any, top: int = 8
) -> list[tuple[str, int, float]]:
    """Run fn under cProfile; return (function, calls, cumulative s), slowest first."""
    profile = cProfile.Profile()
    profile.runcall(fn, *args)
    stats = pstats.Stats(profile).stats  # type: ignore[attr-defined]
    rows = [
        (func, calls, cumulative)
        for (_, _, func), (_, calls, _, cumulative, _) in stats.items()
        if "_lsprof.Profiler" not in func
    ]
    rows.sort(key=lambda row: -row[2])
    return [(func, calls, round(cum, 6)) for func, calls, cum in rows[:top]]


# ---------------------------------------------------------------------------
# PermitPal, the agent under the profiler
# ---------------------------------------------------------------------------


class PermitAgent:
    """One request: render history, search the FAQ, plan with the model, call two
    back ends (sleeps stand in for them), and fill a template answer.

    config["parallel_tools"] runs the two back-end calls at the same time.
    config["history_render"] is "naive" or "incremental".
    """

    def __init__(
        self,
        llm: Any,
        profiler: Profiler,
        config: dict,
        tool_s: tuple[float, float] = (0.35, 0.40),
        sleep: Callable[[float], Any] = time.sleep,
    ):
        self.llm = llm
        self.profiler = profiler
        self.config = config
        self.tool_s = tool_s
        self.sleep = sleep
        self.index = TfidfIndex(FAQ)
        self.plan_source = ""  # "model JSON" or "regex fallback"

    def handle(self, rid: Any, question: str) -> str:
        """Answer one question under the profiler (exactly one model call)."""
        profiler = self.profiler
        with profiler.request(rid):
            with profiler.range("step-1", "step"):
                with profiler.range("render_history", "preprocess"):
                    RENDERERS[self.config["history_render"]](HISTORY)
                with profiler.range("search_faq", "retrieval"):
                    hits = self.index.search(question, 2)
                top_doc = FAQ[hits[0][0]] if hits else "(no FAQ entry matched)"
                with profiler.range("llm_plan", "llm"):
                    reply = self.llm.generate(
                        PLAN_PROMPT.format(top_doc=top_doc, q=question),
                        cache=False,  # a cached reply would fake the latency
                    )
                    permit_id, need_slots = self._parse_plan(reply, question)
                self._call_tools()
            answer = self._answer(permit_id, need_slots)
        return answer

    def _parse_plan(self, reply: str, question: str) -> tuple[str, bool]:
        try:
            plan = labkit.extract_json(reply)
        except labkit.JSONError:
            plan = None
        if isinstance(plan, dict):
            permit_id = plan.get("permit_id")
            if isinstance(permit_id, str) and permit_id in PERMITS:
                self.plan_source = "model JSON"
                return permit_id, plan.get("need_slots") is not False
        self.plan_source = "regex fallback"
        found = re.search(r"BP-\d{4}", question)
        return (found.group() if found else ""), True

    def _tool(self, name: str, seconds: float) -> None:
        with self.profiler.range(name, "tool", parent="step-1"):
            self.sleep(seconds)  # a simulated back end

    def _call_tools(self) -> None:
        calls = (
            ("permit_status", self.tool_s[0]),
            ("inspection_slots", self.tool_s[1]),
        )
        if self.config["parallel_tools"]:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for future in [pool.submit(self._tool, *call) for call in calls]:
                    future.result()
            return
        self._tool(*calls[0])
        self.sleep(0.01)  # glue code between the two calls
        self._tool(*calls[1])

    @staticmethod
    def _answer(permit_id: str, need_slots: bool) -> str:
        record = PERMITS.get(permit_id)
        if record is None:
            return "I could not find that permit. Please check the number."
        text = f"Permit {permit_id} is {record['status']}. Fee: {record['fee']}."
        if need_slots:
            text += f" Inspection slots: {record['slots']}."
        return text


# ---------------------------------------------------------------------------
# Live measurement
# ---------------------------------------------------------------------------


def profile_live(llm: Any, n: int = 1, config: Optional[dict] = None) -> list:
    """Profile n real requests (n model calls) and print each timeline."""
    if llm is None:
        print("SKIP: live cells need a backend")
        return []
    profiler = Profiler()
    agent = PermitAgent(llm, profiler, dict(BASE_LIVE if config is None else config))
    for i in range(n):
        question = LIVE_QUESTIONS[i % len(LIVE_QUESTIONS)]
        answer = agent.handle(i, question)
        print(f"Q: {question}")
        print(f"A: {answer}  (plan from {agent.plan_source})")
        print_timeline(profiler.traces[-1])
    return profiler.traces


def run_live_compare(
    llm: Any,
    compare: Callable[..., Any],
    runs: int = 2,
    requests: int = 4,
    warmup: int = 1,
) -> dict:
    """Measure sequential against parallel tools: runs x requests calls per side.

    Sides alternate, so a slow minute at the provider hits both of them.
    """
    if runs < 2 or not 0 <= warmup < requests:
        raise ValueError("need at least 2 runs, and more requests than warmup")
    sides: dict[str, dict] = {
        "before": {"config": dict(BASE_LIVE), "runs": []},
        "after": {"config": {**BASE_LIVE, "parallel_tools": True}, "runs": []},
    }
    traces: dict[str, list] = {"before": [], "after": []}
    spent = labkit.usage["seconds"]
    for _ in range(runs):
        for side, measured in sides.items():
            profiler = Profiler()
            agent = PermitAgent(llm, profiler, measured["config"])
            for i in range(requests):
                agent.handle(i, LIVE_QUESTIONS[i % len(LIVE_QUESTIONS)])
            measured["runs"].append([latency(t) for t in profiler.traces])
            traces[side] += profiler.traces
    llm_s = [
        round(r["end"] - r["start"], 6)
        for side in traces.values()
        for trace in side
        for r in trace
        if r["cat"] == "llm"
    ]
    return {
        "before": sides["before"],
        "after": sides["after"],
        "traces": traces,
        "llm_s": llm_s,
        "usage_s": labkit.usage["seconds"] - spent,
        "verdict": compare(sides["before"], sides["after"], warmup=warmup),
    }


# ---------------------------------------------------------------------------
# The report (recorded data only: no model calls)
# ---------------------------------------------------------------------------


def _report_time(attribute: Callable[..., Any], traces: dict) -> None:
    columns = CATEGORIES + ("overhead",)
    picks = (
        ("baseline request 0 (warmup)", traces["baseline"][0]),
        ("baseline request 1", traces["baseline"][1]),
        ("parallel_tools request 1", traces["parallel_tools"][1]),
    )
    results = [(label, attribute(trace)) for label, trace in picks]
    print(
        f"{'recorded request':<28}{'total':>7}" + "".join(f"{c:>11}" for c in columns)
    )
    for label, result in results:
        print(
            f"{label:<28}{result.total_s:>7.3f}"
            + "".join(f"{result.seconds[c]:>11.3f}" for c in columns)
        )
    for label, result in results:
        share = result.shares[result.bottleneck]
        print(f"{label}: bottleneck {result.bottleneck} ({share:.1%})")
    later = [attribute(trace) for trace in traces["baseline"][1:]]
    pre = sum(b.seconds["preprocess"] for b in later)
    print(
        f"All {len(later)} later baseline requests: preprocess is "
        f"{pre / sum(b.total_s for b in later):.1%} of the time "
        f"({pre / len(later):.3f} s per request)"
    )
    counts = Counter(b.bottleneck for b in later).most_common()
    print("Their bottlenecks: " + ", ".join(f"{c} in {n}" for c, n in counts))


def _report_gpu(gpu_idle: Callable[..., Any]) -> None:
    samples, ranges, _ = load_gpu_window()
    result = gpu_idle(samples, ranges)
    print(
        f"GPU mean {result.mean_util:.1f}%  idle {result.idle_fraction:.1%}  "
        f"{result.verdict}"
    )
    print(
        "Idle seconds by phase: "
        + ", ".join(f"{k} {v:.1f}" for k, v in result.idle_s.items())
    )


def _report_compare(compare: Callable[..., Any], data: dict) -> None:
    print(
        f"{'recorded set':<22}{'p50':>7}{'p95':>7}{'p99':>7}{'n':>5}"
        "  p95 of each run"
    )
    for name, measured in data.items():
        kept = [x for run in measured["runs"] for x in run[1:]]
        per_run = " ".join(f"{percentile(r[1:], 95):.3f}" for r in measured["runs"])
        print(
            f"{name:<22}{percentile(kept, 50):>7.3f}{percentile(kept, 95):>7.3f}"
            f"{percentile(kept, 99):>7.3f}{len(kept):>5}  {per_run}"
        )
    for name in list(data)[1:]:
        result = compare(data["baseline"], data[name])
        change = f"p95 {result.before['p95']:.3f} -> {result.after['p95']:.3f} s"
        if result.verdict == "CONFOUNDED":
            detail = f"changed {' and '.join(result.changed)}; {change}"
        else:
            slo = "meets SLO" if result.meets_slo else "misses SLO"
            detail = f"{change}, noise {result.noise_s:.3f} s, {slo}"
        print(f"{name}: {result.verdict} ({detail})")


def run_report(
    attribute: Callable[..., Any],
    gpu_idle: Callable[..., Any],
    compare: Callable[..., Any],
    llm: Any = None,
) -> None:
    """Print the three findings. Pass llm to add one live request (1 call)."""
    data, traces = load_recorded()
    sections: tuple[tuple[str, Callable[[], None]], ...] = (
        (
            "1. Where the time goes (seconds)",
            lambda: _report_time(attribute, traces),
        ),
        (
            "2. GPU window (synthetic, four requests)",
            lambda: _report_gpu(gpu_idle),
        ),
        (
            "3. Each change against the baseline (3 runs of 40, first of each "
            "run dropped, SLO p95 2.0 s)",
            lambda: _report_compare(compare, data),
        ),
    )
    print("PermitPal latency report (recorded, synthetic data)")
    for title, section in sections:
        print(f"\n{title}")
        try:
            section()
        except NotImplementedError as exc:
            print(f"{exc} not done")
    if llm is not None:
        print("\nOne live request:")
        profile_live(llm, n=1)


def run_main(report: Callable[..., None]) -> None:
    """What `python3 starter.py` does."""
    _, traces = load_recorded()
    print("Recorded baseline request 1:")
    print_timeline(traces["baseline"][1])
    print()
    report()
    print()
    llm = labkit.connect(needs={"text"}, call_budget=24, required=False)
    if llm is None:
        print("SKIP: live cells need a backend")
        return
    profile_live(llm, n=1)
    labkit.report()
