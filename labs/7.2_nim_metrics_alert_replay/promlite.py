"""
A very small stand-in for the parts of Prometheus this lab needs (provided).

It parses exposition text, keeps one hour of samples, answers range and instant
queries, estimates quantiles from histogram buckets, and runs your alert
evaluator over the four rules. It is a teaching model, not Prometheus:

* rate() here has no extrapolation to the window edges (your TODO 1);
* an instant query returns only what the scrape at that moment reported, so a
  missed scrape means no value (much like Prometheus's staleness marker);
* PromQL strings on the rules are text for reading. Nothing evaluates them.

All names are metric names the docs listed on 2026-12-07; all values are
synthetic (see fleet_data.py).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import fleet_data

REQUESTS = "vllm:request_success_total"  # every finished request, by reason
LATENCY = "vllm:e2e_request_latency_seconds"  # a histogram, in seconds
GPU_UTIL = "DCGM_FI_DEV_GPU_UTIL_RATIO"  # 0 to 1

Labels = Dict[str, str]
LabelKey = Tuple[Tuple[str, str], ...]
Points = List[Tuple[int, float]]
Sample = Tuple[str, Labels, float]
Values = Dict[str, Optional[float]]

_SAMPLE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?[ \t]+(\S+)(?:[ \t]+-?\d+)?$"
)
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*(,|$)')


def _parse_labels(block: str, number: int) -> Labels:
    labels: Labels = {}
    position = 0
    while position < len(block):
        match = _LABEL.match(block, position)
        if match is None:
            raise ValueError(f"line {number}: malformed labels")
        labels[match.group(1)] = re.sub(
            r"\\(.)",
            lambda m: "\n" if m.group(1) == "n" else m.group(1),
            match.group(2),
        )
        position = match.end()
    return labels


def parse_exposition(text: str) -> List[Sample]:
    """Parse Prometheus text format into (name, labels, value) samples."""
    samples: List[Sample] = []
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            raise ValueError(f"line {number}: not a sample: {line[:60]!r}")
        try:
            value = float(match.group(3))  # float() also reads +Inf and NaN
        except ValueError:
            raise ValueError(f"line {number}: bad value {match.group(3)!r}") from None
        labels = _parse_labels(match.group(2) or "", number)
        samples.append((match.group(1), labels, value))
    return samples


class Replay:
    """Recorded scrapes, indexed so they can be queried like a tiny Prometheus."""

    def __init__(
        self,
        scrapes: Dict[Tuple[str, int], List[Sample]],
        times: Sequence[int],
        target_labels: Dict[str, Labels],
    ) -> None:
        self.times = list(times)  # the scrape schedule, including missed scrapes
        self.target_labels = target_labels
        self._scrapes = scrapes
        self._series: Dict[str, Dict[LabelKey, Dict[int, float]]] = {}
        for (target, t), samples in scrapes.items():
            for name, labels, value in samples:
                key = tuple(sorted({**labels, **target_labels[target]}.items()))
                self._series.setdefault(name, {}).setdefault(key, {})[t] = value

    def scrape(self, target: str, t: int) -> List[Sample]:
        """The samples one scrape returned ([] if the scrape was missed)."""
        return list(self._scrapes.get((target, t), []))

    def _matching(self, metric: str, match: Labels):
        for key, samples in self._series.get(metric, {}).items():
            labels = dict(key)
            if all(labels.get(name) == value for name, value in match.items()):
                yield key, samples

    def window(
        self, metric: str, t: int, window_s: int, **match: str
    ) -> Dict[LabelKey, Points]:
        """Each series' samples with t - window_s < time <= t (a range vector)."""
        times = [ts for ts in self.times if t - window_s < ts <= t]
        result = {}
        for key, samples in self._matching(metric, match):
            points = [(ts, samples[ts]) for ts in times if ts in samples]
            if points:
                result[key] = points
        return result

    def instant(self, metric: str, t: int, **match: str) -> Dict[LabelKey, float]:
        """Each series' value from the scrape at `t` (an instant vector)."""
        return {
            key: samples[t]
            for key, samples in self._matching(metric, match)
            if t in samples
        }

    def missed_scrapes(self) -> Dict[str, List[int]]:
        """Scheduled scrape times for which a target returned nothing."""
        missed = {}
        for target in self.target_labels:
            gaps = [t for t in self.times if (target, t) not in self._scrapes]
            if gaps:
                missed[target] = gaps
        return missed

    def without(self, target: str, start: int, end: int) -> "Replay":
        """A copy in which `target`'s scrapes from start to end were never taken."""
        if target not in self.target_labels:
            raise ValueError(f"unknown target {target!r}")
        kept = {
            (name, t): samples
            for (name, t), samples in self._scrapes.items()
            if not (name == target and start <= t <= end)
        }
        return Replay(kept, self.times, self.target_labels)


@lru_cache(maxsize=1)
def load_replay() -> Replay:
    """Generate and parse the whole synthetic hour (cached)."""
    scrapes = {
        (target, t): parse_exposition(fleet_data.generate_scrape(target, t))
        for target in fleet_data.TARGET_LABELS
        for t in fleet_data.TIMES
    }
    return Replay(scrapes, fleet_data.TIMES, fleet_data.TARGET_LABELS)


def bucket_quantile(
    q: float, buckets: Sequence[Tuple[float, float]]
) -> Optional[float]:
    """Prometheus-style quantile from cumulative (le, count) pairs sorted by le.

    Lab 4.1 builds this; here it is given. Returns None where Prometheus would
    return NaN: no +Inf bucket, or no observations.
    """
    if len(buckets) < 2 or not math.isinf(buckets[-1][0]):
        return None
    total = buckets[-1][1]
    if not total > 0:
        return None
    rank = q * total
    lower, below = 0.0, 0.0
    for bound, count in buckets:
        if count >= rank:
            if math.isinf(bound):
                break
            if count == below:
                return lower
            return lower + (bound - lower) * (rank - below) / (count - below)
        lower, below = bound, count
    return buckets[-2][0]  # the rank is in +Inf: report the last finite bound


def count_resets(points: Points) -> int:
    """How often a counter went down between neighbouring samples (PromQL resets)."""
    return sum(1 for (_, a), (_, b) in zip(points, points[1:]) if b < a)


def naive_rate(points: Points) -> Optional[float]:
    """(last - first) / seconds. Wrong across a restart; shown to be broken."""
    if len(points) < 2:
        return None
    return (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])


@dataclass
class Rule:
    """One alert rule: fire when query(replay, t)[instance] > threshold."""

    name: str
    severity: str
    threshold: float
    for_s: int
    keep_firing_for_s: int = 0
    promql: str = ""
    query: Optional[Callable[[Replay, int], Values]] = None
    instances: Tuple[str, ...] = ()  # who should have a value at every evaluation


@dataclass
class Episode:
    """One alert's life for one instance: pending, perhaps firing, then resolved."""

    alert: str
    instance: str
    severity: str
    pending_at: int
    fired_at: Optional[int]
    resolved_at: Optional[int]
    peak: float
    summary: str
    no_data_at_end: bool = False  # set by run_alerts: it ended because data stopped


def has_value(value: Optional[float]) -> bool:
    return value is not None and not math.isnan(value)


def error_ratio(
    replay: Replay, t: int, counter_rate: Callable[[Points], Optional[float]]
) -> Optional[float]:
    """Fleet share of finished requests with finished_reason="error", over 5 m."""
    errors = total = 0.0
    for key, points in replay.window(REQUESTS, t, 300).items():
        rate = counter_rate(points)
        if rate is None:
            return None  # a partial sum would pass for the fleet's ratio
        total += rate
        if dict(key)["finished_reason"] == "error":
            errors += rate
    return errors / total if total else None


def make_rules(
    counter_rate: Callable[[Points], Optional[float]],
    quantile_by: Callable[..., dict],
) -> List[Rule]:
    """The chapter's four alert rules, with current metric names.

    Thresholds, durations and severities are the chapter's. The queries call your
    counter_rate and quantile_by.
    """

    def latency(replay: Replay, t: int) -> Values:
        by_pod = quantile_by(replay, LATENCY, 0.95, t, 300, by=("pod",))
        return {f"pod={group[0]}": value for group, value in by_pod.items()}

    def errors(replay: Replay, t: int) -> Values:
        return {"fleet": error_ratio(replay, t, counter_rate)}

    def gpu(replay: Replay, t: int) -> Values:
        return {
            f"pod={dict(key)['pod']}": value
            for key, value in replay.instant(GPU_UTIL, t).items()
        }

    def restarts(replay: Replay, t: int) -> Values:
        series = replay.window(REQUESTS, t, 900, finished_reason="stop")
        return {
            f"pod={dict(key)['pod']}": float(count_resets(points))
            for key, points in series.items()
        }

    pods = tuple(f"pod={pod}" for pod in fleet_data.PODS)
    return [
        Rule(
            "NIMHighLatency",
            "warning",
            2.0,
            300,
            promql=f"histogram_quantile(0.95, sum by (le, pod) "
            f"(rate({LATENCY}_bucket[5m]))) > 2",
            query=latency,
            instances=pods,
        ),
        Rule(
            "NIMHighErrorRate",
            "critical",
            0.05,
            120,
            promql=f'sum(rate({REQUESTS}{{finished_reason="error"}}[5m])) / '
            f"sum(rate({REQUESTS}[5m])) > 0.05",
            query=errors,
            instances=("fleet",),
        ),
        Rule(
            "GPUSaturation",
            "warning",
            0.95,
            600,
            promql=f"{GPU_UTIL} > 0.95",
            query=gpu,
            instances=pods,
        ),
        Rule(
            "NIMRestart",
            "critical",
            0,
            300,
            promql=f'resets({REQUESTS}{{finished_reason="stop"}}[15m]) > 0',
            query=restarts,
            instances=pods,
        ),
    ]


def _table(rule: Rule, replay: Replay) -> Dict[int, Values]:
    if rule.query is None:
        raise ValueError(f"rule {rule.name} has no query")
    return {t: rule.query(replay, t) for t in replay.times}


def run_alerts(
    evaluate: Callable[..., List[Episode]],
    replay: Replay,
    rules: Sequence[Rule],
    keep_override: Optional[Dict[str, int]] = None,
) -> List[Episode]:
    """Evaluate every rule at every scrape time and collect the episodes."""
    keep = dict(keep_override or {})
    unknown = set(keep) - {rule.name for rule in rules}
    if unknown:
        raise ValueError(f"keep_override names no rule: {sorted(unknown)}")
    episodes = []
    for rule in rules:
        if rule.name in keep:
            rule = replace(rule, keep_firing_for_s=keep[rule.name])
        table = _table(rule, replay)
        for episode in evaluate(rule, list(replay.times), table.__getitem__):
            end = episode.resolved_at
            if end is not None and not has_value(table[end].get(episode.instance)):
                episode = replace(episode, no_data_at_end=True)
            episodes.append(episode)
    return sorted(episodes, key=lambda e: (e.pending_at, e.alert, e.instance))


def no_value_spans(rule: Rule, replay: Replay) -> List[Tuple[str, int, int]]:
    """(instance, first, last) runs of evaluations where a rule had no value.

    Such a rule cannot fire, which on a dashboard looks exactly like "healthy".
    """
    table = _table(rule, replay)
    instances = rule.instances or tuple(
        sorted({name for values in table.values() for name in values})
    )
    if not instances and replay.times:
        return [("(no series at all)", replay.times[0], replay.times[-1])]
    spans = []
    for instance in instances:
        first = last = None
        for t in replay.times:
            if has_value(table[t].get(instance)):
                if first is not None and last is not None:
                    spans.append((instance, first, last))
                first = None
            else:
                first = t if first is None else first
                last = t
        if first is not None and last is not None:
            spans.append((instance, first, last))
    return spans
