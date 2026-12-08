"""
Chapter 7.2 Lab: reference solution.

Same public API as starter.py. The three TODO functions are complete here; every
other line is the provided code, identical to the starter's.
"""

from __future__ import annotations

# Some imports below are for you to use, or for the notebook and tests.
# pylint: disable=unused-import
from collections import defaultdict  # noqa: F401  (for TODO 2)
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import promlite
import replay_views
from promlite import (  # noqa: F401  (re-exported for the notebook and tests)
    LATENCY,
    Episode,
    Points,
    Replay,
    Rule,
    Values,
    bucket_quantile,
    count_resets,
    load_replay,
    naive_rate,
    parse_exposition,
)

# ---------------------------------------------------------------- your three TODOs


def counter_rate(points: Points) -> Optional[float]:
    """TODO 1: per-second rate of one cumulative counter, safe across restarts.

    `points` are (seconds, value) samples in time order. Add up the increase
    between neighbours; when the value went down the process restarted, so the
    new value is the whole increase. Divide by last time minus first time.
    Fewer than 2 points: return None. Times that do not increase: ValueError.
    """
    if len(points) < 2:
        return None
    increase = 0.0
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t1 <= t0:
            raise ValueError(f"sample times must increase: {t0} then {t1}")
        increase += v1 - v0 if v1 >= v0 else v1
    return increase / (points[-1][0] - points[0][0])


def quantile_by(
    replay: Replay,
    metric: str,
    q: float,
    t: int,
    window_s: int,
    by: Tuple[str, ...] = (),
) -> Dict[tuple, Optional[float]]:
    """TODO 2: histogram_quantile(q, sum by (by, le) (rate(metric_bucket[w]))).

    Return {group: quantile}, where group is the tuple of the series' values for
    the labels in `by`; () is the whole fleet. Use replay.window(),
    counter_rate() and bucket_quantile(). A series without a rate makes its
    group None. q outside 0 to 1: ValueError.
    """
    if not 0 <= q <= 1:
        raise ValueError(f"q must be between 0 and 1, not {q}")
    sums: Dict[tuple, Dict[float, float]] = defaultdict(lambda: defaultdict(float))
    incomplete = set()
    for label_key, points in replay.window(metric + "_bucket", t, window_s).items():
        labels = dict(label_key)
        group = tuple(labels[name] for name in by)
        rate = counter_rate(points)
        if rate is None:
            incomplete.add(group)
            rate = 0.0
        sums[group][float(labels["le"])] += rate  # float() reads "+Inf"
    return {
        group: (
            None if group in incomplete else bucket_quantile(q, sorted(buckets.items()))
        )
        for group, buckets in sums.items()
    }


def evaluate_rule(
    rule: Rule, eval_times: Sequence[int], values: Callable[[int], Values]
) -> List[Episode]:
    """TODO 3: turn a rule's values over time into pending/firing episodes.

    values(t) returns {instance: value}. An instance is active when its value is
    not None and is greater than rule.threshold. Like Prometheus:
      * newly active: open an episode with pending_at = t;
      * active: update peak; fire once t - pending_at >= rule.for_s;
      * firing and no longer active: remember the FIRST such time and keep firing
        while t - that time < rule.keep_firing_for_s, else resolve at t;
      * pending and no longer active: close at t with fired_at = None.
    Episodes still open at the end have resolved_at = None. Return them sorted by
    (pending_at, instance). Times that do not increase: ValueError. Summary:
    f"{rule.name} on {instance}: peak {peak:.3f} > {rule.threshold:g} "
    f"for {rule.for_s}s ({rule.severity})"
    """
    if any(later <= earlier for earlier, later in zip(eval_times, eval_times[1:])):
        raise ValueError("eval_times must strictly increase")
    state: Dict[str, dict] = {}
    episodes: List[Episode] = []

    def close(instance: str, resolved_at: Optional[int]) -> None:
        seen = state.pop(instance)
        summary = (
            f"{rule.name} on {instance}: peak {seen['peak']:.3f} > "
            f"{rule.threshold:g} for {rule.for_s}s ({rule.severity})"
        )
        episodes.append(
            Episode(
                rule.name,
                instance,
                rule.severity,
                seen["pending_at"],
                seen["fired_at"],
                resolved_at,
                seen["peak"],
                summary,
            )
        )

    for t in eval_times:
        active = {
            instance: value
            for instance, value in values(t).items()
            if value is not None and value > rule.threshold
        }
        for instance, value in active.items():
            seen = state.setdefault(
                instance, {"pending_at": t, "fired_at": None, "peak": value}
            )
            seen["quiet_since"] = None
            seen["peak"] = max(seen["peak"], value)
            if seen["fired_at"] is None and t - seen["pending_at"] >= rule.for_s:
                seen["fired_at"] = t
        for instance in list(state):
            if instance in active:
                continue
            seen = state[instance]
            if seen["fired_at"] is not None:
                if seen["quiet_since"] is None:
                    seen["quiet_since"] = t
                if t - seen["quiet_since"] < rule.keep_firing_for_s:
                    continue
            close(instance, t)
    for instance in list(state):
        close(instance, None)
    return sorted(episodes, key=lambda e: (e.pending_at, e.instance))


# ---------------------------------------------------------------- provided below

RULES = promlite.make_rules(counter_rate, quantile_by)


def run_alerts(
    replay: Replay,
    rules: Optional[Sequence[Rule]] = None,
    keep_override: Optional[Dict[str, int]] = None,
) -> List[Episode]:
    """Evaluate the rules over the whole hour with your evaluate_rule."""
    return promlite.run_alerts(
        evaluate_rule, replay, RULES if rules is None else rules, keep_override
    )


def show_scrape(target: str, t: int) -> None:
    """We Do 1: the raw text one target returned."""
    replay_views.show_scrape(target, t)


def show_metric_map() -> None:
    """We Do 1: the chapter's names and the real ones."""
    replay_views.show_metric_map()


def naive_rate_demo() -> None:
    """We Do 2: a subtraction that breaks on a restart."""
    replay_views.naive_rate_demo(load_replay())


def show_profiles() -> None:
    """We Do 3: P95 of the three latency shapes."""
    replay_views.show_profiles()


def show_rules() -> None:
    """We Do 4: the four rules."""
    replay_views.show_rules(RULES)


def show_stale_rule() -> None:
    """We Do 4: a rule for a renamed metric."""
    replay_views.show_stale_rule(load_replay())


def dashboard(replay: Replay, every_s: int = 300) -> None:
    """The dashboard, computed with your TODO 1 and TODO 2."""
    replay_views.dashboard(replay, counter_rate, quantile_by, every_s)


def alert_report(episodes: Sequence[Episode], replay: Optional[Replay] = None) -> None:
    """The alert timeline; pass the replay to check data coverage too."""
    replay_views.alert_report(episodes, replay, RULES)


def unfinished() -> List[int]:
    """The numbers of the TODOs that still raise NotImplementedError."""
    replay = load_replay()
    probes: Sequence[Callable[[], object]] = (
        lambda: counter_rate([]),
        lambda: quantile_by(replay, LATENCY, 0.95, 0, 300),
        lambda: evaluate_rule(RULES[0], [], lambda t: {}),
    )
    missing = []
    for number, probe in enumerate(probes, start=1):
        try:
            probe()
        except NotImplementedError as exc:
            if str(exc) == f"TODO {number}":  # not one raised by an earlier TODO
                missing.append(number)
    return missing


def main() -> None:
    """Walk through We Do, then show whatever your TODOs can produce."""
    replay = load_replay()
    print("=== We Do 1: read the raw scrapes (all values are synthetic) ===")
    show_scrape("nim-1", 1500)
    show_scrape("dcgm-nim-1", 1500)
    print()
    show_metric_map()
    print("\n=== We Do 2: a naive rate across a restart ===")
    naive_rate_demo()
    print("\n=== We Do 3: percentiles from histogram buckets ===")
    show_profiles()
    print("\n=== We Do 4: the four alert rules ===")
    show_rules()
    print()
    show_stale_rule()
    print("\n=== You Do: dashboard and alert timeline ===")
    missing = unfinished()
    for number in missing:
        print(f"TODO {number} not done")
    if not {1, 2} & set(missing):
        dashboard(replay)
    if not missing:
        print()
        alert_report(run_alerts(replay), replay)


if __name__ == "__main__":
    main()
