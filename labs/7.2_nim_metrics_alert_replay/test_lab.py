"""
Chapter 7.2 Lab: self-check.

    python3 test_lab.py

Offline and deterministic: simulated time, synthetic scrapes, no model, no
network. There is no live layer, so `--live` changes nothing.

The five TestGuided tests pass before you change anything. Every other test is
named after the TODO it checks, so an ERROR or FAIL line tells you which TODO to
revisit.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

# Test names say what each one checks, so they carry no docstrings.
# pylint: disable=missing-class-docstring,missing-function-docstring
import contextlib
import io
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import load_impl  # noqa: E402

import fleet_data  # noqa: E402
import promlite  # noqa: E402

mod = load_impl()
LATENCY = promlite.LATENCY
REQUESTS = promlite.REQUESTS


def sample_text(target):
    name = f"sample_{target}_t1500.prom"
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as handle:
        return handle.read()


def as_buckets(percents):
    return [
        (float(bound), float(count))
        for bound, count in zip(fleet_data.BUCKET_BOUNDS, percents)
    ]


def captured(function, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args)
    return out.getvalue()


# ------------------------------------------------------------ provided code (guided)


class TestGuided(unittest.TestCase):
    def test_parse_sample_scrape(self):
        for target in ("nim-1", "dcgm-nim-1"):
            self.assertEqual(
                sample_text(target), fleet_data.generate_scrape(target, 1500)
            )
            self.assertIn("SYNTHETIC", sample_text(target).splitlines()[0])
        nim = promlite.parse_exposition(sample_text("nim-1"))
        self.assertEqual(len(nim), 15)
        values = {name: value for name, _, value in nim}
        self.assertEqual(values["vllm:kv_cache_usage_perc"], 0.98)
        self.assertEqual(values["vllm:num_requests_waiting"], 12)
        bounds = [float(lab["le"]) for name, lab, _ in nim if name.endswith("_bucket")]
        self.assertEqual(bounds[-1], math.inf)
        dcgm = promlite.parse_exposition(sample_text("dcgm-nim-1"))
        self.assertEqual(len(dcgm), 2)
        self.assertEqual(dcgm[0][0], "DCGM_FI_DEV_GPU_UTIL_RATIO")
        self.assertEqual(dcgm[0][2], 0.97)
        self.assertEqual(
            promlite.parse_exposition('a{x="q\\"u",y="1"} +Inf\nb 2 1700000000\n'),
            [("a", {"x": 'q"u', "y": "1"}, math.inf), ("b", {}, 2.0)],
        )
        for bad in ("ok 1\nbroken{ 2", "ok 1\na{x=1} 2", "ok 1\na two"):
            with self.assertRaisesRegex(ValueError, "line 2"):
                promlite.parse_exposition(bad)

    def test_bucket_quantile_reference(self):
        expected = {"healthy": 0.490385, "spike": 2.428571, "degraded": 2.818182}
        for name, want in expected.items():
            got = promlite.bucket_quantile(0.95, as_buckets(fleet_data.PROFILES[name]))
            self.assertAlmostEqual(got, want, places=5, msg=name)
        tail = [(1.0, 1.0), (5.0, 2.0), (math.inf, 10.0)]
        self.assertEqual(promlite.bucket_quantile(0.95, tail), 5.0)
        self.assertIsNone(promlite.bucket_quantile(0.95, [(1.0, 0), (math.inf, 0)]))
        self.assertIsNone(promlite.bucket_quantile(0.95, [(1.0, 3), (2.0, 4)]))

    def test_naive_rate_breaks_on_restart(self):
        series = mod.load_replay().window(
            REQUESTS, 3030, 300, pod="nim-0", finished_reason="stop"
        )
        (points,) = series.values()
        self.assertAlmostEqual(promlite.naive_rate(points), -367.25556, places=5)
        self.assertEqual(promlite.count_resets(points), 1)

    def test_generator_check_values(self):
        replay = mod.load_replay()

        def value(metric, t, pod, **match):
            (found,) = replay.instant(metric, t, pod=pod, **match).values()
            return found

        def requests(t, pod, reason):
            return value(REQUESTS, t, pod, finished_reason=reason)

        bounds = fleet_data.BUCKET_BOUNDS
        self.assertEqual(requests(0, "nim-1", "stop"), 29950)
        self.assertEqual(requests(0, "nim-1", "error"), 50)
        self.assertEqual(requests(1500, "nim-1", "stop"), 62900)
        self.assertEqual(requests(1500, "nim-1", "error"), 100)
        self.assertEqual(
            [value(LATENCY + "_bucket", 1500, "nim-1", le=le) for le in bounds],
            [38520, 54954, 59256, 60840, 61452, 62694, 63000, 63000],
        )
        self.assertEqual(requests(2970, "nim-0", "stop"), 104251)
        self.assertEqual(requests(3000, "nim-0", "stop"), 300)
        self.assertEqual(
            [value(LATENCY + "_bucket", 3000, "nim-0", le=le) for le in bounds],
            [210, 288, 297, 300, 300, 300, 300, 300],
        )
        self.assertEqual(requests(3600, "nim-0", "stop"), 12280)
        self.assertEqual(requests(3600, "nim-1", "stop"), 115758)
        self.assertEqual(requests(3600, "nim-1", "error"), 1242)

    def test_missing_data_is_visible(self):
        replay = mod.load_replay()
        self.assertEqual(replay.missed_scrapes(), {})
        blind = replay.without("dcgm-nim-1", 1500, 1560)
        self.assertEqual(blind.missed_scrapes(), {"dcgm-nim-1": [1500, 1530, 1560]})
        self.assertEqual(len(blind.instant(promlite.GPU_UTIL, 1500)), 1)
        self.assertEqual(blind.scrape("dcgm-nim-1", 1500), [])
        self.assertEqual(replay.instant("DCGM_FI_DEV_GPU_UTIL", 1500), {})

        def old_gpu_rule(source, t):
            found = source.instant("DCGM_FI_DEV_GPU_UTIL", t)
            return {f"pod={dict(key)['pod']}": v for key, v in found.items()}

        rule = promlite.Rule("Old", "warning", 95, 600, query=old_gpu_rule)
        self.assertEqual(
            promlite.no_value_spans(rule, replay), [("(no series at all)", 0, 3600)]
        )
        rule.instances = ("pod=nim-1",)
        self.assertEqual(
            promlite.no_value_spans(rule, replay), [("pod=nim-1", 0, 3600)]
        )


# ----------------------------------------------------------------------- TODO 1


class TestTodo1CounterRate(unittest.TestCase):
    def test_todo1_steady(self):
        self.assertEqual(mod.counter_rate([(0, 0), (30, 60), (60, 120)]), 2.0)

    def test_todo1_reset_counts_the_new_value(self):
        points = [(0, 100), (30, 160), (60, 20), (90, 80)]
        self.assertAlmostEqual(mod.counter_rate(points), 140 / 90, places=5)

    def test_todo1_fewer_than_two_points_is_none(self):
        self.assertIsNone(mod.counter_rate([]))
        self.assertIsNone(mod.counter_rate([(30, 5)]))

    def test_todo1_times_must_increase(self):
        with self.assertRaises(ValueError):
            mod.counter_rate([(0, 1), (0, 2)])
        with self.assertRaises(ValueError):
            mod.counter_rate([(0, 1), (60, 2), (30, 3)])

    def test_todo1_missed_scrape_uses_the_real_span(self):
        self.assertEqual(mod.counter_rate([(0, 0), (30, 60), (120, 240)]), 2.0)

    def test_todo1_replay_across_the_restart(self):
        replay = mod.load_replay()
        for t, window_s, want in ((3030, 300, 18.859259), (3000, 60, 10.0)):
            (points,) = replay.window(
                REQUESTS, t, window_s, pod="nim-0", finished_reason="stop"
            ).values()
            self.assertAlmostEqual(mod.counter_rate(points), want, places=5)


# ----------------------------------------------------------------------- TODO 2


def p95(t, window_s=300, by=(), replay=None):
    source = mod.load_replay() if replay is None else replay
    return mod.quantile_by(source, LATENCY, 0.95, t, window_s, by=by)


class TestTodo2QuantileBy(unittest.TestCase):
    def test_todo2_fleet_peak(self):
        fleet = p95(1500)
        self.assertEqual(set(fleet), {()})
        self.assertAlmostEqual(fleet[()], 2.363636, places=5)

    def test_todo2_by_pod(self):
        by_pod = p95(1500, by=("pod",))
        self.assertEqual(set(by_pod), {("nim-0",), ("nim-1",)})
        self.assertAlmostEqual(by_pod[("nim-0",)], 0.490385, places=5)
        self.assertAlmostEqual(by_pod[("nim-1",)], 2.818182, places=5)
        # The lab's point: the average of the pods hides that the SLA is missed.
        average = sum(by_pod.values()) / 2
        self.assertGreater(p95(1500)[()], 2.0)
        self.assertLess(average, 2.0)

    def test_todo2_short_window_sees_the_spike(self):
        self.assertAlmostEqual(p95(660, 60)[()], 2.428571, places=5)
        diluted = max(p95(t)[()] for t in range(600, 1081, 30))
        self.assertAlmostEqual(diluted, 2.071429, places=5)

    def test_todo2_restart_window(self):
        self.assertAlmostEqual(p95(3030)[()], 0.490385, places=5)

    def test_todo2_single_point_is_none_and_bad_q_raises(self):
        self.assertEqual(p95(0), {(): None})
        for q in (1.5, -0.1):
            with self.assertRaises(ValueError):
                mod.quantile_by(mod.load_replay(), LATENCY, q, 1500, 300)

    def test_todo2_half_missing_pod_is_not_left_out_quietly(self):
        # nim-1 has a single sample in the window: no rate, so no fleet figure.
        blind = mod.load_replay().without("nim-1", 1230, 1470)
        self.assertEqual(p95(1500, replay=blind), {(): None})
        by_pod = p95(1500, by=("pod",), replay=blind)
        self.assertIsNone(by_pod[("nim-1",)])
        self.assertAlmostEqual(by_pod[("nim-0",)], 0.490385, places=5)


# ----------------------------------------------------------------------- TODO 3


def run_case(series, for_s, keep=0, threshold=1.0):
    """Feed {instance: [value per minute]} to the learner's evaluator."""
    length = len(next(iter(series.values())))
    times = [60 * i for i in range(length)]
    rule = promlite.Rule("R", "warning", threshold, for_s, keep)

    def values(t):
        return {name: column[t // 60] for name, column in series.items()}

    return mod.evaluate_rule(rule, times, values)


def spans(episodes):
    return [(e.instance, e.pending_at, e.fired_at, e.resolved_at) for e in episodes]


class TestTodo3EvaluateRule(unittest.TestCase):
    def test_todo3_for_duration_fires(self):
        episodes = run_case({"a": [2, 2, 2, 2, 0]}, for_s=120)
        self.assertEqual(spans(episodes), [("a", 0, 120, 240)])

    def test_todo3_transient_stays_pending(self):
        episodes = run_case({"a": [2, 2, 0]}, for_s=180)
        self.assertEqual(spans(episodes), [("a", 0, None, 120)])

    def test_todo3_zero_for_fires_immediately(self):
        episodes = run_case({"a": [0, 2, 0]}, for_s=0)
        self.assertEqual(spans(episodes), [("a", 60, 60, 120)])
        self.assertEqual(run_case({"a": [1.0, 1.0]}, for_s=0), [])  # not above

    def test_todo3_keep_firing_merges_flaps(self):
        flapping = [2, 2, 2, 0, 2, 2, 0, 0, 0, 0]
        merged = run_case({"a": flapping}, for_s=60, keep=180)
        self.assertEqual(spans(merged), [("a", 0, 60, 540)])
        # As in Prometheus, the 180 s count from the first quiet evaluation (360),
        # so at 480 the alert is still firing.
        shorter = run_case({"a": flapping[:9]}, for_s=60, keep=180)
        self.assertEqual(spans(shorter), [("a", 0, 60, None)])
        split = run_case({"a": flapping}, for_s=60)
        self.assertEqual(spans(split), [("a", 0, 60, 180), ("a", 240, 300, 360)])
        pending_only = run_case({"a": [2, 0, 0]}, for_s=120, keep=600)
        self.assertEqual(spans(pending_only), [("a", 0, None, 60)])

    def test_todo3_instances_are_independent(self):
        episodes = run_case({"a": [2, 2, 0], "b": [0, 2, 2]}, for_s=60)
        self.assertEqual(spans(episodes), [("a", 0, 60, 120), ("b", 60, 120, None)])
        self.assertEqual(
            episodes[1].summary, "R on b: peak 2.000 > 1 for 60s (warning)"
        )
        self.assertEqual((episodes[1].alert, episodes[1].severity), ("R", "warning"))
        rising = run_case({"a": [2, 5, 3]}, for_s=0)
        self.assertEqual(rising[0].peak, 5)

    def test_todo3_still_firing_at_the_end(self):
        episodes = run_case({"a": [2, 2, 2]}, for_s=60)
        self.assertEqual(spans(episodes), [("a", 0, 60, None)])

    def test_todo3_none_and_vanished_instances_are_not_active(self):
        self.assertEqual(run_case({"a": [None, None]}, for_s=0), [])
        episodes = run_case({"a": [2, None, 2, 2]}, for_s=60)
        self.assertEqual(spans(episodes), [("a", 0, None, 60), ("a", 120, 180, None)])

        def vanishing(t):  # the instance disappears from the result altogether
            return {"a": 2.0} if t < 120 else {}

        rule = promlite.Rule("R", "warning", 1.0, 60)
        gone = mod.evaluate_rule(rule, [0, 60, 120, 180], vanishing)
        self.assertEqual(spans(gone), [("a", 0, 60, 120)])

    def test_todo3_times_must_increase(self):
        rule = promlite.Rule("R", "warning", 1.0, 60)
        for times in ([0, 0], [60, 0]):
            with self.assertRaises(ValueError):
                mod.evaluate_rule(rule, times, lambda t: {})

    def test_todo3_replay_alert_table(self):
        replay = mod.load_replay()
        want = [
            ("NIMHighLatency", "pod=nim-0", 780, None, 900, 2.071),
            ("NIMHighLatency", "pod=nim-1", 780, None, 900, 2.071),
            ("GPUSaturation", "pod=nim-1", 1230, 1830, 2730, 0.97),
            ("NIMHighLatency", "pod=nim-1", 1290, 1590, 1980, 2.818),
            ("NIMHighLatency", "pod=nim-1", 2220, 2520, 2910, 2.818),
            ("NIMHighErrorRate", "fleet", 2580, 2700, 2760, 0.067),
            ("NIMRestart", "pod=nim-0", 3000, 3300, None, 1.0),
        ]

        def table(episodes):
            return [
                (
                    e.alert,
                    e.instance,
                    e.pending_at,
                    e.fired_at,
                    e.resolved_at,
                    round(e.peak, 3),
                )
                for e in episodes
            ]

        episodes = mod.run_alerts(replay)
        self.assertEqual(table(episodes), want)
        self.assertFalse(any(e.no_data_at_end for e in episodes))
        kept = mod.run_alerts(replay, keep_override={"NIMHighLatency": 600})
        merged = ("NIMHighLatency", "pod=nim-1", 1290, 1590, 3510, 2.818)
        self.assertEqual(table(kept), want[:3] + [merged] + want[5:])
        with self.assertRaises(ValueError):
            mod.run_alerts(replay, keep_override={"NIMHighLatncy": 600})

    def test_todo3_gaps_are_reported_not_read_as_health(self):
        replay = mod.load_replay()
        report = captured(mod.alert_report, mod.run_alerts(replay), replay)
        for words in ("PENDING ONLY", "STILL FIRING", "Missed scrapes: none"):
            self.assertIn(words, report)

        # Lose nim-1 during its error burst: the critical error alert disappears.
        blind = replay.without("nim-1", 2400, 2700)
        episodes = mod.run_alerts(blind)
        self.assertNotIn("NIMHighErrorRate", [e.alert for e in episodes])
        lost = [e for e in episodes if e.no_data_at_end]
        self.assertEqual(
            [(e.alert, e.instance, e.fired_at, e.resolved_at) for e in lost],
            [("NIMHighLatency", "pod=nim-1", 2520, 2640)],
        )
        report = captured(mod.alert_report, episodes, blind)
        for words in (
            "44:00 NO DATA",
            "Missed scrapes: nim-1 missed 11 of 121",
            "NIMHighErrorRate fleet: 44:00",
        ):
            self.assertIn(words, report)
        self.assertIn("NOT CHECKED", captured(mod.alert_report, episodes))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
