"""
Chapter 4.7 Lab: self-check.

Layer 1 (offline, always):        python3 test_lab.py
Layer 2 (optional, real model):   python3 test_lab.py --live
                                  (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. All of them run on a
simulated clock with seeded traffic, so the numbers are the same on every run.
Layer 2 is one optional test that asks a model to route 12 requests (at most 9
calls); without --live, or without any model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import unittest
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
try:
    import labkit  # noqa: E402
    from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

    HAVE_KIT = True
except ImportError:  # Layer 1 also runs without labs/_kit
    HAVE_KIT = False

    def load_impl() -> Any:
        name = os.environ.get("LAB_MODULE", os.environ.get("LAB_IMPL", "starter"))
        return importlib.import_module(name)


import fleet_env as fleet  # noqa: E402
import tool_env as tools  # noqa: E402

mod = load_impl()

# Values recorded from solution.py: completed, errors, p50, p95, max, requests
FLEET = {
    "rr, no crash": (2381, 0, 3.19, 40.20, 59.6, [477, 476, 476, 476, 476]),
    "rr": (2367, 14, 3.60, 62.97, 96.9, [534, 534, 534, 534, 245]),
    "lc": (2375, 6, 0.56, 4.53, 15.1, [924, 787, 300, 247, 123]),
    "wlc": (2375, 6, 0.60, 4.51, 15.0, [971, 876, 239, 193, 102]),
    "lc, ignore": (1950, 431, 0.56, 4.48, 15.0, [766, 625, 254, 188, 548]),
    "rr, ignore": (2136, 245, 2.48, 41.00, 59.6, [477, 476, 476, 476, 476]),
}
# p50, p95, max, mean batch (milliseconds), in the order of fleet.BATCH_CASES
BATCH = [
    (441, 797, 1081, 31.8),
    (133, 175, 194, 6.0),
    (40830, 77744, 81857, 32.0),
    (81417, 153892, 162066, 32.0),
    (170, 231, 297, 19.1),
]
# hits, hit rate, stale, tools executed, tool time (ms)
CACHE = {
    "none": (0, 0.0, 0, 600, 74110),
    "memo": (490, 0.904, 315, 92, 13528),
    "ttl": (392, 0.723, 77, 208, 29302),
    "invalidate": (334, 0.616, 0, 266, 37164),
    "raw_keys": (276, 0.509, 0, 324, 41746),
}


def quiet(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a function that prints a table, and keep only what it returns."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def fleet_numbers(result: dict) -> tuple:
    keys = ("completed", "errors", "p50", "p95", "max")
    return (*(result[k] for k in keys), list(result["share"].values()))


def cache_numbers(result: dict) -> tuple:
    keys = ("hits", "hit_rate", "stale", "executed", "tool_ms")
    return tuple(result[k] for k in keys)


def replay(make_cache: Callable[[Any], Any]) -> dict:
    return tools.replay_tool_trace(make_cache, tools.make_calls())


def views(*specs: tuple) -> list:
    """ReplicaView list from (name, weight, active, healthy) tuples."""
    return [mod.ReplicaView(*spec) for spec in specs]


class FakeEnv:
    """Three tools and a log of every real execution."""

    registry = {
        "read_rules": {"mode": "read", "tables": ["rules"]},
        "read_cases": {"mode": "read", "tables": ["cases"]},
        "write_rules": {"mode": "write", "tables": ["rules"]},
    }

    def __init__(self) -> None:
        self.log: list = []

    def execute(self, tool: str, args: dict) -> str:
        self.log.append((tool, dict(args)))
        return f"result {len(self.log)}"


class TestGuided(unittest.TestCase):
    """The provided data and functions. These pass from the start."""

    def test_trace_is_deterministic(self):
        trace = fleet.make_trace()
        self.assertEqual(trace, fleet.make_trace())
        self.assertEqual(len(trace), 2381)
        self.assertEqual(sum(r.kind == "complex" for r in trace), 240)

    def test_round_robin_misses_slo(self):
        result = quiet(mod.run_policy, "round_robin", crash=False)
        self.assertGreater(result["p95"], fleet.SLO_P95_S)
        self.assertFalse(result["slo_pass"])
        share = result["share"].values()
        self.assertLessEqual(max(share) - min(share), 1)
        self.assertEqual(fleet_numbers(result), FLEET["rr, no crash"])

    def test_batcher_capacity(self):
        rows = list(quiet(mod.batching_table).values())
        static, dynamic, short, long, third = rows
        self.assertGreater(short["p95"], 10_000)
        self.assertGreater(long["p95"], 1.8 * short["p95"])  # the queue only grows
        self.assertLess(third["p95"], 1000)
        self.assertLess(dynamic["max"], 300)
        self.assertGreater(static["p95"], 600)
        keys = ("p50", "p95", "max", "mean_batch")
        self.assertEqual([tuple(r[k] for k in keys) for r in rows], BATCH)

    def test_tool_trace_counts(self):
        names = [tool for _, tool, _ in tools.make_calls()]
        expected = [281, 148, 113, 39, 19]
        order = [
            "get_program_rules",
            "get_office_hours",
            "get_case_status",
            "update_case",
            "update_program_rules",
        ]
        self.assertEqual([names.count(tool) for tool in order], expected)
        none = quiet(mod.run_cache_policy, "none")
        self.assertEqual((none["reads"], none["writes"]), (542, 58))
        self.assertEqual(cache_numbers(none), CACHE["none"])
        memo = quiet(mod.run_cache_policy, "memo")
        self.assertEqual(cache_numbers(memo), CACHE["memo"])
        self.assertEqual(memo["skipped_writes"], 18)

    def test_keyword_baseline(self):
        requests = mod.load_requests()
        labels = [mod.keyword_tier(r["text"]) for r in requests]
        report = mod.tier_report(labels, requests)
        self.assertEqual((report["correct"], report["total"]), (8, 12))
        self.assertEqual(report["complex_to_small"], 2)
        self.assertEqual(report["simple_to_large"], 2)
        self.assertEqual(report["cost"], 48)
        self.assertEqual(report["oracle_cost"], 48)
        self.assertEqual(report["all_large_cost"], 120)


class TestTodo1Routing(unittest.TestCase):
    """TODO 1: the two pickers."""

    def test_todo1_lc_picks_fewest_active(self):
        fleet_view = views(("a", 1, 3, True), ("b", 1, 1, True), ("c", 1, 2, True))
        self.assertEqual(mod.pick_least_connections(fleet_view), "b")

    def test_todo1_lc_tie_goes_to_first(self):
        fleet_view = views(("a", 1, 2, True), ("b", 1, 1, True), ("c", 3, 1, True))
        self.assertEqual(mod.pick_least_connections(fleet_view), "b")

    def test_todo1_skips_unhealthy(self):
        fleet_view = views(("dead", 3, 0, False), ("a", 1, 5, True), ("b", 1, 4, True))
        self.assertEqual(mod.pick_least_connections(fleet_view), "b")
        self.assertEqual(mod.pick_weighted_least_connections(fleet_view), "b")

    def test_todo1_no_healthy_raises(self):
        for picker in (
            mod.pick_least_connections,
            mod.pick_weighted_least_connections,
        ):
            for fleet_view in ([], views(("a", 1, 0, False), ("b", 1, 0, False))):
                with self.assertRaises(mod.NoHealthyReplica):
                    picker(fleet_view)

    def test_todo1_wlc_divides_by_weight(self):
        fleet_view = views(("std", 1, 1, True), ("gpu", 3, 2, True))
        self.assertEqual(mod.pick_least_connections(fleet_view), "std")
        self.assertEqual(mod.pick_weighted_least_connections(fleet_view), "gpu")
        tie = views(("std", 1, 1, True), ("gpu", 3, 3, True))
        self.assertEqual(mod.pick_weighted_least_connections(tie), "std")

    def test_todo1_wlc_rejects_bad_weight(self):
        with self.assertRaises(ValueError):
            mod.pick_weighted_least_connections(views(("a", 0, 1, True)))
        # An unhealthy replica is out of the running, whatever its weight says.
        fleet_view = views(("drained", 0, 0, False), ("a", 1, 1, True))
        self.assertEqual(mod.pick_weighted_least_connections(fleet_view), "a")

    def test_todo1_fleet_meets_slo(self):
        trace = fleet.make_trace()
        lc = fleet.simulate(mod.pick_least_connections, trace)
        wlc = fleet.simulate(mod.pick_weighted_least_connections, trace)
        for result in (lc, wlc):
            self.assertLess(result["p95"], fleet.SLO_P95_S)
            self.assertLessEqual(result["errors"], 10)
        self.assertLessEqual(wlc["max"], lc["max"])
        self.assertEqual(fleet_numbers(lc), FLEET["lc"])
        self.assertEqual(fleet_numbers(wlc), FLEET["wlc"])
        rr = fleet.simulate(mod.make_picker("round_robin"), trace)
        self.assertEqual(fleet_numbers(rr), FLEET["rr"])

    def test_todo1_dead_replica_black_hole(self):
        trace = fleet.make_trace()
        aware = fleet.simulate(mod.pick_least_connections, trace)
        blind = fleet.simulate(mod.pick_least_connections, trace, health_view="ignore")
        blind_rr = fleet.simulate(
            mod.make_picker("round_robin"), trace, health_view="ignore"
        )
        self.assertGreaterEqual(blind["errors"], 30 * aware["errors"])
        self.assertGreater(blind["errors"], blind_rr["errors"])
        self.assertEqual(fleet_numbers(blind), FLEET["lc, ignore"])
        self.assertEqual(fleet_numbers(blind_rr), FLEET["rr, ignore"])


class TestTodo2Cache(unittest.TestCase):
    """TODO 2: cache_key and ToolCache.call.

    Invalidation is switched off here, so these pass before TODO 3 is written.
    """

    def test_todo2_key_normalizes_order_case_spaces(self):
        messy = mod.cache_key(
            "get_office_hours", {"office": "  HILL   crest ", "day": "Mon"}
        )
        tidy = mod.cache_key("get_office_hours", {"day": "mon", "office": "Hill Crest"})
        self.assertEqual(messy, tidy)
        self.assertEqual(
            tidy, 'get_office_hours:{"day": "mon", "office": "hill crest"}'
        )

    def test_todo2_key_distinguishes_values(self):
        mon = mod.cache_key("hours", {"office": "Harbor", "day": "mon"})
        sat = mod.cache_key("hours", {"office": "Harbor", "day": "sat"})
        self.assertNotEqual(mon, sat)
        for left, right in ((True, 1), (None, "none"), (5, "5"), (1, 2)):
            self.assertNotEqual(
                mod.cache_key("t", {"x": left}), mod.cache_key("t", {"x": right})
            )
        self.assertNotEqual(
            mod.cache_key("read_a", {"x": "1"}), mod.cache_key("read_b", {"x": "1"})
        )

    def test_todo2_key_rejects_nested_values(self):
        for nested in ({"a": 1}, ["a"]):
            with self.assertRaises(TypeError):
                mod.cache_key("t", {"x": nested})

    def test_todo2_hit_until_ttl_then_miss(self):
        env = FakeEnv()
        cache = mod.ToolCache(env, ttl_s=300.0, invalidate_on_write=False)
        first = cache.call("read_rules", {"program": "x"}, 1000.0)
        self.assertFalse(first.hit)
        early = cache.call("read_rules", {"program": "X "}, 1299.0)
        self.assertEqual((early.hit, early.value), (True, first.value))
        self.assertEqual(len(env.log), 1)
        expired = cache.call("read_rules", {"program": "x"}, 1300.0)
        self.assertFalse(expired.hit)
        self.assertEqual(len(env.log), 2)
        again = cache.call("read_rules", {"program": "x"}, 1599.0)
        self.assertEqual((again.hit, again.value), (True, expired.value))
        self.assertEqual((cache.stats["hits"], cache.stats["misses"]), (2, 2))

    def test_todo2_writes_always_execute(self):
        env = FakeEnv()
        cache = mod.ToolCache(env, invalidate_on_write=False)
        for now in (0.0, 1.0):
            self.assertFalse(cache.call("write_rules", {"program": "x"}, now).hit)
        self.assertEqual(len(env.log), 2)
        self.assertEqual(cache.entries, {})
        self.assertEqual(cache.stats["writes"], 2)

    def test_todo2_unknown_tool_raises(self):
        env = FakeEnv()
        cache = mod.ToolCache(env, invalidate_on_write=False)
        with self.assertRaises(ValueError):
            cache.call("delete_everything", {}, 0.0)
        self.assertEqual(env.log, [])

    def test_todo2_ttl_only_replay(self):
        result = replay(lambda env: mod.ToolCache(env, invalidate_on_write=False))
        self.assertEqual((result["hits"], result["stale"]), (392, 77))
        self.assertEqual(cache_numbers(result), CACHE["ttl"])


class TestTodo3Invalidation(unittest.TestCase):
    """TODO 3: ToolCache.invalidate."""

    def test_todo3_returns_removed_count(self):
        cache = mod.ToolCache(FakeEnv())
        cache.entries = {
            "a": mod.CacheEntry("1", 0.0, ["rules"]),
            "b": mod.CacheEntry("2", 0.0, ["cases"]),
            "c": mod.CacheEntry("3", 0.0, ["rules", "offices"]),
        }
        self.assertEqual(cache.invalidate(["rules"]), 2)
        self.assertEqual(list(cache.entries), ["b"])
        self.assertEqual(cache.invalidate(["offices"]), 0)
        self.assertEqual(cache.invalidate([]), 0)

    def test_todo3_write_removes_only_its_tables(self):
        env = FakeEnv()
        cache = mod.ToolCache(env)
        cache.call("read_rules", {"program": "x"}, 0.0)
        cache.call("read_cases", {"case_id": "c-1"}, 1.0)
        cache.call("write_rules", {"program": "x"}, 2.0)
        self.assertEqual(cache.stats["invalidated"], 1)
        self.assertFalse(cache.call("read_rules", {"program": "x"}, 3.0).hit)
        self.assertTrue(cache.call("read_cases", {"case_id": "c-1"}, 4.0).hit)

    def test_todo3_replay_serves_no_stale_answers(self):
        result = replay(mod.ToolCache)
        self.assertEqual((result["hits"], result["stale"]), (334, 0))
        self.assertEqual(cache_numbers(result), CACHE["invalidate"])

    def test_todo3_raw_keys_hit_less(self):
        result = replay(lambda env: mod.ToolCache(env, key_fn=tools.raw_key))
        self.assertEqual(result["hits"], 276)
        self.assertEqual(cache_numbers(result), CACHE["raw_keys"])


class TestLive(unittest.TestCase):
    """Layer 2 (optional): a model right-sizes 12 requests. At most 9 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        # 3 trials at most, each one generate_json call with 2 repair retries.
        if HAVE_KIT:
            cls.llm = live_llm(needs={"text"}, call_budget=9)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend (optional)")

    def test_live_tier_classifier(self):
        requests = mod.load_requests()

        def trial():
            try:
                labels = mod.classify_tiers(self.llm, requests)
            except labkit.LabkitError as exc:  # a failed call is a failed run
                return False, f"{type(exc).__name__}: {exc}"[:200]
            report = mod.tier_report(labels, requests)
            good = report["correct"] >= 10 and report["complex_to_small"] <= 1
            return good, report

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
