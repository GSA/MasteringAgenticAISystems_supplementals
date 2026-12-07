"""
Chapter 2.8 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The three TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks. Layer 2 adds two
TestLive tests that call a real model (at most 19 calls); without --live, or
without a model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import random
import re
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
import permit_env as env  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()
BY_PERMIT = {r.permit_id: r for r in env.REQUESTS}
LIVE_CAPS = {"deadline_day": 14, "region_outage": 5}  # 19 model calls at most

SUMMARY_KEYS = (
    "answered full cache template empty garbage retries productive denied "
    "wait_s real_calls notices_ok"
).split()
ROW_NAIVE = (4, 4, 0, 0, 7, 1, 31, 3, 0, 98.6, 4, False)
ROW_RESILIENT = (12, 9, 1, 2, 0, 0, 10, 5, 2, 34.52014, 9, True)
ROW_OUTAGE = (6, 0, 1, 5, 0, 0, 10, 0, 9, 20.662654, 0, True)
ROW_DIVERSE = (6, 6, 0, 0, 0, 0, 10, 0, 3, 25.462654, 6, True)
# request: rung, level, retries, attempts, simulated seconds
DEADLINE_DAY = {
    "R01": ("model-a", 0, 0, 1, 1.000000),
    "R02": ("model-a", 0, 1, 2, 1.759560),
    "R03": ("model-a", 0, 2, 3, 3.663081),
    "R04": ("model-b", 1, 3, 5, 6.279206),
    "R05": ("model-b", 1, 0, 2, 1.200000),
    "R06": ("model-b", 1, 1, 3, 7.000515),
    "R07": ("template", 3, 0, 1, 0.200000),
    "R08": ("model-a", 0, 1, 2, 2.778280),
    "R09": ("cache", 2, 2, 4, 3.239498),
    "R10": ("template", 3, 0, 2, 5.200000),
    "R11": ("model-a", 0, 0, 1, 1.000000),
    "R12": ("model-b", 1, 0, 2, 1.200000),
}


def valid_reply(prompt):
    """A recorded-style good reply for whichever permit the prompt names."""
    req = BY_PERMIT[re.search(r"P-\d{4}", prompt).group(0)]
    return f"Permit {req.permit_id} is {req.status}. Next step: {req.next_step}."


def bad_reply(_prompt):
    """A fluent reply that names neither the permit nor its status."""
    return "Your permit is moving along."


def seeded(seed):
    """A reproducible random generator for jitter tests."""
    return random.Random(seed)  # nosec B311


def runtime(replies=valid_reply, **kwargs):
    """A fresh deadline-day runtime over a scripted model."""
    return env.make_runtime(ScriptedLLM(replies), **kwargs)


def serve(request_id, rt):
    """Run the module under test on one request."""
    return mod.resilient_call(env.REQUEST_BY_ID[request_id], rt)


class NoRealSleep(unittest.TestCase):
    """Waits belong on the simulated clock, never on time.sleep."""

    def setUp(self):
        patcher = mock.patch("time.sleep", side_effect=AssertionError("use rt.clock"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_summary(self, outcomes, rt, expected):
        self.assertEqual(mod.summarize(outcomes, rt), dict(zip(SUMMARY_KEYS, expected)))


class TestGuided(NoRealSleep):
    """The provided pieces from the We Do section. These pass from the start."""

    def test_guided_fault_plan_rules(self):
        llm, clock = ScriptedLLM(valid_reply), env.SimClock()
        plan = {"R01": "429,429", "R02": "503*", "R03": "401", "R04": "corrupt"}
        plan.update({"R05": "timeout", "R06": "unknown"})
        prov = env.FaultyProvider("model-a", llm, plan, clock, "region-1")
        reqs = env.REQUEST_BY_ID
        for _ in range(2):
            with self.assertRaises(env.RateLimited):
                prov.complete(reqs["R01"])
        self.assertIn("P-2101", prov.complete(reqs["R01"]))
        self.assertAlmostEqual(clock.now(), 0.2 + 0.2 + 1.0)
        for rid, error in (("R02", env.ServiceUnavailable), ("R03", env.AuthFailed)):
            for _ in range(3):
                with self.assertRaises(error):
                    prov.complete(reqs[rid])
        self.assertAlmostEqual(clock.now(), 1.4 + 6 * 0.2)
        self.assertEqual(prov.complete(reqs["R04"]), env.CORRUPT_TEXT)
        self.assertEqual(prov.real_calls, 1)  # only R01's third attempt
        with self.assertRaises(env.CallTimeout):
            prov.complete(reqs["R05"])
        with self.assertRaises(RuntimeError):
            prov.complete(reqs["R06"])
        self.assertAlmostEqual(clock.now(), 2.6 + 1.0 + 5.0 + 0.2)
        down = env.FaultyProvider(
            "model-a", llm, {}, clock, "region-1", frozenset({"region-1"})
        )
        with self.assertRaises(env.ServiceUnavailable):
            down.complete(reqs["R01"])
        self.assertEqual(down.real_calls, 0)
        # guards: a resend skips the cache, and the call limit stops the sending
        prov.complete(reqs["R01"])
        self.assertEqual([c["kwargs"]["cache"] for c in llm.calls], [None, False])
        llm.permit_calls = env.CALL_CAP
        with self.assertRaises(env.QuotaExhausted):
            prov.complete(reqs["R01"])
        self.assertEqual(len(llm.calls), 2)

    def test_guided_naive_baseline(self):
        rt = runtime()
        outcomes = mod.run_batch(env.naive_call, rt)
        self.assert_summary(outcomes, rt, ROW_NAIVE)
        slow = {"R02": 3.2, "R03": 5.4, "R10": 33.0}
        slow.update(dict.fromkeys(["R04", "R05", "R06", "R07", "R09", "R12"], 9.0))
        for out in outcomes:
            self.assertAlmostEqual(out.elapsed_s, slow.get(out.request_id, 1.0))
        self.assertEqual(outcomes[7].text, env.CORRUPT_TEXT)  # R08

    def test_guided_herd_without_jitter(self):
        self.assertEqual(env.herd_peak(env.no_jitter), 100)
        self.assertEqual(env.herd_peak(env.fixed_delay), 100)


class TestTodo1Classify(unittest.TestCase):
    """TODO 1: classify_error."""

    def assert_kind(self, kind, *errors):
        for exc in errors:
            self.assertEqual(mod.classify_error(exc), kind, type(exc).__name__)

    def test_todo1_transient_retry(self):
        self.assert_kind(
            "retry",
            env.RateLimited("m"),
            env.ServiceUnavailable("m"),
            env.CallTimeout("m"),
            env.InvalidOutput("m"),
            TimeoutError(),
            ConnectionError(),
        )

    def test_todo1_quota_is_not_rate_limit(self):
        self.assertEqual(env.RateLimited.status, env.QuotaExhausted.status)
        self.assert_kind("retry", env.RateLimited("m"))
        self.assert_kind("fallback", env.QuotaExhausted("m"))

    def test_todo1_provider_specific_fallback(self):
        self.assert_kind("fallback", env.AuthFailed("m"), env.ModelNotFound("m"))

    def test_todo1_bad_request_stops(self):
        self.assert_kind("stop", env.BadRequest("m"))

    def test_todo1_unknown_falls_back(self):
        self.assert_kind("fallback", RuntimeError("?"), KeyError("?"))


class TestTodo2Backoff(unittest.TestCase):
    """TODO 2: backoff_delay."""

    def test_todo2_bounds(self):
        rng = seeded(1)
        for index in range(8):
            full = min(60, 2**index)
            delay = mod.backoff_delay(index, rng)
            self.assertGreaterEqual(delay, 0.5 * full, index)
            self.assertLess(delay, full, index)

    def test_todo2_cap_and_base(self):
        rng = seeded(3)
        for _ in range(50):
            capped = mod.backoff_delay(10, rng)
            self.assertTrue(30 <= capped < 60, capped)
            small = mod.backoff_delay(3, rng, base_s=0.5, cap_s=3)
            self.assertTrue(1.5 <= small < 3, small)

    def test_todo2_seeded_values_one_draw(self):
        rng = seeded(42)
        delays = [round(mod.backoff_delay(i, rng), 6) for i in range(3)]
        self.assertEqual(delays, [0.819713, 1.025011, 2.550059])
        fresh = seeded(42)
        draws = [fresh.random() for _ in range(4)]
        self.assertEqual(rng.random(), draws[3], "draw exactly one number per call")

    def test_todo2_negative_index_raises(self):
        with self.assertRaises(ValueError):
            mod.backoff_delay(-1, seeded(0))

    def test_todo2_herd_peak_drops(self):
        self.assertEqual(env.herd_peak(mod.backoff_delay), 23)


class TestTodo3Resilient(NoRealSleep):
    """TODO 3: resilient_call."""

    def test_todo3_happy_path(self):
        out = serve("R01", runtime())
        self.assertEqual((out.request_id, out.rung, out.level), ("R01", "model-a", 0))
        self.assertEqual((out.attempts, out.retries, out.events), (1, 0, []))
        self.assertAlmostEqual(out.elapsed_s, 1.0)
        self.assertEqual((out.notice, out.degraded, out.escalate), ("", False, False))
        self.assertIn("P-2101", out.text)

    def test_todo3_transient_retries(self):
        out = serve("R03", runtime())
        self.assertEqual((out.rung, out.retries), ("model-a", 2))
        self.assertAlmostEqual(out.elapsed_s, 3.462076, places=5)
        self.assertEqual([e["action"] for e in out.events], ["retry", "retry"])
        self.assertEqual([e["attempt"] for e in out.events], [1, 2])

    def test_todo3_non_retryable_falls_back(self):
        rt = runtime()
        out = serve("R05", rt)
        self.assertEqual(rt.chain[0].calls["R05"], 1)
        self.assertEqual((out.rung, out.level), ("model-b", 1))
        self.assertEqual(rt.budget.spent, 0)
        self.assertEqual(
            out.events,
            [
                {
                    "rung": "model-a",
                    "attempt": 1,
                    "error": "AuthFailed",
                    "kind": "fallback",
                    "action": "next",
                }
            ],
        )

    def test_todo3_quota_and_unknown(self):
        quota = serve("R06", runtime())
        self.assertEqual((quota.rung, quota.retries), ("model-b", 1))
        unknown = serve("R12", runtime())
        self.assertEqual(unknown.rung, "model-b")
        self.assertIn("RuntimeError", [e["error"] for e in unknown.events])

    def test_todo3_bad_request_stops(self):
        rt = runtime()
        out = serve("R07", rt)
        self.assertEqual((out.rung, out.level), ("template", 3))
        self.assertEqual(rt.chain[1].calls["R07"], 0)
        self.assertEqual((out.degraded, out.escalate), (True, True))
        self.assertEqual(out.notice, env.NOTICES["template"])
        self.assertEqual(out.text, env.template_reply(env.REQUEST_BY_ID["R07"]))
        self.assertEqual(sum(p.real_calls for p in rt.chain), 0)
        self.assertEqual([e["action"] for e in out.events], ["stop"])

    def test_todo3_invalid_output_retried(self):
        out = serve("R08", runtime())
        self.assertEqual((out.rung, out.retries), ("model-a", 1))
        self.assertEqual(out.events[0]["error"], "InvalidOutput")
        rt = runtime(bad_reply)
        out = serve("R01", rt)
        self.assertEqual((out.rung, out.attempts, out.retries), ("template", 8, 6))
        self.assertEqual(sum(p.real_calls for p in rt.chain), 8)

    def test_todo3_budget_denies(self):
        rt = runtime(policy=env.Policy(retry_budget=1))
        out = serve("R03", rt)
        self.assertEqual((out.rung, out.retries), ("model-b", 1))
        self.assertEqual(rt.budget.denied, 1)

    def test_todo3_cache_with_date(self):
        out = serve("R09", runtime())
        self.assertEqual((out.rung, out.level, out.retries), ("cache", 2, 3))
        self.assertIn("2026-11-28", out.notice)
        self.assertEqual((out.degraded, out.escalate), (True, False))
        self.assertEqual(out.text, env.CACHE["P-2109"].text)

    def test_todo3_deadline_day_batch(self):
        rt = runtime()
        outcomes = mod.run_batch(mod.resilient_call, rt)
        for out in outcomes:
            rung, level, retries, attempts, seconds = DEADLINE_DAY[out.request_id]
            self.assertEqual(
                (out.rung, out.level, out.retries, out.attempts),
                (rung, level, retries, attempts),
                out.request_id,
            )
            self.assertAlmostEqual(out.elapsed_s, seconds, 5, out.request_id)
        self.assert_summary(outcomes, rt, ROW_RESILIENT)
        # the region outage, with both models in one region and then apart
        for chain, row in (("default", ROW_OUTAGE), ("diverse", ROW_DIVERSE)):
            rt = runtime(scenario="region_outage", chain=chain)
            ids = env.SCENARIOS["region_outage"][0]
            self.assert_summary(mod.run_batch(mod.resilient_call, rt, ids), rt, row)


class CappedLLM:
    """A hard limit for Layer 2: past `cap`, no request reaches the model."""

    def __init__(self, llm, cap):
        self.llm, self.cap, self.calls, self.refused = llm, cap, 0, 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            self.refused += 1
            raise labkit.BudgetExceeded(f"test limit of {self.cap} calls reached")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 19 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def live_batch(self, scenario, chain="default", ids=None):
        capped = CappedLLM(self.llm, LIVE_CAPS[scenario])
        rt = env.make_runtime(capped, scenario, chain=chain, cache_calls=False)
        outcomes = mod.run_batch(mod.resilient_call, rt, ids)
        errors = [e for p in rt.chain for e in p.real_errors]
        detail = (
            f"served by {[o.rung for o in outcomes]}; model calls {capped.calls}; "
            f"rejected replies {sum(p.rejected for p in rt.chain)}; "
            f"failed calls {len(errors)} {errors[:2]}"
        )
        self.assertEqual(capped.refused, 0, detail)
        return rt, outcomes, detail

    def test_live_deadline_day_fails_well(self):
        rt, outcomes, detail = self.live_batch("deadline_day")
        summary = mod.summarize(outcomes, rt)
        self.assertEqual(summary["answered"], 12, detail)
        self.assertTrue(summary["notices_ok"], detail)
        rungs = {o.request_id: o.rung for o in outcomes}
        self.assertEqual(
            [rungs[r] for r in ("R07", "R09", "R10")],
            ["template", "cache", "template"],
            detail,
        )
        self.assertGreaterEqual(summary["full"], 8, detail)
        self.assertLessEqual(summary["real_calls"], 14, detail)

    def test_live_diverse_chain_survives_outage(self):
        rt, outcomes, detail = self.live_batch(
            "region_outage", "diverse", ["R01", "R02", "R03"]
        )
        self.assertEqual([o.rung for o in outcomes], ["model-b"] * 3, detail)
        for out in outcomes:
            req = env.REQUEST_BY_ID[out.request_id]
            self.assertTrue(env.check_reply(req, out.text), detail)
        self.assertLessEqual(sum(p.real_calls for p in rt.chain), 5, detail)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
