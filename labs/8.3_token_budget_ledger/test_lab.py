"""
Chapter 8.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 28 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. (The cost checks of TODO 2 and everything in TODO 3
that goes through the meter or the log also use your TODO 1.) Layer 2 adds two
TestLive tests that call a real model, at most 10 calls in all; without --live, or
without any model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest
from decimal import Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import econ_data as data  # noqa: E402

mod = load_impl()

D = Decimal
LIVE_CALL_CAP = 10  # 2 in the first live test, at most 8 in the second

# A 200-character prompt is 50 estimated tokens; a 400-character reply is 100.
PROMPT = "p" * 200
REPLY = "r" * 400
PRE_CALL = D("0.00192")  # 50 in + 150 assumed out on fict-large
ACTUAL = D("0.00132")  # 50 in + 100 out


def month_end() -> float:
    return 30.0


def guard_for(budget, clock=month_end, tenant="sandbox"):
    return mod.BudgetGuard({tenant: D(budget)}, clock)


def metered(llm, budget, tenant="sandbox"):
    guard = guard_for(budget, tenant=tenant)
    return mod.MeteredLLM(llm, guard, month_end), guard


def ask(meter, prompt=PROMPT, tenant="sandbox", **kwargs):
    return meter.generate(prompt, tenant=tenant, feature="test", **kwargs)


def usage(input_tokens, output_tokens, read=0, write=0):
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": read,
        "cache_write_tokens": write,
    }


def statuses_for(kind):
    trace = data.make_trace(kind)
    return trace, mod.simulate_prefix_cache(trace, data.TTL_S, data.MIN_PREFIX)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_quick_cost_asymmetry(self):
        row = {"model": "fict-large", "input_tokens": 67, "output_tokens": 267}
        cost = mod.quick_cost(row)
        self.assertEqual(cost, D("0.0033648"))
        output_only = mod.quick_cost(dict(row, input_tokens=0))
        self.assertEqual(round(output_only / cost, 4), D("0.9522"))
        with self.assertRaises(ValueError):
            mod.quick_cost(dict(row, cache_read_tokens=10))

    def test_compound_and_levers(self):
        cuts = [D(percent) / 100 for percent in (20, 15, 10, 5)]
        self.assertEqual(mod.compound(cuts), D("0.4186"))
        saved = mod.lever_savings(D(10000), D(2000), D(30) / 100)
        self.assertEqual(saved, (D(3000), D(600)))

    def test_drilldown_finds_spike(self):
        self.assertEqual(len(data.LOG), 812)
        found = mod.drill_down(data.LOG, mod.quick_cost)
        self.assertEqual(found["spike_day"], 9)
        before, after = found["day_totals"]
        self.assertEqual(round(before, 6), D("0.216849"))
        self.assertEqual(round(after, 6), D("0.461649"))
        self.assertEqual(found["feature"], "case_summary")
        old, new = found["feature_totals"]["case_summary"]
        self.assertEqual(round(old, 6), D("0.131837"))
        self.assertEqual(round(new, 6), D("0.376637"))
        self.assertEqual(found["prompt_versions"], {"v2-fullcatalog"})
        self.assertEqual(round(found["avg_input_before"], 2), 3570.17)
        self.assertEqual(round(found["avg_input_after"], 2), 11370.17)
        top = found["top5"][0]
        self.assertEqual(
            (top["request_id"], top["input_tokens"], top["output_tokens"]),
            ("cas-09-09", 11533, 357),
        )
        self.assertEqual(top["cost_usd"], D("0.0319632"))

    def test_estimate_table_math(self):
        counts = {
            "items": [
                {"id": "a", "kind": "x", "chars": 401, "counted_tokens": 80},
                {"id": "b", "kind": "y", "chars": 80, "counted_tokens": 30},
            ]
        }
        rows = mod.estimate_table(counts)
        self.assertEqual([r["est"] for r in rows], [101, 20])
        self.assertEqual([r["ratio"] for r in rows], [0.79, 1.5])
        # The committed recording must describe the texts shipped with the lab.
        recorded = mod.load_counts()["items"]
        self.assertEqual(
            [(r["id"], r["chars"]) for r in recorded],
            [(t["id"], len(t["text"])) for t in data.TEXTS],
        )


class TestTodo1PriceUsage(unittest.TestCase):
    """TODO 1: price_usage."""

    def test_todo1_plain_call(self):
        cost = mod.price_usage(
            {"input_tokens": 9000, "output_tokens": 500}, "fict-large"
        )
        self.assertEqual(cost["input_usd"], D("0.0216"))
        self.assertEqual(cost["output_usd"], D("0.006"))
        self.assertEqual(cost["cache_read_usd"], 0)
        self.assertEqual(cost["cache_write_usd"], 0)
        self.assertEqual(cost["total_usd"], D("0.0276"))
        for name, amount in cost.items():
            self.assertIsInstance(amount, Decimal, name)

    def test_todo1_cache_read(self):
        cost = mod.price_usage(usage(9000, 500, read=5800), "fict-large")
        self.assertEqual(cost["input_usd"], D("0.00768"))  # 3,200 uncached
        self.assertEqual(cost["cache_read_usd"], D("0.001392"))
        self.assertEqual(cost["total_usd"], D("0.015072"))

    def test_todo1_cache_write(self):
        cost = mod.price_usage(usage(9000, 500, write=5800), "fict-large")
        self.assertEqual(cost["cache_write_usd"], D("0.0174"))
        self.assertEqual(cost["total_usd"], D("0.03108"))

    def test_todo1_small_model(self):
        cost = mod.price_usage(usage(1200, 180), "fict-small")
        self.assertEqual(cost["total_usd"], D("0.000384"))

    def test_todo1_rejects_what_it_cannot_price(self):
        good = usage(100, 10)
        with self.assertRaises(ValueError, msg="unknown model"):
            mod.price_usage(good, "fict-huge")
        no_output_price = {"m": {"input": D(1), "cache_read": D(1)}}
        with self.assertRaises(ValueError, msg="incomplete rate card"):
            mod.price_usage(good, "m", no_output_price)
        bad_counts = (-1, 1.5, float("nan"), float("inf"), None, True, "100")
        for key in good:
            for bad in bad_counts:
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    mod.price_usage(dict(good, **{key: bad}), "fict-large")
        for key in ("input_tokens", "output_tokens"):
            missing = {k: v for k, v in good.items() if k != key}
            with self.assertRaises(ValueError, msg=f"{key} missing"):
                mod.price_usage(missing, "fict-large")
        with self.assertRaises(ValueError, msg="cache tokens above input"):
            mod.price_usage(usage(100, 10, read=60, write=41), "fict-large")


class TestTodo2PrefixCache(unittest.TestCase):
    """TODO 2: simulate_prefix_cache and break_even_hit_rate."""

    def test_todo2_steady_traffic_saves(self):
        trace, statuses = statuses_for("steady")
        self.assertEqual(len(statuses), 52)
        self.assertEqual((statuses.count("hit"), statuses.count("write")), (43, 9))
        result = mod.cache_report(trace, statuses)
        self.assertEqual(round(result["hit_rate"], 6), 0.826923)
        self.assertEqual(result["cost_usd"], D("0.927816"))
        self.assertEqual(result["baseline_usd"], D("1.4352"))
        self.assertEqual(round(result["savings_pct"], 2), D("35.35"))

    def test_todo2_sparse_traffic_costs_more(self):
        trace, statuses = statuses_for("sparse")
        self.assertEqual(statuses, ["write"] * 52)
        result = mod.cache_report(trace, statuses)
        self.assertEqual(result["cost_usd"], D("1.61616"))
        self.assertEqual(round(result["savings_pct"], 2), D("-12.61"))

    def test_todo2_volatile_prefix_never_hits(self):
        trace, statuses = statuses_for("volatile")
        self.assertEqual(statuses, ["write"] * 52)
        self.assertEqual(mod.cache_report(trace, statuses)["hits"], 0)

    def test_todo2_short_prefix_is_not_cached(self):
        requests = [
            {"t": 0, "prefix_key": "a", "prefix_tokens": 800},
            {"t": 1, "prefix_key": "a", "prefix_tokens": 800},
            {"t": 2, "prefix_key": "b", "prefix_tokens": 1024},
        ]
        self.assertEqual(
            mod.simulate_prefix_cache(requests, 300), ["none", "none", "write"]
        )

    def test_todo2_ttl_boundary_and_refresh(self):
        def run(*times):
            requests = [
                {"t": t, "prefix_key": "a", "prefix_tokens": 2000} for t in times
            ]
            return mod.simulate_prefix_cache(requests, 300)

        # 500 is more than 300 s after the write, but only 250 s after the hit.
        self.assertEqual(run(0, 250, 500), ["write", "hit", "hit"])
        self.assertEqual(run(0, 300), ["write", "hit"])
        self.assertEqual(run(0, 301), ["write", "write"])
        two_keys = [
            {"t": 0, "prefix_key": "a", "prefix_tokens": 2000},
            {"t": 1, "prefix_key": "b", "prefix_tokens": 2000},
        ]
        self.assertEqual(mod.simulate_prefix_cache(two_keys, 300), ["write", "write"])

    def test_todo2_break_even(self):
        self.assertEqual(round(mod.break_even_hit_rate("fict-large"), 6), 0.217391)

        def card(read, write):
            prices = {"input": D(2), "cache_read": D(read), "cache_write": D(write)}
            return {"m": dict(prices, output=D(8))}

        self.assertEqual(mod.break_even_hit_rate("m", card(1, 2)), 0.0)
        with self.assertRaises(ValueError):
            mod.break_even_hit_rate("m", card(3, 4))  # reads cost more than input
        with self.assertRaises(ValueError):
            mod.break_even_hit_rate("unknown-model")


class TestTodo3BudgetGuard(unittest.TestCase):
    """TODO 3: BudgetGuard, then the meter built on it."""

    def test_todo3_day_ten_forecast(self):
        # Key question 3: a $30,000 budget with $12,000 spent after 10 days.
        guard = guard_for(30000, lambda: 10.0, "t")
        self.assertEqual(guard.record("t", D(12000)), ["forecast"])
        self.assertEqual(guard.burn_rate("t"), 1200)
        self.assertEqual(guard.forecast("t"), 36000)

    def test_todo3_thresholds_fire_once_in_order(self):
        guard = guard_for(100)
        self.assertEqual(guard.record("sandbox", D(55)), ["threshold:50"])
        self.assertEqual(guard.record("sandbox", D(30)), ["threshold:80"])
        self.assertEqual(guard.record("sandbox", D(30)), ["threshold:100", "forecast"])
        self.assertEqual(guard.record("sandbox", D(1)), [])
        self.assertEqual(
            guard_for(100).record("sandbox", D(80)),
            ["threshold:50", "threshold:80"],
        )

    def test_todo3_one_day_floor(self):
        guard = guard_for(100, lambda: 0.25)
        guard.record("sandbox", D(1))
        self.assertEqual(guard.burn_rate("sandbox"), 1)
        self.assertEqual(guard.forecast("sandbox"), 30)

    def test_todo3_allow_boundary(self):
        guard = guard_for(10)
        guard.record("sandbox", D("9.5"))
        self.assertIs(guard.allow("sandbox", D("0.5")), True)
        self.assertIs(guard.allow("sandbox", D("0.500001")), False)
        self.assertIs(guard.allow("sandbox", D("0.6")), False)

    def test_todo3_rejects_bad_tenants_and_amounts(self):
        guard = guard_for(10)
        with self.assertRaises(ValueError):
            guard.record("nobody", D(1))
        with self.assertRaises(ValueError):
            guard.allow("nobody", D(1))
        with self.assertRaises(ValueError):
            guard.burn_rate("nobody")
        for bad in (D(-1), -1, D("NaN"), D("Infinity"), 0.5, float("nan"), None):
            with self.assertRaises(ValueError, msg=f"record({bad!r})"):
                guard.record("sandbox", bad)
            with self.assertRaises(ValueError, msg=f"allow({bad!r})"):
                guard.allow("sandbox", bad)
        self.assertEqual(guard.spent["sandbox"], 0)

    def test_todo3_replay_month(self):
        box = [0.0]
        guard = mod.BudgetGuard(data.BUDGETS, lambda: box[0])
        alerts = mod.replay_month(data.LOG, guard, box)
        self.assertEqual(
            alerts,
            [
                (12, "benefits", "forecast", "cas-12-06"),
                (14, "benefits", "threshold:50", "cas-14-02"),
            ],
        )
        spent = {t: round(v, 6) for t, v in guard.spent.items()}
        self.assertEqual(
            spent,
            {
                "permits": D("0.239624"),
                "benefits": D("3.314515"),
                "records": D("0.950544"),
            },
        )

    def test_todo3_meter_blocks_without_calling(self):
        llm = ScriptedLLM([REPLY] * 3)
        meter, guard = metered(llm, "0.004")
        ask(meter)
        ask(meter)
        with self.assertRaises(mod.BudgetBlocked):
            ask(meter)
        self.assertEqual(len(llm.prompts), 2)
        self.assertEqual(len(meter.ledger), 2)
        self.assertEqual(guard.spent["sandbox"], 2 * ACTUAL)

    def test_todo3_meter_rows_priced_and_tagged(self):
        llm = ScriptedLLM([REPLY] * 2)
        meter, _ = metered(llm, "0.004")
        self.assertEqual(ask(meter), REPLY)
        ask(meter)
        self.assertIs(llm.calls[0]["kwargs"]["cache"], False)
        for row in meter.ledger:
            self.assertEqual(row["token_source"], "estimated")
            self.assertEqual((row["input_tokens"], row["output_tokens"]), (50, 100))
            self.assertEqual(row["est_usd"], PRE_CALL)
            self.assertEqual(row["cost_usd"], ACTUAL)
            self.assertEqual(
                row["cost_usd"], mod.price_usage(row, row["model"])["total_usd"]
            )
        self.assertEqual(meter.alerts, [("threshold:50", "live-002")])


class ModelDown(Exception):
    """Its own type: catching RuntimeError would also catch NotImplementedError."""


class _Fails:
    """A model whose every call raises."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, **kwargs):
        self.calls += 1
        raise ModelDown("connection lost")


class _NoUsage:
    """A model object that reports nothing about usage."""

    def __init__(self, reply=REPLY):
        self.reply = reply

    def generate(self, prompt, **kwargs):
        return self.reply


class _StaleUsage(_NoUsage):
    """last_usage never changes, so it cannot describe the latest call."""

    last_usage = {"prompt_tokens": 1, "completion_tokens": 1, "estimated": False}


class TestTodo3Overspend(unittest.TestCase):
    """TODO 3 (with TODO 1): attempts to spend more than the budget."""

    def test_todo3_many_small_calls_cannot_overspend(self):
        # Each call costs exactly $0.0000144, so the budget holds exactly 100.
        llm = ScriptedLLM(lambda prompt: "abcd")
        meter, guard = metered(llm, "0.00144")
        blocked = 0
        for _ in range(1000):
            try:
                ask(meter, "abcd", est_output_tokens=1)
            except mod.BudgetBlocked:
                blocked += 1
        self.assertEqual((len(llm.prompts), blocked), (100, 900))
        self.assertEqual(guard.spent["sandbox"], D("0.00144"))

    def test_todo3_oversized_calls(self):
        # A request bigger than what is left never reaches the model.
        llm = ScriptedLLM([REPLY])
        meter, guard = metered(llm, "0.004")
        ask(meter)
        with self.assertRaises(mod.BudgetBlocked):
            ask(meter, "p" * 4000)
        self.assertEqual((len(llm.prompts), guard.spent["sandbox"]), (1, ACTUAL))
        # A reply far longer than estimated is booked in full, then all stops.
        llm = ScriptedLLM(["r" * 8000, "never used"])
        meter, guard = metered(llm, "0.004")
        ask(meter)
        row = meter.ledger[-1]
        self.assertEqual(row["cost_usd"], D("0.02412"))
        self.assertEqual(guard.spent["sandbox"], D("0.02412"))
        overshoot = guard.spent["sandbox"] - guard.budgets["sandbox"]
        self.assertLessEqual(overshoot, row["cost_usd"] - row["est_usd"])
        with self.assertRaises(mod.BudgetBlocked):
            ask(meter, "p", est_output_tokens=1)
        self.assertEqual(len(llm.prompts), 1)

    def test_todo3_failed_calls_are_not_free(self):
        llm = _Fails()
        meter, guard = metered(llm, "0.004")
        for _ in range(2):
            with self.assertRaises(ModelDown):
                ask(meter)
        self.assertEqual(guard.spent["sandbox"], 2 * PRE_CALL)
        self.assertEqual([r["status"] for r in meter.ledger], ["failed"] * 2)
        with self.assertRaises(mod.BudgetBlocked):
            ask(meter)  # a retry loop runs into the cap too
        self.assertEqual(llm.calls, 2)

    def test_todo3_bad_usage_is_never_zero(self):
        def booked(llm):
            meter, _ = metered(llm, 1)
            ask(meter)
            row = meter.ledger[0]
            self.assertGreater(row["cost_usd"], 0)
            return row["input_tokens"], row["output_tokens"], row["token_source"]

        for bad in (0, -5, None, float("nan"), 12.5):
            claimed = {
                "prompt_tokens": bad,
                "completion_tokens": bad,
                "estimated": False,
            }
            llm = ScriptedLLM([REPLY], usage=[claimed])
            self.assertEqual(booked(llm), (50, 150, "estimated"), repr(bad))
        # Half a report: the one real count is kept when it is the larger figure.
        half = {"prompt_tokens": 500, "completion_tokens": None, "estimated": False}
        self.assertEqual(
            booked(ScriptedLLM([REPLY], usage=[half])), (500, 150, "estimated")
        )
        real = {"prompt_tokens": 61, "completion_tokens": 97, "estimated": False}
        self.assertEqual(
            booked(ScriptedLLM([REPLY], usage=[real])), (61, 97, "reported")
        )
        self.assertEqual(booked(_NoUsage()), (50, 100, "estimated"))
        self.assertEqual(booked(_StaleUsage()), (50, 100, "estimated"))
        # An empty reply with no usage is charged as the pre-call estimate.
        self.assertEqual(booked(_NoUsage("")), (50, 150, "estimated"))

    def test_todo3_meter_refuses_before_calling(self):
        llm = ScriptedLLM([REPLY])
        with self.assertRaises(ValueError):
            mod.MeteredLLM(llm, guard_for(1), month_end, model="fict-unpriced")
        meter, guard = metered(llm, 1)
        with self.assertRaises(ValueError):
            ask(meter, tenant="nobody")
        with self.assertRaises(ValueError):
            ask(meter, "")
        with self.assertRaises(ValueError):
            ask(meter, est_output_tokens=0)
        self.assertEqual((llm.prompts, meter.ledger), ([], []))
        self.assertEqual(guard.spent["sandbox"], 0)


class CappedLLM:
    """Forwards to the live model and refuses any call past the cap.

    labkit's call_budget only warns when passed, so the tests count themselves.
    """

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0

    @property
    def last_usage(self):
        return self.llm.last_usage

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"live call cap of {self.cap} reached")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 10 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        real = live_llm(needs={"text"}, call_budget=12)
        cls.llm = None if real is None else CappedLLM(real, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_meter_records_honest_source(self):
        meter, _ = metered(self.llm, data.BUDGETS["permits"], "permits")
        for prompt in data.LIVE_PROMPTS[:2]:
            reply = ask(meter, prompt, "permits")
            self.assertTrue(reply.strip(), "the model returned an empty reply")
            row, seen = meter.ledger[-1], self.llm.last_usage
            # "Reported" only when the backend gave two real counts, not zeros.
            if (
                not seen["estimated"]
                and seen["prompt_tokens"] > 0
                and seen["completion_tokens"] > 0
            ):
                self.assertEqual(row["token_source"], "reported")
                self.assertEqual(row["input_tokens"], seen["prompt_tokens"])
                self.assertEqual(row["output_tokens"], seen["completion_tokens"])
            else:
                self.assertEqual(row["token_source"], "estimated")
            self.assertGreater(row["input_tokens"], 0)
            self.assertGreater(row["output_tokens"], 0)
            self.assertEqual(
                row["cost_usd"], mod.price_usage(row, row["model"])["total_usd"]
            )
        self.assertEqual(len(meter.ledger), 2)

    def test_live_hard_cap_blocks_before_call(self):
        first = mod.price_usage(
            {
                "input_tokens": mod.estimate_tokens(data.LIVE_PROMPTS[0]),
                "output_tokens": 150,
            },
            "fict-large",
        )["total_usd"]
        meter, guard = metered(self.llm, 2 * first)
        calls_before = labkit.usage["calls"]
        blocked = 0
        for prompt in data.LIVE_PROMPTS:
            try:
                reply = ask(meter, prompt)
            except mod.BudgetBlocked:
                blocked += 1
                break
            self.assertTrue(reply.strip(), "the model returned an empty reply")
        self.assertGreaterEqual(blocked, 1, "8 prompts never reached the cap")
        self.assertEqual(labkit.usage["calls"] - calls_before, len(meter.ledger))
        last = meter.ledger[-1]
        overshoot = guard.spent["sandbox"] - guard.budgets["sandbox"]
        self.assertLessEqual(
            overshoot, max(Decimal(0), last["cost_usd"] - last["est_usd"])
        )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
