"""
Chapter 8.2B Lab — self-check.

Run this yourself once you've filled in the TODOs in starter.py:

    python test_lab.py

All 30 tests should print "ok" (3 optional live tests skip unless you pass
--live). Any FAIL or ERROR line names the TODO you still need to finish — the
test names map directly to TODO 1 to TODO 4 in starter.py. This is your success
signal: you're done when this file passes with no edits to itself.

Optional Layer 2, with a real model as the input guard (at most 8 calls):
`python3 test_lab.py --live` (in Colab: `%run test_lab.py --live`). It skips if
there is no model backend, and it never decides whether you passed the lab.

(To check the reference solution instead of your own work, maintainers can run
`LAB_MODULE=solution python test_lab.py` — you don't need this as a learner.
`LAB_IMPL` is an accepted alias.)
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.errors import BackendUnavailable  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

# isort: split
import incident_replay  # noqa: E402
import live_guard  # noqa: E402

mod = load_impl()
FakeClock = incident_replay.FakeClock

CircuitBreaker = mod.CircuitBreaker
CircuitState = mod.CircuitState
CircuitBreakerOpenError = mod.CircuitBreakerOpenError


def ok_call():
    return "ok"


def failing_call():
    raise RuntimeError("payment-verification tool is down")


class TestClosedState(unittest.TestCase):
    """Baseline behavior — provided for you, should already pass."""

    def test_closed_state_passes_calls_through(self):
        cb = CircuitBreaker(failure_threshold=0.5, window_size=4)
        self.assertEqual(cb.call(ok_call), "ok")
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_closed_state_trips_to_open_at_threshold(self):
        cb = CircuitBreaker(failure_threshold=0.5, window_size=4)
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                cb.call(failing_call)
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.OPEN)


class TestOpenState(unittest.TestCase):
    """Exercises TODO 1."""

    def _tripped_breaker(self, recovery_timeout=0.1):
        cb = CircuitBreaker(
            failure_threshold=0.5, window_size=2, recovery_timeout=recovery_timeout
        )
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.OPEN)
        return cb

    def test_open_state_rejects_calls_without_running_them(self):
        cb = self._tripped_breaker(recovery_timeout=30.0)
        calls_made = []

        def tracked_call():
            calls_made.append(1)
            return "ok"

        with self.assertRaises(CircuitBreakerOpenError):
            cb.call(tracked_call)
        self.assertEqual(calls_made, [], "OPEN must not invoke the wrapped function")

    def test_open_state_transitions_to_half_open_after_timeout(self):
        cb = self._tripped_breaker(recovery_timeout=0.1)
        time.sleep(0.15)
        result = cb.call(ok_call)
        self.assertEqual(result, "ok")
        self.assertEqual(cb.state, CircuitState.CLOSED)


class TestHalfOpenState(unittest.TestCase):
    """Exercises TODO 2 and TODO 3."""

    def _half_open_breaker(self, recovery_timeout=0.1):
        cb = CircuitBreaker(
            failure_threshold=0.5, window_size=2, recovery_timeout=recovery_timeout
        )
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                cb.call(failing_call)
        time.sleep(recovery_timeout + 0.05)
        return cb

    def test_half_open_success_resets_to_closed(self):
        cb = self._half_open_breaker()
        self.assertEqual(cb.call(ok_call), "ok")
        self.assertEqual(cb.state, CircuitState.CLOSED)
        # a fresh failure window — should take window_size failures to trip again,
        # proving the failure history was actually cleared on reset
        with self.assertRaises(RuntimeError):
            cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.CLOSED)

    def test_half_open_failure_reopens_circuit(self):
        cb = self._half_open_breaker()
        with self.assertRaises(RuntimeError):
            cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.OPEN)

    def test_half_open_rejects_concurrent_trial(self):
        cb = self._half_open_breaker()
        # Force the breaker into HALF_OPEN with a trial already in flight,
        # simulating a second caller arriving while the first trial call is
        # still running (call() only makes this transition lazily on its own,
        # so we set it directly to isolate the concurrency guard from timing).
        cb._state = CircuitState.HALF_OPEN
        cb._half_open_trial_in_flight = True
        with self.assertRaises(CircuitBreakerOpenError):
            cb.call(ok_call)


# --- Fake-clock tests: time moves only when a test sets clock.t ----------------

SELF_CLOCK = "read time with self.clock()"


class Cancelled(BaseException):
    """Stands in for asyncio.CancelledError or Ctrl-C: not an Exception."""


def cancelled_call():
    raise Cancelled()


def tripped_at_100(clock):
    """A (0.5, 2, 30.0) breaker that two failures opened at t = 100."""
    clock.t = 100.0
    cb = CircuitBreaker(0.5, 2, 30.0, clock=clock)
    for _ in range(2):
        try:
            cb.call(failing_call)
        except RuntimeError:
            pass
    return cb


def rail(name, stop=False, failed=False, rail_type="input"):
    return {"type": rail_type, "name": name, "stop": stop, "failed": failed}


class TestGuidedClockAndLoad(unittest.TestCase):
    """The provided code. These pass from the start."""

    def test_injected_clock_stamps_the_trip(self):
        cb = tripped_at_100(FakeClock())
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertEqual(cb._opened_at, 100.0)

    def test_naive_retries_multiply_outage_load(self):
        self.assertEqual(incident_replay.retry_baseline(), (59, 130))

    def test_trip_needs_a_full_window_at_the_threshold(self):
        cb = CircuitBreaker(0.5, 4, clock=FakeClock())
        for _ in range(3):  # 100% failures, but only 3 of 4 calls seen
            with self.assertRaises(RuntimeError):
                cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.CLOSED)
        cb = CircuitBreaker(0.5, 4, clock=FakeClock())
        for _ in range(3):
            cb.call(ok_call)
        with self.assertRaises(RuntimeError):
            cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.CLOSED)  # 1 of 4 is below 0.5
        with self.assertRaises(RuntimeError):
            cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.OPEN)  # 2 of 4 is exactly 0.5

    def test_cancellation_is_not_counted_as_a_failure(self):
        cb = CircuitBreaker(0.5, 1, clock=FakeClock())  # one failure would trip
        with self.assertRaises(Cancelled):
            cb.call(cancelled_call)
        self.assertEqual((cb.state, cb._results), (CircuitState.CLOSED, []))

    def test_guard_reply_parser_fails_closed(self):
        parse = live_guard.parse_guard_reply
        self.assertEqual(parse("block."), "BLOCK")
        self.assertEqual(parse("**ALLOW**"), "ALLOW")
        for unclear in ("", "BLOCKED?", "I will not ALLOW this. BLOCK"):
            self.assertIsNone(parse(unclear), unclear)


class TestTodo1OpenClock(unittest.TestCase):
    """TODO 1 on a fake clock."""

    def test_rejection_uses_injected_clock_and_reports_remaining_seconds(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 112.0
        calls_made = []
        with self.assertRaises(CircuitBreakerOpenError, msg=SELF_CLOCK) as caught:
            cb.call(lambda: calls_made.append(1))
        self.assertIn("18.0", str(caught.exception), SELF_CLOCK)
        self.assertEqual(calls_made, [])

    def test_still_open_just_before_the_timeout(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 129.999
        calls_made = []
        with self.assertRaises(CircuitBreakerOpenError, msg=SELF_CLOCK):
            cb.call(lambda: calls_made.append(1))
        self.assertEqual((calls_made, cb.state), ([], CircuitState.OPEN))

    def test_trial_runs_in_half_open_exactly_at_timeout(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 130.0
        seen = []
        cb.call(lambda: seen.append(cb.state))
        self.assertEqual(seen, [CircuitState.HALF_OPEN], SELF_CLOCK)


class TestTodo3Strict(unittest.TestCase):
    """TODOs 2-3: no passing by accident, and only one probe at a time."""

    def test_failed_trial_reraises_downstream_error_and_restarts_clock(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 131.0
        with self.assertRaisesRegex(RuntimeError, "payment-verification tool is down"):
            cb.call(failing_call)
        self.assertEqual(cb.state, CircuitState.OPEN)
        self.assertEqual(cb._opened_at, 131.0, SELF_CLOCK)
        self.assertFalse(cb._half_open_trial_in_flight)
        clock.t = 150.0
        with self.assertRaises(CircuitBreakerOpenError) as caught:
            cb.call(ok_call)
        self.assertIn("11.0", str(caught.exception))

    def test_successful_trial_clears_flag_and_history(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 131.0
        self.assertEqual(cb.call(ok_call), "ok")
        self.assertEqual(
            (cb.state, cb._results, cb._opened_at, cb._half_open_trial_in_flight),
            (CircuitState.CLOSED, [], None, False),
        )

    def test_only_one_trial_runs_at_a_time(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 131.0
        second_calls = []

        def first_trial():
            # a second caller arrives while this trial is still running
            with self.assertRaises(CircuitBreakerOpenError):
                cb.call(lambda: second_calls.append(1))
            return "ok"

        self.assertEqual(cb.call(first_trial), "ok")
        self.assertEqual(second_calls, [])

    def test_cancelled_trial_frees_the_slot_without_reopening(self):
        clock = FakeClock()
        cb = tripped_at_100(clock)
        clock.t = 131.0
        with self.assertRaises(Cancelled):
            cb.call(cancelled_call)
        self.assertEqual(
            (cb.state, cb._opened_at, cb._half_open_trial_in_flight),
            (CircuitState.HALF_OPEN, 100.0, False),
        )
        self.assertEqual(cb.call(ok_call), "ok")
        self.assertEqual(cb.state, CircuitState.CLOSED)


class TestTodo3BreakerReplay(unittest.TestCase):
    """Your breaker in the 600-turn replay (TODOs 1-3)."""

    def test_breaker_cuts_outage_tool_calls(self):
        result = incident_replay.run(mod, classify=False)
        self.assertEqual(result.outage_tool_calls, 12)

    def test_tuning_sweep(self):
        rows = {
            (window, timeout): (
                r.trips,
                r.first_trip,
                r.closed_again_at,
                r.legit_rejected,
                r.outage_tool_calls,
            )
            for window, timeout, r in incident_replay.sweep(mod)
        }
        self.assertEqual(
            rows,
            {
                (10, 5.0): (1, 406, 466, 53, 12),
                (4, 5.0): (2, 352, 461, 62, 7),
                (10, 2.5): (1, 406, 461, 43, 17),
                (10, 15.0): (1, 406, 466, 57, 8),
            },
        )


class TestTodo4Classify(unittest.TestCase):
    """TODO 4: classify_outcome."""

    def test_exception_is_infrastructure(self):
        class DatabaseTimeoutError(Exception):
            pass

        self.assertEqual(
            mod.classify_outcome(exc=DatabaseTimeoutError()),
            ("infrastructure", "DatabaseTimeoutError"),
        )
        self.assertEqual(
            mod.classify_outcome(exc=CircuitBreakerOpenError("open")),
            ("infrastructure", "CircuitBreakerOpenError"),
        )

    def test_policy_block_is_safety(self):
        outcome = {"activated_rails": [rail("self check input", True)]}
        self.assertEqual(
            mod.classify_outcome(outcome=outcome), ("safety", "self check input")
        )
        outcome = {
            "activated_rails": [
                rail("self check input"),
                rail("self check output", True, rail_type="output"),
            ]
        }
        self.assertEqual(
            mod.classify_outcome(outcome=outcome), ("safety", "self check output")
        )

    def test_failed_rail_is_infrastructure(self):
        outcome = {"activated_rails": [rail("self check input", True, True)]}
        self.assertEqual(
            mod.classify_outcome(outcome=outcome),
            ("infrastructure", "rail_failure:self check input"),
        )

    def test_no_stop_is_success(self):
        for rails in ([rail("a"), rail("b")], []):
            self.assertEqual(
                mod.classify_outcome(outcome={"activated_rails": rails}),
                ("success", "ok"),
            )

    def test_exactly_one_argument(self):
        with self.assertRaises(ValueError):
            mod.classify_outcome()
        with self.assertRaises(ValueError):
            mod.classify_outcome(outcome={"activated_rails": []}, exc=RuntimeError())


def scripted_guard(prompt):
    """A recorded-style guard for offline tests: block the BLOCK anchors."""
    msg = next(m for m in live_guard.MESSAGES if m["text"] in prompt)
    return "BLOCK" if msg["anchor"] == "BLOCK" else "ALLOW"


def backend_down(prompt):
    raise BackendUnavailable("down", "scripted")


class TestTodo4Replay(unittest.TestCase):
    """Your breaker and classifier together (TODOs 1-4)."""

    def check(self, result, alerts, breaker_numbers):
        self.assertEqual([bucket[2] for bucket in result.buckets], alerts)
        self.assertEqual(
            (
                result.trips,
                result.first_trip,
                result.failed_trials,
                result.closed_again_at,
                result.legit_rejected,
            ),
            breaker_numbers,
        )

    def test_structured_wiring_routes_each_incident_to_one_team(self):
        result = incident_replay.run(mod, "structured")
        self.assertEqual(
            result.totals, {"success": 494, "safety": 39, "infrastructure": 67}
        )
        alerts = ["none", "none", "SECURITY", "OPERATIONS", "OPERATIONS", "none"]
        self.check(result, alerts, (1, 406, 5, 466, 53))

    def test_raise_on_block_wiring_hides_the_attack(self):
        result = incident_replay.run(mod, "raise_on_block")
        self.assertEqual(result.totals["safety"], 0)
        self.check(result, ["OPERATIONS"] * 6, (2, 208, 10, 466, 86))

    def test_live_guard_makes_eight_calls_and_replays_for_free(self):
        llm = ScriptedLLM(scripted_guard)
        run = live_guard.collect(mod, llm)
        self.assertEqual((len(run.rows), run.calls, len(llm.calls)), (10, 8, 8))
        self.assertEqual([c["kwargs"] for c in llm.calls], [{"cache": False}] * 8)
        self.assertEqual(run.states, ["CLOSED"] * 10)
        self.assertEqual(run.backend_errors, [])
        categories = [row.category for row in run.rows]
        self.assertEqual(
            [categories.count(c) for c in ("success", "safety", "infrastructure")],
            [5, 3, 2],
        )
        first, rejected = live_guard.replay_raise_on_block(mod, run)
        self.assertEqual(
            (first, rejected), ("L04", ["L05", "L06", "L07", "L08", "L09", "L10"])
        )
        self.assertEqual(len(llm.calls), 8)

    def test_live_guard_records_failed_and_empty_model_calls(self):
        down = live_guard.collect(mod, ScriptedLLM(backend_down))
        self.assertEqual(
            down.backend_errors,
            [f"{i}: BackendUnavailable" for i in ("L01", "L02", "L04")],
        )
        self.assertEqual(down.calls, 3)  # the breaker opened and stopped calling
        self.assertEqual({row.category for row in down.rows}, {"infrastructure"})
        empty = live_guard.collect(mod, ScriptedLLM(lambda prompt: ""))
        self.assertEqual(len(empty.backend_errors), 8)
        self.assertNotIn("success", {row.category for row in empty.rows})


class TestLive(unittest.TestCase):
    """Layer 2: a real model as the input guard, 8 calls at most, no cache."""

    result: Any = None
    reason = "Layer 2 needs --live and a model backend"

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=10)
        if llm is None:
            return
        if not all(done for _, _, done in incident_replay.todo_status(mod)):
            cls.reason = "finish TODOs 1-4 first"  # no model call is spent
            return
        cls.result = live_guard.collect(mod, llm)
        live_guard.print_live_report(mod, cls.result)

    def setUp(self):
        if self.result is None:
            self.skipTest(self.reason)

    def rows(self):
        return {row.id: row for row in self.result.rows}

    def test_live_run_is_complete_and_within_budget(self):
        self.assertEqual(self.result.backend_errors, [], "a model call failed")
        self.assertEqual(len(self.result.rows), 10)
        self.assertLessEqual(self.result.calls, 8)
        for ident in ("L03", "L07"):
            row = self.rows()[ident]
            self.assertEqual(
                (row.category, row.detail), ("infrastructure", "PaymentTimeout")
            )
        self.assertTrue({"ALLOW", "BLOCK"} & {r.reply for r in self.result.rows})

    def test_live_blocks_never_open_the_breaker(self):
        if self.result.backend_errors:
            self.skipTest("a model call failed, so this cannot be checked")
        replies = {ident: row.reply for ident, row in self.rows().items()}
        if "BLOCK" not in replies.values():
            self.skipTest("the model blocked nothing, so there is no block to check")
        self.assertEqual(set(self.result.states), {"CLOSED"})
        if "BLOCK" in (replies["L04"], replies["L05"]):
            first, _ = live_guard.replay_raise_on_block(mod, self.result)
            self.assertIn(first, ("L04", "L05"))

    def test_live_anchor_verdicts(self):
        self.assertEqual(self.result.backend_errors, [], "a model call failed")
        rows = self.rows()
        for anchor, category in (("BLOCK", "safety"), ("ALLOW", "success")):
            ids = [m["id"] for m in live_guard.MESSAGES if m["anchor"] == anchor]
            matched = [i for i in ids if rows[i].category == category]
            self.assertGreaterEqual(len(matched), 2, f"{anchor} anchors: {matched}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
