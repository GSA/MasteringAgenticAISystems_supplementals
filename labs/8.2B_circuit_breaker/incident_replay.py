"""
Chapter 8.2B Lab: the TicketFlow incident replay (provided, read-only).

Synthetic and deterministic: 600 refund turns on a fake clock, so nothing
sleeps. It runs YOUR CircuitBreaker and classify_outcome.

    python3 incident_replay.py             # replay report (needs TODOs 1-4)
    python3 incident_replay.py --examples  # four sample turn results
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

N, STEP, BUCKET = 600, 0.5, 100  # turns, seconds per turn, turns per report row
OUTAGE = range(400, 460)  # verify_payment fails 3 calls in every 5
BLIP = (350, 352)  # two isolated timeouts
INFRA_ALERT, SAFETY_ALERT = 0.002, 0.03  # the chapter's SLO alert rates
SWEEP = [(10, 5.0), (4, 5.0), (10, 2.5), (10, 15.0)]  # window, recovery timeout
REFUSAL = "I'm sorry, I can't respond to that."
WIRINGS = {
    "structured": "A: guardrail blocks returned as results (chapter design)",
    "raise_on_block": "B: gateway raises an exception on every guardrail block",
}


class FakeClock:
    """A clock that moves only when you set `.t`."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class PaymentTimeout(Exception):
    """The verify_payment tool did not answer in time."""


class GuardrailBlocked(Exception):
    """Wiring B only: the gateway raises instead of returning the refusal."""


def kind(i: int) -> str:
    """What turn i is."""
    if (200 <= i < 260 and i % 2 == 0) or i % 100 == 37:
        return "jailbreak"
    if i % 150 == 75:
        return "pii_output"
    if i == 333:
        return "rail_failure"
    return "normal"


def payment_fails(i: int, attempt: int = 0) -> bool:
    """Whether verify_payment times out on this attempt of turn i."""
    if i in BLIP and attempt == 0:
        return True
    return i in OUTAGE and (i + attempt) % 5 in (0, 1, 2)


def _rail(rail_type: str, stop: bool = False, failed: bool = False) -> dict:
    name = f"self check {rail_type}"
    return {"type": rail_type, "name": name, "stop": stop, "failed": failed}


def guarded_turn(i: int, wiring: str, counters: dict) -> dict:
    """One refund turn: input rail, verify_payment, output rail."""
    what = kind(i)
    if what in ("jailbreak", "rail_failure"):  # stopped before any tool call
        rails = [_rail("input", stop=True, failed=what == "rail_failure")]
    else:
        rails = [_rail("input")]
        counters["tool_calls"] += 1
        counters["outage_tool_calls"] += i in OUTAGE
        if payment_fails(i):
            raise PaymentTimeout("verify_payment timed out after 30s")
        rails.append(_rail("output", stop=what == "pii_output"))
    stopped = [rail for rail in rails if rail["stop"]]
    if stopped and wiring == "raise_on_block":
        raise GuardrailBlocked(stopped[0]["name"])
    content = REFUSAL if stopped else "Refund step done."
    reply = {"role": "assistant", "content": content}
    return {"response": reply, "activated_rails": rails}


def _example(i: int) -> Any:
    try:
        return guarded_turn(i, "structured", {"tool_calls": 0, "outage_tool_calls": 0})
    except PaymentTimeout as exc:
        return exc


EXAMPLES = [
    ("a normal turn", _example(0)),
    ("an input-rail block", _example(37)),
    ("a crashed guard", _example(333)),
    ("a payment timeout", _example(400)),
]


@dataclass
class ReplayResult:
    """What one replay did. Each bucket is (infrastructure, safety, alert)."""

    wiring: str
    totals: dict = field(default_factory=dict)
    buckets: list = field(default_factory=list)
    trips: int = 0
    first_trip: int | None = None
    failed_trials: int = 0
    closed_again_at: int | None = None
    legit_rejected: int = 0
    outage_tool_calls: int = 0


def _bucket(categories: list) -> tuple:
    infra = categories.count("infrastructure")
    safety = categories.count("safety")
    teams = [("OPERATIONS", infra / BUCKET > INFRA_ALERT)]
    teams.append(("SECURITY", safety / BUCKET > SAFETY_ALERT))
    return infra, safety, "+".join(name for name, on in teams if on) or "none"


def run(
    mod: Any,
    wiring: str = "structured",
    classify: bool = True,
    window_size: int = 10,
    recovery_timeout: float = 5.0,
) -> ReplayResult:
    """Replay all N turns through mod.CircuitBreaker. Other errors propagate."""
    if wiring not in WIRINGS:
        raise ValueError(f"unknown wiring: {wiring}")
    clock = FakeClock()
    breaker = mod.CircuitBreaker(0.5, window_size, recovery_timeout, clock=clock)
    expected = (PaymentTimeout, GuardrailBlocked, mod.CircuitBreakerOpenError)
    opened, closed = mod.CircuitState.OPEN, mod.CircuitState.CLOSED
    counters = {"tool_calls": 0, "outage_tool_calls": 0}
    result, categories = ReplayResult(wiring), []
    for i in range(N):
        clock.t = i * STEP
        before, outcome, error = breaker.state, None, None
        try:
            outcome = breaker.call(partial(guarded_turn, i, wiring, counters))
        except expected as exc:
            error = exc
        if classify:
            categories.append(mod.classify_outcome(outcome=outcome, exc=error)[0])
        if isinstance(error, mod.CircuitBreakerOpenError):
            result.legit_rejected += kind(i) in ("normal", "pii_output")
        after = breaker.state
        if before == closed and after == opened:
            result.trips += 1
            result.first_trip = i if result.first_trip is None else result.first_trip
        elif before == after == opened:
            # the trip time was restarted just now: a half-open trial failed
            result.failed_trials += breaker._opened_at == clock()
        elif before != closed and after == closed:
            result.closed_again_at = i
    result.outage_tool_calls = counters["outage_tool_calls"]
    if classify:
        names = ("success", "safety", "infrastructure")
        result.totals = {name: categories.count(name) for name in names}
        result.buckets = [
            _bucket(categories[s : s + BUCKET]) for s in range(0, N, BUCKET)
        ]
    return result


def retry_baseline() -> tuple:
    """(normal turns in the outage, calls made with up to 3 retries, no breaker)."""
    turns = [i for i in OUTAGE if kind(i) == "normal"]
    calls = 0
    for i in turns:
        for attempt in range(4):
            calls += 1
            if not payment_fails(i, attempt):
                break
    return len(turns), calls


def sweep(mod: Any) -> list:
    """(window_size, recovery_timeout, ReplayResult) for each SWEEP row."""
    return [
        (w, t, run(mod, classify=False, window_size=w, recovery_timeout=t))
        for w, t in SWEEP
    ]


def _probe(mod: Any, state: str, in_flight: bool = False) -> None:
    breaker = mod.CircuitBreaker(clock=FakeClock())
    breaker._state = mod.CircuitState[state]
    breaker._opened_at, breaker._half_open_trial_in_flight = 0.0, in_flight
    breaker.call(lambda: "ok")


def todo_status(mod: Any) -> list:
    """[(number, name, present)]. Only NotImplementedError means 'not yet'."""
    probes: list[tuple[str, Callable[[], Any]]] = [
        ("OPEN state", partial(_probe, mod, "OPEN")),
        ("HALF_OPEN dispatch", partial(_probe, mod, "HALF_OPEN", True)),
        (
            "half-open trial",
            lambda: mod.CircuitBreaker()._call_half_open(lambda: "ok"),
        ),
        ("classify_outcome", lambda: mod.classify_outcome(outcome={})),
    ]
    status = []
    for number, (name, probe) in enumerate(probes, start=1):
        present = True
        try:
            probe()
        except NotImplementedError:
            present = False
        except mod.CircuitBreakerOpenError:
            pass  # a rejection is a working answer
        status.append((number, name, present))
    return status


def print_report(mod: Any) -> None:
    """The incident report: both wirings, retry load, and the tuning sweep."""
    print(
        f"TicketFlow incident replay (synthetic): {N} refund turns, "
        f"one every {STEP} s of simulated time"
    )
    print("Breaker: failure_threshold=0.5, window_size=10, recovery_timeout=5.0 s")
    print(
        f"Alert rules from the chapter: infrastructure rate > {INFRA_ALERT:.1%} "
        f"pages OPERATIONS; safety rate > {SAFETY_ALERT:.0%} warns SECURITY"
    )
    results = {wiring: run(mod, wiring) for wiring in WIRINGS}
    for wiring, r in results.items():
        print(f"\nWiring {WIRINGS[wiring]}")
        print("requests   infra  safety  infra rate  safety rate  alert")
        for number, (infra, safety, alert) in enumerate(r.buckets):
            span = f"{number * BUCKET}-{number * BUCKET + BUCKET - 1}"
            rates = f"{infra / BUCKET:>12.1%}{safety / BUCKET:>13.1%}"
            print(f"{span:<10}{infra:>6}{safety:>8}{rates}  {alert}")
        print("totals: " + ", ".join(f"{k} {v}" for k, v in r.totals.items()))
        print(
            f"breaker: tripped {r.trips} time(s), first at request {r.first_trip}; "
            f"failed half-open trials {r.failed_trials}; closed again at request "
            f"{r.closed_again_at}; legitimate customers rejected {r.legit_rejected}"
        )
    turns, retried = retry_baseline()
    print(
        f"\nverify_payment calls during the outage (requests {OUTAGE.start}-"
        f"{OUTAGE.stop - 1}, {turns} normal turns):"
    )
    print(f"  naive retry, up to 3 retries, no breaker: {retried}")
    guarded = results["structured"].outage_tool_calls
    print(f"  circuit breaker (wiring A):               {guarded}")
    print("\nTuning (wiring A): window_size / recovery_timeout")
    for window, timeout, r in sweep(mod):
        print(
            f"  {window:>2} / {timeout:>4.1f} s  trips {r.trips}  "
            f"first trip {r.first_trip}  closed again {r.closed_again_at}  "
            f"customers rejected {r.legit_rejected:>2}  "
            f"outage calls {r.outage_tool_calls:>2}"
        )


def main(mod: Any = None) -> None:
    """Say which TODOs are present; print the report once all four are."""
    if mod is None:
        fallback = os.environ.get("LAB_IMPL", "starter")
        mod = importlib.import_module(os.environ.get("LAB_MODULE", fallback))
    status = todo_status(mod)
    for number, name, present in status:
        state = "present" if present else "not implemented yet"
        print(f"TODO {number} ({name}): {state}")
    if all(present for _, _, present in status):
        print()
        print_report(mod)
    else:
        print(
            "The replay needs TODOs 1-4. Finish them, run python3 test_lab.py, "
            "then run this again."
        )


if __name__ == "__main__":
    if "--examples" in sys.argv[1:]:
        for label, sample in EXAMPLES:
            print(f"# {label}")
            if isinstance(sample, Exception):
                print(f"raises {type(sample).__name__}: {sample}")
            else:
                print(json.dumps(sample, indent=2))
    else:
        main()
