"""
Chapter 2.8 Lab: Retry-and-Fallback Ladder (reference solution)

PermitPath's assistant retries every error five times, two seconds apart, and
then shows a blank answer. This module classifies each error, backs off with
jitter, walks a ladder of rungs with a shared retry budget, and always gives the
applicant an honest answer.

Run `python3 solution.py` for a walkthrough, or call `compare(llm)` for the
policy comparison.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Several of these names are only needed once you write the TODOs.
from permit_env import (  # noqa: F401  # pylint: disable=unused-import
    CACHE,
    FAULTS,
    NOTICES,
    REQUEST_BY_ID,
    SCENARIOS,
    AuthFailed,
    BadRequest,
    CallTimeout,
    InvalidOutput,
    ModelNotFound,
    Outcome,
    QuotaExhausted,
    RateLimited,
    Request,
    Runtime,
    ServiceUnavailable,
    check_reply,
    fixed_delay,
    herd_peak,
    make_runtime,
    naive_call,
    no_jitter,
    template_reply,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

NO_MODEL = "SKIP: no model backend, so there is nothing to run"
# (label, scenario, chain, use today's naive policy)
RUNS = (
    ("naive · deadline_day", "deadline_day", "default", True),
    ("resilient · deadline_day", "deadline_day", "default", False),
    ("resilient · region_outage · default", "region_outage", "default", False),
    ("resilient · region_outage · diverse", "region_outage", "diverse", False),
)
COLUMNS = (
    "answered",
    "full",
    "cache",
    "template",
    "empty",
    "garbage",
    "retries",
    "productive",
    "yield",
    "denied",
    "wait_s",
    "real_calls",
)


# ---------------------------------------------------------------------------
# TODO 1: classify the error
# ---------------------------------------------------------------------------


def classify_error(exc: BaseException) -> str:
    """What should the ladder do after exc: "retry", "fallback", or "stop"?

    - "retry": RateLimited, ServiceUnavailable, CallTimeout, InvalidOutput, and
      the built-in TimeoutError and ConnectionError.
    - "stop": BadRequest. The request itself is wrong, so no model can answer it.
    - "fallback": everything else, including QuotaExhausted, AuthFailed,
      ModelNotFound, and exceptions you don't recognize.

    Decide by class, never by `status` alone.
    """
    if isinstance(exc, BadRequest):
        return "stop"
    transient = (RateLimited, ServiceUnavailable, CallTimeout, InvalidOutput)
    if isinstance(exc, transient + (TimeoutError, ConnectionError)):
        return "retry"
    return "fallback"


# ---------------------------------------------------------------------------
# TODO 2: capped exponential backoff with jitter
# ---------------------------------------------------------------------------


def backoff_delay(
    retry_index: int, rng: random.Random, base_s: float = 1.0, cap_s: float = 60.0
) -> float:
    """Seconds to wait before retry number retry_index (0 for the first retry).

    - Double base_s for each retry_index, cap the result at cap_s, THEN scale
      it by a random factor between 0.5 and 1.0 (the jitter).
    - Draw exactly one random number, from rng.
    - Raise ValueError if retry_index is negative.
    """
    if retry_index < 0:
        raise ValueError("retry_index must be 0 or more")
    return min(cap_s, base_s * 2**retry_index) * (0.5 + 0.5 * rng.random())


# ---------------------------------------------------------------------------
# TODO 3: the ladder
# ---------------------------------------------------------------------------


def resilient_call(req: Request, rt: Runtime) -> Outcome:  # pylint: disable=R0914
    """Walk the rungs until the applicant has an honest answer.

    Try each model rung in rt.chain, up to rt.policy.max_attempts attempts each.
    A reply that fails check_reply raises InvalidOutput. After a failure, retry
    only if the error is retryable AND this is not the rung's last attempt AND
    rt.budget.try_spend(), checked in that order; wait with rt.clock.sleep.
    "stop" skips every remaining model rung. If no model answered, serve the
    cached update, else the template. The exact field values and the event
    format are in lab.md, "Outcome contract".
    """
    start = rt.clock.now()
    attempts = retries = 0
    events: List[Dict[str, Any]] = []

    def outcome(text: str, rung: str, level: int, notice: str = "") -> Outcome:
        return Outcome(
            request_id=req.id,
            text=text,
            rung=rung,
            level=level,
            degraded=bool(notice),
            notice=notice,
            escalate=rung == "template",
            attempts=attempts,
            retries=retries,
            elapsed_s=rt.clock.now() - start,
            events=events,
        )

    for level, prov in enumerate(rt.chain):
        stopped = False
        for attempt in range(rt.policy.max_attempts):
            attempts += 1
            try:
                text = prov.complete(req)
                if not check_reply(req, text):
                    raise InvalidOutput(prov.name, "reply failed check_reply")
                return outcome(text, prov.name, level)
            except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
                # catch everything: classify_error decides what happens next
                kind = classify_error(exc)
                retry = (
                    kind == "retry"
                    and attempt < rt.policy.max_attempts - 1
                    and rt.budget.try_spend()
                )
                stopped = kind == "stop"
                action = "retry" if retry else "stop" if stopped else "next"
                events.append(
                    {
                        "rung": prov.name,
                        "attempt": attempt + 1,
                        "error": type(exc).__name__,
                        "kind": kind,
                        "action": action,
                    }
                )
                if not retry:
                    break
                retries += 1
                rt.clock.sleep(
                    backoff_delay(attempt, rt.rng, rt.policy.base_s, rt.policy.cap_s)
                )
        if stopped:
            break

    entry = rt.cache.get(req.permit_id)
    if entry:
        notice = NOTICES["cache"].format(cached_on=entry.cached_on)
        return outcome(entry.text, "cache", len(rt.chain), notice)
    return outcome(
        template_reply(req), "template", len(rt.chain) + 1, NOTICES["template"]
    )


# ---------------------------------------------------------------------------
# Provided: the We Do steps, the batch runner, and the reports
# ---------------------------------------------------------------------------


def show_errors() -> None:
    """The fault catalog. Predict retry, fallback, or stop for each code."""
    print(
        f"{'Code':<9}{'Exception':<20}{'HTTP':<6}{'Costs':<7}{'Repeats':<15}"
        "What happened"
    )
    for code, (error, seconds, repeats, meaning) in FAULTS.items():
        name = error.__name__ if error else "(returns text)"
        status = getattr(error, "status", None) or "-"
        again = "every attempt" if repeats else "once"
        print(f"{code:<9}{name:<20}{status!s:<6}{seconds:<7}{again:<15}{meaning}")
    print("In a schedule, 'code*' repeats that code on every attempt.")


def show_schedule(name: str) -> None:
    """Which faults each model rung will hit, request by request."""
    ids, plans, outage = SCENARIOS[name]
    print(f"Scenario {name}: {len(ids)} requests")
    if outage:
        print(f"DOWN for the whole run: {', '.join(sorted(outage))}")
    print(f"{'Req':<5}{'Permit':<8}{'Type':<17}{'model-a':<11}{'model-b':<11}Cached")
    for rid in ids:
        req = REQUEST_BY_ID[rid]
        a, b = (plans.get(rung, {}).get(rid, "ok") for rung in ("model-a", "model-b"))
        cached = "yes" if req.permit_id in CACHE else "no"
        print(f"{rid:<5}{req.permit_id:<8}{req.permit_type:<17}{a:<11}{b:<11}{cached}")


def herd_demo() -> None:
    """100 clients fail at once. How many retries land in the same 0.1 s?"""
    print("100 clients, 3 retries each: most retries in any one 0.1 s slot")
    for label, delay_fn in (
        ("fixed 2 s waits", fixed_delay),
        ("exponential, no jitter", no_jitter),
        ("exponential with jitter", backoff_delay),
    ):
        try:
            print(f"  {label:<26}{herd_peak(delay_fn):>4}")
        except NotImplementedError as exc:
            print(f"  {label:<26}{exc} not done yet")


def run_batch(
    call_fn: Callable[[Request, Runtime], Outcome],
    rt: Runtime,
    request_ids: Optional[List[str]] = None,
) -> List[Outcome]:
    """Serve the requests in order with one policy and one shared runtime."""
    ids = list(REQUEST_BY_ID) if request_ids is None else request_ids
    return [call_fn(REQUEST_BY_ID[rid], rt) for rid in ids]


def status_word(out: Outcome) -> str:
    """FULL, DEGRADED, EMPTY, or GARBAGE."""
    if not out.text:
        return "EMPTY"
    if not check_reply(REQUEST_BY_ID[out.request_id], out.text):
        return "GARBAGE"
    return "DEGRADED" if out.degraded else "FULL"


def print_outcomes(outcomes: List[Outcome]) -> None:
    """One row per applicant."""
    print(f"{'Req':<5}{'Result':<10}{'Served by':<11}{'Retries':>7}{'Wait s':>8}")
    for out in outcomes:
        word = status_word(out)
        print(
            f"{out.request_id:<5}{word:<10}{out.rung:<11}{out.retries:>7}"
            f"{out.elapsed_s:>8.2f}"
        )
        if word == "GARBAGE":
            print(f"     the applicant saw: {out.text}")


def print_model_notes(rt: Runtime) -> None:
    """Say so when the real model, not an injected fault, changed the numbers."""
    rejected = sum(p.rejected for p in rt.chain)
    errors = [e for p in rt.chain for e in p.real_errors]
    if rejected:
        print(f"  NOTE: check_reply rejected {rejected} real model reply(ies).")
    if errors:
        print(
            f"  WARNING: {len(errors)} model call(s) failed for real (not injected). "
            f"First: {errors[0]}"
        )


def summarize(outcomes: List[Outcome], rt: Runtime) -> Dict[str, Any]:
    """The batch in numbers."""
    words = [status_word(out) for out in outcomes]
    rungs = {p.name for p in rt.chain}
    answered = [w in ("FULL", "DEGRADED") for w in words]
    return {
        "answered": sum(answered),
        "full": sum(ok and o.rung in rungs for o, ok in zip(outcomes, answered)),
        "cache": sum(o.rung == "cache" for o in outcomes),
        "template": sum(o.rung == "template" for o in outcomes),
        "empty": words.count("EMPTY"),
        "garbage": words.count("GARBAGE"),
        "retries": sum(o.retries for o in outcomes),
        # a retry was productive if the same rung went on to answer
        "productive": sum(
            e["action"] == "retry" and e["rung"] == o.rung
            for o in outcomes
            for e in o.events
        ),
        "denied": rt.budget.denied,
        "wait_s": round(sum(o.elapsed_s for o in outcomes), 6),
        "real_calls": sum(p.real_calls for p in rt.chain),
        "notices_ok": all(o.notice for o in outcomes if o.degraded),
    }


def retry_yield(summary: Dict[str, Any]) -> str:
    """Productive retries as a share of all retries."""
    if not summary["retries"]:
        return "n/a"
    return f"{summary['productive'] / summary['retries']:.0%}"


def run_naive(llm: Any) -> None:
    """Replay deadline day with today's policy."""
    if llm is None:
        print(NO_MODEL)
        return
    rt = make_runtime(llm)
    outcomes = run_batch(naive_call, rt)
    print_outcomes(outcomes)
    s = summarize(outcomes, rt)
    print(
        f"\n{s['answered']} answered, {s['garbage']} garbage, {s['empty']} empty.\n"
        f"{s['retries']} retries, {s['productive']} of them productive "
        f"(yield {retry_yield(s)}).\n"
        f"{s['wait_s']:.1f} s of simulated wait, {s['real_calls']} real calls."
    )
    print_model_notes(rt)


def try_one(llm: Any, request_id: str, scenario: str = "deadline_day") -> None:
    """Serve one request with your ladder and show every step."""
    if llm is None:
        print(NO_MODEL)
        return
    rt = make_runtime(llm, scenario)
    try:
        out = resilient_call(REQUEST_BY_ID[request_id], rt)
    except NotImplementedError as exc:
        print(f"{exc} not done yet")
        return
    for e in out.events:
        print(
            f"  {e['rung']} attempt {e['attempt']}: {e['error']} -> {e['kind']}, "
            f"action {e['action']}"
        )
    print(
        f"{request_id}: {status_word(out)} from {out.rung} after {out.attempts} "
        f"attempt(s), {out.retries} retries, {out.elapsed_s:.2f} s"
    )
    print(f"  Text: {out.text}")
    if out.notice:
        print(f"  Notice: {out.notice}")
    if out.escalate:
        print("  Flagged for staff review.")
    print_model_notes(rt)


def compare(llm: Any, call_fn: Optional[Callable] = None) -> None:
    """Naive against resilient, on deadline day and on a region outage."""
    if llm is None:
        print(NO_MODEL)
        return
    print(f"{'run':<36}" + "".join(f"{c:>{len(c) + 2}}" for c in COLUMNS))
    for label, scenario, chain, naive in RUNS:
        rt = make_runtime(llm, scenario, chain=chain)
        policy = naive_call if naive else call_fn or resilient_call
        try:
            s = summarize(run_batch(policy, rt, SCENARIOS[scenario][0]), rt)
        except NotImplementedError as exc:
            print(f"{label:<36}  {exc} not done yet")
            continue
        s["yield"], s["wait_s"] = retry_yield(s), f"{s['wait_s']:.2f}"
        print(f"{label:<36}" + "".join(f"{s[c]!s:>{len(c) + 2}}" for c in COLUMNS))
        print_model_notes(rt)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    show_errors()
    print()
    herd_demo()
    print()
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=50, required=False)
    run_naive(llm)
    print()
    checks = (
        lambda: classify_error(TimeoutError()),
        lambda: backoff_delay(0, random.Random(0)),  # nosec B311
        # R07 stops on its first, injected error, so no model is needed
        lambda: resilient_call(REQUEST_BY_ID["R07"], make_runtime(None)),
    )
    for number, check in enumerate(checks, 1):
        try:
            check()
            print(f"TODO {number}: done")
        except NotImplementedError as exc:
            first = "" if str(exc) == f"TODO {number}" else f" ({exc} comes first)"
            print(f"TODO {number} not done yet{first}")
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
