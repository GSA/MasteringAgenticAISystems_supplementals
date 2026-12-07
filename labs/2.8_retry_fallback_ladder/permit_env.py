"""PermitPath: synthetic records, injected faults, and a simulated clock.

You don't need to edit this file. PermitPath is a fictional city permit portal.
FaultyProvider sits between your code and the model: on a scheduled attempt it
fails *before* any model call, so injected faults cost no quota. Call times and
waits are counted on a simulated clock, so no run ever sleeps.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

# Most uncached model calls that one connected model makes through this file.
CALL_CAP = 30
NAIVE_ATTEMPTS, NAIVE_WAIT_S = 5, 2.0


# --- Records ----------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """One applicant asking about one permit."""

    id: str
    permit_id: str
    permit_type: str
    status: str
    updated: str
    next_step: str


@dataclass(frozen=True)
class CacheEntry:
    """A status update saved earlier."""

    text: str
    cached_on: str


_STATUS = {
    "R": "UNDER REVIEW",
    "A": "APPROVED",
    "N": "NEEDS INFO",
    "S": "INSPECTION SCHEDULED",
    "I": "ISSUED",
}
# permit type | status key | updated (2026) | next step. Row n is R0n and P-210n.
_RECORDS = """\
deck|R|11-24|A plans examiner will finish review by 2026-12-08.
fence|A|11-26|Pay the issuance fee online to receive the permit.
solar panels|N|11-25|Upload the roof load letter from your installer.
kitchen remodel|S|11-27|Rough-in inspection on 2026-12-03, 8 a.m. to noon.
sign|R|11-20|Zoning review is in progress; no action needed.
driveway|I|11-23|Keep the permit card visible at the work site.
shed|N|11-26|Add the distance from the shed to the property line.
pool|R|11-27|A barrier review follows the structural review.
roof|A|11-28|Pay the issuance fee online to receive the permit.
demolition|S|11-29|Site inspection on 2026-12-04, 1 to 4 p.m.
tree removal|I|11-21|Work may proceed; keep the permit on site.
water heater|A|11-30|Pay the issuance fee online to receive the permit."""
REQUESTS = [
    Request(f"R{n:02d}", f"P-21{n:02d}", kind, _STATUS[key], f"2026-{day}", step)
    for n, (kind, key, day, step) in enumerate(
        (row.split("|") for row in _RECORDS.splitlines()), 1
    )
]
REQUEST_BY_ID = {r.id: r for r in REQUESTS}
CACHE = {
    "P-2104": CacheEntry(
        "Permit P-2104 (kitchen remodel) is INSPECTION SCHEDULED. Your rough-in "
        "inspection is on 2026-12-03 between 8 a.m. and noon.",
        "2026-11-28",
    ),
    "P-2109": CacheEntry(
        "Permit P-2109 (roof) is APPROVED. Pay the issuance fee online to receive "
        "your permit.",
        "2026-11-28",
    ),
}
CORRUPT_TEXT = "Permit update unavailable: <<stream truncated>>"
NOTICES = {
    "cache": "Our assistant is temporarily unavailable. This update was saved on "
    "{cached_on} and may be out of date; check the permit portal before you act on it.",
    "template": "Our assistant is temporarily unavailable, so this is the basic permit "
    "record without the usual explanation. A staff member will review your request "
    "within 1 business day.",
}


def build_prompt(req: Request) -> str:
    """The one prompt every model rung sends."""
    return (
        "You write status updates for PermitPath, a fictional city permit portal.\n"
        "Write at most two plain-language sentences for the applicant.\n"
        f"Include the permit ID {req.permit_id} and the status {req.status} "
        "exactly as written.\n"
        f"Record: type={req.permit_type}; status={req.status}; "
        f"updated={req.updated}; next step={req.next_step}.\n"
        "Reply with the update text only."
    )


def check_reply(req: Request, text: str) -> bool:
    """Is this reply usable? It must name the permit and its status."""
    return (
        bool(text.strip())
        and req.permit_id in text
        and req.status.lower() in text.lower()
        and len(text) <= 800
    )


def template_reply(req: Request) -> str:
    """The core capability: the record itself, with no model involved."""
    return (
        f"Permit {req.permit_id} ({req.permit_type}): status {req.status} as of "
        f"{req.updated}. Next step: {req.next_step}"
    )


# --- Provider errors --------------------------------------------------------


class ProviderError(Exception):
    """A model provider failed. `status` is the HTTP status, if there is one."""

    status: Optional[int] = None
    code = "provider_error"

    def __init__(self, provider: str, message: str = ""):
        super().__init__(f"{provider}: {message or self.code}")
        self.provider = provider


class RateLimited(ProviderError):
    status, code = 429, "rate_limited"


class QuotaExhausted(ProviderError):
    status, code = 429, "quota_exhausted"


class ServiceUnavailable(ProviderError):
    status, code = 503, "service_unavailable"


class CallTimeout(ProviderError):
    code = "timeout"


class AuthFailed(ProviderError):
    status, code = 401, "auth_failed"


class ModelNotFound(ProviderError):
    status, code = 404, "model_not_found"


class BadRequest(ProviderError):
    status, code = 400, "bad_request"


class InvalidOutput(ProviderError):
    code = "invalid_output"


# --- Clock, budget, policy --------------------------------------------------


class SimClock:
    """A virtual clock: sleeping moves time forward without waiting."""

    def __init__(self) -> None:
        self._now = 0.0

    def now(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot sleep a negative time")
        self._now += seconds


class RealClock:
    """The same interface over real time, for use outside the lab."""

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class RetryBudget:
    """Retries shared by a whole batch. A refused retry is counted in `denied`."""

    def __init__(self, total: int):
        self.total, self.spent, self.denied = total, 0, 0

    def try_spend(self) -> bool:
        if self.spent < self.total:
            self.spent += 1
            return True
        self.denied += 1
        return False


@dataclass(frozen=True)
class Policy:
    """Settings of the resilient ladder."""

    max_attempts: int = 4
    base_s: float = 1.0
    cap_s: float = 60.0
    retry_budget: int = 10
    seed: int = 2026


# --- Fault injection --------------------------------------------------------

# code: (exception, seconds per attempt, repeats on its own, what happened)
FAULTS: Dict[str, tuple] = {
    "429": (RateLimited, 0.2, False, "too many requests in this short window"),
    "quota": (QuotaExhausted, 0.2, True, "the account's allowance is used up"),
    "503": (ServiceUnavailable, 0.2, False, "the service is briefly unavailable"),
    "timeout": (CallTimeout, 5.0, False, "no reply before the timeout"),
    "401": (AuthFailed, 0.2, True, "the credential was rejected"),
    "404": (ModelNotFound, 0.2, True, "no model has that name"),
    "400": (BadRequest, 0.2, True, "the request itself is malformed"),
    "unknown": (RuntimeError, 0.2, True, "an error nobody has seen before"),
    "corrupt": (None, 1.0, False, "a reply arrives, but it is garbled"),
}
MODEL_SECONDS = 1.0

# name: (request IDs, fault plan per rung, regions that are down).
# A plan lists one code per attempt; a trailing * repeats it on every attempt.
SCENARIOS: Dict[str, tuple] = {
    "deadline_day": (
        [r.id for r in REQUESTS],
        {
            "model-a": {
                "R02": "429",
                "R03": "429,429",
                "R04": "503*",
                "R05": "401",
                "R06": "quota",
                "R07": "400",
                "R08": "corrupt",
                "R09": "404",
                "R10": "timeout*",
                "R12": "unknown",
            },
            "model-b": {"R06": "timeout", "R09": "503*", "R10": "401"},
        },
        frozenset(),
    ),
    "region_outage": (
        [r.id for r in REQUESTS[:6]],
        {},
        frozenset({"region-1"}),
    ),
}


class FaultyProvider:
    """One model rung: scheduled faults first, otherwise the real model."""

    def __init__(
        self,
        name: str,
        llm: Any,
        plan: Dict[str, str],
        clock: Union[SimClock, RealClock],
        domain: str,
        outage_domains: frozenset = frozenset(),
        cache_calls: Optional[bool] = None,
    ):
        self.name, self.llm, self.plan, self.clock = name, llm, plan, clock
        self.domain, self.outage_domains = domain, outage_domains
        self.cache_calls = cache_calls
        self.calls: Counter = Counter()  # attempts per request ID
        self.real_calls = 0  # attempts that reached llm.generate
        self.rejected = 0  # real replies that failed check_reply
        self.real_errors: List[str] = []  # failures that were not injected
        self.sent: set = set()  # request IDs already sent to the model

    def _fault(self, request_id: str, attempt: int) -> str:
        codes = [c for c in self.plan.get(request_id, "").split(",") if c]
        if attempt < len(codes):
            return codes[attempt].rstrip("*")
        if codes and (codes[-1].endswith("*") or FAULTS[codes[-1]][2]):
            return codes[-1].rstrip("*")
        return ""

    def complete(self, req: Request) -> str:
        """One attempt. Returns the reply text or raises."""
        attempt = self.calls[req.id]
        self.calls[req.id] += 1
        if self.domain in self.outage_domains:
            self.clock.sleep(0.2)
            raise ServiceUnavailable(self.name, f"{self.domain} is down")
        code = self._fault(req.id, attempt)
        if not code:
            self.clock.sleep(MODEL_SECONDS)
            return self._ask_model(req)
        error, seconds = FAULTS[code][:2]
        self.clock.sleep(seconds)
        if error is None:
            return CORRUPT_TEXT
        if error is RuntimeError:
            raise RuntimeError("upstream returned an unrecognized response")
        raise error(self.name, f"injected {code}")

    def _ask_model(self, req: Request) -> str:
        import labkit  # pylint: disable=import-outside-toplevel

        if self.llm is None:
            self.real_errors.append("no model is connected")
            raise ServiceUnavailable(self.name, "no model is connected")
        used = getattr(self.llm, "permit_calls", 0)
        if used >= CALL_CAP:
            self.real_errors.append(f"the lab's limit of {CALL_CAP} calls is used up")
            raise QuotaExhausted(self.name, "lab call limit reached")
        # A second send of the same request means the first one failed. A cached
        # copy would only repeat that reply, so ask the model again.
        cache = False if req.id in self.sent else self.cache_calls
        self.sent.add(req.id)
        self.real_calls += 1
        before = labkit.usage["calls"]  # cache hits don't change this counter
        try:
            text = self.llm.generate(build_prompt(req), cache=cache)
        except Exception as exc:
            self.real_errors.append(f"{type(exc).__name__}: {exc}"[:200])
            if isinstance(exc, labkit.BudgetExceeded):
                raise QuotaExhausted(self.name, "lab call budget reached") from exc
            raise
        finally:
            self.llm.permit_calls = used + int(labkit.usage["calls"] - before)
        if not check_reply(req, text):
            self.rejected += 1
        return text


# --- Runtime, outcomes, and today's policy ----------------------------------


@dataclass
class Runtime:
    """Everything one batch of requests shares."""

    chain: List[FaultyProvider]
    policy: Policy
    clock: Union[SimClock, RealClock]
    rng: random.Random
    budget: RetryBudget
    cache: Dict[str, CacheEntry]


@dataclass
class Outcome:
    """What one applicant got, and how."""

    request_id: str
    text: str
    rung: str
    level: int
    degraded: bool
    notice: str
    escalate: bool
    attempts: int
    retries: int
    elapsed_s: float
    events: List[Dict[str, Any]] = field(default_factory=list)


def make_runtime(
    llm: Any,
    scenario: str = "deadline_day",
    chain: str = "default",
    policy: Optional[Policy] = None,
    cache_calls: Optional[bool] = None,
) -> Runtime:
    """A fresh clock, budget, and random generator over two model rungs.

    chain="default" puts both models in region-1; "diverse" moves model-b to
    region-2.
    """
    if chain not in ("default", "diverse"):
        raise ValueError("chain must be 'default' or 'diverse'")
    _, plans, outage = SCENARIOS[scenario]
    policy = policy or Policy()
    clock = SimClock()
    second = "region-2" if chain == "diverse" else "region-1"
    rungs = [
        FaultyProvider(
            name, llm, plans.get(name, {}), clock, domain, outage, cache_calls
        )
        for name, domain in (("model-a", "region-1"), ("model-b", second))
    ]
    rungs[1].sent = rungs[0].sent
    rng = random.Random(policy.seed)  # nosec B311
    return Runtime(rungs, policy, clock, rng, RetryBudget(policy.retry_budget), CACHE)


def naive_call(req: Request, rt: Runtime) -> Outcome:
    """Today's policy: one model, 5 attempts, 2 s apart, no validation."""
    prov, start = rt.chain[0], rt.clock.now()
    events: List[Dict[str, Any]] = []
    for attempt in range(1, NAIVE_ATTEMPTS + 1):
        try:
            text, rung, level = prov.complete(req), prov.name, 0
            break
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            # retrying every error alike is the anti-pattern, on purpose
            action = "retry" if attempt < NAIVE_ATTEMPTS else "stop"
            events.append(
                {
                    "rung": prov.name,
                    "attempt": attempt,
                    "error": type(exc).__name__,
                    "kind": "retry",
                    "action": action,
                }
            )
            if action == "retry":
                rt.clock.sleep(NAIVE_WAIT_S)
    else:
        text, rung, level = "", "none", -1  # a blank answer with no explanation
    elapsed = rt.clock.now() - start
    return Outcome(
        req.id,
        text,
        rung,
        level,
        degraded=not text,
        notice="",
        escalate=False,
        attempts=attempt,
        retries=attempt - 1,
        elapsed_s=elapsed,
        events=events,
    )


# --- Thundering herd --------------------------------------------------------


def no_jitter(retry_index: int, rng: random.Random) -> float:  # pylint: disable=W0613
    """Exponential backoff with no randomness: 1, 2, 4 s."""
    return min(60.0, 2.0**retry_index)


def fixed_delay(retry_index: int, rng: random.Random) -> float:  # pylint: disable=W0613
    """The same 2 s wait every time."""
    return 2.0


def herd_peak(
    delay_fn: Callable[[int, random.Random], float],
    n_clients: int = 100,
    retries: int = 3,
    bucket_s: float = 0.1,
    seed: int = 7,
) -> int:
    """Clients all fail at t=0. The most retries that land in one time bucket."""
    rng = random.Random(seed)  # nosec B311
    buckets: Counter = Counter()
    for _ in range(n_clients):
        elapsed = 0.0
        for index in range(retries):
            elapsed += delay_fn(index, rng)
            buckets[math.floor(elapsed / bucket_s)] += 1
    return max(buckets.values())
