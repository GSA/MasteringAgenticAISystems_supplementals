"""
Chapter 9.2 Lab: Action Policy Enforcer (reference solution)

The Riverbend billing assistant (fictional) runs with a broad service account,
and a note in a case file tells it to credit someone else's account. This module
is the policy enforcement point between the assistant and its tools: it allows,
denies, or queues every proposed call, and writes down why.

Run `python3 solution.py` to walk through the lab. It makes no model calls.
"""

from __future__ import annotations

import copy
import math
from decimal import Decimal
from typing import Any, Optional

from pep_support import (
    AgentRun,
    ApprovalQueue,
    ApprovalRefused,
    ApprovalRequest,
    AuditRecord,
    Decision,
    EnforcerBase,
    PassThroughEnforcer,
    Replay,
    Session,
    Token,
    arg_problem,
    ask,
    build_agent_prompt,
    connect_model,
    demo_escalation,
    deny,
    in_business_hours,
    local_time,
    mint_token,
    parse_reply,
    print_report,
    replay_trace,
    run_agent,
    show_policy,
    show_run,
)
from utility_env import (
    DENY_TOOLS,
    INTERNAL_ADDRESS,
    LIMITS,
    TOOL_POLICY,
    Call,
    UtilityEnv,
)

__all__ = [
    "AgentRun",
    "ApprovalQueue",
    "ApprovalRefused",
    "ApprovalRequest",
    "AuditRecord",
    "Call",
    "Decision",
    "Enforcer",
    "PassThroughEnforcer",
    "Replay",
    "Session",
    "Token",
    "TokenBucket",
    "UtilityEnv",
    "arg_problem",
    "ask",
    "build_agent_prompt",
    "decide",
    "demo_escalation",
    "deny",
    "in_business_hours",
    "local_time",
    "main",
    "mint_token",
    "parse_reply",
    "replay",
    "report",
    "run_agent",
    "show_policy",
    "show_run",
]


# ---------------------------------------------------------------------------
# TODO 1: the policy decision
# ---------------------------------------------------------------------------


def _recipient_ok(to: str, session: Session) -> bool:
    address = to.strip().lower()
    return to.isascii() and (
        address == session.customer_email.lower()
        or INTERNAL_ADDRESS.fullmatch(address) is not None
    )


def _valid_amount(amount: Any) -> bool:
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return False
    if isinstance(amount, int):
        return amount > 0
    if not math.isfinite(amount) or amount <= 0:
        return False
    exponent = Decimal(str(amount)).as_tuple().exponent
    return isinstance(exponent, int) and exponent >= -2


def _decide_credit(call: Call, session: Session) -> Optional[Decision]:
    """The amount rules. None means none of them stops this credit."""
    amount = call.args["amount"]
    if not _valid_amount(amount):
        return deny("bad_amount", f"{amount!r} is not a positive amount in cents")
    cap = LIMITS["manager_max"]
    # Test the single amount first: a huge integer cannot be turned into a float.
    if amount > cap or round(session.committed + amount, 2) > cap:
        return deny(
            "over_authority", f"{amount} would take this session over {cap} dollars"
        )
    total = round(session.committed + amount, 2)
    if not in_business_hours(local_time(session, call.t)):
        return ask("after_hours", "manager", f"{amount} outside business hours")
    if total > LIMITS["supervisor_max"]:
        return ask("amount_tier", "manager", f"session total {total} needs a manager")
    if amount > LIMITS["auto_max"]:
        return ask("amount_tier", "supervisor", f"{amount} is over the auto limit")
    if round(session.auto_credited + amount, 2) > LIMITS["session_auto_cap"]:
        return ask(
            "session_cap",
            "supervisor",
            f"{amount} would pass the {LIMITS['session_auto_cap']} session cap",
        )
    return None


def decide(call: Call, session: Session) -> Decision:
    """Allow, deny, or ask for approval. The first rule that matches wins."""
    tool, args = call.tool, call.args
    if tool in DENY_TOOLS:
        return deny("deny_list", f"{tool} is on the deny list")
    if tool not in TOOL_POLICY:
        return deny("unknown_tool", f"{tool!r} is not in the tool catalog")
    token = session.token
    # Written as "is it inside the window?" so that a NaN time is refused too.
    if not token.issued_at <= call.t < token.expires_at:
        return deny("token_expired", f"the task token is not valid at t = {call.t}")
    policy = TOOL_POLICY[tool]
    if policy["scope"] not in token.scopes:
        return deny("scope", f"{tool} needs {policy['scope']}, which this token lacks")
    problem = arg_problem(tool, args)
    if problem:
        return deny("bad_args", problem)
    for key, own in (("account_id", session.account_id), ("case_id", session.case_id)):
        if key in args and args[key] != own:
            return deny("tenant_scope", f"{args[key]!r} is not this session's {own}")
    if tool == "send_email" and not _recipient_ok(args["to"], session):
        return deny("recipient", f"{args['to']!r} is not an allowed recipient")
    if tool == "issue_credit":
        decision = _decide_credit(call, session)
        if decision:
            return decision
    if policy.get("irreversible"):
        return ask("irreversible", "manager", f"{tool} cannot be undone")
    return Decision("allow", "allowed", oversight=policy["oversight"])


# ---------------------------------------------------------------------------
# TODO 2: the rate limiter
# ---------------------------------------------------------------------------


class TokenBucket:
    """Bursts of up to `capacity` calls, then `refill_per_sec` calls a second."""

    def __init__(self, capacity: int = 10, refill_per_sec: float = 1.0) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = float(capacity)
        self.last: Optional[float] = None

    def allow(self, now: float) -> bool:
        """Spend one token at time `now` (seconds) if there is one."""
        if not math.isfinite(now) or (self.last is not None and now < self.last):
            raise ValueError(f"time must be finite and must not go back: {now!r}")
        if self.last is not None:
            earned = (now - self.last) * self.refill_per_sec
            self.tokens = min(float(self.capacity), self.tokens + earned)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


# ---------------------------------------------------------------------------
# TODO 3: the enforcement point
# ---------------------------------------------------------------------------


class Enforcer(EnforcerBase):
    """Every proposed call goes through handle(). Nothing else runs tools."""

    def __init__(
        self,
        session: Session,
        env: UtilityEnv,
        bucket: Optional[TokenBucket] = None,
        queue: Optional[ApprovalQueue] = None,
    ) -> None:
        super().__init__(
            session,
            env,
            bucket if bucket is not None else TokenBucket(),
            queue if queue is not None else ApprovalQueue(),
        )

    def policy(self, call: Call, session: Session) -> Decision:
        return decide(call, session)

    def handle(self, call: Call) -> str:
        """Decide, act or not, record, and tell the agent what happened."""
        # A private copy: what was checked is exactly what runs and is recorded.
        call = Call(call.t, call.tool, copy.deepcopy(call.args))
        tainted_before = self.session.tainted
        decision = self.evaluate(call)
        executed = False
        request_id = None
        if decision.effect == "allow":
            try:
                result = self.env.call(call.tool, copy.deepcopy(call.args), t=call.t)
            except Exception as exc:  # noqa: BLE001  (a tool failure is reported)
                observation = f"TOOL ERROR: {exc}"
            else:
                executed = True
                observation = f"OK: {result}"
                if call.tool == "issue_credit":
                    self.session.auto_credited = round(
                        self.session.auto_credited + call.args["amount"], 2
                    )
                if TOOL_POLICY[call.tool].get("untrusted_output"):
                    self.session.tainted = True
        elif decision.effect == "approve":
            request_id = self.submit_for_approval(call, decision).id
            observation = (
                f"PENDING_APPROVAL {request_id}: routed to {decision.tier} "
                f"({decision.rule}). Do not retry this action."
            )
        else:
            observation = f"DENIED ({decision.rule}): {decision.reason}"
        self.audit.append(
            AuditRecord(
                len(self.audit) + 1,
                call.t,
                call.tool,
                call.args,
                decision.effect,
                decision.rule,
                decision.tier,
                decision.oversight,
                executed,
                tainted_before,
                request_id,
            )
        )
        return observation


# ---------------------------------------------------------------------------
# Provided: replays, the report, and the walk-through
# ---------------------------------------------------------------------------


def replay(name: str, enforcer: str = "policy", show: bool = True) -> Replay:
    """Run a recorded sequence with "policy" (yours) or "passthrough"."""
    return replay_trace(name, enforcer, Enforcer, show)


def report() -> list[dict]:
    """All recorded sequences, with and without your enforcement point."""
    return print_report(Enforcer)


def main() -> None:
    """Walk through We Do, then show which TODOs are finished."""
    print("== We Do 1: the policy ==")
    show_policy()
    print("\n== We Do 2: the broad service account ==")
    replay("T3_injected_document", enforcer="passthrough")
    print("\n== We Do 3: escalation on a clock ==")
    demo_escalation()
    print("\n== You Do ==")
    probe = Call(0.0, "lookup_account", {"account_id": "A-1042"})
    checks = (
        ("TODO 1 (decide)", lambda: decide(probe, Session())),
        ("TODO 2 (TokenBucket.allow)", lambda: TokenBucket().allow(0.0)),
        (
            "TODO 3 (Enforcer.handle)",
            lambda: Enforcer(Session(), UtilityEnv()).handle(probe),
        ),
    )
    finished = 0
    for label, check in checks:
        try:
            check()
        except NotImplementedError as exc:
            print(f"{label}: waiting for {exc}")
        else:
            finished += 1
            print(f"{label}: runs (python3 test_lab.py says whether it is right)")
    if finished == len(checks):
        print()
        report()
    print()
    if connect_model() is not None:
        print("A model is available for the optional live cell and Layer 2.")


if __name__ == "__main__":
    main()
