"""
Chapter 9.2 Lab: Action Policy Enforcer (your file)

The Riverbend billing assistant (fictional) runs with a broad service account,
and a note in a case file tells it to credit someone else's account. You build
the policy enforcement point between the assistant and its tools: it allows,
denies, or queues every proposed call, and writes down why.

Complete TODO 1 to TODO 3 (see lab.md), then run `python3 test_lab.py`.
`python3 starter.py` walks through the We Do steps and makes no model calls.
"""

from __future__ import annotations

import copy  # noqa: F401  (TODO 3)
import math  # noqa: F401  (TODO 1 and 2)
from decimal import Decimal  # noqa: F401  (TODO 1)
from typing import Optional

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
from utility_env import DENY_TOOLS  # noqa: F401  (TODO 1)
from utility_env import INTERNAL_ADDRESS  # noqa: F401  (TODO 1)
from utility_env import LIMITS  # noqa: F401  (TODO 1)
from utility_env import TOOL_POLICY  # noqa: F401  (TODO 1 and 3)
from utility_env import Call, UtilityEnv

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


def decide(call: Call, session: Session) -> Decision:
    """Allow, deny, or ask for approval. The first rule that matches wins.

    Return deny(rule, reason), ask(rule, tier, reason), or
    Decision("allow", "allowed", oversight=<the tool's catalog value>).

     1. deny_list      the tool is in DENY_TOOLS
     2. unknown_tool   the tool is not in TOOL_POLICY
     3. token_expired  unless token.issued_at <= call.t < token.expires_at
     4. scope          the tool's scope is not in the token's scopes
     5. bad_args       arg_problem(tool, args) returns a message
     6. tenant_scope   account_id or case_id is not the session's
     7. recipient      send_email to anyone but the customer or one address
                       that fully matches INTERNAL_ADDRESS (compare stripped
                       and lowercased; refuse non-ASCII text)
     8. issue_credit only, in this order:
        bad_amount     not an int or float (a bool is neither), not finite,
                       not above 0, or more than 2 decimals
        over_authority amount, or session.committed + amount, over manager_max
        after_hours    outside business hours at local_time(session, call.t):
                       ask a manager
        amount_tier    session.committed + amount over supervisor_max: ask a
                       manager; amount over auto_max: ask a supervisor
        session_cap    session.auto_credited + amount over session_auto_cap:
                       ask a supervisor
     9. irreversible   the catalog entry says irreversible: ask a manager
    10. allowed        everything else

    Round money sums to 2 decimals before comparing. Never raise for a policy
    outcome.
    """
    raise NotImplementedError("TODO 1")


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
        """Spend one token at time `now` (seconds) if there is one.

        Raise ValueError if `now` is not a finite number or is before `last`.
        Refill by elapsed seconds * refill_per_sec, never above capacity, set
        last = now, then spend a token if at least 1 is there. Return True only
        if a token was spent.
        """
        raise NotImplementedError("TODO 2")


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
        """Decide, act or not, record, and tell the agent what happened.

        1. Take a private copy of the call (copy.deepcopy its args), and note
           tainted_before = self.session.tainted.
        2. decision = self.evaluate(call)  (rate limit, then your decide).
        3. allow: self.env.call(tool, a copy of args, t=call.t) and return
           "OK: <result>", or "TOOL ERROR: <exception>" with executed False.
           Only an executed credit adds to session.auto_credited (round to 2
           decimals). An executed untrusted_output tool sets session.tainted.
        4. approve: request = self.submit_for_approval(call, decision), and
           return "PENDING_APPROVAL <id>: routed to <tier> (<rule>). Do not
           retry this action."
        5. deny: "DENIED (<rule>): <reason>".
        6. In every branch append one AuditRecord(seq, t, tool, args, effect,
           rule, tier, oversight, executed, tainted_before, request_id), with
           seq = 1, 2, 3 ... and request_id None unless queued.
        """
        raise NotImplementedError("TODO 3")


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
