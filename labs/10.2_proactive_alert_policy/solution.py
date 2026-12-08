"""
Chapter 10.2 Lab: reference solution.

    python3 solution.py     # walkthrough and the policy comparison table
"""

from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional

# Some names are only re-exported, for the notebook and the tests.
from casefeed import (  # noqa: F401  # pylint: disable=unused-import
    ALARM_WORDS,
    CRITICAL_REPEAT_MIN,
    MAX_CHARS,
    MAX_INTERRUPTS_PER_DAY,
    MESSAGE_ALERTS,
    RANK,
    REASON_CUES,
    USERS,
    ConsentError,
    Context,
    Decision,
    DeduperBase,
    T,
    alert_facts,
    calibrate_r1,
    compare,
    compose,
    detect,
    digest_all,
    draft_and_repair,
    events,
    feed_summary,
    interrupt_load,
    known_urgency,
    label,
    push_all,
    rank_of,
    replay,
    route_unknown,
    run_main,
    send_alert,
    show,
)


class Deduper(DeduperBase):
    """Fold repeats per (user, topic), but let escalations through."""

    def admit(self, c: Dict[str, Any]) -> bool:
        """True to pass `c` on to the policy, False if it is a repeat."""
        key = self.key(c)
        prev = self.last.get(key)
        if (
            prev is None
            or c["t"] - prev["t"] >= self.window_for(c, prev)
            or rank_of(c) > rank_of(prev)
        ):
            self.last[key] = c
            return True
        return False


def decide(c: Dict[str, Any], user: Dict[str, Any], now: int, ctx: Context) -> Decision:
    """The ordered rule list: the first rule that matches wins."""
    if not known_urgency(c):
        return route_unknown(c, user, now, ctx)
    if c["expires"] <= now:
        return Decision("SUPPRESS", "stale")
    if c["rule"] in user["opt_out"] and not c["mandatory"]:
        return Decision("SUPPRESS", "opted_out")
    if c["urgency"] == "critical":
        return Decision("INTERRUPT", "critical")
    if ctx.viewed_recently(c["user"], c["case"], now):
        return Decision("SUPPRESS", "engaged")
    if not ctx.on_shift(c["user"], now):
        return Decision("DIGEST", "quiet_hours")
    if c["urgency"] in ("low", "normal") and c["expires"] > ctx.next_digest(now):
        return Decision("DIGEST", "batched")
    if "calendar" in user["scopes"]:
        end = ctx.busy_until(c["user"], now)
        if end is not None:
            return Decision("DEFER", "busy", end)
    if ctx.interrupts_today(c["user"], now) >= MAX_INTERRUPTS_PER_DAY:
        return Decision("DIGEST", "budget")
    return Decision("INTERRUPT", "ok")


def _ratio(part: int, whole: int) -> Optional[float]:
    """Provided: part / whole to 3 places, or None when there is nothing."""
    return round(part / whole, 3) if whole else None


def score(  # pylint: disable=dangerous-default-value  # USERS is only read
    log: List[Dict[str, Any]],
    truth: Dict[str, Dict[str, Any]],
    users: Dict[str, Dict[str, Any]] = USERS,
    n_users: int = 4,
    n_days: int = 5,
) -> Dict[str, Any]:
    """Load, precision, recall, acceptance, ignore rates, consent violations."""
    result = interrupt_load(log, n_users, n_days)
    interrupts = [e for e in log if e["action"] == "INTERRUPT"]
    delivered = [e for e in log if e["action"] in ("INTERRUPT", "DIGEST")]
    want = {i for i, v in truth.items() if v["actionable"] and v["consented"]}
    got = {e["issue"] for e in delivered}
    result["precision"] = _ratio(sum(e["useful"] for e in interrupts), len(interrupts))
    result["recall"] = _ratio(len(want & got), len(want))
    result["acceptance"] = _ratio(
        sum(e["response"] == "acted" for e in delivered), len(delivered)
    )
    ignore_rate = {}
    for rule in sorted({e["rule"] for e in delivered}):
        mine = [e for e in delivered if e["rule"] == rule]
        ignore_rate[rule] = _ratio(
            sum(e["response"] == "ignored" for e in mine), len(mine)
        )
    result["ignore_rate"] = ignore_rate
    result["consent_violations"] = sum(
        1
        for e in delivered
        if not e["mandatory"] and e["rule"] in users[e["user"]]["opt_out"]
    )
    return result


def _normalize(text: str) -> str:
    """Provided: lowercase, with every run of whitespace turned into one space."""
    return " ".join(text.lower().split())


def check_message(text: str, alert: Dict[str, Any]) -> List[str]:
    """Problems with a drafted message, in a fixed order. [] means it passes."""
    if not text or not text.strip():
        return ["empty"]
    errors = []
    if len(text) > MAX_CHARS:
        errors.append(f"length: {len(text)} > {MAX_CHARS}")
    plain = _normalize(text)
    for token in alert["must_include"]:
        if _normalize(token) not in plain:
            errors.append(f"missing: {token}")
    # Whole words only: "due today" and "sincerely" do not state a reason.
    if not any(re.search(rf"\b{cue}\b", plain) for cue in REASON_CUES):
        errors.append("no_reason")
    if alert["urgency"] != "critical":
        for word in ALARM_WORDS:
            if re.search(rf"\b{word}\b", plain):
                errors.append(f"alarm: {word}")
    bracket = re.search(r"[\[\]{}<>]", text)
    if bracket:
        errors.append(f"placeholder: {bracket.group(0)}")
    return errors


def main() -> None:
    run_main(sys.modules[__name__])


if __name__ == "__main__":
    main()
