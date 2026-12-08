"""
Chapter 8.3 Lab: Token Cost Ledger (reference solution)

You run the shared AI assistant platform of Harborview County, a fictional county.
This file prices model calls with prompt caching, simulates a provider's prefix
cache, and guards each office's monthly budget. All prices are from FRC-26, a
fictional rate card.

Provided code is in ledger_tools.py and econ_data.py. Money is always `Decimal`.
Run `python3 solution.py` for the walk-through.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

import ledger_tools
from econ_data import (
    BUDGETS,
    LIVE_PROMPTS,
    LOG,
    MIN_PREFIX,
    RATE_CARD,
    TEXTS,
    TTL_S,
    load_counts,
    make_log,
    make_trace,
)
from ledger_tools import (
    PER_MILLION,
    BudgetBlocked,
    compound,
    drill_down,
    estimate_table,
    estimate_tokens,
    lever_savings,
    money,
    print_asymmetry,
    print_drill_down,
    print_estimate_table,
    print_ledger,
    quick_cost,
    rate_for,
    recount,
    rollup,
    show_usd,
    token_count,
)

Rates = Mapping[str, Mapping[str, Decimal]]

__all__ = [
    # your work
    "price_usage",
    "simulate_prefix_cache",
    "break_even_hit_rate",
    "BudgetGuard",
    # provided, wired to your work (bottom of this file)
    "MeteredLLM",
    "cache_report",
    "replay_month",
    "show_cache_reports",
    "show_replay",
    "demo_live",
    "report",
    "main",
    # provided in ledger_tools.py and econ_data.py
    "BUDGETS",
    "LIVE_PROMPTS",
    "LOG",
    "MIN_PREFIX",
    "PER_MILLION",
    "RATE_CARD",
    "TEXTS",
    "TTL_S",
    "BudgetBlocked",
    "compound",
    "drill_down",
    "estimate_table",
    "estimate_tokens",
    "lever_savings",
    "load_counts",
    "make_log",
    "make_trace",
    "money",
    "print_asymmetry",
    "print_drill_down",
    "print_estimate_table",
    "print_ledger",
    "quick_cost",
    "rate_for",
    "recount",
    "rollup",
    "show_usd",
    "token_count",
]


# ---------------------------------------------------------------------------
# TODO 1: price one call
# ---------------------------------------------------------------------------


def price_usage(
    usage: Mapping[str, Any], model: str, rates: Rates = RATE_CARD
) -> dict[str, Decimal]:
    """Dollars for one call, split by token kind. Exact Decimals, not rounded."""
    card = rate_for(model, rates)
    prompt = token_count(usage, "input_tokens")  # every prompt token
    read = token_count(usage, "cache_read_tokens", 0)
    write = token_count(usage, "cache_write_tokens", 0)
    output = token_count(usage, "output_tokens")
    if read + write > prompt:
        raise ValueError("cache reads plus writes exceed input_tokens")
    parts = {
        "input_usd": (prompt - read - write) * card["input"] / PER_MILLION,
        "cache_read_usd": read * card["cache_read"] / PER_MILLION,
        "cache_write_usd": write * card["cache_write"] / PER_MILLION,
        "output_usd": output * card["output"] / PER_MILLION,
    }
    parts["total_usd"] = sum(parts.values(), Decimal(0))
    return parts


# ---------------------------------------------------------------------------
# TODO 2: the prefix cache and its break-even point
# ---------------------------------------------------------------------------


def simulate_prefix_cache(
    requests: Sequence[Mapping[str, Any]],
    ttl_s: float,
    min_prefix_tokens: int = MIN_PREFIX,
) -> list[str]:
    """ "hit", "write", or "none" for each request, in time order."""
    last_used: dict[str, float] = {}
    statuses = []
    for request in requests:
        if request["prefix_tokens"] < min_prefix_tokens:
            statuses.append("none")
            continue
        key, now = request["prefix_key"], request["t"]
        hit = key in last_used and now - last_used[key] <= ttl_s
        statuses.append("hit" if hit else "write")
        last_used[key] = now  # every use restarts the TTL
    return statuses


def break_even_hit_rate(model: str, rates: Rates = RATE_CARD) -> float:
    """The hit rate above which caching costs less than not caching."""
    card = rate_for(model, rates)
    plain, read, write = card["input"], card["cache_read"], card["cache_write"]
    if write <= plain:
        return 0.0
    if read >= plain:
        raise ValueError("cached reads are not cheaper: caching can never pay")
    return float((write - plain) / (write - read))


# ---------------------------------------------------------------------------
# TODO 3: the budget guard
# ---------------------------------------------------------------------------


class BudgetGuard(ledger_tools.GuardBase):
    """Per-tenant spend, alerts, forecast, and a cap. See GuardBase for state."""

    def record(self, tenant: str, usd: Decimal) -> list[str]:
        """Add spend; return the alerts that fire now (each once per tenant)."""
        self.check_tenant(tenant)
        self.spent[tenant] += money(usd)
        budget, fired = self.budgets[tenant], self.fired[tenant]
        new = []
        for level in self.alert_levels:
            tag = f"threshold:{round(level * 100)}"
            if self.spent[tenant] >= level * budget and tag not in fired:
                fired.add(tag)
                new.append(tag)
        if "forecast" not in fired and self.forecast(tenant) > budget:
            fired.add("forecast")
            new.append("forecast")
        return new

    def burn_rate(self, tenant: str) -> Decimal:
        """Dollars per day so far, never dividing by less than one day."""
        self.check_tenant(tenant)
        return self.spent[tenant] / max(self.elapsed_days(), Decimal(1))

    def forecast(self, tenant: str) -> Decimal:
        """Month-end spend if the burn rate holds."""
        return self.burn_rate(tenant) * self.days_in_month

    def allow(self, tenant: str, est_usd: Decimal) -> bool:
        """May a call with this estimated cost start?"""
        self.check_tenant(tenant)
        total = self.spent[tenant] + money(est_usd, "est_usd")
        return total <= self.budgets[tenant]


# ---------------------------------------------------------------------------
# Provided: the same in starter.py and solution.py
# ---------------------------------------------------------------------------


class MeteredLLM(ledger_tools.MeteredBase):
    """The meter from ledger_tools, pricing with your price_usage."""

    def price(self, usage: Mapping[str, Any], model: str) -> Mapping[str, Decimal]:
        return price_usage(usage, model)


def cache_report(
    trace: Sequence[Mapping[str, Any]],
    statuses: Sequence[str],
    model: str = "fict-large",
) -> dict[str, Any]:
    """Cost of a trace with these cache statuses, against no caching."""
    return ledger_tools.cache_report(trace, statuses, model, price_usage)


def replay_month(
    rows: Sequence[Mapping[str, Any]], guard: Any, clock_box: list[float]
) -> list[tuple[int, str, str, str]]:
    """Feed the log to a guard; return (day, tenant, alert, request_id)."""
    return ledger_tools.replay_month(rows, guard, clock_box, price_usage)


def show_cache_reports() -> None:
    """The three traffic patterns, priced with and without caching."""
    ledger_tools.show_cache_reports(sys.modules[__name__])


def show_replay() -> list[tuple[int, str, str, str]]:
    """The 14-day alert timeline."""
    return ledger_tools.show_replay(sys.modules[__name__])


def demo_live(llm: Any) -> list[dict[str, Any]]:
    """Meter real calls until the sandbox budget blocks one."""
    return ledger_tools.demo_live(llm, sys.modules[__name__])


def report() -> None:
    """The analyst summary (no model calls)."""
    ledger_tools.report(sys.modules[__name__])


def main() -> None:
    """Walk through the lab from the command line."""
    ledger_tools.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
