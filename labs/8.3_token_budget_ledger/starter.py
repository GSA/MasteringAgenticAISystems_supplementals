"""
Chapter 8.3 Lab: Token Cost Ledger (starter)

You run the shared AI assistant platform of Harborview County, a fictional county.
Finance wants each office's model spending priced correctly, forecast before the
month ends, and capped. All prices are from FRC-26, a fictional rate card.
Read lab.md first.

Your job: implement the parts marked TODO below (TODO 1 to TODO 3). Do not change
their names or signatures, because test_lab.py calls them directly.

The provided code is in ledger_tools.py (helpers, drill-down, meter) and
econ_data.py (rate card, budgets, traffic). Money is always `Decimal`: a float
amount is refused.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
shows which TODOs are still open.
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
    """Dollars for one call, split by token kind. Exact Decimals, not rounded.

    `usage` has input_tokens (EVERY prompt token, cached or not), output_tokens,
    and optionally cache_read_tokens and cache_write_tokens (default 0). Prices
    in `rates` are dollars per 1,000,000 tokens.

    Return {"input_usd", "cache_read_usd", "cache_write_usd", "output_usd",
    "total_usd"}, where input_usd covers only the UNCACHED prompt tokens.

    Raise ValueError for an unknown model, a count that is missing, negative or
    not a whole number, or cache reads plus writes above input_tokens.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: the prefix cache and its break-even point
# ---------------------------------------------------------------------------


def simulate_prefix_cache(
    requests: Sequence[Mapping[str, Any]],
    ttl_s: float,
    min_prefix_tokens: int = MIN_PREFIX,
) -> list[str]:
    """ "hit", "write", or "none" for each request, in time order.

    Each request has t (seconds), prefix_key, and prefix_tokens; the list is
    already sorted by t. A prefix shorter than min_prefix_tokens is "none". A
    "hit" needs the same key to have been used at most ttl_s seconds ago. Every
    other cacheable request is a "write". Hits and writes both restart the TTL.
    """
    raise NotImplementedError("TODO 2")


def break_even_hit_rate(model: str, rates: Rates = RATE_CARD) -> float:
    """The hit rate above which caching costs less than not caching.

    Every cacheable miss pays the write price. Return 0.0 when a write costs no
    more than ordinary input. Otherwise raise ValueError if a cached read is not
    cheaper than ordinary input (no hit rate could pay for the writes).
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: the budget guard
# ---------------------------------------------------------------------------


class BudgetGuard(ledger_tools.GuardBase):
    """Per-tenant spend, alerts, forecast, and a cap.

    GuardBase (provided) gives you self.budgets, self.spent (Decimals),
    self.fired (a set of alert names per tenant), self.alert_levels (ascending
    Decimals), self.days_in_month, self.check_tenant(), and self.elapsed_days().
    """

    def record(self, tenant: str, usd: Decimal) -> list[str]:
        """Add spend; return the alerts that fire now, each once per tenant.

        Order: thresholds from low to high ("threshold:50" when spend reaches
        half the budget, and so on), then "forecast" when the forecast is above
        the budget. ValueError for an unknown tenant or a bad amount (see
        money()), and then nothing is added.
        """
        raise NotImplementedError("TODO 3")

    def burn_rate(self, tenant: str) -> Decimal:
        """Dollars per day so far, never dividing by less than one day."""
        raise NotImplementedError("TODO 3")

    def forecast(self, tenant: str) -> Decimal:
        """Month-end spend if the burn rate holds."""
        raise NotImplementedError("TODO 3")

    def allow(self, tenant: str, est_usd: Decimal) -> bool:
        """May a call with this estimated cost start? Spending the exact budget is
        allowed. ValueError for an unknown tenant or a bad estimate.
        """
        raise NotImplementedError("TODO 3")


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
