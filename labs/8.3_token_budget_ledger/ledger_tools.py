"""
Provided code for lab 8.3. Read it; you do not need to edit it.

starter.py and solution.py both import from here, so the code around your TODOs is
the same in both.

Money rule: every amount is a `Decimal`. A whole number of tokens times a
two-decimal price per million tokens is exact, so nothing is rounded while pricing
or adding. Only printing rounds (half up, six decimal places unless shown
otherwise). Burn rate and forecast divide, so they use Decimal's 28-digit context.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Optional, TypeGuard

import econ_data as data

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

PER_MILLION = Decimal(1_000_000)
RATE_KINDS = ("input", "cache_read", "cache_write", "output")
EST_OUTPUT_TOKENS = 150  # what the meter assumes a reply costs, before the call
PROBE = "Reply with OK."


class BudgetBlocked(Exception):
    """The guard refused a call before it reached the model."""


# ---------------------------------------------------------------------------
# Validation: anything that cannot be priced is an error, never free
# ---------------------------------------------------------------------------


def _is_count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def token_count(
    record: Mapping[str, Any], key: str, default: Optional[int] = None
) -> int:
    """record[key] as a whole number of tokens >= 0, or ValueError.

    With no default the key is required: a missing count is not a zero count.
    """
    value = record.get(key, default)
    if not _is_count(value):
        raise ValueError(f"{key} must be a whole number >= 0, got {value!r}")
    return int(value)


def rate_for(
    model: Any, rates: Mapping[str, Mapping[str, Decimal]]
) -> Mapping[str, Decimal]:
    """The four prices of a model. An unknown or incomplete entry is an error."""
    card = rates.get(model)
    if card is None:
        raise ValueError(f"no price for model {model!r}")
    for kind in RATE_KINDS:
        price = card.get(kind)
        if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
            raise ValueError(f"{model}: {kind} price must be a Decimal above 0")
    return card


def money(value: Any, name: str = "usd") -> Decimal:
    """A finite amount >= 0 as a Decimal. Floats are refused."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise ValueError(f"{name} must be a Decimal or int, got {value!r}")
    amount = Decimal(value)
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return amount


def show_usd(amount: Decimal, places: int = 6) -> str:
    """For printing only: dollars rounded half up."""
    step = Decimal(1).scaleb(-places)
    return f"${amount.quantize(step, rounding=ROUND_HALF_UP)}"


def estimate_tokens(text: str) -> int:
    """The rule of thumb: ceil(characters / 4). An estimate, not a count."""
    return math.ceil(len(text) / 4)


# ---------------------------------------------------------------------------
# We Do 1: asymmetry, the production paradox, and compounding
# ---------------------------------------------------------------------------


def quick_cost(
    row: Mapping[str, Any],
    rates: Mapping[str, Mapping[str, Decimal]] = data.RATE_CARD,
) -> Decimal:
    """The chapter's Tier 1 formula: input and output tokens only (no cache)."""
    card = rate_for(row.get("model"), rates)
    if token_count(row, "cache_read_tokens", 0) or token_count(
        row, "cache_write_tokens", 0
    ):
        raise ValueError("quick_cost cannot price cache tokens; use price_usage")
    return (
        token_count(row, "input_tokens") * card["input"]
        + token_count(row, "output_tokens") * card["output"]
    ) / PER_MILLION


def compound(cuts: Sequence[Decimal]) -> Decimal:
    """Total reduction from independent cuts applied one after another."""
    left = Decimal(1)
    for cut in cuts:
        if not 0 <= cut <= 1:
            raise ValueError(f"a cut must be between 0 and 1, got {cut}")
        left *= 1 - cut
    return 1 - left


def lever_savings(
    input_usd: Decimal, output_usd: Decimal, cut: Decimal
) -> tuple[Decimal, Decimal]:
    """Dollars saved by the same percentage cut on input or on output."""
    return input_usd * cut, output_usd * cut


def print_asymmetry() -> None:
    """The chapter's arithmetic, redone on the fictional rate card FRC-26."""

    def cost(input_tokens: int, output_tokens: int) -> Decimal:
        row = {
            "model": "fict-large",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        return quick_cost(row)

    base = cost(67, 267)
    print("A short question and a long answer (67 tokens in, 267 out)")
    print(f"  cost per request: ${base}")
    print(f"  output share of the cost: {(base - cost(67, 0)) / base:.1%}")
    print(f"  cut output 20% (267 -> 214): saves {(base - cost(67, 214)) / base:.2%}")
    print(f"  cut input 20% (67 -> 54):    saves {(base - cost(54, 267)) / base:.2%}")
    heavy = cost(12180, 420)
    print("A heavy static prompt (12,180 tokens in, 420 out)")
    print(f"  input share of the cost: {cost(12180, 0) / heavy:.1%}")
    saved_in, saved_out = lever_savings(
        Decimal(10000), Decimal(2000), Decimal(30) / 100
    )
    print("A $12,000 month: $10,000 input and $2,000 output")
    print(f"  a 30% input cut saves ${saved_in:,.0f}")
    print(f"  a 30% output cut saves ${saved_out:,.0f}")
    cuts = [Decimal(percent) / 100 for percent in (20, 15, 10, 5)]
    print("Four cuts of 20%, 15%, 10% and 5%, one after another")
    print(f"  total reduction: {compound(cuts):.2%} (adding them would say 50%)")


# ---------------------------------------------------------------------------
# We Do 2: is len/4 a token count?
# ---------------------------------------------------------------------------


def estimate_table(counts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compare ceil(chars / 4) with the recorded token count of each text."""
    rows = []
    for item in counts["items"]:
        est = math.ceil(item["chars"] / 4)
        rows.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "chars": item["chars"],
                "est": est,
                "counted": item["counted_tokens"],
                "ratio": round(item["counted_tokens"] / est, 2),
            }
        )
    return rows


def print_estimate_table(counts: Mapping[str, Any]) -> None:
    """The estimate table, with where and when the counts came from."""
    print(f"Counts recorded {counts['recorded']} with {counts['model']}")
    print(f"source: {counts['backend']}")
    print(f"{'id':<4}{'kind':<15}{'chars':>6}{'est':>6}{'counted':>9}{'ratio':>7}")
    for row in estimate_table(counts):
        print(
            f"{row['id']:<4}{row['kind']:<15}{row['chars']:>6}{row['est']:>6}"
            f"{row['counted']:>9}{row['ratio']:>7.2f}"
        )
    print("ratio = counted / est. Above 1.00, the estimate is too LOW.")


def _reported_input(usage: Any) -> Optional[int]:
    """The provider's input token count, or None if it did not report one."""
    if not isinstance(usage, Mapping) or usage.get("estimated") is not False:
        return None
    count = usage.get("prompt_tokens")
    return count if _is_count(count) and count > 0 else None


def recount(
    llm: Any, texts: Sequence[Mapping[str, str]] = data.TEXTS
) -> Optional[dict[str, Any]]:
    """Count TEXTS on the live backend, if it reports usage (1 + len(texts) calls).

    The first call is a probe and the baseline: when the backend reports no usage,
    this stops right there and returns None.
    """
    if llm is None:
        print("SKIP: no model backend; showing the build-time recording only")
        return None
    backend = llm.info["backend"]
    skip = f"SKIP: {backend} reports no usage; showing build-time recording"
    llm.generate(PROBE, cache=False)
    baseline = _reported_input(getattr(llm, "last_usage", None))
    if baseline is None:
        print(skip)
        return None
    items = []
    for item in texts:
        llm.generate(f"{item['text']}\n\n{PROBE}", cache=False)
        total = _reported_input(llm.last_usage)
        if total is None:
            print(skip)
            return None
        if total <= baseline:
            print(
                f"SKIP: {backend} reported {total} tokens for {item['id']}, not above "
                f"the {baseline} of the probe; showing build-time recording"
            )
            return None
        items.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "chars": len(item["text"]),
                "counted_tokens": total - baseline,
            }
        )
    return {
        "backend": backend,
        "model": llm.info["model"],
        "recorded": date.today().isoformat(),
        "baseline_prompt_tokens": baseline,
        "items": items,
    }


# ---------------------------------------------------------------------------
# We Do 3: three-tier drill-down
# ---------------------------------------------------------------------------


def rollup(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    price_fn: Callable[[Mapping[str, Any]], Decimal],
) -> dict[Any, Decimal]:
    """Total cost per distinct value of `key` (day, feature, tenant, ...)."""
    totals: dict[Any, Decimal] = {}
    for row in rows:
        totals[row[key]] = totals.get(row[key], Decimal(0)) + price_fn(row)
    return totals


def drill_down(
    rows: Sequence[Mapping[str, Any]],
    price_fn: Callable[[Mapping[str, Any]], Decimal],
) -> dict[str, Any]:
    """Tier 3 finds the day, Tier 2 the feature, Tier 1 the requests."""
    days = rollup(rows, "day", price_fn)
    ordered = sorted(days)
    spike = next(
        (
            (before, day)
            for before, day in zip(ordered, ordered[1:])
            if days[day] > days[before] * 3 / 2
        ),
        None,
    )
    if spike is None:
        raise ValueError("no day costs more than 1.5 times the day before it")
    previous, day = spike
    old_rows = [r for r in rows if r["day"] == previous]
    new_rows = [r for r in rows if r["day"] == day]
    old = rollup(old_rows, "feature", price_fn)
    new = rollup(new_rows, "feature", price_fn)
    feature = max(sorted(new), key=lambda f: new[f] - old.get(f, Decimal(0)))

    def average_input(day_rows: Sequence[Mapping[str, Any]]) -> float:
        sizes = [r["input_tokens"] for r in day_rows if r["feature"] == feature]
        return sum(sizes) / len(sizes) if sizes else 0.0

    top5 = sorted(new_rows, key=lambda r: (-price_fn(r), r["request_id"]))[:5]
    return {
        "spike_day": day,
        "previous_day": previous,
        "day_totals": (days[previous], days[day]),
        "feature": feature,
        "feature_totals": {f: (old.get(f, Decimal(0)), new[f]) for f in sorted(new)},
        "prompt_versions": {r["prompt_version"] for r in top5},
        "avg_input_before": average_input(old_rows),
        "avg_input_after": average_input(new_rows),
        "top5": [dict(r, cost_usd=price_fn(r)) for r in top5],
    }


def print_drill_down(found: Mapping[str, Any]) -> None:
    """The drill-down, one tier at a time."""
    before, after = found["day_totals"]
    day, previous = found["spike_day"], found["previous_day"]
    print(f"Tier 3 (organization): day {day} cost jumps")
    print(f"  day {previous}: {show_usd(before)}   day {day}: {show_usd(after)}")
    print("Tier 2 (feature): which feature grew?")
    for feature, (old, new) in found["feature_totals"].items():
        print(f"  {feature:<14}{show_usd(old)} -> {show_usd(new)}")
    print(f"Tier 1 (request): the five costliest requests on day {day}")
    for row in found["top5"]:
        print(
            f"  {row['request_id']}  {row['feature']:<13}{row['prompt_version']:<16}"
            f"{row['input_tokens']:>6} in {row['output_tokens']:>4} out  "
            f"{show_usd(row['cost_usd'], 7)}"
        )
    print(
        f"  average {found['feature']} input: {found['avg_input_before']:,.2f}"
        f" -> {found['avg_input_after']:,.2f} tokens"
    )


# ---------------------------------------------------------------------------
# Around TODO 1 and 2: pricing a traffic trace
# ---------------------------------------------------------------------------


def cache_report(
    trace: Sequence[Mapping[str, Any]],
    statuses: Sequence[str],
    model: str,
    price_fn: Callable[[dict[str, int], str], Mapping[str, Decimal]],
) -> dict[str, Any]:
    """Cost of a trace with caching, against the same trace without it."""
    if len(statuses) != len(trace):
        raise ValueError("one status per request is required")
    cost = baseline = Decimal(0)
    for request, status in zip(trace, statuses):
        if status not in ("hit", "write", "none"):
            raise ValueError(f"unknown cache status {status!r}")
        usage = {
            "input_tokens": request["prefix_tokens"] + request["suffix_tokens"],
            "output_tokens": request["output_tokens"],
        }
        baseline += price_fn(dict(usage), model)["total_usd"]
        if status != "none":
            kind = "cache_read_tokens" if status == "hit" else "cache_write_tokens"
            usage[kind] = request["prefix_tokens"]
        cost += price_fn(usage, model)["total_usd"]
    hits = list(statuses).count("hit")
    return {
        "requests": len(trace),
        "hits": hits,
        "writes": list(statuses).count("write"),
        "none": list(statuses).count("none"),
        "hit_rate": hits / len(trace) if trace else 0.0,
        "cost_usd": cost,
        "baseline_usd": baseline,
        "savings_pct": ((baseline - cost) / baseline * 100 if baseline else Decimal(0)),
    }


def show_cache_reports(mod: Any) -> None:
    """Run the learner's (or solution's) cache simulator on the three traces."""
    print(
        f"{'trace':<10}{'req':>4}{'hits':>6}{'writes':>7}{'hit rate':>10}"
        f"{'cost':>11}{'no cache':>11}{'savings':>9}"
    )
    for kind in ("steady", "sparse", "volatile"):
        trace = data.make_trace(kind)
        statuses = mod.simulate_prefix_cache(trace, data.TTL_S, data.MIN_PREFIX)
        r = mod.cache_report(trace, statuses)
        print(
            f"{kind:<10}{r['requests']:>4}{r['hits']:>6}{r['writes']:>7}"
            f"{r['hit_rate']:>10.2%}{show_usd(r['cost_usd']):>11}"
            f"{show_usd(r['baseline_usd']):>11}{r['savings_pct']:>8.2f}%"
        )
    print(
        "break-even hit rate (fict-large): "
        f"{mod.break_even_hit_rate('fict-large'):.2%}"
    )
    print("Negative savings means caching cost MORE than not caching.")


# ---------------------------------------------------------------------------
# Around TODO 3: the guard's provided half, the replay, and the meter
# ---------------------------------------------------------------------------


class GuardBase:
    """The provided half of BudgetGuard: budgets, state, validation, the clock.

    `clock()` returns the days elapsed in the month.
    """

    def __init__(
        self,
        budgets: Mapping[str, Decimal],
        clock: Callable[[], float],
        days_in_month: int = data.DAYS_IN_MONTH,
        alert_levels: Sequence[float] = (0.5, 0.8, 1.0),
    ) -> None:
        self.budgets = {t: money(v, f"budget of {t}") for t, v in budgets.items()}
        self.clock = clock
        if not _is_count(days_in_month) or days_in_month < 1:
            raise ValueError("days_in_month must be a whole number >= 1")
        self.days_in_month = days_in_month
        self.alert_levels = tuple(sorted(Decimal(str(lv)) for lv in alert_levels))
        self.spent: dict[str, Decimal] = {t: Decimal(0) for t in self.budgets}
        self.fired: dict[str, set[str]] = {t: set() for t in self.budgets}

    def check_tenant(self, tenant: str) -> None:
        """ValueError for a tenant with no budget: no budget means no spending."""
        if tenant not in self.budgets:
            raise ValueError(f"no budget for tenant {tenant!r}")

    def elapsed_days(self) -> Decimal:
        """clock() as a Decimal, refusing negative or non-finite time."""
        value = self.clock()
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"clock() returned {value!r}")
        return Decimal(str(value))


def replay_month(
    rows: Sequence[Mapping[str, Any]],
    guard: Any,
    clock_box: list[float],
    price_fn: Callable[[Mapping[str, Any], str], Mapping[str, Decimal]],
) -> list[tuple[int, str, str, str]]:
    """Feed the log to the guard day by day; return (day, tenant, alert, request).

    A replay records what was already spent. It does not block anything.
    """
    alerts = []
    for day in sorted({r["day"] for r in rows}):
        clock_box[0] = float(day)
        for row in rows:
            if row["day"] != day:
                continue
            cost = price_fn(row, row["model"])["total_usd"]
            for tag in guard.record(row["tenant"], cost):
                alerts.append((day, row["tenant"], tag, row["request_id"]))
    return alerts


def show_replay(mod: Any) -> list[tuple[int, str, str, str]]:
    """The alert timeline of the 14-day log, then where each tenant stands."""
    box = [0.0]
    guard = mod.BudgetGuard(data.BUDGETS, lambda: box[0])
    alerts = mod.replay_month(data.LOG, guard, box)
    print(f"Prompt change (benefits): day {data.PROMPT_CHANGE_DAY}")
    print("Alerts:")
    for day, tenant, tag, request_id in alerts:
        print(f"  day {day} {tenant} {tag} ({request_id})")
    print(f"After day {box[0]:.0f} of {guard.days_in_month}:")
    print(f"  {'tenant':<10}{'spent':>11}{'budget':>11}{'forecast':>11}")
    for tenant, budget in guard.budgets.items():
        print(
            f"  {tenant:<10}{show_usd(guard.spent[tenant]):>11}"
            f"{show_usd(budget, 2):>11}{show_usd(guard.forecast(tenant), 2):>11}"
        )
    return alerts


class MeteredBase:
    """Puts a budget guard in front of a model, and keeps a request ledger.

    Before each call it prices an estimate and asks the guard. After the call it
    books what the provider reported, or an estimate tagged as one. A call that
    raises is booked at its estimate, because a provider may bill a call whose
    reply you never received.

    Two limits to know:
    - The check uses an estimate, so the last admitted call can overshoot the
      budget by (actual cost - estimate). Nothing here caps the reply length.
    - allow() and record() are separate steps, so this is NOT atomic. Use one
      meter in one thread. Concurrent callers could all pass the check before any
      of them records; a shared service needs a locked reserve-then-settle step.
    """

    def __init__(
        self,
        llm: Any,
        guard: Any,
        clock: Callable[[], float],
        model: str = "fict-large",
    ) -> None:
        rate_for(model, data.RATE_CARD)  # no price, no calls
        self.llm = llm
        self.guard = guard
        self.clock = clock
        self.model = model
        self.ledger: list[dict[str, Any]] = []
        self.alerts: list[tuple[str, str]] = []

    def price(self, usage: Mapping[str, Any], model: str) -> Mapping[str, Decimal]:
        """Supplied by the subclass: your price_usage."""
        raise NotImplementedError("price")

    def generate(
        self,
        prompt: str,
        *,
        tenant: str,
        feature: str,
        est_output_tokens: int = EST_OUTPUT_TOKENS,
    ) -> str:
        """Call the model if the estimate fits the budget, else BudgetBlocked."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if not _is_count(est_output_tokens) or est_output_tokens < 1:
            raise ValueError("est_output_tokens must be a whole number >= 1")
        est_in = estimate_tokens(prompt)
        est_usd = self.price(
            {"input_tokens": est_in, "output_tokens": est_output_tokens}, self.model
        )["total_usd"]
        if not self.guard.allow(tenant, est_usd):
            raise BudgetBlocked(
                f"{tenant}: estimate {show_usd(est_usd)} does not fit; spent "
                f"{show_usd(self.guard.spent[tenant])} of "
                f"{show_usd(self.guard.budgets[tenant])}"
            )
        row = {"tenant": tenant, "feature": feature, "est_usd": est_usd}
        before = getattr(self.llm, "last_usage", None)
        answered = False
        try:
            reply = self.llm.generate(prompt, cache=False)
            answered = True
        finally:
            if not answered:  # the error still propagates
                self._book(row, est_in, est_output_tokens, "estimated", "failed")
        text = reply if isinstance(reply, str) else ""
        usage = getattr(self.llm, "last_usage", None)
        if usage is before:
            usage = None  # stale: it describes an earlier call
        tokens_in, tokens_out, source = self._read_usage(
            usage, est_in, text, est_output_tokens
        )
        self._book(row, tokens_in, tokens_out, source, "ok")
        return text

    @staticmethod
    def _read_usage(
        usage: Any, est_in: int, reply: str, est_out: int
    ) -> tuple[int, int, str]:
        """(input tokens, output tokens, "reported" or "estimated")."""
        from_reply = estimate_tokens(reply)
        if isinstance(usage, Mapping) and usage.get("estimated") is False:
            tokens_in = usage.get("prompt_tokens")
            tokens_out = usage.get("completion_tokens")
            if (
                _is_count(tokens_in)
                and _is_count(tokens_out)
                and tokens_in > 0
                and tokens_out > 0
            ):
                return tokens_in, tokens_out, "reported"
            # "Reported", but unusable: take the largest figure at hand, never zero.
            known_in = tokens_in if _is_count(tokens_in) else 0
            known_out = tokens_out if _is_count(tokens_out) else 0
            return (
                max(est_in, known_in),
                max(from_reply, est_out, known_out),
                "estimated",
            )
        return est_in, from_reply or est_out, "estimated"

    def _book(
        self,
        row: Mapping[str, Any],
        tokens_in: int,
        tokens_out: int,
        source: str,
        status: str,
    ) -> None:
        entry = dict(
            row,
            request_id=f"live-{len(self.ledger) + 1:03d}",
            day=self.clock(),
            model=self.model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cache_read_tokens=0,
            cache_write_tokens=0,
            token_source=source,
            status=status,
        )
        entry["cost_usd"] = self.price(entry, self.model)["total_usd"]
        self.ledger.append(entry)
        for tag in self.guard.record(entry["tenant"], entry["cost_usd"]):
            self.alerts.append((tag, entry["request_id"]))


def print_ledger(rows: Sequence[Mapping[str, Any]]) -> None:
    """One line per metered call; "est." marks token counts that are estimates."""
    print(f"{'request':<10}{'in':>6}{'out':>6}  {'tokens':<10}{'status':<8}cost")
    for row in rows:
        source = "est." if row["token_source"] == "estimated" else "reported"
        print(
            f"{row['request_id']:<10}{row['input_tokens']:>6}"
            f"{row['output_tokens']:>6}  {source:<10}{row['status']:<8}"
            f"{show_usd(row['cost_usd'])}"
        )


def demo_live(llm: Any, mod: Any) -> list[dict[str, Any]]:
    """Meter up to 5 real calls against a sandbox budget of two estimates."""
    if llm is None:
        print("SKIP: no model backend, so the live budget demo is not run")
        return []
    first = mod.price_usage(
        {
            "input_tokens": estimate_tokens(data.LIVE_PROMPTS[0]),
            "output_tokens": EST_OUTPUT_TOKENS,
        },
        "fict-large",
    )["total_usd"]

    def month_end() -> float:
        return float(data.DAYS_IN_MONTH)

    guard = mod.BudgetGuard({"sandbox": 2 * first}, month_end)
    meter = mod.MeteredLLM(llm, guard, month_end)
    print(f"sandbox budget: {show_usd(2 * first)} (two pre-call estimates)")
    for prompt in data.LIVE_PROMPTS[:5]:
        try:
            meter.generate(prompt, tenant="sandbox", feature="demo")
        except BudgetBlocked as blocked:
            print(f"BLOCKED before the call. {blocked}")
            break
    else:
        print("The cap was not reached in 5 calls: the replies were short.")
    print_ledger(meter.ledger)
    print(f"spent {show_usd(guard.spent['sandbox'])}; alerts: {meter.alerts}")
    print("These are FRC-26 prices on this traffic, not a bill.")
    return meter.ledger


# ---------------------------------------------------------------------------
# The analyst report and the command-line walk-through
# ---------------------------------------------------------------------------


def report(mod: Any) -> None:
    """The analyst summary. It makes no model calls."""
    print("== 1. Price levers ==")
    print_asymmetry()
    print("\n== 2. Where the day-9 cost came from ==")
    print_drill_down(drill_down(data.LOG, quick_cost))
    print("\n== 3. Prompt caching on three traffic patterns ==")
    try:
        show_cache_reports(mod)
    except NotImplementedError as exc:
        print(f"{exc} not finished")
    print("\n== 4. Budget alerts over 14 days ==")
    try:
        show_replay(mod)
    except NotImplementedError as exc:
        print(f"{exc} not finished")


def _probe_guard(mod: Any) -> None:
    guard = mod.BudgetGuard({"t": Decimal(1)}, lambda: 1.0)
    guard.record("t", Decimal(0))
    guard.burn_rate("t")
    guard.forecast("t")
    guard.allow("t", Decimal(0))


def main(mod: Any) -> None:
    """Walk through We Do, show which TODOs are done, then the live part."""
    print("== We Do 1: the chapter's arithmetic on FRC-26 (fictional prices) ==")
    print_asymmetry()
    print("\n== We Do 2: is len/4 a token count? ==")
    print_estimate_table(data.load_counts())
    print("\n== We Do 3: three-tier drill-down ==")
    print_drill_down(drill_down(data.LOG, quick_cost))
    print("\n== Your TODOs ==")
    checks: dict[str, Callable[[], Any]] = {
        "TODO 1": lambda: mod.price_usage(
            {"input_tokens": 1, "output_tokens": 1}, "fict-large"
        ),
        "TODO 2": lambda: (
            mod.simulate_prefix_cache([], data.TTL_S),
            mod.break_even_hit_rate("fict-large"),
        ),
        "TODO 3": lambda: _probe_guard(mod),
    }
    done = set()
    for name, check in checks.items():
        try:
            check()
        except NotImplementedError:
            print(f"{name}: not finished")
        else:
            done.add(name)
            print(f"{name}: implemented (run test_lab.py to check it)")
    if {"TODO 1", "TODO 2"} <= done:
        print()
        show_cache_reports(mod)
    if {"TODO 1", "TODO 3"} <= done:
        print()
        show_replay(mod)

    print("\n== Live part ==")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=24, required=False)
    if llm is None:
        print("SKIP: the recount probe and the budget demo need a model backend")
        return
    recorded = recount(llm)
    if recorded:
        print_estimate_table(recorded)
    if {"TODO 1", "TODO 3"} <= done:
        demo_live(llm, mod)
    else:
        print("SKIP: the budget demo needs TODO 1 and TODO 3")
    labkit.report()
