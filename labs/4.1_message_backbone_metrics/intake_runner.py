"""
The simulated intake fleet for Lab 4.1. You read this file; you do not edit it.

It drives the classes you write: publishers, taking-turns consumers, the
dashboard, the replay demo, and the optional live sample. `starter.py` and
`solution.py` pass their own `WorkQueue`, `EventLog`, and `histogram_quantile`
in, so this file never imports either of them.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import intake_data as data
from backbone import (
    Histogram,
    Message,
    MetricsRegistry,
    OffsetOutOfRange,
    TopicExchange,
    alert_states,
    format_number,
    pages,
    print_table,
    raw_percentile,
)

Buckets = Sequence[Tuple[float, int]]
Quantile = Callable[[float, Buckets], Optional[float]]
Handler = Callable[[Message], None]


def show_routing(make_queue: Callable[[str], Any]) -> None:
    """We Do 1: which queues receive each sample routing key."""
    queues = {name: make_queue(name) for name, _ in data.BINDINGS}
    exchange = TopicExchange(data.BINDINGS)
    print_table(["Queue", "Binding pattern"], data.BINDINGS)
    rows = []
    for number, key in enumerate(data.SAMPLE_KEYS, 1):
        names = exchange.publish(Message(f"S{number}", key, {}), queues)
        rows.append([key, ", ".join(names) or "UNROUTABLE"])
    print()
    print_table(["Routing key", "Copied to"], rows)


def demo_metrics() -> None:
    """We Do 2: a counter, a gauge, and a histogram as Prometheus text."""
    registry = MetricsRegistry()
    requests = registry.counter("intake_requests_total")
    successes = registry.counter("intake_success_total")
    requests.inc(50)
    successes.inc(47)
    registry.gauge("intake_queue_depth").set(8)
    registry.gauge("intake_queue_depth").set(3)  # a gauge keeps only the latest
    latency = registry.histogram("intake_latency_seconds", (0.5, 1, 2, 4, math.inf))
    for seconds in (0.4, 0.9, 1.2, 1.8, 6.0):
        latency.observe(seconds)
    print(registry.exposition())
    ratio = successes.value / requests.value
    print(f"success ratio = intake_success_total / intake_requests_total = {ratio:.2f}")


def show_alerts() -> None:
    """We Do 3: one p95 series with no for-duration and with `for: 2m`."""
    limit = data.ALERT_THRESHOLD_S
    at_once = alert_states(data.P95_SERIES, limit, 0)
    held = alert_states(data.P95_SERIES, limit, data.ALERT_FOR_S)
    rows = [[t // 60, v, a, b] for (t, v), a, b in zip(data.P95_SERIES, at_once, held)]
    print_table(["Minute", "p95 (s)", "for: 0s", "for: 2m"], rows)
    print(f"PAGES: for 0s = {pages(at_once)}, for 2m = {pages(held)} (p95 > {limit} s)")


def drain(
    queue: Any,
    workers: Sequence[str],
    handler: Handler,
    crash_plan: Optional[Dict[str, int]] = None,
    prefetch: int = data.PREFETCH,
    max_turns: int = 1000,
) -> None:
    """Simulated consumers: take turns until the queue is empty.

    Success is acked; a ValueError is rejected. `crash_plan` maps a worker to
    the turn on which it dies while holding its batch.
    """
    live, turns = list(workers), dict.fromkeys(workers, 0)
    for _ in range(max_turns):
        if not queue.ready and not queue.unacked:
            return
        for worker in list(live):
            batch = [d for d in (queue.get(worker) for _ in range(prefetch)) if d]
            if not batch:
                continue
            turns[worker] += 1
            if (crash_plan or {}).get(worker) == turns[worker]:
                queue.crash(worker)
                live.remove(worker)
                continue
            for delivery in batch:
                try:
                    handler(delivery.message)
                except ValueError:
                    queue.reject(delivery.tag)
                else:
                    queue.ack(delivery.tag)
    raise RuntimeError(f"queue {queue.name} did not drain in {max_turns} turns")


def _latency(registry: MetricsRegistry, release: str) -> Histogram:
    return registry.histogram(
        "agent_llm_latency_seconds", data.INTAKE_BUCKETS, release=release
    )


def stub_handler(registry: MetricsRegistry, release: str = "v2") -> Handler:
    """The offline extraction agent: injected latency, tokens, and cost."""

    def handle(message: Message) -> None:
        if not message.body["text"]:
            raise ValueError(f"{message.msg_id}: blank document")
        number = data.doc_number(message.msg_id)
        _latency(registry, release).observe(data.latency_s(number))
        cost = registry.counter("agent_cost_usd_total", release=release)
        for kind, count in zip(("prompt", "completion"), data.tokens(number)):
            used = registry.counter("agent_tokens_total", release=release, kind=kind)
            used.inc(count)
            cost.inc(count / 1000 * data.PRICE_PER_1K[kind])

    return handle


@dataclass
class IntakeResult:
    """What one simulated intake day leaves behind."""

    queues: Dict[str, Any]
    unroutable: List[str]
    registry: MetricsRegistry
    log: Any
    latencies: List[float]


def day_log(make_log: Callable[[str], Any]) -> Any:
    """The event log holding all 24 documents (analytics keeps every arrival)."""
    log = make_log("doc-events")
    for message in data.intake_messages():
        log.append(dict(message.body))
    return log


def _record_queue(registry: MetricsRegistry, queue: Any) -> None:
    stats = queue.stats()
    for outcome in ("acked", "dead_lettered"):
        registry.counter("agent_messages_total", queue=queue.name, outcome=outcome).inc(
            stats[outcome]
        )
    again = registry.counter("agent_redeliveries_total", queue=queue.name)
    again.inc(stats["redelivered"])


def run_intake_day(
    make_queue: Callable[[str, int], Any],
    make_log: Callable[[str], Any],
    delivery_limit: int,
    crash_plan: Optional[Dict[str, int]] = None,
) -> IntakeResult:
    """Publish 24 documents, log them all, drain every queue, record metrics."""
    plan = data.CRASH_PLAN if crash_plan is None else crash_plan
    queues = {name: make_queue(name, delivery_limit) for name, _ in data.BINDINGS}
    exchange, registry = TopicExchange(data.BINDINGS), MetricsRegistry()
    for message in data.intake_messages():
        exchange.publish(message, queues)
    for name, queue in queues.items():
        registry.gauge("queue_depth", queue=name).set(len(queue.ready))
    agent = stub_handler(registry)
    for name, queue in queues.items():
        handler = (lambda _m: None) if name == data.NOTIFY_ONLY else agent
        drain(queue, data.WORKERS[name], handler, plan)
        _record_queue(registry, queue)
    latencies = _latency(registry, "v2").values
    return IntakeResult(
        queues, exchange.unroutable, registry, day_log(make_log), latencies
    )


def replay_demo(log: Any) -> Dict[str, Any]:
    """Restart a live consumer, replay the day through v3, then apply retention.

    It trims the log it is given, so pass a fresh one.
    """
    live, replay = "live-extract", "reprocess-v3"
    read = [offset for offset, _ in log.poll(live)]
    log.commit(live)
    read += [offset for offset, _ in log.poll(live)]
    log.restart(live)  # it crashed before committing that second batch
    read += [offset for offset, _ in log.poll(live)]
    log.commit(live)
    read += [offset for offset, _ in log.poll(live)]
    log.commit(live)
    prompt = data.RELEASES["v3"]["prompt"]
    reprocessed = MetricsRegistry().counter(
        "agent_reprocessed_total", release="v3", prompt=prompt
    )
    log.seek(replay, 0)
    while batch := log.poll(replay):
        reprocessed.inc(len(batch))
    log.commit(replay)
    result = {
        "live_deliveries": len(read),
        "live_duplicates": len(read) - len(set(read)),
        "live_committed": log.committed(live),
        "live_lag": log.lag(live),
        "reprocessed_v3": int(reprocessed.value),
    }
    log.apply_retention(keep_last=12)
    result["log_start_after_retention"] = log.log_start
    try:
        log.seek("audit", 0)
        result["seek_below_retention_raises"] = False
    except OffsetOutOfRange:
        result["seek_below_retention_raises"] = True
    log.seek("audit", log.log_start)
    result["audit_after_retention"] = len(log.poll("audit", max_records=24))
    return result


def _estimate(quantile: Quantile, q: float, buckets: Buckets) -> str:
    try:
        value = quantile(q, buckets)
    except NotImplementedError as exc:
        return f"{exc} not done"
    if value is None:
        return "no data"
    beyond = q * buckets[-1][1] > buckets[-2][1]
    return f"{value:.3f}" + (" (at least; +Inf bucket)" if beyond else "")


def print_latency(histogram: Histogram, quantile: Quantile) -> None:
    """Buckets, then histogram estimates beside the raw percentiles."""
    buckets = histogram.cumulative()
    rows = [[format_number(le), count] for le, count in buckets]
    print_table(["le (s)", "Observations <= le"], rows)
    if not histogram.count:
        print("no observations")
        return
    quantiles = (0.5, 0.9, 0.95, 0.99)
    estimates = {q: _estimate(quantile, q, buckets) for q in quantiles}
    rows = [
        [f"p{q * 100:.0f}", estimates[q], f"{raw_percentile(histogram.values, q):.3f}"]
        for q in quantiles
    ]
    print_table(["Percentile", "Histogram estimate", "Raw nearest-rank"], rows)
    joined = " / ".join(estimates[q] for q in (0.5, 0.95, 0.99))
    print(f"p50/p95/p99 (histogram): {joined}")
    mean = histogram.sum / histogram.count
    print(f"Mean: {mean:.2f} s over {histogram.count} observations (budget 3.0 s)")


def print_delivery(result: IntakeResult) -> None:
    """Where every message went, per queue, plus what never reached one."""
    keys = ("enqueued", "acked", "dead_lettered", "deliveries", "redelivered")
    rows = []
    for name, queue in result.queues.items():
        check = "PASS" if queue.conserved() else "FAIL"
        stats = queue.stats()
        rows.append([name, *(stats[k] for k in keys), f"CONSERVED: {check}"])
    heads = ["Queue", "Enqueued", "Acked", "Dead", "Deliveries", "Redelivered"]
    print_table([*heads, "Check"], rows)
    dead = [
        f"{message.msg_id} ({reason})"
        for queue in result.queues.values()
        for message, reason in queue.dead_letters
    ]
    print(f"UNROUTABLE: {', '.join(result.unroutable) or 'none'}")
    print(f"DEAD-LETTERED: {', '.join(dead) or 'none'}")


def print_cost(result: IntakeResult) -> None:
    """Token counters turned into cost per interaction."""
    prompt, completion = (
        result.registry.counter("agent_tokens_total", release="v2", kind=kind).value
        for kind in ("prompt", "completion")
    )
    cost = result.registry.counter("agent_cost_usd_total", release="v2").value
    each = cost / max(_latency(result.registry, "v2").count, 1)
    rows = [
        ["Prompt tokens", f"{prompt:.0f}"],
        ["Completion tokens", f"{completion:.0f}"],
        ["Total cost", f"${cost:.6f}"],
        ["Cost per interaction", f"${each:.6f}"],
        ["Cost per 1,000 interactions", f"${each * 1000:.2f}"],
    ]
    print_table(["Measure", "Value"], rows)


def print_dashboard(result: IntakeResult, quantile: Quantile) -> None:
    """Four plain-text tables: delivery, latency, cost, and alerting."""
    print("1. Delivery")
    print_delivery(result)
    print("\n2. Extraction latency, release v2")
    print_latency(_latency(result.registry, "v2"), quantile)
    print("\n3. Tokens and cost, release v2 (fictional prices)")
    print_cost(result)
    print("\n4. Alerting (a separate 10-minute p95 sample)")
    show_alerts()


@dataclass
class LiveResult:
    """The optional live sample: real model calls, real latencies."""

    enqueued: int
    acked: int
    dead_lettered: int
    latencies: List[float]
    calls: int
    cost_usd: float
    histogram: List[Tuple[float, int]]


def live_handler(
    llm: Any, histogram: Histogram, spent: List[float], call_cap: int
) -> Handler:
    """One model call per delivery; a bad extraction is rejected and redelivered.

    `spent` gets one price per completed call. A backend failure is not caught:
    it stops the run.
    """
    # labkit is repo-local (labs/_kit) and only the live path needs it.
    # pylint: disable-next=import-outside-toplevel,import-error
    from labkit import JSONError

    def price() -> float:
        used = llm.last_usage
        return sum(
            used.get(f"{kind}_tokens", 0) / 1000 * rate
            for kind, rate in data.PRICE_PER_1K.items()
        )

    def handle(message: Message) -> None:
        text = message.body["text"]
        if not text:
            raise ValueError(f"{message.msg_id}: blank document")
        if len(spent) >= call_cap:
            raise RuntimeError(
                f"stopped at {call_cap} model calls: check WorkQueue.get and reject"
            )
        prompt = data.LIVE_PROMPT.format(text=text)
        start = time.perf_counter()
        try:
            reply = llm.generate_json(
                prompt, data.EXTRACT_SCHEMA, retries=0, cache=False
            )
        except JSONError as exc:
            spent.append(price())
            raise ValueError(f"{message.msg_id}: reply was not valid JSON") from exc
        seconds = time.perf_counter() - start
        spent.append(price())
        right_type = reply["doc_type"] == message.body["type"]
        if not (right_type and abs(reply["amount"] - data.amount_in(text)) < 0.01):
            raise ValueError(f"{message.msg_id}: wrong type or amount")
        histogram.observe(seconds)

    return handle


def run_live_sample(
    make_queue: Callable[[str], Any], llm: Any, doc_ids: Sequence[str]
) -> LiveResult:
    """Send a few documents through your queues to a real model.

    Calls are capped at 3 per document, whatever the queue code does.
    """
    bindings = [b for b in data.BINDINGS if b[0] != data.NOTIFY_ONLY]
    queues = {name: make_queue(name) for name, _ in bindings}
    exchange = TopicExchange(bindings)
    for message in data.intake_messages():
        if message.msg_id in doc_ids:
            exchange.publish(message, queues)
    histogram = Histogram(data.LIVE_BUCKETS)
    spent: List[float] = []
    cap = len(doc_ids) * (data.DELIVERY_LIMIT + 1)
    handler = live_handler(llm, histogram, spent, cap)
    for name, queue in queues.items():
        drain(queue, [f"{name}-agent"], handler)
    totals = [queue.stats() for queue in queues.values()]
    return LiveResult(
        enqueued=sum(s["enqueued"] for s in totals),
        acked=sum(s["acked"] for s in totals),
        dead_lettered=sum(s["dead_lettered"] for s in totals),
        latencies=histogram.values,
        calls=len(spent),
        cost_usd=sum(spent),
        histogram=histogram.cumulative(),
    )


def run_main(lab: Any) -> None:
    """The We Do output, then whatever the TODOs in `lab` can already do."""
    print("We Do 1: topic routing")
    lab.show_routing()
    print("\nWe Do 2: metric types")
    lab.demo_metrics()
    print("\nWe Do 3: when to page")
    lab.show_alerts()
    hand = [(1.0, 2), (2.0, 6), (math.inf, 8)]
    steps: Dict[str, Callable[[], None]] = {
        "Intake day": lambda: lab.print_dashboard(lab.run_intake_day()),
        "Replay": lambda: print_table(
            ["Measure", "Value"], list(lab.replay_demo().items())
        ),
        "Quantile hand case": lambda: print(
            f"p50 = {lab.histogram_quantile(0.5, hand)}"
        ),
    }
    for title, step in steps.items():
        print(f"\n{title}")
        try:
            step()
        except NotImplementedError as exc:
            print(f"{exc} not done")
