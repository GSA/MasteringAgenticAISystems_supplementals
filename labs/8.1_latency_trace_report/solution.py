"""Lab 8.1: trace a help-desk agent and find what drives its P95 (solution).

Run `python3 solution.py` to see the We Do steps and the finished report.
No model is called: the only model calls are in run_live(), which you start
from the notebook or through `test_lab.py --live`.
"""

from __future__ import annotations

import math  # noqa: F401  # pylint: disable=unused-import
import sys
from typing import Any, Dict, List, Mapping, Sequence

import helpdesk_env as desk
import labtrace
import report_views as views


# -- We Do (provided) ---------------------------------------------------------
def handle_faq(query: Mapping[str, str], env: Any, tracer: Any) -> str:
    """A two-step FAQ path, traced. Read it before you start TODO 1."""
    with tracer.start_as_current_span("customer_query"):
        with tracer.start_as_current_span("vector_search"):
            docs = env.vector_search(query["text"])
        with tracer.start_as_current_span("response_generation") as span:
            reply = ""
            for chunk in env.response_generation(docs):
                if chunk and not reply:
                    span.add_event("first_token")
                reply += chunk
    return reply


# -- You Do -------------------------------------------------------------------
def handle_query(query: Mapping[str, str], env: Any, tracer: Any) -> str:
    """TODO 1: run the five steps, each inside its own span; return the reply.

    Root span "customer_query": attributes query.type and query.length (the
    length of query["text"]). Never record the text itself.
    Child spans, in this order, each its own `with` block:
      vector_search        docs = env.vector_search(text)
      reasoning            intent = env.reasoning(text, docs)
      database_query       record = env.database_query(intent)
      tool_execution       rules = env.tool_execution(record); set tool.cache_hit
      response_generation  loop over env.response_generation(rules)
    In the last span: add_event("first_token") at the first non-empty chunk, and
    set gen.chunks (non-empty chunks) and gen.tokens (desk.estimate_tokens).
    """
    text = query["text"]
    with tracer.start_as_current_span("customer_query") as root:
        root.set_attribute("query.type", query["type"])
        root.set_attribute("query.length", len(text))  # the length, never the text
        with tracer.start_as_current_span("vector_search"):
            docs = env.vector_search(text)
        with tracer.start_as_current_span("reasoning"):
            intent = env.reasoning(text, docs)
        with tracer.start_as_current_span("database_query"):
            record = env.database_query(intent)
        with tracer.start_as_current_span("tool_execution") as span:
            rules = env.tool_execution(record)
            span.set_attribute("tool.cache_hit", rules["cache_hit"])
        with tracer.start_as_current_span("response_generation") as span:
            chunks: List[str] = []
            for chunk in env.response_generation(rules):
                if not chunk:
                    continue
                if not chunks:
                    span.add_event("first_token")
                chunks.append(chunk)
            reply = "".join(chunks)
            span.set_attribute("gen.chunks", len(chunks))
            span.set_attribute("gen.tokens", desk.estimate_tokens(reply))
    return reply


def request_metrics(spans: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """TODO 2: the latency metrics of one trace (span times are nanoseconds).

    Start with labtrace.check_trace(spans): it returns the root span and raises
    ValueError for a broken trace. Return a dict with
      trace_id       the root's
      e2e_ms         root end - root start
      ttft_ms        earliest "first_token" event - root start
      model_ttft_ms  that event - the start of the span that holds it
      tokens_per_s   (gen.tokens - 1) / seconds from the event to that span's end
      steps          {direct child name: ms}, repeated names added together
    No first_token: those three token values are None. tokens_per_s is also None
    if gen.tokens < 2 or the interval is 0. Span order must not matter.
    """
    root = labtrace.check_trace(spans)
    step_ns: Dict[str, int] = {}
    for span in spans:
        if span["parent_id"] == root["span_id"]:
            took = span["end_ns"] - span["start_ns"]
            step_ns[span["name"]] = step_ns.get(span["name"], 0) + took
    firsts = [
        (event["ts_ns"], span)
        for span in spans
        for event in span["events"]
        if event["name"] == "first_token"
    ]
    ttft = model_ttft = rate = None
    if firsts:
        stamp, span = min(firsts, key=lambda pair: pair[0])
        ttft = (stamp - root["start_ns"]) / 1e6
        model_ttft = (stamp - span["start_ns"]) / 1e6
        tokens = span["attributes"].get("gen.tokens")
        seconds = (span["end_ns"] - stamp) / 1e9
        if isinstance(tokens, int) and tokens >= 2 and seconds > 0:
            rate = (tokens - 1) / seconds
    return {
        "trace_id": root["trace_id"],
        "e2e_ms": (root["end_ns"] - root["start_ns"]) / 1e6,
        "ttft_ms": ttft,
        "model_ttft_ms": model_ttft,
        "tokens_per_s": rate,
        "steps": {name: ns / 1e6 for name, ns in step_ns.items()},
    }


def tail_attribution(
    rows: Sequence[Mapping[str, Any]], pct: float = 95
) -> Dict[str, Any]:
    """TODO 3: each step's share of all time and of the slowest requests' time.

    `rows` are request_metrics() results. Start with desk.check_rows(rows): it
    raises ValueError for empty or unusable rows. Return a dict with
      threshold_ms  desk.percentile of e2e_ms at `pct`
      n_tail        number of rows with e2e_ms >= threshold_ms
      mean_share    {step: total step ms / total e2e_ms} over all rows
      tail_share    the same over the tail rows only
      mean_driver, tail_driver  the biggest share's step (tie: alphabetical)
    Both share dicts have every step seen in any row (missing in a row = 0).
    """
    desk.check_rows(rows)
    threshold = desk.percentile([row["e2e_ms"] for row in rows], pct)
    tail = [row for row in rows if row["e2e_ms"] >= threshold]
    names = sorted({name for row in rows for name in row["steps"]})

    def shares(subset: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        total = math.fsum(row["e2e_ms"] for row in subset)
        return {
            name: math.fsum(row["steps"].get(name, 0.0) for row in subset) / total
            for name in names
        }

    mean_share, tail_share = shares(rows), shares(tail)
    return {
        "threshold_ms": threshold,
        "n_tail": len(tail),
        "mean_share": mean_share,
        "tail_share": tail_share,
        # names is sorted, so max() breaks a tie alphabetically
        "mean_driver": max(names, key=lambda name: mean_share[name]),
        "tail_driver": max(names, key=lambda name: tail_share[name]),
    }


# -- reports (provided) -------------------------------------------------------
def compare_scenarios(mod: Any = None, n: int = 2000, slo_ms: float = 2000) -> None:
    """Before/after the cache, mean vs tail, and the load test."""
    mod = mod if mod is not None else sys.modules[__name__]
    try:
        results = {
            name: views.measure(
                desk.run_requests(mod.handle_query, n, cache_hit_rate=rate),
                mod.request_metrics,
            )
            for name, rate in (("baseline", 0.0), ("cache", desk.CACHE_HIT_RATE))
        }
    except NotImplementedError as exc:
        print(f"{exc} not finished: the before/after tables need TODO 1 and 2")
    else:
        print(f"Before and after the cache: {n} requests each, one at a time")
        views.print_latency_table(results, slo_ms)
        views.print_tool_prediction(results["baseline"], results["cache"])
        try:
            tails = {k: mod.tail_attribution(r["rows"]) for k, r in results.items()}
        except NotImplementedError as exc:
            print(f"{exc} not finished: the mean-vs-tail table needs it")
        else:
            views.print_shares(tails)
    views.print_load_table(slo_ms)


def run_live(llm: Any, n: int = 4, seed: int = 8101) -> List[Dict[str, Any]]:
    """Optional: real waits, and `n` real model replies (one call each)."""
    if llm is None:
        print("SKIP: the live run needs a model backend")
        return []
    # Try TODO 1 and 2 on the simulator first, so unfinished code costs no calls.
    request_metrics(desk.run_requests(handle_query, 1, seed=seed))
    clock, exporter = labtrace.RealClock(), labtrace.InMemoryExporter()
    tracer = labtrace.Tracer(clock, exporter)
    stream = desk.capped_stream(llm.stream, n)
    env = desk.HelpDeskEnv(clock, seed=seed, stream_fn=stream)
    for i in range(n):
        env.new_request()
        handle_query(desk.make_query(i), env, tracer)
    views.print_live_table(exporter.spans, request_metrics)
    return exporter.spans


def main() -> None:
    """The We Do steps, TODO status, and as much of the report as runs."""
    print("We Do 1: trace the FAQ path")
    spans = desk.run_requests(handle_faq, 1)
    for span in spans:
        print(span)
    labtrace.print_waterfall(spans)

    print("\nWe Do 2: same average, different users (ms)")
    for name, values in (("Agent A", desk.AGENT_A), ("Agent B", desk.AGENT_B)):
        print(name, desk.summarize(values))

    print("\nWe Do 3: where tracing stops")
    for name, snapshot in desk.GPU_SNAPSHOTS.items():
        print(f"{name:<9}{snapshot} -> {desk.diagnose_gpu(snapshot)}")

    print()
    row = {"e2e_ms": 1.0, "steps": {"reasoning": 1.0}}
    views.print_todo_status(
        (
            ("handle_query", lambda: desk.run_requests(handle_query, 1)),
            ("request_metrics", lambda: request_metrics(spans)),
            ("tail_attribution", lambda: tail_attribution([row])),
        )
    )
    print()
    compare_scenarios()


if __name__ == "__main__":
    main()
