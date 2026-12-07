"""
Synthetic operations data and tools for the fictional BenefitsConnect portal.

Read-only for learners. Everything here is made up and deterministic: the same
call always returns the same result, so a run's right answer can be checked.
"""

from __future__ import annotations

from typing import Any, Callable

SERVICES = ["intake-api", "payment-api", "notify-svc"]
WINDOWS = ["last_24h", "crash_windows"]
UPTIME = {
    "2026-W47": {"intake-api": 99.97, "payment-api": 99.20, "notify-svc": 99.81},
    "2026-W48": {"intake-api": 99.95, "payment-api": 98.70, "notify-svc": 99.40},
}

TASK_REPORT = (
    "Write the 2026-W48 uptime summary for every service, "
    "ordered from lowest to highest uptime."
)
TASK_INCIDENT = (
    "payment-api crashes intermittently. Find the root cause and name the exact fix."
)

_CRASH_LOG = [
    "2026-11-24T14:02:11Z ERROR db connection timeout after 30000ms (pool exhausted)",
    "2026-11-24T14:02:12Z ERROR POST /payments/submit failed: no db connection",
    "2026-11-24T14:02:15Z FATAL worker exited after repeated connection timeouts",
    "2026-11-24T14:02:20Z WARN restarting worker; 12 half-finished forms discarded",
]
_SLOW_QUERY_ID = "Q-7731"


def _check_service(service: str) -> None:
    if service not in SERVICES:
        raise ValueError(f"unknown service {service!r}")


def list_services() -> list[str]:
    """Names of the portal's services."""
    return list(SERVICES)


def get_uptime(service: str, week: str) -> dict:
    """Uptime percentage of one service in one week."""
    _check_service(service)
    if week not in UPTIME:
        raise ValueError(f"no data for week {week!r}")
    return {"service": service, "week": week, "uptime_pct": UPTIME[week][service]}


def fetch_logs(service: str, window: str) -> list[str]:
    """Log lines for one service."""
    _check_service(service)
    if (service, window) == ("payment-api", "crash_windows"):
        return list(_CRASH_LOG)
    return [
        f"2026-11-24T09:00:00Z INFO {service} health check ok",
        f"2026-11-24T09:05:00Z INFO {service} request volume within normal range",
    ]


def query_db_metrics(window: str) -> dict:
    """Database load for a time window."""
    if window == "crash_windows":
        return {"cpu_pct_p95": 100, "active_conns": 200, "max_conns": 200}
    return {"cpu_pct_p95": 35, "active_conns": 42, "max_conns": 200}


def get_slow_queries(window: str) -> list[dict]:
    """Slowest queries in a time window."""
    if window == "crash_windows":
        return [{"query_id": _SLOW_QUERY_ID, "table": "orders", "p95_ms": 9200}]
    return []


def explain_query(query_id: str) -> str:
    """Execution plan for one query."""
    if query_id != _SLOW_QUERY_ID:
        raise ValueError(f"unknown query_id {query_id!r}")
    return (
        "Seq Scan on orders (rows=4,800,000) Filter: customer_id = $1 "
        "-- no index on orders.customer_id"
    )


def _text(*allowed: str) -> dict:
    """A required string parameter, limited to `allowed` when values are given."""
    rule: dict[str, Any] = {"type": "string", "required": True}
    if allowed:
        rule["enum"] = list(allowed)
    return rule


# What the model is told about each tool. Nothing here names a query ID.
REGISTRY: dict[str, dict] = {
    "list_services": {
        "description": "List the names of the services the portal runs.",
        "params": {},
    },
    "get_uptime": {
        "description": "Uptime percentage of one service in one ISO week.",
        "params": {"service": _text(*SERVICES), "week": _text(*UPTIME)},
    },
    "fetch_logs": {
        "description": (
            "Log lines for one service. The window crash_windows limits them to "
            "the times of recent crashes."
        ),
        "params": {"service": _text(*SERVICES), "window": _text(*WINDOWS)},
    },
    "query_db_metrics": {
        "description": "Database CPU (95th percentile) and connection counts.",
        "params": {"window": _text(*WINDOWS)},
    },
    "get_slow_queries": {
        "description": "The slowest database queries, with the ID of each one.",
        "params": {"window": _text(*WINDOWS)},
    },
    "explain_query": {
        "description": (
            "The database execution plan for one query. Needs a query_id "
            "returned by get_slow_queries."
        ),
        "params": {"query_id": _text()},
    },
}

TOOLS: dict[str, Callable[..., Any]] = {
    "list_services": list_services,
    "get_uptime": get_uptime,
    "fetch_logs": fetch_logs,
    "query_db_metrics": query_db_metrics,
    "get_slow_queries": get_slow_queries,
    "explain_query": explain_query,
}


def check_report(answer: str) -> bool:
    """All three services appear, first mentioned from lowest to highest uptime."""
    text = (answer or "").lower()
    order = ("payment-api", "notify-svc", "intake-api")
    spots = [text.find(name) for name in order]
    return min(spots) >= 0 and spots == sorted(spots)


def check_incident(answer: str) -> bool:
    """The answer names the fix: an index, on customer_id."""
    text = (answer or "").lower()
    return "customer_id" in text and "index" in text
