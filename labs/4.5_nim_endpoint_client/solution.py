"""
Chapter 4.5 Lab: Portable NIM Client (solution)

GrantDesk, a fictional grants help assistant, moves from NVIDIA's hosted NIM API
to a NIM container in your own cluster. This file holds the endpoint layer: pick
an endpoint from configuration, wait until it is ready, and check it before any
real traffic. Read lab.md first.
"""

from __future__ import annotations

import os  # noqa: F401  # pylint: disable=unused-import
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import nim_views
from nim_env import (  # noqa: F401  # pylint: disable=unused-import
    ENDPOINTS,
    SMOKE_PROMPT,
    ConfigError,
    ContractError,
    EndpointConfig,
    Finding,
    NimClient,
    NotReady,
    PreflightReport,
    ReadyReport,
    Response,
    TransportError,
    finding,
    grant_messages,
    parse_chat,
)
from nim_views import (  # noqa: F401  # pylint: disable=unused-import
    serve_and_sdk_demo,
    show_profiles,
    tour_stub,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


def ask_grantdesk(client: NimClient, qid: str) -> str:
    """The whole "agent": it never knows which endpoint it is talking to."""
    return client.chat(grant_messages(qid), max_tokens=200).content


def resolve_endpoint(  # pylint: disable=dangerous-default-value
    name: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    catalog: Mapping[str, Mapping[str, str]] = ENDPOINTS,
) -> EndpointConfig:
    """Turn an endpoint name plus environment overrides into a checked config.

    TODO 1 (details in lab.md). Return an EndpointConfig; raise ConfigError for
    an unknown name or a base URL that cannot work. Never change `catalog`.
    """
    env = os.environ if env is None else env
    if name is None:
        name = env.get("NIM_ENDPOINT") or "stub"
    if name not in catalog:
        choices = ", ".join(sorted(catalog))
        raise ConfigError(f"unknown endpoint '{name}'; choose one of: {choices}")
    entry = dict(catalog[name])
    for variable, key in (("NIM_BASE_URL", "base_url"), ("NIM_MODEL", "model")):
        value = env.get(variable, "").strip()
        if value:
            entry[key] = value
    url = entry["base_url"].strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ConfigError(f"base_url must start with http:// or https://: {url}")
    if not url.endswith("/v1"):
        raise ConfigError(f"base_url must end with /v1: {url}")
    return EndpointConfig(name, url, entry["model"], entry["auth"], entry["health"])


def _probe(client: NimClient) -> str:
    """One readiness probe: READY, LOADING, DOWN, or UNREACHABLE."""
    try:
        live = client.get("/health/live", timeout=5)
    except TransportError:
        return "UNREACHABLE"
    if live.status != 200:
        return "DOWN"
    try:
        ready = client.get("/health/ready", timeout=5)
    except TransportError:
        return "DOWN"  # liveness answered, so something is listening
    return {200: "READY", 503: "LOADING"}.get(ready.status, "DOWN")


def wait_until_ready(
    client: NimClient,
    timeout_s: float = 180.0,
    interval_s: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ReadyReport:
    """Poll the health routes until the endpoint is ready.

    TODO 2 (details in lab.md). Return a ReadyReport, or raise NotReady after
    3 silent probes in a row or once `timeout_s` has passed.
    """
    if timeout_s <= 0 or interval_s <= 0:
        raise ValueError("timeout_s and interval_s must be greater than 0")
    if client.config.health == "none":
        return ReadyReport("SKIPPED", 0.0, 0, [])
    start = clock()
    history: list[tuple[float, str]] = []
    silent = 0
    while True:
        state = _probe(client)
        waited = round(clock() - start, 3)
        history.append((waited, state))
        if state == "READY":
            return ReadyReport(state, waited, len(history), history)
        silent = silent + 1 if state == "UNREACHABLE" else 0
        if silent >= 3 or clock() - start >= timeout_s:
            raise NotReady(state, waited, len(history), history)
        sleep(interval_s)


def _transport_finding(client: NimClient, err: TransportError) -> Finding:
    if err.kind == "timeout":
        return finding(
            "TIMEOUT", host_port=client.host_port, timeout_s=client.timeout_s
        )
    return finding("UNREACHABLE", host_port=client.host_port, detail=err.detail)


def _status_finding(client: NimClient, resp: Response, rel: str) -> Finding:
    path = client.path(rel)
    if resp.status in (401, 403):
        return finding("AUTH", status=resp.status, path=path)
    if resp.status == 404 and rel == "/models":
        return finding("BASE_URL", path=path, base_url=client.config.base_url)
    if resp.status == 503:
        return finding("NOT_READY", path=path)
    return finding("HTTP_ERROR", status=resp.status, path=path)


def preflight(
    client: NimClient,
    prompt: str = SMOKE_PROMPT,
    max_tokens: int = 16,
    clock: Callable[[], float] = time.perf_counter,
) -> PreflightReport:
    """Check an endpoint before sending it real traffic.

    TODO 3 (details in lab.md). Look at the model list first, then send one
    smoke request. Report problems as findings instead of raising.
    """
    served: list[str] = []
    latency: Optional[float] = None

    def stop(item: Finding) -> PreflightReport:
        return PreflightReport(False, [item], served, latency, None)

    try:
        resp = client.get("/models")
    except TransportError as err:
        return stop(_transport_finding(client, err))
    if resp.status != 200:
        return stop(_status_finding(client, resp, "/models"))
    data = resp.json.get("data") if isinstance(resp.json, dict) else None
    if not isinstance(data, list):
        return stop(finding("CONTRACT", detail="GET /models: missing data list"))
    served = [m["id"] for m in data if isinstance(m, dict) and "id" in m]
    model = client.config.model
    if model not in served:
        return stop(finding("MODEL_NOT_SERVED", model=model, served=served))
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    start = clock()
    try:
        resp = client.post_json("/chat/completions", payload)
    except TransportError as err:
        return stop(_transport_finding(client, err))
    latency = round(clock() - start, 3)
    if resp.status != 200:
        return stop(_status_finding(client, resp, "/chat/completions"))
    try:
        result = parse_chat(resp.json)
    except ContractError as err:
        return stop(finding("CONTRACT", detail=str(err)))
    return PreflightReport(True, [], served, latency, result.content)


def compare_endpoints(llm: Any, hosted: Optional[dict] = None) -> list:
    """Provided: stub, self-hosted, and hosted side by side (nim_views.py)."""
    return nim_views.compare_endpoints(sys.modules[__name__], llm, hosted)


def diagnosis_table(llm: Any = None) -> list:
    """Seven deployments and what preflight says about each."""
    return nim_views.diagnosis_table(sys.modules[__name__], llm)


def report(llm: Any = None) -> None:
    """The Analyst path report."""
    nim_views.report(sys.modules[__name__], llm)


def main() -> None:
    """The We Do walkthrough, then which TODOs are written."""
    nim_views.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
