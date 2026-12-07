"""
Chapter 4.5 Lab: Portable NIM Client (starter)

GrantDesk, a fictional grants help assistant, moves from NVIDIA's hosted NIM API
to a NIM container in your own cluster. This file holds the endpoint layer: pick
an endpoint from configuration, wait until it is ready, and check it before any
real traffic. Read lab.md first.

Your job: write the three functions marked TODO 1 to TODO 3. Do not change their
names or signatures, because test_lab.py calls them directly. You may add helper
functions.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are written.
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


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
    raise NotImplementedError("TODO 3")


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
