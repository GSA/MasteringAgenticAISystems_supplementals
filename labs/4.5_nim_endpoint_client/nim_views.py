"""
Chapter 4.5 Lab: the provided demos and printed tables. Do not edit.

`starter.py` and `solution.py` call these. Functions that exercise your code take
the module as `impl`, so the tables always show what your own functions do.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, cast
from urllib.parse import urlsplit

from nim_env import (
    ENDPOINTS,
    GPUS,
    MANIFEST,
    MODEL,
    UNUSED,
    ContractError,
    EndpointError,
    FakeClock,
    NimClient,
    NimStub,
    NotReady,
    TransportError,
    catalog_config,
    check_answer,
    diagnosis_cases,
    grant_messages,
    make_client,
    parse_chat,
    profile_table,
)

_FAILURES = (EndpointError, TransportError, ContractError)


class Uncached:
    """Send each request to the model, so a printed latency is a real one."""

    def __init__(self, llm: Any):
        self.llm = llm

    def chat(self, messages: list[dict]) -> str:
        return str(self.llm.chat(messages, cache=False))


def print_table(headers: tuple, rows: list) -> None:
    """A plain aligned text table."""
    cells = [[str(c) for c in row] for row in [headers, *rows]]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    for number, row in enumerate(cells):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if number == 0:
            print("  ".join("-" * w for w in widths))


# ---------------------------------------------------------------------------
# We Do (these work before you write any code)
# ---------------------------------------------------------------------------


def tour_stub(llm: Any) -> None:
    """We Do 1: walk through the routes a NIM serves."""
    clock = FakeClock()
    stub = NimStub(llm, load_seconds=12.0, clock=clock)
    client = NimClient(catalog_config("stub"), transport=stub.transport)
    print("A model that takes 12 s to load (simulated clock):")
    for _ in range(2):
        live = client.get("/health/live").status
        ready = client.get("/health/ready").status
        print(f"  t={clock():>4.0f} s  /v1/health/live {live}  /ready {ready}")
        clock.advance(12.0)
    for rel in ("/models", "/metadata"):
        print(f"\nGET {client.path(rel)}\n  {json.dumps(client.get(rel).json)}")
    print("\nPOST /v1/chat/completions (one GrantDesk question)")
    if llm is None:
        print("  SKIP: no model backend, so no chat request was sent.")
        return
    payload = {"model": MODEL, "messages": grant_messages("Q2"), "max_tokens": 200}
    reply = client.post_json("/chat/completions", payload)
    print(f"  status {reply.status}, raw JSON:")
    print(json.dumps(reply.json, indent=2))
    if reply.status == 200:
        result = parse_chat(reply.json)
        print(f"Parsed: {result.content!r} (finish_reason={result.finish_reason})")


def serve_and_sdk_demo(llm: Any) -> None:
    """We Do 2: the official OpenAI SDK and our client against the same server."""
    stub = NimStub(None if llm is None else Uncached(llm))
    stub.serve()
    try:
        try:
            import openai  # pylint: disable=import-outside-toplevel
        except ImportError:
            print("SKIP: the openai package is missing (pip install -r ...).")
            return
        print(f"Stand-in NIM listening at {stub.base_url} (this machine only)")
        sdk = openai.OpenAI(
            base_url=stub.base_url, api_key=UNUSED, max_retries=0, timeout=120
        )
        local = NimClient(catalog_config("stub", base_url=stub.base_url), timeout_s=120)
        print(f"  openai SDK lists: {[m.id for m in sdk.models.list()]}")
        listed = local.get("/models").json["data"]
        print(f"  NimClient lists:  {[m['id'] for m in listed]}")
        if llm is None:
            print("SKIP chat: no model backend.")
            return
        messages = grant_messages("Q1")
        try:
            done = sdk.chat.completions.create(
                model=MODEL, messages=cast(Any, messages), max_tokens=200
            )
            print(f"  openai SDK answers: {done.choices[0].message.content}")
            answer = local.chat(messages, max_tokens=200).content
            print(f"  NimClient answers:  {answer}")
        except (openai.OpenAIError, *_FAILURES) as exc:
            print(f"Chat request failed: {type(exc).__name__}: {exc}")
    finally:
        stub.close()


def show_profiles() -> None:
    """We Do 3: the synthetic profile list and what fits each machine."""
    print("Synthetic profiles for the lab (not a real NIM listing):")
    print_table(
        ("profile", "GPU", "GPUs", "precision", "objective", "min GB/GPU"), MANIFEST
    )
    memory = ", ".join(f"{gpu} {gb} GB" for gpu, gb in GPUS.items())
    print(f"\nMemory per GPU: {memory}\n")
    print_table(("GPU", "count", "wanted", "pick", "compatible"), profile_table())


# ---------------------------------------------------------------------------
# Tables that run your code
# ---------------------------------------------------------------------------


def _unfinished(exc: NotImplementedError) -> None:
    print(f"{exc} is not finished yet, so this table cannot be built.")


def _probes(count: int) -> str:
    return f"{count} probe" if count == 1 else f"{count} probes"


def readiness_traces(impl: Any) -> list:
    """Four simulated waits, probing every 5 s."""
    cases = [
        ("loads in 12 s, timeout 180 s", 12, 180, 8000),
        ("loads in 1000 s, timeout 30 s", 1000, 30, 8000),
        ("wrong port, timeout 180 s", 0, 180, 9000),
        ("loads in 240 s, timeout 180 s", 240, 180, 8000),
    ]
    rows = []
    try:
        for label, load, timeout_s, port in cases:
            clock = FakeClock()
            stub = NimStub(None, load_seconds=load, clock=clock)
            config = catalog_config(
                "stub", base_url=f"http://nim-stub.internal:{port}/v1"
            )
            client = NimClient(config, transport=stub.transport)
            try:
                done = impl.wait_until_ready(
                    client, timeout_s, 5, clock=clock, sleep=clock.sleep
                )
                outcome = done.state
            except NotReady as exc:
                done, outcome = exc, f"NotReady {exc.state}"
            rows.append((label, outcome, done.probes, f"{done.waited_s:g}"))
    except NotImplementedError as exc:
        _unfinished(exc)
        return []
    print_table(("scenario", "outcome", "probes", "waited s"), rows)
    return rows


def _endpoint_row(
    impl: Any, name: str, llm: Any, hosted: Optional[dict], notes: list
) -> list:
    config = impl.resolve_endpoint(name, env={})  # the catalog, no overrides
    row = [name, urlsplit(config.base_url).netloc, "-", "not run", "-", "-"]
    if name == "hosted":
        if not hosted or not hosted.get("api_key"):
            row[3] = "SKIP (no key)"
            return row
        nvidia = ENDPOINTS["hosted"]["base_url"]
        if str(hosted.get("base_url", "")).rstrip("/") != nvidia:
            row[3] = "SKIP (not an NVIDIA key)"  # never send it to NVIDIA
            return row
        client = make_client(config, api_key=hosted["api_key"])
        notes.append("hosted requests are not counted by labkit")
    elif name == "stub":
        engine = None if llm is None else Uncached(llm)
        client = make_client(config, transport=NimStub(engine).transport)
    else:
        client = make_client(config)
    timeout_s, interval_s = (5, 0.5) if name == "stub" else (30, 1)
    try:
        ready = impl.wait_until_ready(client, timeout_s, interval_s)
    except NotReady as exc:
        row[2] = f"NotReady {exc.state} ({_probes(exc.probes)})"
        return row
    if ready.state == "SKIPPED":
        row[2] = "SKIPPED (no probe)"
    else:
        row[2] = f"{ready.state} ({_probes(ready.probes)})"
    if name == "stub" and llm is None:
        row[3] = "SKIP (no model)"
        return row
    result = impl.preflight(client)
    row[3] = "PASS" if result.ok else "FAIL " + result.findings[0].code
    notes.extend(f"{name}: {item.message}" for item in result.findings)
    if result.latency_s is not None:
        row[4] = f"{result.latency_s:.3f} s"
    if result.ok:
        try:
            answer = impl.ask_grantdesk(client, "Q1")
            row[5] = "yes" if check_answer("Q1", answer) else "no"
        except _FAILURES as exc:
            row[5] = "error"
            notes.append(f"{name}: {type(exc).__name__}: {exc}")
    return row


def compare_endpoints(impl: Any, llm: Any, hosted: Optional[dict] = None) -> list:
    """The same readiness wait, preflight, and agent on all three endpoints."""
    notes: list[str] = []
    try:
        rows = [
            _endpoint_row(impl, name, llm, hosted, notes)
            for name in ("stub", "selfhosted", "hosted")
        ]
    except NotImplementedError as exc:
        _unfinished(exc)
        return []
    print_table(("endpoint", "host", "ready", "preflight", "latency", "Q1 ok"), rows)
    for note in notes:
        print(f"  {note}")
    return rows


def diagnosis_table(impl: Any, llm: Any = None) -> list:
    """Run preflight on seven deployments and name what is wrong with each."""
    rows: list[tuple] = []
    messages: list[str] = []
    engine = None if llm is None else Uncached(llm)
    try:
        for sid, label, config, stub in diagnosis_cases(engine):
            if sid == "S1" and llm is None:
                rows.append((sid, label, "SKIP (no model)", "-"))
                continue
            result = impl.preflight(make_client(config, transport=stub.transport))
            first = None if result.ok else result.findings[0]
            code = "PASS" if first is None else first.code
            rows.append((sid, label, code, "-" if first is None else first.owner))
            messages.extend(f"{sid}: {item.message}" for item in result.findings)
    except NotImplementedError as exc:
        _unfinished(exc)
        return []
    print_table(("#", "scenario", "finding", "owner"), rows)
    print()
    for message in messages:
        print(message)
    return rows


def report(impl: Any, llm: Any = None) -> None:
    """Everything the Analyst path reads."""
    print("1. Readiness waits (simulated clock, one probe every 5 s)\n")
    readiness_traces(impl)
    print("\n2. NIM profiles\n")
    show_profiles()
    print("\n3. One agent, three endpoints\n")
    compare_endpoints(impl, llm)
    print("\n4. Diagnosis table\n")
    diagnosis_table(impl, llm)


def main(impl: Any) -> None:
    """`python3 starter.py`: the We Do steps, then which TODOs are written."""
    print("We Do 3: NIM profiles (no model needed)\n")
    show_profiles()
    import labkit  # pylint: disable=import-outside-toplevel

    print()
    llm = labkit.connect(needs={"text"}, call_budget=16, required=False)
    print("\nWe Do 1: tour a NIM's API\n")
    tour_stub(llm)
    print("\nWe Do 2: same code, two clients\n")
    serve_and_sdk_demo(llm)
    print()
    local = NimClient(catalog_config("stub"), transport=NimStub(None).transport)
    wrong_port = catalog_config("stub", base_url="http://nim-stub.internal:9/v1")
    silent = NimClient(wrong_port, transport=NimStub(None).transport)
    checks: tuple[Callable[[], Any], ...] = (
        lambda: impl.resolve_endpoint("stub", env={}),
        lambda: impl.wait_until_ready(local, timeout_s=1, interval_s=0.5),
        lambda: impl.preflight(silent),
    )
    done = True
    for number, check in enumerate(checks, 1):
        try:
            check()
            print(f"TODO {number}: written (python3 test_lab.py checks it)")
        except NotImplementedError:
            done = False
            print(f"TODO {number}: not finished")
    if done:
        print()
        report(impl, llm)
    if llm is not None:
        labkit.report()
