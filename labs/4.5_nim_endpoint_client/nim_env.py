"""
Chapter 4.5 Lab: the provided environment. Read it if you like; do not edit it.

It holds the endpoint catalog, a small HTTP client with an injectable transport,
the response contract, a stand-in server shaped like a NIM (`NimStub`), the
synthetic profile table, and the fictional GrantDesk FAQ. Standard library only.

The stand-in uses the route names of the NIM for LLMs API reference (2.1.x, read
2026-12-07). Its JSON bodies are this lab's own, and no GPU or NIM runs here.
"""

from __future__ import annotations

import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

# The name the self-hosted NIM (and the stand-in) serves, as in NVIDIA's 2.1.x
# quickstart. NVIDIA's hosted catalog has its own list, which changes often.
MODEL = "meta/llama-3.1-8b-instruct"
# Checked on build.nvidia.com 2026-12-07. If it is retired, pick another there.
HOSTED_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

ENDPOINTS: dict[str, dict[str, str]] = {
    "hosted": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": HOSTED_MODEL,
        "auth": "bearer",
        "health": "none",
    },
    "selfhosted": {
        "base_url": "http://nim-llm.grantdesk.internal:8000/v1",
        "model": MODEL,
        "auth": "none",
        "health": "nim",
    },
    "stub": {
        "base_url": "http://nim-stub.internal:8000/v1",
        "model": MODEL,
        "auth": "none",
        "health": "nim",
    },
}

# Extra request fields one model needs. The hosted model "thinks" by default and
# could spend a small max_tokens before writing any answer, so thinking is off.
REQUEST_EXTRAS: dict[str, dict] = {
    HOSTED_MODEL: {"chat_template_kwargs": {"enable_thinking": False}},
}

GATEWAY_KEY = "grantdesk-gw-key"  # made-up value the stand-in gateway expects
UNUSED = "unused"  # placeholder for SDKs that insist on some key
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


# ---------------------------------------------------------------------------
# Configuration, transport, and client
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EndpointConfig:
    """Everything the agent needs to know about one endpoint."""

    name: str
    base_url: str
    model: str
    auth: str  # "bearer" or "none"
    health: str  # "nim" (has health routes) or "none"


class ConfigError(ValueError):
    """The endpoint configuration cannot work."""


def catalog_config(name: str, **changes: str) -> EndpointConfig:
    """A catalog entry as an EndpointConfig, with no validation."""
    return EndpointConfig(name=name, **{**ENDPOINTS[name], **changes})


@dataclass
class Response:
    """One HTTP response. `json` is None when the body is not JSON."""

    status: int
    json: Any
    text: str


class TransportError(Exception):
    """No HTTP response at all. `kind` is "connect" or "timeout"."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


Transport = Callable[[str, str, dict, Optional[bytes], float], Response]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it could carry the API key to another host."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs


def _response(status: int, raw: bytes) -> Response:
    text = raw.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    return Response(status, body, text)


def urllib_transport(
    method: str, url: str, headers: dict, body: Optional[bytes], timeout: float
) -> Response:
    """Send one real HTTP request. An error status comes back as a Response."""
    if not url.startswith(("http://", "https://")):
        raise TransportError("connect", "unsupported URL scheme")
    handlers: list[Any] = [_NoRedirect()]
    if urlsplit(url).hostname in _LOOPBACK:
        handlers.append(urllib.request.ProxyHandler({}))  # never proxy loopback
    opener = urllib.request.build_opener(*handlers)
    try:
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        with opener.open(request, timeout=timeout) as reply:
            return _response(reply.status, reply.read())
    except urllib.error.HTTPError as exc:
        return _response(exc.code, exc.read())
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TransportError("timeout", "timed out") from None
        raise TransportError("connect", str(exc.reason)) from None
    except TimeoutError:
        raise TransportError("timeout", "timed out") from None
    except (OSError, http.client.HTTPException) as exc:
        raise TransportError("connect", type(exc).__name__) from None
    except ValueError:  # its message could quote a header, so it is dropped
        raise TransportError("connect", "invalid URL or header") from None


class ContractError(ValueError):
    """A 200 response that is not an OpenAI-style chat completion."""


@dataclass
class ChatResult:
    """The parts of a chat completion the agent uses."""

    content: str
    finish_reason: str
    model: str
    prompt_tokens: int
    completion_tokens: int


def parse_chat(body: Any) -> ChatResult:
    """Check a chat completion body against the contract. Extra fields are fine."""
    if not isinstance(body, dict):
        raise ContractError("response is not a JSON object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ContractError("choices missing or empty")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message")
    if not isinstance(message, dict):
        raise ContractError("choices[0].message missing")
    role = message.get("role")
    if role != "assistant":
        raise ContractError(
            f"choices[0].message.role is '{role}', expected 'assistant'"
        )
    content = message.get("content")
    if not isinstance(content, str):
        if not message.get("tool_calls"):
            raise ContractError("choices[0].message.content is not text")
        content = ""
    reason = first.get("finish_reason")
    if reason not in ("stop", "length", "tool_calls"):
        raise ContractError(
            f"choices[0].finish_reason '{reason}' not in stop, length, tool_calls"
        )
    usage = body.get("usage") or {}
    return ChatResult(
        content,
        reason,
        str(body.get("model", "")),
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
    )


class EndpointError(Exception):
    """A chat request got a status other than 200."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class NimClient:
    """A tiny OpenAI-compatible client. The same code serves every endpoint."""

    def __init__(
        self,
        config: EndpointConfig,
        api_key: Optional[str] = None,
        transport: Transport = urllib_transport,
        timeout_s: float = 30.0,
    ):
        self.config = config
        self.timeout_s = timeout_s
        self._api_key = (api_key or "").strip()
        self._transport = transport

    def __repr__(self) -> str:
        state = "set" if self._api_key else "not set"
        return (
            f"NimClient({self.config.name!r}, base_url={self.config.base_url!r}, "
            f"model={self.config.model!r}, api_key={state})"
        )

    @property
    def host_port(self) -> str:
        return urlsplit(self.config.base_url).netloc

    def path(self, rel: str) -> str:
        """The URL path a relative route ends up at, for error messages."""
        return urlsplit(self.config.base_url).path.rstrip("/") + rel

    def _send(
        self, method: str, rel: str, payload: Optional[dict], timeout: Optional[float]
    ) -> Response:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = self.config.base_url + rel
        limit = self.timeout_s if timeout is None else timeout
        return self._transport(method, url, headers, body, limit)

    def get(self, rel: str, timeout: Optional[float] = None) -> Response:
        return self._send("GET", rel, None, timeout)

    def post_json(
        self, rel: str, payload: dict, timeout: Optional[float] = None
    ) -> Response:
        extras = REQUEST_EXTRAS.get(str(payload.get("model")), {})
        return self._send("POST", rel, {**extras, **payload}, timeout)

    def chat(
        self, messages: list[dict], max_tokens: int = 256, **extra: Any
    ) -> ChatResult:
        """One chat completion; raises EndpointError unless the status is 200."""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            **extra,
        }
        reply = self.post_json("/chat/completions", payload)
        if reply.status != 200:
            detail = reply.text[:200]
            if self._api_key:
                detail = reply.text.replace(self._api_key, "***")[:200]
            where = self.path("/chat/completions")
            raise EndpointError(reply.status, f"{reply.status} from {where}: {detail}")
        return parse_chat(reply.json)


def make_client(
    config: EndpointConfig,
    api_key: Optional[str] = None,
    transport: Optional[Transport] = None,
) -> NimClient:
    """Build a client, refusing a bearer endpoint that has no key."""
    if config.auth == "bearer" and not (api_key or "").strip():
        raise ConfigError(
            f"endpoint '{config.name}' needs an API key; add NVIDIA_API_KEY to "
            "Colab Secrets (labkit reads it)"
        )
    return NimClient(config, api_key, transport or urllib_transport)


# ---------------------------------------------------------------------------
# The NIM stand-in
# ---------------------------------------------------------------------------


class FakeClock:
    """A clock that only moves when told to, so waits take no real time."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _error(status: int, message: str, **more: Any) -> tuple[int, dict]:
    return status, {"error": {"message": message, **more, "code": status}}


class NimStub:  # pylint: disable=too-many-instance-attributes
    """A stand-in with a NIM's HTTP routes; `engine.chat(messages)` answers."""

    ROUTES = {
        ("GET", "/v1/health/live"),
        ("GET", "/v1/health/ready"),
        ("GET", "/v1/models"),
        ("GET", "/v1/metadata"),
        ("POST", "/v1/chat/completions"),
    }

    def __init__(  # pylint: disable=too-many-arguments
        self,
        engine: Any,
        *,
        model: str = MODEL,
        load_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        require_key: Optional[str] = None,
        engine_delay_s: float = 0.0,
        mode: str = "openai",
        netloc: str = "nim-stub.internal:8000",
    ):
        self.engine = engine
        self.model = model
        self.load_seconds = load_seconds
        self.require_key = require_key
        self.engine_delay_s = engine_delay_s
        self.mode = mode
        self.netloc = netloc
        self.base_url = f"http://{netloc}/v1"
        self.requests: list[dict] = []
        self._clock = clock
        self._started = clock()
        self._completions = 0
        self._server: Optional[ThreadingHTTPServer] = None

    def transport(
        self,
        method: str,
        url: str,
        headers: dict,
        body: Optional[bytes],
        timeout: float,
    ) -> Response:
        """In-process transport: no sockets. Only `netloc` is listening."""
        del timeout  # nothing here can be slow
        parts = urlsplit(url)
        if parts.netloc != self.netloc:
            raise TransportError("connect", "connection refused")
        status, payload = self._handle(method, parts.path, headers, body)
        return Response(status, payload, json.dumps(payload))

    def _handle(
        self, method: str, path: str, headers: dict, body: Optional[bytes]
    ) -> tuple[int, dict]:
        try:
            data = json.loads(body) if body else None
        except ValueError:
            return _error(400, "request body is not JSON")
        self.requests.append({"method": method, "path": path, "body": data})
        if (method, path) not in self.ROUTES:
            return 404, {"detail": "Not Found"}
        loading = self._clock() - self._started < self.load_seconds
        if path == "/v1/health/live":
            return 200, {"status": "live"}
        if path == "/v1/health/ready":
            if loading:
                return 503, {"status": "loading"}
            return 200, {"status": "ready"}
        given = {k.lower(): v for k, v in headers.items()}.get("authorization")
        if self.require_key and given != f"Bearer {self.require_key}":
            return _error(
                401,
                "Unauthorized: missing or invalid API key",
                type="authentication_error",
            )
        if loading:
            return _error(503, "model is loading")
        if path == "/v1/models":
            entry = {"id": self.model, "object": "model", "created": 0}
            return 200, {
                "object": "list",
                "data": [{**entry, "owned_by": "lab-stub"}],
            }
        if path == "/v1/metadata":
            return 200, {
                "model": self.model,
                "active_profile": "vllm-bf16-tp1-pp1",
                "server": "lab-stub-0.1",
            }
        return self._chat(data)

    def _chat(self, data: Any) -> tuple[int, dict]:
        if not isinstance(data, dict) or not data.get("messages"):
            return _error(400, "messages is required")
        if data.get("model") != self.model:
            return _error(
                404,
                f"The model `{data.get('model')}` does not exist.",
                type="NotFoundError",
            )
        if data.get("stream"):
            return _error(400, "this stand-in does not stream")
        if self.mode == "legacy":  # an old server that is not OpenAI chat format
            choice = {"index": 0, "text": "(legacy completion)"}
            return 200, {
                "object": "text_completion",
                "choices": [{**choice, "finish_reason": "stop"}],
            }
        if self.engine is None:
            return _error(500, "no model backend is connected to this stand-in")
        try:
            text = str(self.engine.chat(data["messages"]))
        except AssertionError:  # a test's scripted engine: let the test see it
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            return _error(500, f"engine failed: {type(exc).__name__}: {exc}"[:300])
        advance = getattr(self._clock, "advance", None)
        if advance is not None:
            advance(self.engine_delay_s)
        self._completions += 1
        sent = sum(len(str(m.get("content", ""))) for m in data["messages"])
        tokens_in, tokens_out = math.ceil(sent / 4), math.ceil(len(text) / 4)
        message = {"role": "assistant", "content": text}
        return 200, {
            "id": f"chatcmpl-stub-{self._completions:04d}",
            "object": "chat.completion",
            "created": 1767225600,
            "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        }

    def serve(self) -> str:
        """Serve the same routes over real HTTP on a free loopback port."""
        stub = self

        class Handler(BaseHTTPRequestHandler):
            """Pass each HTTP request to the stub."""

            def _reply(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                status, payload = stub._handle(  # pylint: disable=protected-access
                    self.command,
                    urlsplit(self.path).path,
                    dict(self.headers.items()),
                    self.rfile.read(length) if length else None,
                )
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _reply
            do_POST = _reply

            def log_message(self, *args: Any) -> None:  # keep output quiet
                return None

        self.close()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        ).start()
        self._server = server
        self.base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        return self.base_url

    def close(self) -> None:
        """Stop the loopback server, if one is running."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# ---------------------------------------------------------------------------
# Readiness and preflight results
# ---------------------------------------------------------------------------


@dataclass
class ReadyReport:
    """How a readiness wait ended well: state is "READY" or "SKIPPED"."""

    state: str
    waited_s: float
    probes: int
    history: list[tuple[float, str]]


class NotReady(Exception):
    """The endpoint never became ready; the fields say what was seen."""

    def __init__(
        self,
        state: str,
        waited_s: float,
        probes: int,
        history: list[tuple[float, str]],
    ):
        super().__init__(f"{state} after {probes} probes and {waited_s:g} s")
        self.state = state
        self.waited_s = waited_s
        self.probes = probes
        self.history = history


@dataclass
class Finding:
    """One named problem, who fixes it, and what to do."""

    code: str
    owner: str
    message: str


_FINDINGS = {
    "UNREACHABLE": (
        "platform",
        "UNREACHABLE: nothing answered at {host_port} ({detail}). Check the port "
        "mapping; NIM serves on 8000 by default (NIM_SERVER_PORT).",
    ),
    "TIMEOUT": (
        "platform",
        "TIMEOUT: {host_port} did not answer within {timeout_s:g} s.",
    ),
    "AUTH": (
        "key owner",
        "AUTH: {status} from {path}. The endpoint rejected the API key. Hosted NIM "
        "needs NVIDIA_API_KEY; NGC_API_KEY only authorizes pulling NIM images and "
        "weights.",
    ),
    "BASE_URL": (
        "app config",
        "BASE_URL: 404 from {path}. base_url must be the OpenAI-compatible root "
        "ending in /v1 (got {base_url}).",
    ),
    "NOT_READY": (
        "platform",
        "NOT_READY: 503 from {path}. The model is still loading; wait for "
        "/v1/health/ready.",
    ),
    "MODEL_NOT_SERVED": (
        "platform",
        "MODEL_NOT_SERVED: '{model}' is not served here. Served: {served}. Set "
        "NIM_MODEL or deploy a profile for this model.",
    ),
    "CONTRACT": ("app config", "CONTRACT: {detail}"),
    "HTTP_ERROR": ("platform", "HTTP_ERROR: {status} from {path}."),
}


def finding(code: str, **fields: Any) -> Finding:
    """Fill the message template for `code`."""
    owner, template = _FINDINGS[code]
    if isinstance(fields.get("served"), list):
        fields["served"] = ", ".join(fields["served"])
    return Finding(code, owner, template.format(**fields))


@dataclass
class PreflightReport:
    """The result of checking one endpoint before sending it real traffic."""

    ok: bool
    findings: list[Finding]
    served: list[str]
    latency_s: Optional[float]
    reply: Optional[str]


def diagnosis_cases(
    engine: Any,
) -> list[tuple[str, str, EndpointConfig, NimStub]]:
    """Seven deployments, one healthy and six broken: (id, label, config, stub)."""
    good = catalog_config("stub")
    wrong_port = catalog_config("stub", base_url="http://nim-stub.internal:9000/v1")
    no_v1 = catalog_config("stub", base_url="http://nim-stub.internal:8000")
    wrong_model = catalog_config("stub", model="meta/llama-3.1-70b-instruct")
    return [
        ("S1", "healthy", good, NimStub(engine)),
        (
            "S2",
            "missing key at the gateway",
            good,
            NimStub(None, require_key=GATEWAY_KEY),
        ),
        ("S3", "port mismatch (9000)", wrong_port, NimStub(None)),
        ("S4", "base URL without /v1", no_v1, NimStub(None)),
        ("S5", "wrong model for the deployment", wrong_model, NimStub(None)),
        (
            "S6",
            "still loading",
            good,
            NimStub(None, load_seconds=240, clock=FakeClock()),
        ),
        ("S7", "not OpenAI-compatible", good, NimStub(None, mode="legacy")),
    ]


# ---------------------------------------------------------------------------
# Synthetic NIM profiles for MODEL (invented values, for the exercise only)
# ---------------------------------------------------------------------------

GPUS = {"T4": 16, "L4": 24, "L40S": 48, "A100": 80, "H100": 80}  # GB per GPU

# (name, GPU family, tensor parallelism, precision, objective, min GB per GPU)
MANIFEST: list[tuple[str, str, int, str, str, int]] = [
    ("tensorrt_llm-h100-fp8-tp1-pp1-latency", "H100", 1, "fp8", "latency", 24),
    ("tensorrt_llm-h100-fp8-tp2-pp1-throughput", "H100", 2, "fp8", "throughput", 24),
    ("tensorrt_llm-a100-bf16-tp1-pp1-throughput", "A100", 1, "bf16", "throughput", 40),
    ("tensorrt_llm-l40s-fp8-tp1-pp1-latency", "L40S", 1, "fp8", "latency", 24),
    ("vllm-bf16-tp1-pp1", "any", 1, "bf16", "generic", 24),
    ("vllm-int4-awq-tp1-pp1", "any", 1, "int4", "memory", 12),
]

PROFILE_CASES = (
    ("T4", 1, "latency"),
    ("L4", 1, "latency"),
    ("A100", 1, "throughput"),
    ("H100", 2, "throughput"),
    ("H100", 1, "throughput"),
)


def pick_profile(
    gpu: str, gpu_count: int, objective: str
) -> tuple[Optional[str], int, list[str]]:
    """(best profile or None, number compatible, why the others were rejected)."""
    if gpu not in GPUS:
        raise ValueError(f"unknown GPU '{gpu}'; choose one of: {', '.join(GPUS)}")
    vram = GPUS[gpu]
    fits: list[tuple[bool, bool, int, int, str]] = []
    rejected: list[str] = []
    for order, (name, family, tp, _, goal, min_gb) in enumerate(MANIFEST):
        if family not in ("any", gpu):
            rejected.append(f"{name}: needs {family}")
        elif tp > gpu_count:
            rejected.append(f"{name}: needs {tp} GPUs")
        elif min_gb > vram:
            rejected.append(f"{name}: needs {min_gb} GB per GPU, has {vram}")
        else:
            generic = not name.startswith("tensorrt_llm")
            fits.append((goal != objective, generic, tp, order, name))
    return (min(fits)[-1] if fits else None), len(fits), rejected


def profile_table() -> list[tuple[str, int, str, Optional[str], int]]:
    """(GPU, count, objective, pick, number compatible) for the lab's cases."""
    rows = []
    for gpu, count, objective in PROFILE_CASES:
        name, fits, _ = pick_profile(gpu, count, objective)
        rows.append((gpu, count, objective, name, fits))
    return rows


# ---------------------------------------------------------------------------
# GrantDesk (fictional State Grants Office)
# ---------------------------------------------------------------------------

GRANT_FAQ = "\n".join(
    [
        "Applications close on March 14, 2027 at 5:00 p.m. Pacific.",
        "The maximum award is $250,000 per applicant, with a 10% local match.",
        "Counties, tribal governments, and special water districts are eligible; "
        "private companies are not.",
    ]
)

QUESTIONS = {
    "Q1": "When do applications for the Community Water Resilience grant close?",
    "Q2": "What is the maximum award?",
    "Q3": "Who is eligible to apply?",
}

_ACCEPT = {
    "Q1": ("march 14",),
    "Q2": ("250,000", "250000", "250k"),
    "Q3": ("tribal",),
}

SMOKE_PROMPT = "Reply with the single word READY."


def grant_messages(qid: str) -> list[dict]:
    """The chat messages for one GrantDesk question."""
    system = (
        "You are GrantDesk, a grants help assistant. Answer in one short sentence, "
        "using only this FAQ.\n" + GRANT_FAQ
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": QUESTIONS[qid]},
    ]


def check_answer(qid: str, text: str) -> bool:
    """True when the answer contains the expected fact."""
    low = text.lower()
    return any(wanted in low for wanted in _ACCEPT[qid])
