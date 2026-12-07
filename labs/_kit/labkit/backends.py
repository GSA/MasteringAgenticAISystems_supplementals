"""Model backends. Each one detects itself cheaply and maps provider errors.

A backend receives messages as [{"role": ..., "content": ...}]. Backends
without a system role get one flattened user message from labkit.core.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil

# subprocess runs only the fixed `claude` CLI argv list, never a shell.
import subprocess  # nosec B404
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .errors import (
    AuthError,
    BackendError,
    BackendTimeout,
    BackendUnavailable,
    BadRequest,
    CapabilityError,
    RateLimited,
)
from .keys import get_key, in_colab, register_secret, scrub

ALL_CAPS = (
    "text",
    "stream",
    "system",
    "temperature",
    "json",
    "tools",
    "vision",
    "agent",
)

# Defaults used only when LABKIT_MODEL (or LAB_NVIDIA_MODEL) is unset.
# Provisional: confirm against each provider's live catalog (see README "Verified on").
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
OPENAI_DEFAULT_MODEL = "gpt-5-mini"
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"
# Chosen 2026-12-07 from the public catalog GET /v1/models (32 models, no key used).
NVIDIA_DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
OLLAMA_PREFERRED = ("qwen3", "qwen2.5", "llama3.2", "llama3.1", "mistral", "gemma3")
OLLAMA_URL = "http://localhost:11434"

# K-V4 has not passed yet: colab_ai_ext stays off unless LABKIT_COLAB_EXT=1.
COLAB_EXT_VERIFIED = False

Usage = Optional[Dict[str, int]]


def _param_from(exc: Exception) -> Optional[str]:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        if isinstance(inner, dict) and inner.get("param"):
            return str(inner["param"])
    text = str(exc).lower()
    for name in ("temperature", "top_p", "max_tokens", "tools", "response_format"):
        if name in text:
            return name
    return None


def map_error(exc: Exception, backend: str) -> BackendError:
    """Translate any provider exception into a labkit BackendError subclass."""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    text = str(exc)
    msg = scrub(f"{backend}: {name}: {text}")[:500]
    low = text.lower()
    if status == 429 or "RateLimit" in name:
        return RateLimited(msg, backend)
    if "Timeout" in name:
        return BackendTimeout(msg, backend)
    if "Connection" in name:
        return BackendUnavailable(msg, backend)
    if status in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return AuthError(msg, backend)
    if status in (400, 404, 422) or any(
        k in name for k in ("BadRequest", "NotFound", "UnprocessableEntity")
    ):
        return BadRequest(msg, backend, param=_param_from(exc))
    if isinstance(status, int) and status >= 500:
        return BackendUnavailable(msg, backend)
    if any(k in low for k in ("429", "quota", "resource_exhausted", "rate limit")):
        return RateLimited(msg, backend)
    if "timed out" in low or "timeout" in low:
        return BackendTimeout(msg, backend)
    if any(k in low for k in ("503", "unavailable", "502", "500 ")):
        return BackendUnavailable(msg, backend)
    return BackendError(msg, backend, retryable=False)


def _version_key(model_id: str) -> List[Any]:
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", model_id)]


def pick_flash(model_ids: List[str]) -> Optional[str]:
    """Newest '*flash*' model that is not '-lite' (or a media/live variant)."""
    skip = ("lite", "image", "tts", "audio", "live", "embedding")
    flash = [
        m
        for m in model_ids
        if "flash" in m.lower() and not any(s in m.lower() for s in skip)
    ]
    return max(flash, key=_version_key) if flash else None


class Backend:
    """Interface every backend implements."""

    name = "base"
    SUPPORTS: frozenset = frozenset()

    def __init__(self, model: Optional[str] = None):
        self.model = model or os.environ.get("LABKIT_MODEL") or self.default_model()

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        raise NotImplementedError

    @staticmethod
    def fix() -> str:
        return ""

    def default_model(self) -> str:
        return ""

    def complete(
        self,
        messages: List[dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Tuple[str, Usage]:
        """Return (reply text, usage or None) for one request."""
        raise NotImplementedError

    def stream(
        self, messages: List[dict], max_tokens: Optional[int] = None
    ) -> Iterator[Any]:
        text, _ = self.complete(messages, max_tokens=max_tokens)
        yield text

    def chat_tools(
        self, messages: List[dict], tools: List[dict], tool_choice: Any
    ) -> dict:
        """Native tool calling; backends without it raise CapabilityError."""
        raise CapabilityError(f"{self.name} has no native tool calling")

    def vision(self, prompt: str, image: bytes, mime: str) -> Tuple[str, Usage]:
        """Image input; backends without it raise CapabilityError."""
        raise CapabilityError(f"{self.name} has no image input")

    def list_models(self) -> List[str]:
        return [self.model] if self.model else []

    def openai_params(self) -> Optional[dict]:
        return None


class ColabAI(Backend):
    """google.colab.ai: free, key-free, text-only (no system role or temperature)."""

    name = "colab_ai"
    SUPPORTS = frozenset({"text", "stream"})

    @staticmethod
    def _ai() -> Any:
        # Optional dependency: present only inside Colab.
        # pylint: disable-next=import-outside-toplevel,import-error,no-name-in-module
        from google.colab import ai  # type: ignore

        return ai

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        try:
            cls._ai()
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            return False, "not running in Colab (google.colab.ai not importable)"
        return True, "google.colab.ai is available"

    @staticmethod
    def fix() -> str:
        return "Open the lab in Google Colab with the badge at the top of lab.md."

    def default_model(self) -> str:
        try:
            return pick_flash(list(self._ai().list_models())) or ""
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            return ""  # the library default model

    def _gen(self, prompt: str, stream: bool) -> Any:
        kwargs: Dict[str, Any] = {"stream": stream}
        if self.model:
            kwargs["model_name"] = self.model
        return self._ai().generate_text(prompt, **kwargs)

    def complete(self, messages, max_tokens=None, temperature=None, top_p=None):
        return str(self._gen(messages[-1]["content"], stream=False) or ""), None

    def stream(self, messages, max_tokens=None):
        yield from self._gen(messages[-1]["content"], stream=True)

    def list_models(self):
        return list(self._ai().list_models())


class OpenAICompatible(Backend):
    """Any OpenAI-compatible chat endpoint, through the `openai` SDK."""

    base_url: Optional[str] = None
    key_env = ""
    limit_param = "max_tokens"

    def api_key(self) -> Optional[str]:
        return get_key(self.key_env)

    def _client(self) -> Any:
        import openai  # pylint: disable=import-outside-toplevel

        return openai.OpenAI(
            base_url=self.base_url, api_key=self.api_key(), timeout=120, max_retries=1
        )

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        if not get_key(cls.key_env):
            return False, f"{cls.key_env} not set (environment or Colab Secrets)"
        return True, f"{cls.key_env} is set"

    def _kwargs(self, messages, max_tokens, temperature, top_p) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages}
        if max_tokens is not None:
            kwargs[self.limit_param] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        return kwargs

    def complete(self, messages, max_tokens=None, temperature=None, top_p=None):
        resp = self._client().chat.completions.create(
            **self._kwargs(messages, max_tokens, temperature, top_p)
        )
        usage = None
        if getattr(resp, "usage", None) is not None:
            usage = {
                "prompt_tokens": int(resp.usage.prompt_tokens or 0),
                "completion_tokens": int(resp.usage.completion_tokens or 0),
            }
        return resp.choices[0].message.content or "", usage

    def stream(self, messages, max_tokens=None):
        events = self._client().chat.completions.create(
            stream=True, **self._kwargs(messages, max_tokens, None, None)
        )
        with events:  # closes the connection when the caller stops early
            for chunk in events:
                if chunk.choices:
                    yield chunk.choices[0].delta.content

    def chat_tools(self, messages, tools, tool_choice):
        kwargs = self._kwargs(messages, None, None, None)
        kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        msg = self._client().chat.completions.create(**kwargs).choices[0].message
        calls = [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.function.name,
                    "arguments": c.function.arguments,
                },
            }
            for c in (msg.tool_calls or [])
        ]
        return {"role": "assistant", "content": msg.content, "tool_calls": calls}

    def vision(self, prompt, image, mime):
        url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        return self.complete([{"role": "user", "content": content}])

    def list_models(self):
        return [m.id for m in self._client().models.list()]

    def openai_params(self):
        return {
            "base_url": self.base_url,
            "api_key": self.api_key(),
            "model": self.model,
        }


class Gemini(OpenAICompatible):
    """Google Gemini through its OpenAI-compatible endpoint (free key)."""

    name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    key_env = "GEMINI_API_KEY"
    SUPPORTS = frozenset(
        {"text", "stream", "system", "temperature", "json", "tools", "vision"}
    )

    @staticmethod
    def fix() -> str:
        return (
            "Create a free key at https://aistudio.google.com/apikey, then add it as "
            "GEMINI_API_KEY (Colab: Secrets panel, and allow notebook access; "
            "locally: export GEMINI_API_KEY=...)."
        )

    def default_model(self) -> str:
        try:
            ids = [m.split("/", 1)[-1] for m in self.list_models()]
            return pick_flash(ids) or GEMINI_FALLBACK_MODEL
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            return GEMINI_FALLBACK_MODEL


class Ollama(OpenAICompatible):
    """A local Ollama server: private, no key."""

    name = "ollama"
    base_url = OLLAMA_URL + "/v1"
    SUPPORTS = frozenset({"text", "stream", "system", "temperature", "json", "tools"})

    def api_key(self) -> Optional[str]:
        return "ollama"

    @staticmethod
    def tags() -> List[str]:
        """Names of the models pulled into the local Ollama server."""
        url = OLLAMA_URL + "/api/tags"
        # Fixed http://localhost URL, never user input.
        with urllib.request.urlopen(url, timeout=0.5) as resp:  # nosec B310
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        try:
            models = cls.tags()
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            return False, "no Ollama server at localhost:11434"
        if not models:
            return False, "Ollama is running but no model is pulled"
        return True, f"Ollama has {len(models)} model(s)"

    @staticmethod
    def fix() -> str:
        return "Install Ollama (https://ollama.com), then run: ollama pull qwen3:4b"

    def default_model(self) -> str:
        try:
            models = self.tags()
        except Exception:  # noqa: BLE001  # pylint: disable=broad-except
            return ""
        for family in OLLAMA_PREFERRED:
            for m in models:
                if m.startswith(family):
                    return m
        return models[0] if models else ""

    def list_models(self):
        return self.tags()

    def openai_params(self):
        return {"base_url": self.base_url, "api_key": "ollama", "model": self.model}


class OpenAI(OpenAICompatible):
    """OpenAI's API (paid key)."""

    name = "openai"
    base_url = None
    key_env = "OPENAI_API_KEY"
    limit_param = "max_completion_tokens"
    SUPPORTS = frozenset(
        {"text", "stream", "system", "temperature", "json", "tools", "vision"}
    )

    @staticmethod
    def fix() -> str:
        return "Set OPENAI_API_KEY (a paid API key; a ChatGPT subscription is not one)."

    def default_model(self) -> str:
        return OPENAI_DEFAULT_MODEL

    def openai_params(self):
        return {
            "base_url": "https://api.openai.com/v1",
            "api_key": self.api_key(),
            "model": self.model,
        }


class Nvidia(OpenAICompatible):
    """NVIDIA's hosted API catalog (free developer key)."""

    name = "nvidia"
    base_url = "https://integrate.api.nvidia.com/v1"
    key_env = "NVIDIA_API_KEY"
    SUPPORTS = frozenset({"text", "stream", "system", "temperature", "json", "tools"})

    @staticmethod
    def fix() -> str:
        return "Set NVIDIA_API_KEY (free developer key from https://build.nvidia.com)."

    def default_model(self) -> str:
        return os.environ.get("LAB_NVIDIA_MODEL") or NVIDIA_DEFAULT_MODEL


class ColabAIExt(OpenAICompatible):
    """Experimental: the proxy behind google.colab.ai, via its OpenAI-style API."""

    name = "colab_ai_ext"
    SUPPORTS = frozenset({"text", "stream", "system", "temperature"})

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        flag = os.environ.get("LABKIT_COLAB_EXT", "")
        if flag == "0" or not (COLAB_EXT_VERIFIED or flag == "1"):
            return False, "experimental; off until kit check K-V4 passes"
        if not in_colab() or not os.environ.get("MODEL_PROXY_HOST"):
            return False, "Colab model proxy not found"
        return True, "Colab model proxy found (experimental)"

    @staticmethod
    def fix() -> str:
        return "Optional: in Colab, set LABKIT_COLAB_EXT=1 to try this backend."

    @property
    def base_url(self):  # type: ignore[override]
        return os.environ.get("MODEL_PROXY_HOST", "").rstrip("/") + "/models/openapi"

    def api_key(self) -> Optional[str]:
        # pylint: disable-next=import-outside-toplevel,import-error,no-name-in-module
        from google.colab import ai  # type: ignore

        token = ai._get_model_proxy_token()  # pylint: disable=protected-access
        register_secret(token)
        return token

    def default_model(self) -> str:
        return ColabAI().model


class Anthropic(Backend):
    """Anthropic's Messages API (optional `anthropic` package)."""

    name = "anthropic"
    SUPPORTS = frozenset({"text", "stream", "system", "temperature", "tools", "vision"})

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        if not get_key("ANTHROPIC_API_KEY"):
            return False, "ANTHROPIC_API_KEY not set (environment or Colab Secrets)"
        try:
            # pylint: disable-next=unused-import,import-outside-toplevel
            import anthropic  # type: ignore  # noqa: F401
        except ImportError:
            return (
                False,
                "ANTHROPIC_API_KEY is set but the anthropic package is not installed",
            )
        return True, "ANTHROPIC_API_KEY is set"

    @staticmethod
    def fix() -> str:
        return "Set ANTHROPIC_API_KEY and run: pip install anthropic"

    def default_model(self) -> str:
        return ANTHROPIC_DEFAULT_MODEL

    def _client(self) -> Any:
        import anthropic  # type: ignore  # pylint: disable=import-outside-toplevel

        return anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"), max_retries=1)

    @staticmethod
    def _split(messages: List[dict]) -> Tuple[Optional[str], List[dict]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest: List[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", ""),
                    "content": str(m.get("content", "")),
                }
                rest.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks: List[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for c in m["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": c["id"],
                            "name": c["function"]["name"],
                            "input": json.loads(c["function"]["arguments"] or "{}"),
                        }
                    )
                rest.append({"role": "assistant", "content": blocks})
            else:
                rest.append({"role": m["role"], "content": m["content"]})
        return (system or None), rest

    def _kwargs(self, messages, max_tokens, temperature, top_p) -> Dict[str, Any]:
        system, rest = self._split(messages)
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or 1024,
            "messages": rest,
        }
        if system:
            kwargs["system"] = system
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        return kwargs

    def complete(self, messages, max_tokens=None, temperature=None, top_p=None):
        resp = self._client().messages.create(
            **self._kwargs(messages, max_tokens, temperature, top_p)
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        usage = {
            "prompt_tokens": int(resp.usage.input_tokens),
            "completion_tokens": int(resp.usage.output_tokens),
        }
        return text, usage

    def stream(self, messages, max_tokens=None):
        with self._client().messages.stream(
            **self._kwargs(messages, max_tokens, None, None)
        ) as events:
            yield from events.text_stream

    def chat_tools(self, messages, tools, tool_choice):
        kwargs = self._kwargs(messages, None, None, None)
        kwargs["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object"}),
            }
            for t in tools
        ]
        if tool_choice == "required":
            kwargs["tool_choice"] = {"type": "any"}
        elif isinstance(tool_choice, dict) and "function" in tool_choice:
            kwargs["tool_choice"] = {
                "type": "tool",
                "name": tool_choice["function"]["name"],
            }
        resp = self._client().messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text") or None
        calls = [
            {
                "id": b.id,
                "type": "function",
                "function": {"name": b.name, "arguments": json.dumps(b.input)},
            }
            for b in resp.content
            if b.type == "tool_use"
        ]
        return {"role": "assistant", "content": text, "tool_calls": calls}

    def vision(self, prompt, image, mime):
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": base64.b64encode(image).decode("ascii"),
                },
            },
            {"type": "text", "text": prompt},
        ]
        return self.complete([{"role": "user", "content": content}])

    def list_models(self):
        return [m.id for m in self._client().models.list()]


class ClaudeCode(Backend):
    """The learner's Claude subscription through `claude -p` (agent labs only)."""

    name = "claude_code"
    SUPPORTS = frozenset({"text", "json", "agent"})

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        exe = shutil.which("claude")
        if not exe:
            return False, "the claude CLI is not on PATH"
        try:
            # Fixed argv list, no shell; exe comes from shutil.which.
            done = subprocess.run(  # nosec B603
                [exe, "auth", "status"],
                capture_output=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False, "claude auth status failed to run"
        if done.returncode != 0:
            return False, "claude is not logged in (run: claude, then /login)"
        return True, "claude CLI is logged in"

    @staticmethod
    def fix() -> str:
        return "Install Claude Code and log in; used only by labs with needs={'agent'}."

    def default_model(self) -> str:
        return ""

    def complete(self, messages, max_tokens=None, temperature=None, top_p=None):
        exe = shutil.which("claude") or "claude"
        argv = [exe, "-p", messages[-1]["content"], "--output-format", "json"]
        if self.model:
            argv += ["--model", self.model]
        try:
            # argv list without a shell: the prompt is one argument, never parsed.
            done = subprocess.run(  # nosec B603
                argv, capture_output=True, text=True, timeout=600, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendTimeout("claude_code: timed out", self.name) from exc
        if done.returncode != 0:
            tail = scrub((done.stderr or done.stdout or "")[-300:])
            raise BackendUnavailable(
                f"claude_code: exit {done.returncode}: {tail}", self.name
            )
        data = json.loads(done.stdout)
        if data.get("is_error"):
            raise BackendError(
                scrub(f"claude_code: {str(data.get('result'))[:300]}"), self.name
            )
        raw = data.get("usage") or {}
        usage = None
        if raw:
            usage = {
                "prompt_tokens": int(raw.get("input_tokens", 0)),
                "completion_tokens": int(raw.get("output_tokens", 0)),
            }
        return str(data.get("result", "")), usage


BACKENDS = {
    cls.name: cls
    for cls in (
        ColabAI,
        ColabAIExt,
        Gemini,
        Ollama,
        Nvidia,
        OpenAI,
        Anthropic,
        ClaudeCode,
    )
}
AUTO_ORDER = (
    "colab_ai",
    "colab_ai_ext",
    "gemini",
    "ollama",
    "nvidia",
    "openai",
    "anthropic",
    "claude_code",
)
