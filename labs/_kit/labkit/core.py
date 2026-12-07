"""The LLM object labs use, plus usage counters and the end-of-lab report."""

from __future__ import annotations

import json
import math
import sys
import time
from typing import Any, Dict, Iterator, List, Optional

from .backends import ALL_CAPS, Backend, map_error
from .cache import ResponseCache, cache_enabled_by_default, make_key
from .errors import BudgetExceeded, CapabilityError, LabkitError
from .jsonutil import json_with_retries

usage: Dict[str, float] = {
    "calls": 0,
    "cache_hits": 0,
    "est_tokens_in": 0,
    "est_tokens_out": 0,
    "seconds": 0.0,
}

_METERS: List["Meter"] = []
_CACHE = ResponseCache()


def _warn(message: str) -> None:
    print(f"labkit warning: {message}", file=sys.stderr)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def flatten(messages: List[dict]) -> str:
    """One prompt for backends without a system role or multi-turn history."""
    system = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1 and turns[0]["role"] == "user":
        body = str(turns[0]["content"])
    else:
        label = {"user": "User", "assistant": "Assistant", "tool": "Tool"}
        body = "\n\n".join(
            f"{label.get(m['role'], m['role'].title())}: {m['content']}" for m in turns
        )
        body += "\n\nAssistant:"
    return f"Instructions:\n{system}\n\nTask:\n{body}" if system else body


class Meter:
    """Counters and the call budget shared by an LLM and its with_model() copies."""

    def __init__(self, backend: str, budget: int):
        self.backend = backend
        self.budget = budget
        self.models: List[str] = []
        self.calls = 0
        self.cache_hits = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.estimated = False
        self.seconds = 0.0
        self.warned = False
        self.framework_bypass = False
        _METERS.append(self)

    def check(self) -> None:
        if self.calls >= 2 * self.budget:
            raise BudgetExceeded(
                f"{self.calls} model calls used; the budget is {self.budget} and "
                f"labkit stops at twice that. Check for a runaway loop."
            )

    def count_call(self) -> None:
        self.calls += 1
        usage["calls"] += 1
        if self.calls > self.budget and not self.warned:
            self.warned = True
            _warn(
                f"call budget {self.budget} exceeded; labkit will stop at "
                f"{2 * self.budget} calls"
            )


class LLM:
    """A connected model. See labs/_kit/README.md for the full API."""

    def __init__(
        self, backend: Backend, meter: Meter, default_cache: Optional[bool] = None
    ):
        self._backend = backend
        self._meter = meter
        self._default_cache = default_cache
        self._caps = set(backend.SUPPORTS)
        self._temp_warned = False
        if backend.model not in meter.models:
            meter.models.append(backend.model)
        self.last_usage: Dict[str, Any] = {}

    # -- description -------------------------------------------------------
    @property
    def info(self) -> Dict[str, Any]:
        return {
            "backend": self._backend.name,
            "model": self._backend.model,
            "supports": {cap: cap in self._caps for cap in ALL_CAPS},
        }

    def __repr__(self) -> str:
        return f"<labkit.LLM {self._backend.name}/{self._backend.model}>"

    def models(self) -> List[str]:
        """Models the backend offers."""
        try:
            return list(self._backend.list_models())
        except LabkitError:
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            raise map_error(exc, self._backend.name) from None

    def with_model(self, name: str) -> "LLM":
        """Same backend and counters, different model."""
        twin = type(self._backend)(model=name)
        return LLM(twin, self._meter, self._default_cache)

    # -- internals ---------------------------------------------------------
    def _require(self, cap: str, what: str) -> None:
        if cap not in self._caps:
            raise CapabilityError(
                f"{what} needs a backend with {cap!r}; {self._backend.name} lacks it. "
                f"Connect with needs={{{cap!r}}} or choose another backend."
            )

    def _messages(self, prompt: str, system: Optional[str]) -> List[dict]:
        if "system" not in self._caps:
            if system:
                prompt = f"Instructions:\n{system}\n\nTask:\n{prompt}"
            return [{"role": "user", "content": prompt}]
        msgs = [{"role": "system", "content": system}] if system else []
        return msgs + [{"role": "user", "content": prompt}]

    def _record(
        self, sent: str, reply: str, raw: Optional[dict], seconds: float, cached: bool
    ):
        estimated = raw is None
        if raw is None:
            tin, tout = estimate_tokens(sent), estimate_tokens(reply)
        else:
            tin, tout = int(raw["prompt_tokens"]), int(raw["completion_tokens"])
        self.last_usage = {
            "prompt_tokens": tin,
            "completion_tokens": tout,
            "seconds": round(seconds, 3),
            "cached": cached,
            "estimated": estimated,
        }
        if cached:
            return
        meter = self._meter
        meter.tokens_in += tin
        meter.tokens_out += tout
        meter.seconds += seconds
        meter.estimated = meter.estimated or estimated
        usage["est_tokens_in"] += tin
        usage["est_tokens_out"] += tout
        usage["seconds"] += seconds

    def _use_cache(self, cache: Optional[bool]) -> bool:
        if cache is not None:
            return cache
        if self._default_cache is not None:
            return self._default_cache
        return cache_enabled_by_default()

    def _call(
        self,
        kind: str,
        messages: List[dict],
        cache: Optional[bool],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> tuple:
        sent = json.dumps(messages, ensure_ascii=False)
        key = None
        if self._use_cache(cache):
            key = make_key(
                backend=self._backend.name,
                model=self._backend.model,
                kind=kind,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            hit = _CACHE.get(key)
            if hit is not None:
                self._meter.cache_hits += 1
                usage["cache_hits"] += 1
                self._record(sent, hit, None, 0.0, cached=True)
                return hit, key
        self._meter.check()
        start = time.perf_counter()
        try:
            text, raw = self._backend.complete(
                messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p
            )
        except LabkitError:
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            raise map_error(exc, self._backend.name) from None
        finally:
            self._meter.count_call()
        self._record(sent, text, raw, time.perf_counter() - start, cached=False)
        if key is not None:
            _CACHE.put(key, text)
        return text, key

    def _sampling(self, temperature: Optional[float], top_p: Optional[float]) -> tuple:
        if top_p is not None and "temperature" not in self._caps:
            raise CapabilityError(
                f"top_p is not supported on {self._backend.name}; "
                "connect with needs={'temperature'}"
            )
        if temperature is not None and "temperature" not in self._caps:
            if not self._temp_warned:
                self._temp_warned = True
                _warn(f"{self._backend.name} cannot set temperature; ignoring it")
            temperature = None
        return temperature, top_p

    # -- public calls ------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        cache: Optional[bool] = None,
    ) -> str:
        """One completion. Cached by default; `system` is prepended where needed."""
        temperature, top_p = self._sampling(temperature, top_p)
        text, _ = self._call(
            "generate",
            self._messages(prompt, system),
            cache,
            max_tokens,
            temperature,
            top_p,
        )
        return text

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        *,
        system: Optional[str] = None,
        retries: int = 2,
        cache: Optional[bool] = None,
    ) -> Any:
        """A JSON value that matches `schema`, re-prompting up to `retries` times."""
        keys: List[Optional[str]] = []

        def send(text: str, attempt: int) -> str:
            use = cache if attempt == 0 else False
            raw, key = self._call("generate", self._messages(text, system), use)
            keys.append(key)
            return raw

        def drop_invalid() -> None:
            if keys and keys[-1] is not None:
                _CACHE.delete(keys[-1])

        return json_with_retries(send, prompt, schema, retries, drop_invalid)

    def stream(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield non-empty text chunks. Never cached; counts as one call."""
        messages = self._messages(prompt, system)
        sent = json.dumps(messages, ensure_ascii=False)
        self._meter.check()
        self._meter.count_call()
        start = time.perf_counter()
        parts: List[str] = []
        try:
            for chunk in self._backend.stream(messages, max_tokens=max_tokens):
                if not isinstance(chunk, str) or chunk == "":
                    continue
                parts.append(chunk)
                yield chunk
        except LabkitError:
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            raise map_error(exc, self._backend.name) from None
        finally:
            self._record(
                sent, "".join(parts), None, time.perf_counter() - start, cached=False
            )

    def chat(
        self,
        messages: List[dict],
        *,
        max_tokens: Optional[int] = None,
        cache: Optional[bool] = None,
    ) -> str:
        """Reply to a message history (flattened for backends without roles)."""
        if "system" not in self._caps:
            messages = [{"role": "user", "content": flatten(messages)}]
        text, _ = self._call("chat", messages, cache, max_tokens)
        return text

    def chat_tools(
        self, messages: List[dict], tools: List[dict], tool_choice: Any = None
    ) -> dict:
        """One native tool-calling turn; returns the assistant message dict."""
        self._require("tools", "chat_tools()")
        sent = json.dumps([messages, tools], ensure_ascii=False)
        self._meter.check()
        start = time.perf_counter()
        try:
            reply = self._backend.chat_tools(messages, tools, tool_choice)
        except LabkitError:
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            raise map_error(exc, self._backend.name) from None
        finally:
            self._meter.count_call()
        self._record(
            sent, json.dumps(reply), None, time.perf_counter() - start, cached=False
        )
        return reply

    def generate_vision(
        self, prompt: str, image: bytes, mime: str = "image/png"
    ) -> str:
        """Describe or read an image (needs={'vision'})."""
        self._require("vision", "generate_vision()")
        self._meter.check()
        start = time.perf_counter()
        try:
            text, raw = self._backend.vision(prompt, image, mime)
        except LabkitError:
            raise
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            raise map_error(exc, self._backend.name) from None
        finally:
            self._meter.count_call()
        self._record(prompt, text, raw, time.perf_counter() - start, cached=False)
        return text

    def generate_n(
        self, prompt: str, n: int, *, temperature: float = 0.8, **kwargs: Any
    ) -> List[str]:
        self._require("temperature", "generate_n()")
        kwargs["cache"] = False
        return [
            self.generate(prompt, temperature=temperature, **kwargs) for _ in range(n)
        ]


def note_framework_bypass(llm: Any) -> None:
    meter = getattr(llm, "_meter", None)
    if isinstance(meter, Meter):
        meter.framework_bypass = True


def report() -> None:
    """Print which backend(s) ran and what they used. Call at the end of a lab."""
    if not _METERS:
        print("This lab ran on: no model backend (offline parts only)")
        return
    for m in _METERS:
        model = ", ".join(x for x in m.models if x) or "default model"
        tilde = "~" if m.estimated else ""
        line = (
            f"This lab ran on: {m.backend}/{model} · calls {m.calls} · "
            f"cache hits {m.cache_hits} · {tilde}tokens in {m.tokens_in:,} / "
            f"out {m.tokens_out:,} · wall {m.seconds:.1f} s"
        )
        if m.framework_bypass:
            line += " · framework calls via openai_compatible() not counted by labkit"
        print(line)
