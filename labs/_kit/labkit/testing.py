"""Test helpers: ScriptedLLM (Layer 1 recorded replies), module loading, live tests."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import math
import os
import re
import sys
import unittest
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

from .backends import ALL_CAPS
from .core import flatten
from .errors import JSONError
from .jsonutil import extract_json, json_with_retries


class ScriptExhausted(AssertionError):
    """A ScriptedLLM was called more times than it has replies."""


Replies = Union[List[str], Callable[[str], str]]


class ScriptedLLM:
    """Recorded replies with the full LLM interface, for deterministic tests.

    `replies` is a list (consumed in order) or a function prompt -> reply.
    Every keyword the real methods take is accepted and ignored.
    """

    def __init__(self, replies: Replies, usage: Optional[List[Dict[str, Any]]] = None):
        self._replies = replies
        self._index = 0
        self._usage = list(usage or [])
        self.prompts: List[str] = []
        self.calls: List[Dict[str, Any]] = []
        self.last_usage: Dict[str, Any] = {}
        self.info = {
            "backend": "scripted",
            "model": "scripted",
            "supports": {cap: True for cap in ALL_CAPS},
        }

    def _next(self, method: str, prompt: str, kwargs: Dict[str, Any]) -> str:
        self.prompts.append(prompt)
        self.calls.append({"method": method, "prompt": prompt, "kwargs": dict(kwargs)})
        if callable(self._replies):
            reply = self._replies(prompt)
        else:
            if self._index >= len(self._replies):
                raise ScriptExhausted(
                    f"ScriptedLLM has {len(self._replies)} replies; call "
                    f"{self._index + 1} ({method}) has none"
                )
            reply = self._replies[self._index]
        self._index += 1
        position = len(self.calls) - 1
        record = {
            "prompt_tokens": math.ceil(len(prompt) / 4),
            "completion_tokens": math.ceil(len(reply) / 4),
            "seconds": 0.0,
            "cached": False,
            "estimated": True,
        }
        if position < len(self._usage):
            record.update(self._usage[position])
        self.last_usage = record
        return reply

    @property
    def remaining(self) -> Optional[int]:
        """Replies not yet used (None for a callable script)."""
        if callable(self._replies):
            return None
        return len(self._replies) - self._index

    def generate(self, prompt: str, **kwargs: Any) -> str:
        return self._next("generate", prompt, kwargs)

    def generate_json(
        self, prompt: str, schema: dict, *, retries: int = 2, **kwargs: Any
    ) -> Any:
        return json_with_retries(
            lambda text, _attempt: self._next("generate_json", text, kwargs),
            prompt,
            schema,
            retries,
        )

    def stream(self, prompt: str, **kwargs: Any) -> Iterator[str]:
        reply = self._next("stream", prompt, kwargs)
        yield from re.findall(r"\S+\s*|\s+", reply)

    def chat(self, messages: List[dict], **kwargs: Any) -> str:
        return self._next("chat", flatten(messages), kwargs)

    def chat_tools(
        self, messages: List[dict], tools: List[dict], tool_choice: Any = None
    ) -> dict:
        """Scripted reply must be JSON: {"content": ..., "tool_calls": [...]}."""
        raw = self._next(
            "chat_tools",
            flatten(messages),
            {"tools": tools, "tool_choice": tool_choice},
        )
        data = extract_json(raw)
        if not isinstance(data, dict):
            raise JSONError("a chat_tools reply must be a JSON object", raw=raw)
        return {
            "role": "assistant",
            "content": data.get("content"),
            "tool_calls": data.get("tool_calls", []),
        }

    def generate_vision(
        self, prompt: str, image: bytes, mime: str = "image/png"
    ) -> str:
        return self._next(
            "generate_vision", prompt, {"mime": mime, "image_bytes": len(image)}
        )

    def generate_n(self, prompt: str, n: int, **kwargs: Any) -> List[str]:
        return [self._next("generate_n", prompt, kwargs) for _ in range(n)]

    def with_model(self, name: str) -> "ScriptedLLM":  # pylint: disable=unused-argument
        return self

    def models(self) -> List[str]:
        return ["scripted"]


def module_name() -> str:
    return os.environ.get("LAB_MODULE", os.environ.get("LAB_IMPL", "starter"))


def load_impl() -> Any:
    """Import the module named by LAB_MODULE (alias LAB_IMPL), default 'starter'."""
    name = module_name()
    if name in sys.modules:
        return importlib.reload(sys.modules[name])
    return importlib.import_module(name)


def live_enabled() -> bool:
    return "--live" in sys.argv or os.environ.get("LAB_LIVE", "") == "1"


def live_llm(needs: Any = ("text",), call_budget: int = 20) -> Any:
    """An LLM for Layer 2 tests (cache off), or None with a printed SKIP reason."""
    if not live_enabled():
        print("SKIP live tests: run with --live (or LAB_LIVE=1) to use a real model")
        return None
    from .selection import connect  # pylint: disable=import-outside-toplevel

    try:
        return connect(
            needs=needs, call_budget=call_budget, required=False, _cache=False
        )
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        print(f"SKIP live tests: {exc}")
        return None


def at_least(k: int, n: int, trial_fn: Callable[[], Any]) -> Tuple[int, int, List[Any]]:
    """Run trial_fn up to n times; stop once k passes are reached or impossible.

    trial_fn returns a bool, or (bool, detail). Returns (passes, trials_run, details).
    """
    passes, details = 0, []
    for run in range(1, n + 1):
        result = trial_fn()
        ok, detail = result if isinstance(result, tuple) else (result, None)
        passes += 1 if ok else 0
        details.append(detail if detail is not None else bool(ok))
        if passes >= k or passes + (n - run) < k:
            return passes, run, details
    return passes, n, details


@contextlib.contextmanager
def _live_env(live: bool) -> Iterator[None]:
    old_env = os.environ.get("LAB_LIVE")
    old_argv = list(sys.argv)
    if live:
        os.environ["LAB_LIVE"] = "1"
    else:
        os.environ.pop("LAB_LIVE", None)
        sys.argv = [a for a in sys.argv if a != "--live"]
    try:
        yield
    finally:
        sys.argv = old_argv
        if old_env is None:
            os.environ.pop("LAB_LIVE", None)
        else:
            os.environ["LAB_LIVE"] = old_env


def run_tests_in_kernel(path: str = "test_lab.py", live: bool = False) -> bool:
    """Run a lab's unittest file inside the notebook kernel; return success.

    Unlike `%run test_lab.py`, this never raises SystemExit, and the tests see
    the kernel's colab_ai credentials.
    """
    with _live_env(live):
        spec = importlib.util.spec_from_file_location("_labkit_test_lab", path)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    return result.wasSuccessful()
