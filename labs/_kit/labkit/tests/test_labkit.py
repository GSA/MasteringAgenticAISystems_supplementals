"""labkit's own offline suite (K-V1, K-V6, K-V7, K-V8). No network, no Colab.

Run from the repository root:  python3 -m unittest discover labs/_kit/labkit/tests
"""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import unittest
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest import mock

KIT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if KIT_DIR not in sys.path:
    sys.path.insert(0, KIT_DIR)

# pylint: disable=wrong-import-position,protected-access
import labkit  # noqa: E402
from labkit import backends, core, keys, selection, testing  # noqa: E402
from labkit.backends import Backend  # noqa: E402
from labkit.text import TfidfIndex, tokenize  # noqa: E402

ENV_VARS = keys.KEY_NAMES + (
    "LAB_LLM",
    "LABKIT_MODEL",
    "LABKIT_CACHE",
    "LABKIT_CACHE_DIR",
    "LABKIT_COLAB_EXT",
    "LAB_LIVE",
    "LAB_MODULE",
    "LAB_IMPL",
    "LAB_NVIDIA_MODEL",
)


class FakeBackend(Backend):
    """Scripted in-process backend for testing LLM behavior."""

    name = "fake"
    SUPPORTS = frozenset({"text", "stream", "system", "temperature", "json", "tools"})

    def __init__(self, model: Optional[str] = None):
        super().__init__(model or "fake-model")
        self.replies: List[Any] = []
        self.sent: List[Dict[str, Any]] = []
        self.usage: Optional[Dict[str, int]] = None

    @classmethod
    def detect(cls) -> Tuple[bool, str]:
        return True, "fake"

    def _reply(self) -> Any:
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        return reply

    def complete(self, messages, max_tokens=None, temperature=None, top_p=None):
        self.sent.append(
            {"messages": messages, "temperature": temperature, "top_p": top_p}
        )
        return self._reply(), self.usage

    def stream(self, messages, max_tokens=None):
        self.sent.append({"messages": messages})
        yield from [None, "Hel", "", "lo", None, " world"]

    def chat_tools(self, messages, tools, tool_choice):
        self.sent.append({"messages": messages, "tools": tools})
        return {"role": "assistant", "content": None, "tool_calls": []}


class TextOnlyBackend(FakeBackend):
    name = "textonly"
    SUPPORTS = frozenset({"text", "stream"})


class FakeHTTPError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class KitTestCase(unittest.TestCase):
    """Clean environment, private cache folder, and no meters from other tests."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        env = {k: v for k, v in os.environ.items() if k not in ENV_VARS}
        env["LABKIT_CACHE_DIR"] = self.tmp
        self._env = mock.patch.dict(os.environ, env, clear=True)
        self._env.start()
        core._METERS.clear()
        selection._LAST.clear()

    def tearDown(self) -> None:
        self._env.stop()
        core._METERS.clear()
        selection._LAST.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_llm(
        self, cls: type = FakeBackend, budget: int = 40, cache: Optional[bool] = None
    ) -> Tuple[labkit.LLM, Any]:
        backend = cls()
        return core.LLM(backend, core.Meter(backend.name, budget), cache), backend


@contextlib.contextmanager
def detection(available: Dict[str, bool]) -> Iterator[None]:
    """Patch every backend's detect(); names not listed are unavailable."""
    with contextlib.ExitStack() as stack:
        for name, cls in backends.BACKENDS.items():
            ok = available.get(name, False)
            stack.enter_context(
                mock.patch.object(
                    cls, "detect", staticmethod(lambda ok=ok: (ok, "patched"))
                )
            )
        yield


def captured(fn: Any, *args: Any, **kwargs: Any) -> Tuple[Any, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        value = fn(*args, **kwargs)
    return value, out.getvalue() + err.getvalue()


# ---------------------------------------------------------------- jsonutil
class ExtractJSONTests(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(labkit.extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_with_prose(self):
        text = 'Sure!\n```json\n{"a": [1, 2]}\n```\nDone.'
        self.assertEqual(labkit.extract_json(text), {"a": [1, 2]})

    def test_braces_inside_strings(self):
        text = 'Answer: {"msg": "use } and { freely", "n": 2} trailing'
        self.assertEqual(
            labkit.extract_json(text), {"msg": "use } and { freely", "n": 2}
        )

    def test_skips_unparseable_then_finds_array(self):
        self.assertEqual(labkit.extract_json("{oops} then [1, 2]"), [1, 2])

    def test_no_json_raises_with_raw(self):
        with self.assertRaises(labkit.JSONError) as ctx:
            labkit.extract_json("no json here")
        self.assertEqual(ctx.exception.raw, "no json here")


class ValidateTests(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "required": ["name", "score", "tags"],
        "additionalProperties": False,
        "description": "ignored keyword",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "score": {"type": "number", "minimum": 0, "maximum": 1},
            "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2},
        },
    }

    def test_valid(self):
        obj = {"name": "x", "score": 0.5, "tags": ["a"]}
        self.assertEqual(labkit.validate(obj, self.SCHEMA), [])

    def test_errors_carry_pointer_paths(self):
        obj = {"name": "", "score": 2, "tags": ["c", "a", "b"], "extra": 1}
        errors = labkit.validate(obj, self.SCHEMA)
        joined = "\n".join(errors)
        for fragment in ("/name", "/score", "/tags/0", "/tags:", "/extra"):
            self.assertIn(fragment, joined)

    def test_missing_required(self):
        errors = labkit.validate({"name": "x"}, self.SCHEMA)
        self.assertTrue(any("'score'" in e for e in errors))

    def test_boolean_is_not_a_number(self):
        self.assertTrue(labkit.validate(True, {"type": "number"}))
        self.assertTrue(labkit.validate(True, {"type": "integer"}))
        self.assertEqual(labkit.validate(3.0, {"type": "integer"}), [])

    def test_type_list(self):
        self.assertEqual(labkit.validate(None, {"type": ["string", "null"]}), [])

    def test_never_raises_on_odd_input(self):
        bad_schema: Any = "not a schema"
        self.assertEqual(labkit.validate(object(), bad_schema), [])


# ---------------------------------------------------------------- core LLM
class LLMTests(KitTestCase):
    def test_generate_counts_calls_and_cache_hits(self):
        llm, backend = self.make_llm()
        backend.replies = ["first"]
        self.assertEqual(llm.generate("hi"), "first")
        self.assertEqual(llm.generate("hi"), "first")  # served from cache
        meter = llm._meter
        self.assertEqual((meter.calls, meter.cache_hits), (1, 1))
        self.assertTrue(llm.last_usage["cached"])
        self.assertEqual(len(backend.sent), 1)

    def test_cache_off_by_env(self):
        os.environ["LABKIT_CACHE"] = "0"
        llm, backend = self.make_llm()
        llm.generate("hi")
        llm.generate("hi")
        self.assertEqual(len(backend.sent), 2)

    def test_estimated_usage(self):
        llm, backend = self.make_llm()
        backend.replies = ["12345678"]
        llm.generate("abcd", cache=False)
        usage = llm.last_usage
        self.assertTrue(usage["estimated"])
        self.assertEqual(usage["completion_tokens"], 2)

    def test_reported_usage(self):
        llm, backend = self.make_llm()
        backend.usage = {"prompt_tokens": 7, "completion_tokens": 3}
        llm.generate("abcd", cache=False)
        self.assertFalse(llm.last_usage["estimated"])
        self.assertEqual(llm.last_usage["prompt_tokens"], 7)

    def test_system_prepended_without_system_role(self):
        llm, backend = self.make_llm(TextOnlyBackend)
        llm.generate("Do it", system="Be brief", cache=False)
        sent = backend.sent[0]["messages"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["content"], "Instructions:\nBe brief\n\nTask:\nDo it")

    def test_system_role_kept_when_supported(self):
        llm, backend = self.make_llm()
        llm.generate("Do it", system="Be brief", cache=False)
        roles = [m["role"] for m in backend.sent[0]["messages"]]
        self.assertEqual(roles, ["system", "user"])

    def test_chat_flattens_history(self):
        llm, backend = self.make_llm(TextOnlyBackend)
        llm.chat(
            [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "A1"},
                {"role": "user", "content": "Q2"},
            ],
            cache=False,
        )
        content = backend.sent[0]["messages"][0]["content"]
        self.assertEqual(
            content,
            "Instructions:\nS\n\nTask:\nUser: Q1\n\nAssistant: A1\n\n"
            "User: Q2\n\nAssistant:",
        )

    def test_temperature_ignored_with_one_warning(self):
        llm, backend = self.make_llm(TextOnlyBackend)
        _, output = captured(llm.generate, "a", temperature=0.2, cache=False)
        _, again = captured(llm.generate, "b", temperature=0.2, cache=False)
        self.assertIn("cannot set temperature", output)
        self.assertEqual(again, "")
        self.assertIsNone(backend.sent[0]["temperature"])
        self.assertFalse(llm.info["supports"]["temperature"])

    def test_top_p_unsupported_raises(self):
        llm, _ = self.make_llm(TextOnlyBackend)
        with self.assertRaises(labkit.CapabilityError):
            llm.generate("a", top_p=0.5)

    def test_capability_errors(self):
        llm, _ = self.make_llm(TextOnlyBackend)
        with self.assertRaises(labkit.CapabilityError):
            llm.chat_tools([{"role": "user", "content": "x"}], [])
        with self.assertRaises(labkit.CapabilityError):
            llm.generate_n("x", 2)
        with self.assertRaises(labkit.CapabilityError):
            llm.generate_vision("x", b"")

    def test_stream_drops_empty_chunks_and_skips_cache(self):
        llm, _ = self.make_llm()
        chunks = list(llm.stream("hi"))
        self.assertEqual(chunks, ["Hel", "lo", " world"])
        list(llm.stream("hi"))
        self.assertEqual((llm._meter.calls, llm._meter.cache_hits), (2, 0))

    def test_generate_json_retries_then_succeeds(self):
        llm, backend = self.make_llm()
        schema = {"type": "object", "required": ["a"]}
        backend.replies = ["not json", '{"b": 1}', '{"a": 1}']
        self.assertEqual(llm.generate_json("give", schema), {"a": 1})
        self.assertEqual(llm._meter.calls, 3)
        last_prompt = backend.sent[-1]["messages"][-1]["content"]
        self.assertIn("missing required property 'a'", last_prompt)

    def test_generate_json_exhaustion_raises(self):
        llm, backend = self.make_llm()
        backend.replies = ["x", "y"]
        with self.assertRaises(labkit.JSONError) as ctx:
            llm.generate_json("give", {"type": "object"}, retries=1)
        self.assertEqual(ctx.exception.raw, "y")

    def test_invalid_json_reply_is_not_cached(self):
        llm, backend = self.make_llm()
        backend.replies = ["bad", '{"a": 1}', '{"a": 2}']
        llm.generate_json("give", {"type": "object"})
        self.assertEqual(llm.generate_json("give", {"type": "object"}), {"a": 2})

    def test_budget_warns_then_raises_at_2x_plus_1(self):  # K-V7
        llm, _ = self.make_llm(budget=3)
        _, output = captured(lambda: [llm.generate(f"p{i}") for i in range(6)])
        self.assertEqual(output.count("call budget 3 exceeded"), 1)
        with self.assertRaises(labkit.BudgetExceeded):
            llm.generate("p6")
        self.assertEqual(llm._meter.calls, 6)

    def test_cache_hits_do_not_spend_budget(self):
        llm, _ = self.make_llm(budget=1)
        for _ in range(5):
            llm.generate("same")
        self.assertEqual(llm._meter.calls, 1)

    def test_with_model_shares_counters(self):
        llm, _ = self.make_llm()
        other = llm.with_model("lite")
        other.generate("x", cache=False)
        llm.generate("y", cache=False)
        self.assertEqual(llm._meter.calls, 2)
        self.assertEqual(other.info["model"], "lite")

    def test_provider_errors_are_mapped(self):
        llm, backend = self.make_llm()
        backend.replies = [FakeHTTPError("slow down", 429)]
        with self.assertRaises(labkit.RateLimited) as ctx:
            llm.generate("x", cache=False)
        self.assertTrue(ctx.exception.retryable)
        self.assertEqual(ctx.exception.backend, "fake")

    def test_report_lines(self):
        llm, _ = self.make_llm()
        llm.generate("x")
        llm.generate("x")
        _, output = captured(labkit.report)
        self.assertIn(
            "This lab ran on: fake/fake-model · calls 1 · cache hits 1", output
        )
        self.assertIn("~tokens in", output)


class MapErrorTests(unittest.TestCase):
    def check(self, exc: Exception, expected: type, retryable: bool) -> Any:
        mapped = backends.map_error(exc, "b")
        self.assertIsInstance(mapped, expected)
        self.assertEqual(mapped.retryable, retryable)
        return mapped

    def test_status_codes(self):
        self.check(FakeHTTPError("x", 429), labkit.RateLimited, True)
        self.check(FakeHTTPError("x", 401), labkit.AuthError, False)
        self.check(FakeHTTPError("x", 503), labkit.BackendUnavailable, True)
        mapped = self.check(
            FakeHTTPError("temperature is not supported", 400), labkit.BadRequest, False
        )
        self.assertEqual(mapped.param, "temperature")

    def test_names_and_text(self):
        class APITimeoutError(Exception):
            pass

        class APIConnectionError(Exception):
            pass

        self.check(APITimeoutError("t"), labkit.BackendTimeout, True)
        self.check(APIConnectionError("c"), labkit.BackendUnavailable, True)
        self.check(RuntimeError("RESOURCE_EXHAUSTED quota"), labkit.RateLimited, True)
        self.check(RuntimeError("weird"), labkit.BackendError, False)

    def test_pick_flash(self):
        ids = [
            "gemini-2.5-flash",
            "gemini-3-flash",
            "gemini-3-flash-lite",
            "gemini-3-pro",
        ]
        self.assertEqual(backends.pick_flash(ids), "gemini-3-flash")
        self.assertIsNone(backends.pick_flash(["gemini-3-pro"]))


class AnthropicConversionTests(unittest.TestCase):
    def test_split_tools_and_system(self):
        system, rest = backends.Anthropic._split(
            [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "Q"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "t1", "function": {"name": "f", "arguments": '{"x": 1}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "42"},
            ]
        )
        self.assertEqual(system, "S")
        self.assertEqual(rest[1]["content"][0]["input"], {"x": 1})
        self.assertEqual(rest[2]["content"][0]["tool_use_id"], "t1")


# ---------------------------------------------------------------- selection
class SelectionTests(KitTestCase):
    def setUp(self) -> None:
        super().setUp()
        os.environ["LABKIT_MODEL"] = "test-model"  # no model listing calls

    def test_auto_order_prefers_colab_ai(self):
        with detection({"colab_ai": True, "gemini": True}):
            result = selection.select({"text"})
        self.assertEqual(result["choice"], "colab_ai")

    def test_needs_filter_skips_colab_ai(self):
        with detection({"colab_ai": True, "gemini": True}):
            result = selection.select({"temperature"})
        self.assertEqual(result["choice"], "gemini")
        rows = {name: status for name, status, _ in result["rows"]}
        self.assertEqual(rows["colab_ai"], "skipped")

    def test_claude_code_only_for_agent_and_small_budgets(self):
        with detection({"claude_code": True}):
            self.assertIsNone(selection.select({"text"})["choice"])
            self.assertEqual(selection.select({"agent"})["choice"], "claude_code")
            self.assertIsNone(selection.select({"agent"}, call_budget=41)["choice"])

    def test_prefer_named_backend_and_fallback_warning(self):
        with detection({"colab_ai": True, "nvidia": True}):
            self.assertEqual(
                selection.select({"text"}, prefer="nvidia")["choice"], "nvidia"
            )
        with detection({"colab_ai": True}):
            result = selection.select({"text"}, prefer="nvidia")
        self.assertEqual(result["choice"], "colab_ai")
        self.assertTrue(result["warnings"])

    def test_prefer_private_uses_only_ollama(self):
        with detection({"colab_ai": True}):
            self.assertIsNone(selection.select({"text"}, prefer="private")["choice"])
        with detection({"ollama": True}):
            self.assertEqual(
                selection.select({"text"}, prefer="private")["choice"], "ollama"
            )

    def test_lab_llm_override_and_loud_failure(self):
        os.environ["LAB_LLM"] = "gemini"
        with detection({"colab_ai": True, "gemini": True}):
            self.assertEqual(selection.select({"text"})["choice"], "gemini")
        with detection({"colab_ai": True}):
            with self.assertRaises(labkit.NoBackend):
                selection.select({"text"})
        os.environ["LAB_LLM"] = "colab_ai"
        with detection({"colab_ai": True}):
            with self.assertRaises(labkit.NoBackend):
                selection.select({"tools"})

    def test_unknown_need_is_an_error(self):
        with self.assertRaises(ValueError):
            selection.select({"telepathy"})

    def test_no_backend_raises_with_fixes(self):  # K-V6
        with detection({}):
            with self.assertRaises(labkit.NoBackend) as ctx:
                captured(labkit.connect, needs={"text"})
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        self.assertIn("ollama pull", str(ctx.exception))

    def test_no_backend_optional_returns_none(self):  # K-V6
        with detection({}):
            llm, output = captured(labkit.connect, needs={"text"}, required=False)
        self.assertIsNone(llm)
        self.assertIn("SKIP", output)

    def test_live_llm_skips(self):  # K-V6
        llm, output = captured(testing.live_llm)
        self.assertIsNone(llm)
        self.assertIn("SKIP live tests: run with --live", output)
        os.environ["LAB_LIVE"] = "1"
        with detection({}):
            llm, output = captured(testing.live_llm)
        self.assertIsNone(llm)
        self.assertIn("SKIP", output)

    def test_connect_returns_llm(self):
        with detection({"gemini": True}):
            llm, output = captured(labkit.connect, needs={"json"}, call_budget=12)
        self.assertEqual(llm.info["backend"], "gemini")
        self.assertEqual(llm.info["model"], "test-model")
        self.assertIn("call budget 12", output)

    def test_colab_ext_off_by_default(self):
        ok, reason = backends.ColabAIExt.detect()
        self.assertFalse(ok)
        self.assertIn("K-V4", reason)

    def test_key_backends_unavailable_without_keys(self):
        for cls in (
            backends.Gemini,
            backends.OpenAI,
            backends.Nvidia,
            backends.Anthropic,
        ):
            self.assertFalse(cls.detect()[0], cls.name)
        os.environ["GEMINI_API_KEY"] = "test-gemini-key-value"
        self.assertTrue(backends.Gemini.detect()[0])

    def test_ollama_unreachable(self):
        with mock.patch.object(backends.Ollama, "tags", side_effect=OSError("refused")):
            self.assertFalse(backends.Ollama.detect()[0])

    def test_adapter_params(self):
        with detection({"colab_ai": True}):
            llm, _ = captured(labkit.connect)
        self.assertIsNone(labkit.openai_compatible(llm))
        with detection({"ollama": True}):
            llm, _ = captured(labkit.connect, prefer="private")
        params = labkit.openai_compatible(llm)
        self.assertEqual(params["base_url"], "http://localhost:11434/v1")
        _, output = captured(labkit.report)
        self.assertIn("not counted by labkit", output)


class SecretsTests(KitTestCase):  # K-V8
    SECRETS = {
        "GEMINI_API_KEY": "AIzaTESTgeminiSECRET123",
        "OPENAI_API_KEY": "sk-TESTopenaiSECRET456",
        "ANTHROPIC_API_KEY": "sk-ant-TESTanthropicSECRET789",
        "NVIDIA_API_KEY": "nvapi-TESTnvidiaSECRET000",
    }

    def test_no_key_in_any_output(self):
        os.environ.update(self.SECRETS)
        os.environ["LABKIT_MODEL"] = "test-model"
        texts: List[str] = []
        with detection({"gemini": True, "openai": True}):
            llm, output = captured(labkit.connect)
            texts.append(output)
            texts.append(captured(labkit.doctor)[1])
        texts.append(repr(llm) + str(llm.info))
        for secret in self.SECRETS.values():
            mapped = backends.map_error(
                FakeHTTPError(f"bad key {secret}", 401), "gemini"
            )
            texts.append(str(mapped))
        fake, backend = self.make_llm()
        backend.replies = [RuntimeError(f"echo {self.SECRETS['OPENAI_API_KEY']}")]
        try:
            fake.generate("x", cache=False)
        except labkit.BackendError as exc:
            texts.append(str(exc))
        texts.append(captured(labkit.report)[1])
        joined = "\n".join(texts)
        self.assertIn("GEMINI_API_KEY set", joined)
        for secret in self.SECRETS.values():
            self.assertNotIn(secret, joined)


# ---------------------------------------------------------------- testing
class ScriptedLLMTests(unittest.TestCase):
    def test_records_and_exhausts(self):
        llm = testing.ScriptedLLM(["a", "b"])
        self.assertEqual(
            llm.generate("p1", system="s", temperature=0.1, cache=False), "a"
        )
        self.assertEqual(llm.chat([{"role": "user", "content": "p2"}]), "b")
        self.assertEqual(llm.prompts, ["p1", "p2"])
        with self.assertRaises(testing.ScriptExhausted):
            llm.generate("p3")
        self.assertTrue(issubclass(testing.ScriptExhausted, AssertionError))

    def test_generate_json_consumes_next_reply_on_retry(self):
        llm = testing.ScriptedLLM(["nope", '{"a": 1}'])
        self.assertEqual(
            llm.generate_json("x", {"type": "object", "required": ["a"]}), {"a": 1}
        )
        self.assertEqual(llm.remaining, 0)
        with self.assertRaises(labkit.JSONError):
            testing.ScriptedLLM(["x", "y", "z"]).generate_json("x", {"type": "object"})

    def test_last_usage_and_override(self):
        llm = testing.ScriptedLLM(["12345678"], usage=[{"seconds": 1.5}])
        llm.generate("abcd")
        self.assertEqual(llm.last_usage["completion_tokens"], 2)
        self.assertEqual(llm.last_usage["seconds"], 1.5)
        self.assertTrue(llm.last_usage["estimated"])

    def test_callable_stream_and_tools(self):
        llm = testing.ScriptedLLM(lambda p: p.upper())
        self.assertEqual("".join(llm.stream("a b")), "A B")
        tools = testing.ScriptedLLM(['{"tool_calls": [{"id": "1"}]}'])
        reply = tools.chat_tools([{"role": "user", "content": "x"}], [])
        self.assertEqual(reply["tool_calls"], [{"id": "1"}])


class HelperTests(KitTestCase):
    def test_load_impl_reads_lab_module_then_alias(self):
        for name in ("lk_starter_mod", "lk_solution_mod"):
            with open(
                os.path.join(self.tmp, f"{name}.py"), "w", encoding="utf-8"
            ) as fh:
                fh.write(f"WHO = {name!r}\n")
        sys.path.insert(0, self.tmp)
        try:
            os.environ["LAB_IMPL"] = "lk_starter_mod"
            self.assertEqual(testing.load_impl().WHO, "lk_starter_mod")
            os.environ["LAB_MODULE"] = "lk_solution_mod"
            self.assertEqual(testing.load_impl().WHO, "lk_solution_mod")
        finally:
            sys.path.remove(self.tmp)
            for name in ("lk_starter_mod", "lk_solution_mod"):
                sys.modules.pop(name, None)

    def test_at_least_early_exit(self):
        results = iter([True, True, False])
        self.assertEqual(
            testing.at_least(2, 3, lambda: next(results)), (2, 2, [True, True])
        )
        results = iter([False, False, True])
        passes, run, _ = testing.at_least(2, 3, lambda: next(results))
        self.assertEqual((passes, run), (0, 2))
        passes, run, details = testing.at_least(1, 2, lambda: (False, "why"))
        self.assertEqual((passes, run, details), (0, 2, ["why", "why"]))

    def test_run_tests_in_kernel(self):
        path = os.path.join(self.tmp, "test_lab.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(
                textwrap.dedent(
                    """
                    import os, unittest
                    class T(unittest.TestCase):
                        def test_live_flag(self):
                            self.assertEqual(os.environ.get("LAB_LIVE"), "1")
                    """
                )
            )
        ok, _ = captured(testing.run_tests_in_kernel, path, live=True)
        self.assertTrue(ok)
        self.assertNotIn("LAB_LIVE", os.environ)
        ok, _ = captured(testing.run_tests_in_kernel, path)
        self.assertFalse(ok)


# ---------------------------------------------------------------- text
class TextTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(
            tokenize("The Cat's dog, and NOT-a bird!"), ["cat", "s", "dog", "bird"]
        )

    def test_tfidf_exact_values(self):
        index = TfidfIndex({"b": "cat", "a": "cat dog"})
        # idf(cat)=1, idf(dog)=ln(3/2)+1; |a| = sqrt(1 + idf(dog)^2)
        self.assertEqual(index.search("cat"), [("b", 1.0), ("a", 0.579739)])
        self.assertEqual(index.search("dog"), [("a", 0.814802)])
        self.assertEqual(index.scores("dog"), {"b": 0.0, "a": 0.814802})
        self.assertEqual(index.search("unknown words"), [])

    def test_ties_break_by_doc_id(self):
        index = TfidfIndex({"z": "alpha", "m": "alpha", "a": "beta"})
        self.assertEqual([d for d, _ in index.search("alpha")], ["m", "z"])

    def test_bm25_exact_value(self):
        index = TfidfIndex({"b": "cat", "a": "cat dog"})
        # idf = ln(2); norm = 1.5*(0.25 + 0.75*2/1.5); score = ln2*2.5/(1+norm)
        self.assertEqual(index.bm25("dog"), [("a", 0.602737)])
        self.assertEqual(len(index.bm25("cat")), 2)


# ---------------------------------------------------------------- openai SDK path
def _chunk(content: str) -> bytes:
    body = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


class FakeOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible /v1/chat/completions on 127.0.0.1."""

    requests: List[dict] = []

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Keep test output quiet."""

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
        """Answer completion, stream, tool, and error requests."""
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length) or b"{}")
        self.requests.append(req)
        if req.get("temperature") == 9:
            error = {"error": {"message": "bad temperature", "param": "temperature"}}
            self._send(400, json.dumps(error).encode(), "application/json")
            return
        if req.get("stream"):
            body = _chunk("Hel") + _chunk("lo") + b"data: [DONE]\n\n"
            self._send(200, body, "text/event-stream")
            return
        message: Dict[str, Any] = {"role": "assistant", "content": "hello"}
        if req.get("tools"):
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": "x"}'},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
        reply = {
            "id": "r",
            "object": "chat.completion",
            "created": 0,
            "model": req.get("model", "m"),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
        }
        self._send(200, json.dumps(reply).encode(), "application/json")


class LocalOpenAI(backends.OpenAICompatible):
    name = "local"
    key_env = "LOCAL_FAKE_KEY"
    SUPPORTS = backends.Gemini.SUPPORTS

    def default_model(self) -> str:
        return "local-model"


@unittest.skipUnless(importlib.util.find_spec("openai"), "openai not installed")
class OpenAISDKTests(KitTestCase):
    """Exercises OpenAICompatible through the real openai SDK, offline."""

    server: http.server.HTTPServer
    thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.HTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        LocalOpenAI.base_url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        super().setUp()
        os.environ["LOCAL_FAKE_KEY"] = "local-fake-key-0000"
        FakeOpenAIHandler.requests.clear()

    def test_generate_usage_and_system_role(self):
        llm, _ = self.make_llm(LocalOpenAI)
        reply = llm.generate("hi", system="S", max_tokens=5, temperature=0.3)
        self.assertEqual(reply, "hello")
        self.assertFalse(llm.last_usage["estimated"])
        self.assertEqual(llm.last_usage["prompt_tokens"], 11)
        sent = FakeOpenAIHandler.requests[-1]
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user"])
        self.assertEqual((sent["max_tokens"], sent["temperature"]), (5, 0.3))

    def test_stream(self):
        llm, _ = self.make_llm(LocalOpenAI)
        self.assertEqual(list(llm.stream("hi")), ["Hel", "lo"])

    def test_stream_closed_early_closes_the_connection(self):
        import openai  # pylint: disable=import-outside-toplevel

        llm, _ = self.make_llm(LocalOpenAI)
        closed = []
        original = openai.Stream.close

        def spy(stream):
            closed.append(True)
            original(stream)

        with mock.patch.object(openai.Stream, "close", spy):
            chunks = llm.stream("hi")
            self.assertEqual(next(chunks), "Hel")
            self.assertEqual(closed, [])
            chunks.close()
            self.assertEqual(closed, [True])

    def test_chat_tools(self):
        llm, _ = self.make_llm(LocalOpenAI)
        tool = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
        reply = llm.chat_tools([{"role": "user", "content": "x"}], [tool], "required")
        self.assertEqual(reply["tool_calls"][0]["function"]["name"], "lookup")
        self.assertEqual(FakeOpenAIHandler.requests[-1]["tool_choice"], "required")

    def test_provider_rejection_maps_to_bad_request(self):
        llm, _ = self.make_llm(LocalOpenAI)
        with self.assertRaises(labkit.BadRequest) as ctx:
            llm.generate("hi", temperature=9, cache=False)
        self.assertEqual(ctx.exception.param, "temperature")
        self.assertNotIn("local-fake-key-0000", str(ctx.exception))

    def test_openai_compatible_params(self):
        llm, _ = self.make_llm(LocalOpenAI)
        params = labkit.openai_compatible(llm)
        self.assertEqual(params["base_url"], LocalOpenAI.base_url)
        self.assertEqual(params["model"], "local-model")
        self.assertEqual(FakeOpenAIHandler.requests, [])  # no call was made


if __name__ == "__main__":
    unittest.main()
