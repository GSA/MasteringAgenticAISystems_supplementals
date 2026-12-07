"""
Chapter 4.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 18 tests and opens no sockets. The five TestGuided tests pass before
you change anything; every other test is named after the TODO it checks. Layer 2
adds two TestLive tests: at most 4 model calls on your backend, plus at most 2 on
NVIDIA's hosted API when NVIDIA_API_KEY is set. Without --live, or without a
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit import openai_compatible  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

# isort: split
import nim_env as env  # noqa: E402

mod = load_impl()

with open(
    os.path.join(HERE, "fixtures", "engine_replies.json"), encoding="utf-8"
) as handle:
    REPLIES = json.load(handle)

FAKE_KEY = "not-a-real-key"
SKIP_LIVE = "no backend; graded result is complete without Layer 2"
AT_8000 = "nim-stub.internal:8000"


def client_for(stub, key=None, **changes):
    """A client wired to an in-process stub (no sockets)."""
    config = env.catalog_config("stub", **changes)
    return env.NimClient(config, key, transport=stub.transport)


def fixed_transport(routes):
    """A transport that answers by path suffix: a status, a body, or an error."""

    def send(method, url, headers, body, timeout):
        del method, headers, body, timeout
        for suffix, outcome in routes.items():
            if url.endswith(suffix):
                if isinstance(outcome, Exception):
                    raise outcome
                status, payload = outcome
                return env.Response(status, payload, json.dumps(payload))
        raise AssertionError(f"unexpected request: {url}")

    return send


def messages_of(report):
    return [item.message for item in report.findings]


class TestGuided(unittest.TestCase):
    """The provided pieces from the We Do section. These pass from the start."""

    def test_stub_contract_chat(self):
        engine = ScriptedLLM([REPLIES["Q1"], "Hello"])
        client = client_for(env.NimStub(engine))
        question = [{"role": "user", "content": env.QUESTIONS["Q1"]}]
        reply = client.post_json(
            "/chat/completions", {"model": env.MODEL, "messages": question}
        )
        self.assertEqual(reply.status, 200)
        self.assertEqual(reply.json["object"], "chat.completion")
        self.assertEqual(reply.json["id"], "chatcmpl-stub-0001")
        result = env.parse_chat(reply.json)
        self.assertEqual(result.content, REPLIES["Q1"])
        self.assertEqual((result.finish_reason, result.model), ("stop", env.MODEL))
        self.assertEqual((result.prompt_tokens, result.completion_tokens), (17, 15))
        short = client.chat([{"role": "user", "content": "Hi"}])
        self.assertEqual((short.prompt_tokens, short.completion_tokens), (1, 2))

    def test_stub_health_and_status_codes(self):
        clock = env.FakeClock()
        engine = ScriptedLLM([])
        stub = env.NimStub(
            engine, load_seconds=12, clock=clock, require_key=env.GATEWAY_KEY
        )
        client = client_for(stub, env.GATEWAY_KEY)
        self.assertEqual(client.get("/health/live").status, 200)
        self.assertEqual(client.get("/health/ready").status, 503)
        self.assertEqual(client.get("/models").status, 503)
        clock.advance(12)
        self.assertEqual(client.get("/health/ready").status, 200)
        self.assertEqual(client.get("/models").json["data"][0]["id"], env.MODEL)
        self.assertEqual(client_for(stub).get("/models").status, 401)
        no_v1 = client_for(stub, env.GATEWAY_KEY, base_url=f"http://{AT_8000}")
        self.assertEqual(no_v1.get("/models").status, 404)
        unknown = client.post_json(
            "/chat/completions",
            {"model": "no-such-model", "messages": [{"role": "user", "content": "x"}]},
        )
        self.assertEqual(unknown.status, 404)
        wrong = client_for(stub, base_url="http://nim-stub.internal:9000/v1")
        with self.assertRaises(env.TransportError) as caught:
            wrong.get("/models")
        self.assertEqual(caught.exception.kind, "connect")
        self.assertEqual(engine.calls, [])

    def test_parse_chat_rejects_broken(self):
        def body(role="assistant", content="ok", finish="stop"):
            message = {"role": role, "content": content}
            return {"choices": [{"message": message, "finish_reason": finish}]}

        cases = [
            ([], "response is not a JSON object"),
            ({"choices": []}, "choices missing or empty"),
            ({"choices": [{"text": "x"}]}, "choices[0].message missing"),
            (
                body(role="user"),
                "choices[0].message.role is 'user', expected 'assistant'",
            ),
            (body(content=None), "choices[0].message.content is not text"),
            (
                body(finish="banana"),
                "choices[0].finish_reason 'banana' not in stop, length, tool_calls",
            ),
        ]
        for broken, message in cases:
            with self.assertRaises(env.ContractError) as caught:
                env.parse_chat(broken)
            self.assertEqual(str(caught.exception), message)
        tool_turn = body(content=None, finish="tool_calls")
        tool_turn["choices"][0]["message"]["tool_calls"] = [{"id": "c1"}]
        self.assertEqual(env.parse_chat(tool_turn).content, "")

    def test_make_client_guards_key(self):
        client = env.make_client(env.catalog_config("hosted"), api_key=FAKE_KEY)
        self.assertNotIn(FAKE_KEY, repr(client))
        self.assertIn("api_key=set", repr(client))
        with self.assertRaises(env.ConfigError) as caught:
            env.make_client(env.catalog_config("hosted"))
        self.assertEqual(
            str(caught.exception),
            "endpoint 'hosted' needs an API key; add NVIDIA_API_KEY to Colab "
            "Secrets (labkit reads it)",
        )

    def test_profile_table(self):
        self.assertEqual(
            [(row[0], row[1], row[3], row[4]) for row in env.profile_table()],
            [
                ("T4", 1, "vllm-int4-awq-tp1-pp1", 1),
                ("L4", 1, "vllm-bf16-tp1-pp1", 2),
                ("A100", 1, "tensorrt_llm-a100-bf16-tp1-pp1-throughput", 3),
                ("H100", 2, "tensorrt_llm-h100-fp8-tp2-pp1-throughput", 4),
                ("H100", 1, "tensorrt_llm-h100-fp8-tp1-pp1-latency", 3),
            ],
        )
        rejected = env.pick_profile("T4", 1, "latency")[2]
        self.assertIn("vllm-bf16-tp1-pp1: needs 24 GB per GPU, has 16", rejected)
        self.assertIn("tensorrt_llm-h100-fp8-tp1-pp1-latency: needs H100", rejected)
        self.assertIn(
            "tensorrt_llm-h100-fp8-tp2-pp1-throughput: needs 2 GPUs",
            env.pick_profile("H100", 1, "throughput")[2],
        )


class TestTodo1ResolveEndpoint(unittest.TestCase):
    """TODO 1: resolve_endpoint."""

    def test_todo1_defaults_and_env_selection(self):
        default = mod.resolve_endpoint(env={})
        self.assertEqual(default, env.catalog_config("stub"))
        self.assertEqual(mod.resolve_endpoint(env={"NIM_ENDPOINT": ""}).name, "stub")
        hosted = mod.resolve_endpoint(env={"NIM_ENDPOINT": "hosted"})
        self.assertEqual(hosted, env.catalog_config("hosted"))
        self.assertEqual((hosted.auth, hosted.health), ("bearer", "none"))
        chosen = mod.resolve_endpoint("stub", env={"NIM_ENDPOINT": "hosted"})
        self.assertEqual(chosen.name, "stub")
        with mock.patch.dict(os.environ, {"NIM_ENDPOINT": "selfhosted"}):
            os.environ.pop("NIM_BASE_URL", None)
            os.environ.pop("NIM_MODEL", None)
            self.assertEqual(mod.resolve_endpoint(), env.catalog_config("selfhosted"))

    def test_todo1_unknown_name(self):
        with self.assertRaises(env.ConfigError) as caught:
            mod.resolve_endpoint("prod", env={})
        self.assertEqual(
            str(caught.exception),
            "unknown endpoint 'prod'; choose one of: hosted, selfhosted, stub",
        )

    def test_todo1_overrides(self):
        before = copy.deepcopy(env.ENDPOINTS)
        config = mod.resolve_endpoint(
            "selfhosted",
            env={"NIM_BASE_URL": "  http://127.0.0.1:5000/v1/ ", "NIM_MODEL": "  "},
        )
        self.assertEqual(config.base_url, "http://127.0.0.1:5000/v1")
        self.assertEqual(config.model, env.MODEL)
        renamed = mod.resolve_endpoint(
            "selfhosted", env={"NIM_MODEL": "example/other-model"}
        )
        self.assertEqual(renamed.model, "example/other-model")
        self.assertEqual(renamed.base_url, before["selfhosted"]["base_url"])
        self.assertEqual(env.ENDPOINTS, before)
        mine = {"lab": dict(before["stub"], base_url="https://example.test/v1/")}
        self.assertEqual(
            mod.resolve_endpoint("lab", env={}, catalog=mine).base_url,
            "https://example.test/v1",
        )

    def test_todo1_bad_urls(self):
        cases = {
            "127.0.0.1:8000/v1": "base_url must start with http:// or https://: "
            "127.0.0.1:8000/v1",
            "http://127.0.0.1:5000": "base_url must end with /v1: "
            "http://127.0.0.1:5000",
        }
        for url, message in cases.items():
            with self.assertRaises(env.ConfigError) as caught:
                mod.resolve_endpoint("stub", env={"NIM_BASE_URL": url})
            self.assertEqual(str(caught.exception), message)


class TestTodo2WaitUntilReady(unittest.TestCase):
    """TODO 2: wait_until_ready (a fake clock, so no real waiting)."""

    def wait(self, client, clock, timeout_s):
        return mod.wait_until_ready(
            client, timeout_s, 5.0, clock=clock, sleep=clock.sleep
        )

    def loading_client(self, load_seconds, **changes):
        clock = env.FakeClock()
        stub = env.NimStub(None, load_seconds=load_seconds, clock=clock)
        return client_for(stub, **changes), clock

    def test_todo2_loads_then_ready(self):
        client, clock = self.loading_client(12)
        report = self.wait(client, clock, 180)
        self.assertEqual(
            (report.state, report.waited_s, report.probes), ("READY", 15.0, 4)
        )
        self.assertEqual(
            report.history,
            [(0.0, "LOADING"), (5.0, "LOADING"), (10.0, "LOADING"), (15.0, "READY")],
        )

    def test_todo2_times_out_while_loading(self):
        client, clock = self.loading_client(1000)
        with self.assertRaises(env.NotReady) as caught:
            self.wait(client, clock, 30)
        gone = caught.exception
        self.assertEqual((gone.state, gone.waited_s, gone.probes), ("LOADING", 30, 7))
        self.assertEqual([t for t, _ in gone.history], [0, 5, 10, 15, 20, 25, 30])
        for bad in ((0, 5), (30, 0), (-1, 5)):
            with self.assertRaises(ValueError):
                mod.wait_until_ready(client, *bad, clock=clock, sleep=clock.sleep)
        broken = env.NimClient(
            env.catalog_config("stub"),
            transport=fixed_transport({"/health/live": (500, {})}),
        )
        clock = env.FakeClock()
        with self.assertRaises(env.NotReady) as caught:
            self.wait(broken, clock, 20)
        self.assertEqual((caught.exception.state, caught.exception.probes), ("DOWN", 5))

    def test_todo2_fails_fast_when_unreachable(self):
        client, clock = self.loading_client(
            0, base_url="http://nim-stub.internal:9000/v1"
        )
        with self.assertRaises(env.NotReady) as caught:
            self.wait(client, clock, 180)
        gone = caught.exception
        self.assertEqual(
            (gone.state, gone.waited_s, gone.probes), ("UNREACHABLE", 10.0, 3)
        )
        # Only 3 silent probes *in a row* give up: two, then an answer, resets.
        silent = env.TransportError("connect", "connection refused")
        script = [silent, silent, 503, silent, silent, 200]
        current = {}

        def flaky(method, url, headers, body, timeout):
            del method, headers, body
            self.assertEqual(timeout, 5)
            if url.endswith("/health/live"):
                current["step"] = script.pop(0)
                if isinstance(current["step"], Exception):
                    raise current["step"]
                return env.Response(200, {}, "{}")
            return env.Response(current["step"], {}, "{}")

        clock = env.FakeClock()
        report = self.wait(
            env.NimClient(env.catalog_config("stub"), transport=flaky), clock, 180
        )
        self.assertEqual((report.state, report.probes), ("READY", 6))

    def test_todo2_no_health_route_is_skipped(self):
        def forbidden(*args):
            raise AssertionError("no request or sleep is allowed here")

        client = env.NimClient(env.catalog_config("hosted"), transport=forbidden)
        report = mod.wait_until_ready(client, sleep=forbidden)
        self.assertEqual(report, env.ReadyReport("SKIPPED", 0.0, 0, []))


class TestTodo3Preflight(unittest.TestCase):
    """TODO 3: preflight. A failing case must never reach the model."""

    def check(self, stub, engine, key=None, **changes):
        report = mod.preflight(client_for(stub, key, **changes))
        self.assertFalse(report.ok)
        self.assertEqual(engine.calls, [])
        return report

    def test_todo3_healthy(self):
        clock = env.FakeClock()
        engine = ScriptedLLM([REPLIES["smoke"]])
        stub = env.NimStub(engine, clock=clock, engine_delay_s=0.8)
        report = mod.preflight(client_for(stub), clock=clock)
        self.assertTrue(report.ok, messages_of(report))
        self.assertEqual(report.findings, [])
        self.assertEqual(report.served, [env.MODEL])
        self.assertEqual(report.latency_s, 0.8)
        self.assertEqual(report.reply, "READY")
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(
            [r["path"] for r in stub.requests],
            ["/v1/models", "/v1/chat/completions"],
        )
        sent = stub.requests[1]["body"]
        self.assertEqual(sent["max_tokens"], 16)
        self.assertEqual(
            sent["messages"], [{"role": "user", "content": env.SMOKE_PROMPT}]
        )

    def test_todo3_auth_and_not_ready(self):
        engine = ScriptedLLM([])
        locked = env.NimStub(engine, require_key=env.GATEWAY_KEY)
        report = self.check(locked, engine)
        self.assertEqual(
            [(f.code, f.owner) for f in report.findings], [("AUTH", "key owner")]
        )
        self.assertTrue(messages_of(report)[0].startswith("AUTH: 401 from /v1/models."))
        loading = env.NimStub(engine, load_seconds=240, clock=env.FakeClock())
        self.assertEqual(
            messages_of(self.check(loading, engine)),
            [
                "NOT_READY: 503 from /v1/models. The model is still loading; wait "
                "for /v1/health/ready."
            ],
        )
        for status, code in ((403, "AUTH"), (500, "HTTP_ERROR")):
            client = env.NimClient(
                env.catalog_config("stub"),
                transport=fixed_transport({"/models": (status, {})}),
            )
            report = mod.preflight(client)
            self.assertEqual([f.code for f in report.findings], [code])
            self.assertIn(str(status), report.findings[0].message)

    def test_todo3_base_url_and_unreachable(self):
        engine = ScriptedLLM([])
        stub = env.NimStub(engine)
        report = self.check(stub, engine, base_url=f"http://{AT_8000}")
        self.assertEqual(
            messages_of(report),
            [
                "BASE_URL: 404 from /models. base_url must be the OpenAI-compatible "
                f"root ending in /v1 (got http://{AT_8000})."
            ],
        )
        report = self.check(stub, engine, base_url="http://nim-stub.internal:9000/v1")
        self.assertEqual(
            messages_of(report),
            [
                "UNREACHABLE: nothing answered at nim-stub.internal:9000 (connection "
                "refused). Check the port mapping; NIM serves on 8000 by default "
                "(NIM_SERVER_PORT)."
            ],
        )
        slow = env.TransportError("timeout", "timed out")
        client = env.NimClient(
            env.catalog_config("stub"),
            transport=fixed_transport({"/models": slow}),
        )
        self.assertEqual(
            messages_of(mod.preflight(client)),
            [f"TIMEOUT: {AT_8000} did not answer within 30 s."],
        )

    def test_todo3_model_not_served(self):
        engine = ScriptedLLM([])
        stub = env.NimStub(engine)
        report = self.check(stub, engine, model="meta/llama-3.1-70b-instruct")
        self.assertEqual(
            messages_of(report),
            [
                "MODEL_NOT_SERVED: 'meta/llama-3.1-70b-instruct' is not served here. "
                f"Served: {env.MODEL}. Set NIM_MODEL or deploy a profile for this "
                "model."
            ],
        )
        self.assertEqual(report.served, [env.MODEL])
        self.assertEqual([r["method"] for r in stub.requests], ["GET"])

    def test_todo3_contract_errors(self):
        engine = ScriptedLLM([])
        report = self.check(env.NimStub(engine, mode="legacy"), engine)
        self.assertEqual(messages_of(report), ["CONTRACT: choices[0].message missing"])
        models = (200, {"data": [{"id": env.MODEL}]})
        cases = [
            (
                {"/models": (200, {"object": "list"})},
                "CONTRACT: GET /models: missing data list",
            ),
            (
                {"/models": models, "/chat/completions": (404, {})},
                "HTTP_ERROR: 404 from /v1/chat/completions.",
            ),
            (
                {"/models": models, "/chat/completions": (503, {})},
                "NOT_READY: 503 from /v1/chat/completions. The model is still "
                "loading; wait for /v1/health/ready.",
            ),
        ]
        for routes, message in cases:
            client = env.NimClient(
                env.catalog_config("stub"), transport=fixed_transport(routes)
            )
            report = mod.preflight(client)
            self.assertFalse(report.ok)
            self.assertEqual(messages_of(report), [message])


class CappedEngine:
    """Counts model calls and refuses to go past the cap."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        if self.calls > self.cap:
            raise AssertionError(f"more than {self.cap} model calls in one test")
        return self.llm.chat(messages, cache=False)


def capped_transport(cap):
    """Real HTTP that allows at most `cap` chat requests."""
    sent = []

    def send(method, url, headers, body, timeout):
        if method == "POST":
            sent.append(url)
            if len(sent) > cap:
                raise AssertionError(f"more than {cap} hosted chat requests")
        return env.urllib_transport(method, url, headers, body, timeout)

    return send


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 4 + 2 model calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=8)

    def test_live_stub_agent(self):
        if self.llm is None:
            self.skipTest(SKIP_LIVE)
        engine = CappedEngine(self.llm, cap=4)  # 1 smoke + at most 3 questions
        client = client_for(env.NimStub(engine, load_seconds=0))
        ready = mod.wait_until_ready(client, timeout_s=5, interval_s=0.5)
        self.assertEqual((ready.state, ready.probes), ("READY", 1))
        report = mod.preflight(client)
        self.assertTrue(report.ok, messages_of(report))
        self.assertTrue((report.reply or "").strip(), "the smoke reply was empty")
        questions = iter(env.QUESTIONS)

        def trial():
            qid = next(questions)
            try:
                answer = mod.ask_grantdesk(client, qid)
            except (env.EndpointError, env.ContractError) as exc:
                return False, f"{qid}: {exc}"
            return env.check_answer(qid, answer), f"{qid}: {answer!r}"

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_hosted_nim(self):
        if self.llm is None:
            self.skipTest(SKIP_LIVE)
        with mock.patch.dict(os.environ, {"LAB_LLM": "nvidia"}):
            nim = live_llm(needs={"text"}, call_budget=4)
        if nim is None:
            self.skipTest("no nvidia backend (NVIDIA_API_KEY); hosted is optional")
        hosted = openai_compatible(nim)
        client = env.make_client(
            mod.resolve_endpoint("hosted", env={}),
            api_key=hosted["api_key"],
            transport=capped_transport(2),
        )
        report = mod.preflight(client)
        self.assertTrue(report.ok, messages_of(report))
        self.assertTrue((report.reply or "").strip(), "the smoke reply was empty")
        answer = mod.ask_grantdesk(client, "Q2")
        self.assertTrue(env.check_answer("Q2", answer), repr(answer))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
