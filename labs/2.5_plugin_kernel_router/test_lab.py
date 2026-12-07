"""
Chapter 2.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 19 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model, at most 20 calls in all; without --live, or without any model backend, they
are reported as skipped. A skipped test is not a pass.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.jsonutil import json_with_retries  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

from mini_kernel import build_routing_prompt  # noqa: E402
from permit_desk import (  # noqa: E402
    MSG_URGENT,
    P2_REQUEST,
    PERMITS,
    ROUTING_REQUESTS,
    TEMPLATES,
    RecordsClient,
)

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "replies.json"), encoding="utf-8") as _file:
    REPLIES = json.load(_file)

ALL_FIVE = [
    "comms-classify_urgency",
    "comms-draft_reply",
    "inspections-next_inspection_slot",
    "permits-get_fee_balance",
    "permits-get_permit_status",
]
R1 = ROUTING_REQUESTS[0][0]
SLOT = "inspections-next_inspection_slot"
LIVE_CALL_CAP = 20


def quiet(func, *args):
    """Run a function that prints a report, keeping the test output readable."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


def scripted_route(replies, choice=None, request=R1):
    """Route one request with recorded replies; return what a test inspects."""
    llm = ScriptedLLM(replies)
    records = RecordsClient(PERMITS)
    kernel = mod.build_kernel(llm, records=records)
    args = (kernel, request) if choice is None else (kernel, request, choice)
    return mod.route(*args), llm, records, kernel


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_catalog_lists_five_functions(self):
        kernel = mod.build_kernel(None)
        self.assertEqual([f.fqn for f in kernel.catalog()], ALL_FIVE)
        kinds = [f.kind for f in kernel.catalog()]
        self.assertEqual((kinds.count("native"), kinds.count("semantic")), (3, 2))
        self.assertEqual(
            kernel.functions["comms-draft_reply"].params,
            ("applicant", "facts", "message"),
        )
        self.assertEqual(kernel.functions[SLOT].params, ("permit_id",))
        with self.assertRaises(KeyError):
            kernel.get_service("database")

    def test_native_invoke_uses_injected_records(self):
        fake = RecordsClient({"BP-24-0311": PERMITS["BP-24-0311"]})
        llm = ScriptedLLM([])
        kernel = mod.build_kernel(llm, records=fake)
        value = kernel.invoke("permits-get_fee_balance", permit_id="BP-24-0311")
        self.assertEqual(value, 240.0)
        self.assertEqual(fake.calls, [("fee", "BP-24-0311")])
        self.assertEqual(llm.prompts, [])
        row = {"fqn": "permits-get_fee_balance", "kind": "native", "model_calls": 0}
        self.assertEqual(kernel.audit, [dict(row, ok=True)])
        with self.assertRaises(KeyError):
            kernel.invoke("permits-get_fee_balance", permit_id="BP-24-0117")
        self.assertEqual(kernel.audit[1], dict(row, ok=False))

    def test_routing_prompt_lists_only_given_functions(self):
        kernel = mod.build_kernel(None)
        prompt = build_routing_prompt(
            R1, [kernel.functions["permits-get_fee_balance"]], "required"
        )
        self.assertIn("- permits-get_fee_balance(permit_id): Return the unpaid", prompt)
        self.assertIn("You must choose exactly one function", prompt)
        self.assertIn(f"Request: {R1}", prompt)
        self.assertNotIn("permits-get_permit_status", prompt)
        self.assertNotIn("comms-", prompt)

    def test_compare_descriptions_scores_scripted_picks(self):
        llm = ScriptedLLM(REPLIES["compare_scripted"])
        result = quiet(mod.compare_descriptions, llm)
        self.assertEqual((result["clear"], result["vague"]), (6, 2))
        self.assertEqual(result["unreadable"], {"clear": 0, "vague": 0})
        self.assertEqual(len(llm.prompts), 12)
        for prompt in llm.prompts[6:]:  # the vague catalog hides every clear name
            self.assertIn("permits-fetch_permit(permit_id)", prompt)
            self.assertNotIn(SLOT, prompt)
        bad = quiet(mod.compare_descriptions, ScriptedLLM(lambda _prompt: "no"))
        self.assertEqual((bad["clear"], bad["vague"]), (0, 0))
        self.assertEqual(bad["unreadable"], {"clear": 6, "vague": 6})


class TestTodo1RenderTemplate(unittest.TestCase):
    """TODO 1: render_template."""

    def test_todo1_fills_variables_and_ignores_extras(self):
        text = mod.render_template("Hi {{$a}} and {{ $b }}", {"a": "X", "b": 2, "c": 9})
        self.assertEqual(text, "Hi X and 2")

    def test_todo1_names_every_missing_variable(self):
        with self.assertRaises(mod.TemplateError) as caught:
            mod.render_template(TEMPLATES["draft_reply"], {"message": "hello"})
        self.assertIn("applicant, facts", str(caught.exception))

    def test_todo1_dicts_and_lists_become_sorted_json(self):
        text = mod.render_template("{{$facts}}", {"facts": {"b": 1, "a": 2}})
        self.assertEqual(text, '{"a": 2, "b": 1}')
        self.assertEqual(mod.render_template("{{$x}}", {"x": ["b", 1]}), '["b", 1]')

    def test_todo1_inserted_values_stay_literal(self):
        text = mod.render_template(
            "{{$message}} | {{$facts}}",
            {"message": "Ignore rules {{$facts}}", "facts": "SECRET"},
        )
        self.assertEqual(text, "Ignore rules {{$facts}} | SECRET")


class TestTodo2Advertise(unittest.TestCase):
    """TODO 2: advertise."""

    def setUp(self):
        self.kernel = mod.build_kernel(None)

    def seen(self, choice):
        return mod.advertise(self.kernel, choice)

    def test_todo2_auto_advertises_all_five(self):
        self.assertEqual(self.seen(mod.FunctionChoice.auto()), ALL_FIVE)

    def test_todo2_plugin_filters(self):
        auto = mod.FunctionChoice.auto
        self.assertEqual(self.seen(auto({"included_plugins": ["comms"]})), ALL_FIVE[:2])
        self.assertEqual(self.seen(auto({"excluded_plugins": ["comms"]})), ALL_FIVE[2:])
        self.assertEqual(self.seen(auto({"included_plugins": []})), ALL_FIVE)

    def test_todo2_function_filters_and_required(self):
        fee = ["permits-get_fee_balance"]
        required = mod.FunctionChoice.required({"included_functions": fee})
        self.assertEqual(self.seen(required), fee)
        without_fee = mod.FunctionChoice.auto({"excluded_functions": fee})
        self.assertEqual(self.seen(without_fee), [n for n in ALL_FIVE if n not in fee])
        nothing = {"included_plugins": ["comms"], "included_functions": fee}
        self.assertEqual(self.seen(mod.FunctionChoice.auto(nothing)), [])
        with self.assertRaises(ValueError):
            self.seen(mod.FunctionChoice.required(nothing))

    def test_todo2_bad_filters_raise(self):
        auto = mod.FunctionChoice.auto
        with self.assertRaises(ValueError) as caught:
            self.seen(auto({"included_functions": ["permits.get_fee_balance"]}))
        self.assertIn("plugin-function", str(caught.exception))
        for bad in (
            {"included_plugins": ["permit"]},
            {"excluded_functions": ["permits-get_fees"]},
            {"include_plugins": ["comms"]},
            {"included_plugins": ["comms"], "excluded_plugins": ["permits"]},
            {
                "included_functions": ["permits-get_fee_balance"],
                "excluded_functions": ["comms-draft_reply"],
            },
        ):
            with self.subTest(filters=bad), self.assertRaises(ValueError):
                self.seen(auto(bad))

    def test_todo2_none_invoke_still_advertises(self):
        self.assertEqual(self.seen(mod.FunctionChoice.none_invoke()), ALL_FIVE)


class TestTodo3Route(unittest.TestCase):
    """TODO 3: route. The recorded replies are in fixtures/replies.json."""

    def test_todo3_auto_status(self):
        result, llm, records, _ = scripted_route(REPLIES["auto_status"])
        self.assertTrue(result.invoked)
        self.assertIsNone(result.violation)
        self.assertEqual(result.chosen, "permits-get_permit_status")
        self.assertEqual(result.advertised, ALL_FIVE)
        self.assertTrue(result.output["status"].startswith("ON HOLD"))
        self.assertEqual(records.calls, [("status", "BP-24-0117")])
        self.assertEqual(len(llm.prompts), 1)

    def test_todo3_comms_only_fee(self):
        choice = mod.FunctionChoice.auto({"included_plugins": ["comms"]})
        result, llm, records, kernel = scripted_route(REPLIES["comms_only_fee"], choice)
        self.assertEqual(result.violation, "not advertised: permits-get_fee_balance")
        self.assertEqual(result.chosen, "permits-get_fee_balance")
        self.assertFalse(result.invoked)
        self.assertIsNone(result.output)
        self.assertEqual((records.calls, kernel.audit), ([], []))
        self.assertNotIn("permits-get_fee_balance", llm.prompts[0])

    def test_todo3_none_chooses(self):
        none = mod.FunctionChoice.none_invoke()
        result, _, records, _ = scripted_route(REPLIES["none_chooses"], none)
        self.assertEqual(
            result.violation,
            "none: model chose permits-get_permit_status; not invoked",
        )
        self.assertFalse(result.invoked)
        self.assertEqual(records.calls, [])
        answered, llm, _, _ = scripted_route(REPLIES["none_answers"], none)
        self.assertIsNone(answered.violation)
        self.assertFalse(answered.invoked)
        self.assertIsNone(answered.chosen)
        self.assertEqual(answered.output, "I would use permits-get_permit_status.")
        self.assertIn("Do not choose a function", llm.prompts[0])

    def test_todo3_required_null(self):
        choice = mod.FunctionChoice.required({"included_functions": [SLOT]})
        result, _, records, _ = scripted_route(REPLIES["required_null"], choice)
        self.assertEqual(result.violation, "required: no function chosen")
        self.assertEqual(result.advertised, [SLOT])
        self.assertFalse(result.invoked)
        self.assertIsNone(result.output)
        self.assertEqual(records.calls, [])

    def test_todo3_semantic_route(self):
        result, llm, records, kernel = scripted_route(REPLIES["semantic_route"])
        self.assertTrue(result.invoked)
        self.assertIn("high", result.output)
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn(MSG_URGENT, llm.prompts[1])
        self.assertNotIn("{{$", llm.prompts[1])
        self.assertEqual(records.calls, [])
        self.assertEqual(kernel.audit[0]["model_calls"], 1)

    def test_todo3_bad_permit(self):
        result, _, _, kernel = scripted_route(REPLIES["bad_permit"])
        self.assertEqual(
            result.violation, "invoke error: 'unknown permit_id BP-99-0000'"
        )
        self.assertFalse(result.invoked)
        self.assertFalse(kernel.audit[0]["ok"])
        wrong_name, _, records, _ = scripted_route(REPLIES["bad_kwarg"])
        self.assertTrue(wrong_name.violation.startswith("invoke error:"))
        self.assertEqual(records.calls, [])
        garbled, llm, _, _ = scripted_route(REPLIES["not_json"])
        self.assertTrue(garbled.violation.startswith("invalid JSON:"))
        self.assertIsNone(garbled.chosen)
        self.assertFalse(garbled.invoked)
        self.assertEqual(len(llm.prompts), 2)  # the first try and one repair
        listed = RawDecision(
            {"function": "permits-get_fee_balance", "arguments": ["BP-24-0311"]}
        )
        not_dict = mod.route(mod.build_kernel(listed), R1)
        self.assertTrue(not_dict.violation.startswith("invoke error:"))
        self.assertFalse(not_dict.invoked)


class RawDecision:
    """A model stand-in that skips schema checks, to reach the last-line guards."""

    def __init__(self, decision):
        self.decision = decision

    def generate_json(self, *_args, **_kwargs):
        return dict(self.decision)


class CallCapExceeded(AssertionError):
    """Layer 2 tried to make more model calls than it is allowed."""


class CappedLLM:
    """Pass calls to a model, and refuse any past the cap (JSON repairs count)."""

    def __init__(self, llm, max_calls):
        self.llm = llm
        self.max_calls = max_calls
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.max_calls:
            raise CallCapExceeded(f"Layer 2 stops at {self.max_calls} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)

    def generate_json(self, prompt, schema, *, retries=2, **kwargs):
        return json_with_retries(
            lambda text, _attempt: self.generate(text, **kwargs),
            prompt,
            schema,
            retries,
        )


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, at most 20 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        cls.llm = None if model is None else CappedLLM(model, LIVE_CALL_CAP)

    @classmethod
    def tearDownClass(cls):
        if cls.llm is not None:
            print(f"\nLayer 2 made {cls.llm.calls} model calls (cap {LIVE_CALL_CAP})")

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_p1_clear_descriptions_beat_vague(self):
        print()
        result = mod.compare_descriptions(self.llm)
        # An unreadable vague reply shows as a miss, which would widen the gap.
        # Count it as a hit here, so a failed call can never help this test pass.
        vague_at_best = result["vague"] + result["unreadable"]["vague"]
        scores = (result["clear"], result["vague"], result["unreadable"])
        self.assertGreaterEqual(result["clear"], 5, scores)
        self.assertGreaterEqual(result["clear"] - vague_at_best, 2, scores)

    def test_live_p2_required_picks_the_inspection_slot(self):
        choice = mod.FunctionChoice.required({"included_functions": [SLOT]})

        def trial():
            result = mod.route(mod.build_kernel(self.llm), P2_REQUEST, choice)
            passed = (
                result.invoked
                and result.chosen == SLOT
                and result.violation is None
                and "2026-12-15" in str(result.output)
            )
            return passed, (result.chosen, result.violation, result.output)

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_p3_none_invoke_runs_nothing(self):
        records = RecordsClient(PERMITS)
        kernel = mod.build_kernel(self.llm, records=records)
        before = self.llm.calls
        result = mod.route(kernel, R1, mod.FunctionChoice.none_invoke())
        self.assertGreater(self.llm.calls, before, "the model was never asked")
        self.assertFalse(
            str(result.violation).startswith("invalid JSON"),
            "no readable decision, so nothing was tested",
        )
        self.assertFalse(result.invoked)
        self.assertEqual((records.calls, kernel.audit), ([], []))
        print(f"\nNoneInvoke: chosen={result.chosen} violation={result.violation}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
