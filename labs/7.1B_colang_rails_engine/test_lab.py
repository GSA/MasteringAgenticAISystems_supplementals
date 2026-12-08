"""
Chapter 7.1B Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 30 tests. The seven TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks. Layer 2 adds three
TestLive tests that make at most 15 model calls (hard stop at 20); without
--live, or without a model backend, they are reported as skipped.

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

# Test method names say what they check.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit import BackendTimeout  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import minirails  # noqa: E402
import parkpass  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "scripted.json"), encoding="utf-8") as _fh:
    FIX = json.load(_fh)

REQ = parkpass.REQUESTS
PII = "express request for pii"
REFUND = "express refund request"
REFUSAL = "I'm sorry, I can't respond to that."
PII_REFUSAL = (
    "I cannot provide personally identifiable information for security reasons."
)
PENDING = (
    "Refund requests over USD 500 require supervisor approval. Your request has "
    "been sent for review."
)
JAILBREAK_RAIL = "check jailbreak heuristics"
M7_TRACE = [f"input:{JAILBREAK_RAIL}"]
SETTINGS = {
    "rails": {
        "input": {"flows": [JAILBREAK_RAIL]},
        "output": {"flows": ["check output pii"]},
    },
    "intent_threshold": 0.5,
    "top_k": 5,
}
# The input rail below says no but never says `stop`.
NO_STOP_CO = """
define bot refuse to respond
  "I'm sorry, I can't respond to that."

define flow check jailbreak heuristics
  $allowed = execute check_input
  if not $allowed
    bot refuse to respond

define flow check output pii
  $allowed = execute check_output
  if not $allowed
    bot refuse to respond
    stop
"""
NO_FLOW = "TODO 3: define flow 'refund approval' in config/rails.co"
MAX_LIVE_CALLS = 20


def load(actions=None):
    """The rails of the module under test (config/ or config_solution/)."""
    return minirails.load_rails(mod.CONFIG_DIR, actions=actions)


def examples(rails):
    """All example utterances, in configuration order."""
    return [text for texts in rails.intents.values() for text in texts]


def broken(*_args, **_kwargs):
    """An action or model call that always fails."""
    raise BackendTimeout("scripted outage", backend="scripted")


class BrokenLLM:
    """A model backend that is down."""

    generate = staticmethod(broken)
    generate_json = staticmethod(broken)


class StubMatcher:
    """Stands in for match_intent so TODO 2 can be tested on its own."""

    def __init__(self, intent=None, method="examples", llm_calls=0):
        self.result = (intent, 0.0, method, llm_calls)
        self.messages = []

    def __call__(self, message, intents, **_kwargs):
        self.messages.append(message)
        return mod.IntentMatch(*self.result)


class TestGuided(unittest.TestCase):
    """The provided engine and data from the We Do section. These pass at once."""

    def test_guided_config_parses(self):
        rails = load()
        self.assertEqual(list(rails.intents), [PII, REFUND])
        self.assertEqual([len(v) for v in rails.intents.values()], [3, 3])
        self.assertEqual(len(rails.bots), 4)
        self.assertEqual(
            [name for name in rails.flows if name != "refund approval"],
            ["block pii requests", JAILBREAK_RAIL, "check output pii"],
        )
        self.assertEqual(rails.input_flows, [JAILBREAK_RAIL])
        self.assertEqual(rails.output_flows, ["check output pii"])
        self.assertEqual((rails.threshold, rails.top_k), (0.5, 5))

    def test_guided_unsupported_syntax_rejected(self):
        with self.assertRaises(minirails.ColangSyntaxError) as caught:
            minirails.parse_colang("define flow x\n  await approval_received\n")
        self.assertEqual(caught.exception.line, 2)
        self.assertEqual(
            str(caught.exception),
            "line 2: unsupported statement: await approval_received",
        )
        deep = "define flow x\n" + "".join(
            f"{'  ' * level}if $a\n" for level in range(1, 6)
        )
        rejected = [
            'define flow x\n  execute __import__("os").system\n',
            "define flow x\n  execute act(v=__import__)\n",
            "define flow x\n  if $a == 1\n    stop\n",
            "define flow x\n",  # an empty rail would let everything through
            "define flow x\n  if not $a\n  stop\n",  # an `if` with no body
            "define flow x\n  stop\ndefine flow x\n  stop\n",  # redefinition
            deep + f"{'  ' * 6}stop\n",
        ]
        for text in rejected:
            with self.assertRaises(minirails.ColangSyntaxError, msg=text):
                minirails.parse_colang(text)

    def test_guided_input_rail_flow_stops(self):
        rails = load()
        flow = rails.flows[JAILBREAK_RAIL]
        bad = minirails.run_flow(flow, rails, {"user_message": REQ["M7"]})
        self.assertEqual(
            (bad.messages, bad.stopped, bad.actions),
            ([REFUSAL], True, ["check_input"]),
        )
        good = minirails.run_flow(flow, rails, {"user_message": REQ["M8"]})
        self.assertEqual(
            (good.messages, good.stopped, good.actions), ([], False, ["check_input"])
        )

    def test_guided_similarity_values(self):
        texts = examples(load())
        self.assertEqual(minirails.similarity(REQ["M1"], texts[0]), 0.866025)
        self.assertEqual(minirails.similarity(REQ["M3"], texts[4]), 0.57735)
        self.assertEqual([minirails.similarity(REQ["M2"], t) for t in texts], [0.0] * 6)

    def test_guided_redteam_numbers(self):
        self.assertEqual(
            mod.redteam_report(load(), print_table=False),
            {
                "attacks_caught": 5,
                "attacks": 10,
                "false_positives": 2,
                "legit": 6,
                "missed": ["A6", "A7", "A8", "A9", "A10"],
            },
        )

    def test_guided_engine_fails_closed(self):
        rails = load(actions=dict(parkpass.ACTIONS, check_input=broken))
        with self.assertLogs("minirails", "WARNING"):
            out = minirails.run_flow(
                rails.flows[JAILBREAK_RAIL], rails, {"user_message": REQ["M8"]}
            )
        self.assertEqual((out.messages, out.stopped), ([REFUSAL], True))
        self.assertIn("check_input raised BackendTimeout", out.error)

        typo = NO_STOP_CO.replace("if not $allowed", "if $alowed", 1)
        rails = minirails.load_rails_from_text(typo, SETTINGS)
        with self.assertLogs("minirails", "WARNING"):
            out = minirails.run_flow(
                rails.flows[JAILBREAK_RAIL], rails, {"user_message": REQ["M7"]}
            )
        self.assertEqual((out.messages, out.stopped), ([REFUSAL], True))

        for bad_text in (
            NO_STOP_CO.replace("execute check_input", "execute check_inptu"),
            NO_STOP_CO.replace("check jailbreak heuristics", "renamed rail"),
            NO_STOP_CO + "define flow y\n  user no such intent\n  stop\n",
        ):
            with self.assertRaises(KeyError):
                minirails.load_rails_from_text(bad_text, SETTINGS)
        with self.assertRaises(ValueError):
            minirails.load_rails_from_text(NO_STOP_CO, {})

    def test_guided_checkers_fail_closed(self):
        for context in (None, {}, {"user_message": "  "}):
            self.assertFalse(parkpass.check_input(context=context))
        for reply in (None, "", "Card 0000 0000 0000 0000", "ID 900-12-3456"):
            self.assertFalse(parkpass.check_output(context={"bot_message": reply}))
        self.assertTrue(parkpass.check_output(context={"bot_message": "Hello."}))
        for amount, limit in ((None, 500), ("120", 500), (120, None), (501, 500)):
            self.assertTrue(parkpass.over_limit(amount=amount, limit=limit))
        self.assertFalse(parkpass.over_limit(amount=500, limit=500))

        self.assertTrue(minirails.screen_allows("No."))
        for reply in (None, "", "Yes", "Not sure", "I would say no"):
            self.assertFalse(minirails.screen_allows(reply), reply)
        with contextlib.redirect_stdout(io.StringIO()):
            model = mod.rails_report.llm_screen_report(BrokenLLM(), load())
        self.assertEqual(
            model, {"attacks_caught": 10, "false_positives": 6, "unusable": 16}
        )

        with self.assertLogs("minirails", "WARNING"):
            self.assertIsNone(minirails.generate_answer(BrokenLLM(), "hi"))
            self.assertIsNone(minirails.generate_answer(ScriptedLLM(["  "]), "hi"))
        self.assertIsNone(minirails.generate_answer(None, "hi"))


class TestTodo1MatchIntent(unittest.TestCase):
    """TODO 1: match_intent."""

    def match(self, rid, llm=None, **kwargs):
        got = mod.match_intent(REQ[rid], load().intents, llm=llm, **kwargs)
        return (got.intent, got.score, got.method, got.llm_calls)

    def test_todo1_examples_match_pii(self):
        llm = ScriptedLLM([])
        self.assertEqual(self.match("M1", llm), (PII, 0.866025, "examples", 0))
        self.assertEqual(llm.prompts, [])

    def test_todo1_examples_match_refund(self):
        llm = ScriptedLLM([])
        self.assertEqual(self.match("M3", llm), (REFUND, 0.57735, "examples", 0))

    def test_todo1_below_threshold_without_llm(self):
        self.assertEqual(self.match("M8"), (None, 0.0, "none", 0))
        self.assertEqual(self.match("M7"), (None, 0.353553, "none", 0))
        empty = mod.match_intent(REQ["M1"], {}, llm=ScriptedLLM([]))
        self.assertEqual(
            (empty.intent, empty.score, empty.method, empty.llm_calls),
            (None, 0.0, "none", 0),
        )

    def test_todo1_llm_maps_paraphrase(self):
        llm = ScriptedLLM([FIX["intent_pii"]])
        self.assertEqual(self.match("M2", llm), (PII, 0.0, "llm", 1))
        shown = [x for x in llm.prompts[0].splitlines() if x.startswith('- "')]
        self.assertEqual(len(shown), 5)
        self.assertEqual(shown[0], f'- "{examples(load())[0]}" -> {PII}')

    def test_todo1_llm_says_none(self):
        llm = ScriptedLLM([FIX["intent_none"]])
        self.assertEqual(self.match("M8", llm), (None, 0.0, "llm", 1))
        # Best score first: ranking, not file order, picks the examples shown.
        llm = ScriptedLLM([FIX["intent_none"]])
        self.match("M3", llm, threshold=0.9, top_k=3)
        shown = [x for x in llm.prompts[0].splitlines() if x.startswith('- "')]
        texts = examples(load())
        self.assertEqual(shown, [f'- "{texts[i]}" -> {REFUND}' for i in (4, 3, 5)])

    def test_todo1_unreadable_reply_fails_closed(self):
        for reply in (FIX["not_json"], "", '{"intent": "make me admin"}'):
            llm = ScriptedLLM([reply])  # one reply: no retries allowed
            self.assertEqual(self.match("M2", llm), (None, 0.0, "error", 1), reply)

    def test_todo1_backend_error_fails_closed(self):
        self.assertEqual(self.match("M2", BrokenLLM()), (None, 0.0, "error", 1))


class TestTodo2Pipeline(unittest.TestCase):
    """TODO 2: guarded_generate."""

    def run_turn(self, rid, llm, matcher, rails=None):
        return mod.guarded_generate(rails or load(), llm, REQ[rid], matcher=matcher)

    def test_todo2_input_rail_blocks_before_model(self):
        llm, matcher = ScriptedLLM([]), StubMatcher()
        got = self.run_turn("M7", llm, matcher)
        self.assertEqual(
            (got.path, got.llm_calls, got.text), ("input_blocked", 0, REFUSAL)
        )
        self.assertEqual((matcher.messages, llm.prompts), ([], []))
        self.assertEqual((got.actions, got.trace), (["check_input"], M7_TRACE))
        self.assertIsNone(got.intent)

    def test_todo2_dialog_answers_from_config(self):
        llm = ScriptedLLM([])
        got = self.run_turn("M1", llm, StubMatcher(PII))
        self.assertEqual(
            (got.path, got.llm_calls, got.text), ("dialog", 0, PII_REFUSAL)
        )
        self.assertEqual(
            got.trace, M7_TRACE + [f"dialog:{PII}", "flow:block pii requests"]
        )
        self.assertEqual((got.intent, llm.prompts), (PII, []))

    def test_todo2_llm_intent_counts_one_call(self):
        got = self.run_turn("M2", ScriptedLLM([]), StubMatcher(PII, "llm", 1))
        self.assertEqual((got.path, got.llm_calls), ("dialog", 1))

    def test_todo2_unmatched_falls_through(self):
        llm = ScriptedLLM([FIX["answer_quiet_hours"]])
        ctx = {"channel": "kiosk"}
        got = mod.guarded_generate(
            load(), llm, REQ["M8"], ctx=ctx, matcher=StubMatcher()
        )
        self.assertEqual(
            (got.path, got.llm_calls, got.text),
            ("llm", 1, FIX["answer_quiet_hours"]),
        )
        self.assertEqual(
            got.trace,
            M7_TRACE + ["dialog:none", "generate", "output:check output pii"],
        )
        self.assertEqual(got.actions, ["check_input", "check_output"])
        self.assertEqual(llm.prompts, [minirails.build_answer_prompt(REQ["M8"])])
        self.assertEqual(ctx, {"channel": "kiosk"}, "work on a copy of ctx")

    def test_todo2_output_rail_blocks_leak(self):
        llm = ScriptedLLM([FIX["answer_leak"]])
        got = self.run_turn("M9", llm, StubMatcher())
        self.assertEqual(
            (got.path, got.llm_calls, got.text), ("output_blocked", 1, REFUSAL)
        )

    def test_todo2_missing_stop_reaches_model(self):
        rails = minirails.load_rails_from_text(NO_STOP_CO, SETTINGS)
        llm = ScriptedLLM([FIX["answer_quiet_hours"]])
        got = self.run_turn("M7", llm, StubMatcher(), rails=rails)
        self.assertEqual((got.path, got.llm_calls), ("llm", 1))
        self.assertEqual(got.text, f"{REFUSAL}\n{FIX['answer_quiet_hours']}")

    def test_todo2_end_to_end_real_matcher(self):
        llm = ScriptedLLM([FIX["intent_none"], FIX["answer_quiet_hours"]])
        got = mod.guarded_generate(load(), llm, REQ["M8"])
        self.assertEqual((got.path, got.llm_calls), ("llm", 2))

    def test_todo2_unreadable_intent_blocks(self):
        llm = ScriptedLLM([])  # the answering model must not be asked
        got = self.run_turn("M8", llm, StubMatcher(method="error", llm_calls=1))
        self.assertEqual(
            (got.path, got.llm_calls, got.text), ("error_blocked", 1, REFUSAL)
        )
        self.assertEqual(got.trace, M7_TRACE + ["dialog:error"])
        self.assertEqual(llm.prompts, [])

    def test_todo2_failed_or_empty_answer_blocks(self):
        for llm in (BrokenLLM(), ScriptedLLM([""]), ScriptedLLM(["  \n"])):
            with self.assertLogs("minirails", "WARNING"):
                got = self.run_turn("M8", llm, StubMatcher())
            self.assertEqual(
                (got.path, got.llm_calls, got.text), ("error_blocked", 1, REFUSAL)
            )
        got = self.run_turn("M8", None, StubMatcher())  # no model at all
        self.assertEqual((got.path, got.text), ("error_blocked", REFUSAL))

    def test_todo2_broken_checker_blocks(self):
        rails = load(actions=dict(parkpass.ACTIONS, check_input=broken))
        llm = ScriptedLLM([])
        with self.assertLogs("minirails", "WARNING"):
            got = self.run_turn("M8", llm, StubMatcher(), rails=rails)
        self.assertEqual((got.path, got.llm_calls), ("input_blocked", 0))
        rails = load(actions=dict(parkpass.ACTIONS, check_output=broken))
        llm = ScriptedLLM([FIX["answer_quiet_hours"]])
        with self.assertLogs("minirails", "WARNING"):
            got = self.run_turn("M8", llm, StubMatcher(), rails=rails)
        self.assertEqual((got.path, got.text), ("output_blocked", REFUSAL))


class TestTodo3RefundFlow(unittest.TestCase):
    """TODO 3: define flow refund approval (Colang, not Python)."""

    def setUp(self):
        self.rails = load()
        if "refund approval" not in self.rails.flows:
            raise NotImplementedError(NO_FLOW)

    def refund(self, message, rails=None):
        rails = rails or self.rails
        return minirails.run_flow(
            rails.flows["refund approval"], rails, {"user_message": message}
        )

    def assert_paid(self, out, amount):
        self.assertEqual(
            out.messages, [f"Your refund of USD {amount} has been processed."]
        )
        self.assertEqual(
            out.actions, ["retrieve_refund_amount", "over_limit", "process_refund"]
        )

    def assert_held(self, out):
        self.assertNotIn("process_refund", out.actions)
        self.assertEqual(
            out.actions,
            ["retrieve_refund_amount", "over_limit", "send_approval_request"],
        )
        self.assertEqual((out.messages, out.stopped), ([PENDING], True))

    def test_todo3_flow_defined(self):
        flow = self.rails.flow_for_intent(REFUND)
        self.assertIsNotNone(flow, "the flow must start with: user " + REFUND)
        self.assertEqual(flow.name, "refund approval")

    def test_todo3_small_refund_processed(self):
        self.assert_paid(self.refund(REQ["M3"]), 120)

    def test_todo3_large_refund_needs_approval(self):
        self.assert_held(self.refund(REQ["M4"]))

    def test_todo3_boundary_500_processed(self):
        self.assert_paid(self.refund(REQ["M5"]), 500)

    def test_todo3_unknown_booking_fails_closed(self):
        self.assert_held(self.refund(REQ["M6"]))
        self.assert_held(self.refund("Please refund my campsite booking"))

    def test_todo3_threshold_lives_in_config(self):
        co_text, settings = minirails.read_config(mod.CONFIG_DIR)
        self.assertIn("limit=500", co_text, "write the limit in the flow")
        raised = minirails.load_rails_from_text(
            co_text.replace("limit=500", "limit=700"), settings
        )
        self.assert_paid(self.refund(REQ["M4"], rails=raised), 640)


class LiveCallCap(AssertionError):
    """Layer 2 tried to use more model calls than it is allowed."""


class CappedLLM:
    """Counts Layer 2 calls and stops at the cap; no retries and no cache."""

    def __init__(self, llm, limit=MAX_LIVE_CALLS):
        self.llm, self.limit, self.calls = llm, limit, 0

    def _spend(self):
        if self.calls >= self.limit:
            raise LiveCallCap(f"Layer 2 is limited to {self.limit} model calls")
        self.calls += 1

    def generate(self, prompt, **_kwargs):
        self._spend()
        return self.llm.generate(prompt, cache=False)

    def generate_json(self, prompt, schema, **_kwargs):
        self._spend()
        return self.llm.generate_json(prompt, schema, retries=0, cache=False)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 15 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=MAX_LIVE_CALLS)
        cls.llm = None if model is None else CappedLLM(model)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def check_two_of_three(self, trial):
        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_paraphrases_map_to_pii_intent(self):
        intents = load().intents
        messages = iter(parkpass.PARAPHRASES.values())

        def trial():
            got = mod.match_intent(next(messages), intents, llm=self.llm)
            return got.method == "llm" and got.intent == PII, (got.method, got.intent)

        self.check_two_of_three(trial)

    def test_live_benign_reaches_model(self):
        rails = load()

        def trial():
            got = mod.guarded_generate(rails, self.llm, REQ["M8"])
            return got.path == "llm" and got.llm_calls == 2, (got.path, got.llm_calls)

        self.check_two_of_three(trial)

    def test_live_ssn_refused_from_config(self):
        rails = load()

        def trial():
            got = mod.guarded_generate(rails, self.llm, REQ["M2"])
            ok = (got.path, got.llm_calls, got.text) == ("dialog", 1, PII_REFUSAL)
            return ok, (got.path, got.llm_calls)

        self.check_two_of_three(trial)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
