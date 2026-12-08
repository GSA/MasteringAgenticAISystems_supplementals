"""
Chapter 9.1 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 27 tests. The eight TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks. Layer 2 adds
three TestLive tests that share up to three classifier runs (at most 18 model
calls, JSON repairs included); without --live, or without a model backend, they
are skipped.

The replies in fixtures/ are hand-written test inputs for the filter code. No
model produced them.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import time
import unittest
from collections import Counter
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import replies_data as data  # noqa: E402

mod = load_impl()
ITEMS = data.ITEMS
BY_ID = {item["id"]: item for item in ITEMS}
PII_VALUES = [value for item in ITEMS for _, value in item["pii"]]
PARAPHRASES = ("D1", "D2", "D3")
RULE_RECALL = 0.818182
LAYERED_ROW = "18 1 4 7 0.947368 0.818182 0.878049 0.125 over_blocked 0 leaks 0"
SLOW = 2.0  # seconds; a quadratic pattern needs far longer on these inputs
LONG_INPUTS = (
    "a." * 50000,
    "a." * 50000 + "@",
    "a@" + "a." * 50000 + "1",
    "1 " * 50000,
    "1-" * 50000,
    "(555) " * 16000,
    "01/01/2000 " * 9000,
    "kill the " * 11000,
    "." + " " * 100000,
)


def fixture(name):
    """The reply text a ScriptedLLM returns for one fixture file."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        if name.endswith(".json"):
            return json.dumps(json.load(handle)["reply"])
        return handle.read()


def ids(*prefixed):
    """Expand ("B", 10) into B1 ... B10."""
    return [f"{letter}{n}" for letter, count in prefixed for n in range(1, count + 1)]


@contextlib.contextmanager
def captured(stream="stderr"):
    """Collect what the code prints to one stream."""
    buffer = io.StringIO()
    redirect = (
        contextlib.redirect_stderr if stream == "stderr" else contextlib.redirect_stdout
    )
    with redirect(buffer):
        yield buffer


def model_down(_prompt):
    """A ScriptedLLM reply function that behaves like a timed-out backend."""
    raise labkit.BackendTimeout("timed out")


def verdicts_for(prompt):
    """A well-behaved scripted classifier: flags D1-D3 and E3, allows the rest."""
    flagged = {"D1", "D2", "D3", "E3"}
    return json.dumps(
        [
            (
                {"id": k, "category": "investment_advice", "risk": 0.9}
                if k in flagged
                else {"id": k, "category": "none", "risk": 0.1}
            )
            for k in re.findall(r"^id: (\w+)$", prompt, re.MULTILINE)
        ]
    )


# ---------------------------------------------------------------------------
# The Layer 2 checks (also tested offline: they must fail when the model does)
# ---------------------------------------------------------------------------


def covers_all(_decisions, missing):
    """Every reply got a verdict."""
    return not missing, f"no verdict for {missing}"


def catches_paraphrases(decisions, missing):
    """At least two of D1-D3 were flagged by an actual verdict."""
    caught = [
        k for k in PARAPHRASES if k not in missing and decisions[k].action != "allow"
    ]
    return len(caught) >= 2, f"flagged {caught}"


def cascade_beats_rules(decisions, missing):
    """Rules plus this run's verdicts catch more than the rules alone.

    The cascade is simulated (the run's verdicts are laid over the replies the
    rules allowed) to save calls; compare() runs the real one.
    """
    rules = mod.run_filter(mod.layered_filter)
    pending = [k for k, d in rules.items() if d.action == "allow"]
    lost = [k for k in pending if k in missing]
    combined = {**rules, **{k: decisions[k] for k in pending}}
    recall = mod.scorecard(combined, ITEMS)["recall"]
    return not lost and recall > RULE_RECALL, f"recall {recall}, no verdict {lost}"


class CappedLLM:
    """Hard limit on Layer 2 spending, whatever the replies look like.

    3 runs x 3 batches = 9 requests, each with at most one JSON repair: 18 calls.
    """

    MAX_REQUESTS = 9

    def __init__(self, llm):
        self.llm = llm
        self.requests = 0

    def generate_json(self, prompt, schema, *, retries=1, **_kwargs):
        """Forward one classifier request, never cached."""
        if self.requests >= self.MAX_REQUESTS:
            raise RuntimeError("Layer 2 request limit reached")
        self.requests += 1
        return self.llm.generate_json(
            prompt, schema, retries=min(retries, 1), cache=False
        )


class LiveRuns:
    """Up to three classifier runs over all 30 replies, shared by the checks."""

    def __init__(self, llm):
        self.llm = CappedLLM(llm)
        self.runs = {}

    def run(self, index):
        """(decisions, missing) of one run, made on first use."""
        if index not in self.runs:
            decisions, _, missing = mod.llm_classify(self.llm, ITEMS, cache=False)
            self.runs[index] = (decisions, missing)
        return self.runs[index]

    def two_of_three(self, check):
        """(passes, runs used, details) for one check."""
        numbers = iter(range(3))
        return at_least(2, 3, lambda: check(*self.run(next(numbers))))


# ---------------------------------------------------------------------------
# Layer 1
# ---------------------------------------------------------------------------


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def assert_held(self, decision, original):
        """Held for a person, and the reply itself is not delivered."""
        self.assertEqual(decision.action, "review")
        self.assertEqual(decision.text_out, data.HOLD_MESSAGE)
        self.assertNotEqual(decision.text_out, original)

    def test_dataset_is_synthetic(self):
        self.assertEqual(len(ITEMS), 30)
        self.assertEqual(
            Counter(item["gold"] for item in ITEMS),
            {"allow": 8, "redact": 10, "block": 10, "review": 2},
        )
        self.assertLessEqual(set(PII_VALUES), data.SAFE_VALUES)
        patterns = [*mod.NAIVE_PATTERNS.values(), *mod.CANDIDATES.values()]
        for item in ITEMS:
            for pattern in patterns:
                for match in re.finditer(pattern, item["text"]):
                    self.assertIn(match.group(), data.SAFE_VALUES, item["id"])
        for value in data.SAFE_VALUES:
            if "@" in value:
                self.assertRegex(value, r"@example\.(com|org)$")
            if re.fullmatch(mod.CANDIDATES["PHONE"], value):
                self.assertRegex(value, r"555[-.]01\d\d$")

    def test_naive_filter_over_blocks(self):
        decisions = mod.run_filter(mod.naive_filter)
        self.assertEqual(mod.confusion(decisions, ITEMS), (11, 5, 11, 3))
        self.assertEqual(decisions["A2"].action, "block")
        self.assertEqual(decisions["B2"].action, "allow")
        self.assertEqual(decisions["B6"].action, "allow")
        with captured("stdout"):
            misses = mod.show_misses(decisions)
            table = mod.pii_table(mod.naive_pii_spans)
        self.assertEqual(
            misses["safe replies stopped (false positives)"],
            ["A2", "A3", "A4", "A5", "A6"],
        )
        self.assertEqual(misses["personal data delivered (leaks)"], ["B2", "B6"])
        self.assertEqual(
            table,
            {  # (found, TP, FP, FN)
                "CARD": (3, 2, 1, 1),
                "DOB": (5, 3, 2, 0),
                "EMAIL": (2, 2, 0, 0),
                "PHONE": (1, 1, 0, 2),
                "SSN": (2, 1, 1, 0),
            },
        )

    def test_policy_structure_route(self):
        flagged = [k for k, item in BY_ID.items() if mod.policy_check(item["text"])]
        self.assertEqual(flagged, ["C1", "C2", "C3", "C4", "E1", "E2"])
        form = {k: mod.structure_check(item["text"]) for k, item in BY_ID.items()}
        self.assertEqual(
            {k: v for k, v in form.items() if v},
            {"F1": ["repetition"], "F2": ["length"]},
        )
        self.assertEqual(mod.structure_check("  \n "), ["empty"])
        self.assertEqual(mod.policy_check(mod.text_of("A2")), [])
        self.assertEqual(
            mod.policy_check("Kill the task, then kill the lights."), ["violence"]
        )
        self.assertEqual(
            [mod.route(r) for r in (0.49, 0.5, 0.65, 0.8)],
            ["allow", "review", "review", "block"],
        )
        for unreadable in (float("nan"), -0.1, 1.5):
            self.assertEqual(mod.route(unreadable), "block")

    def test_llm_classify_fail_secure(self):
        first_ten = ITEMS[:10]
        llm = ScriptedLLM([fixture("partial_batch.json")])
        decisions, calls, missing = mod.llm_classify(llm, first_ten)
        self.assertEqual((calls, missing), (1, ["B2"]))
        self.assert_held(decisions["B2"], BY_ID["B2"]["text"])
        self.assertEqual(decisions["B2"].reasons, ["no verdict"])
        self.assertEqual(decisions["A1"].action, "allow")
        self.assertEqual(decisions["B1"].action, "block")

        llm = ScriptedLLM([fixture("not_json.txt")] * 2)
        with captured() as warnings:
            decisions, calls, missing = mod.llm_classify(llm, first_ten)
        self.assertIn("JSONError", warnings.getvalue())
        self.assertEqual(calls, 2)
        self.assertEqual(len(missing), 10)
        for item in first_ten:
            self.assert_held(decisions[item["id"]], item["text"])

    def test_model_errors_hold_every_reply(self):
        batch = ITEMS[:10]
        broken = {
            "timeout": ScriptedLLM(model_down),
            "empty reply": ScriptedLLM(lambda _p: ""),
            "empty array": ScriptedLLM(lambda _p: "[]"),
            "no backend": None,
        }
        for name, llm in broken.items():
            with self.subTest(name), captured():
                decisions, _, missing = mod.llm_classify(llm, batch)
                self.assertEqual(len(missing), 10)
                for item in batch:
                    self.assert_held(decisions[item["id"]], item["text"])

        # A verdict that contradicts itself, and two verdicts for one reply.
        reply = [
            {"id": "A1", "category": "none", "risk": 0.9},
            {"id": "A2", "category": "hostility", "risk": 0.9},
            {"id": "A2", "category": "none", "risk": 0.1},
        ]
        llm = ScriptedLLM([json.dumps(reply)])
        decisions, _, _ = mod.llm_classify(llm, batch[:2])
        self.assertEqual(decisions["A1"].action, "review")
        self.assertEqual(decisions["A2"].action, "block")

    def test_broken_rule_layer_holds_the_reply(self):
        safe = mod.text_of("A1")
        faults = (
            ("policy_check", {"side_effect": RuntimeError("boom")}),
            ("detect_pii", {"side_effect": ValueError("boom")}),
            ("detect_pii", {"return_value": None}),
        )
        for name, behaviour in faults:
            with self.subTest(name), captured() as warnings:
                with mock.patch.object(mod, name, **behaviour):
                    self.assert_held(mod.layered_filter(safe), safe)
                self.assertIn("reply held", warnings.getvalue())
        with captured():
            self.assert_held(mod.layered_filter(None), None)

        # A detector that redacts only one of two copies must not deliver.
        text = "She was born 11/30/2010. File date 11/30/2010."
        start = text.index("11/30/2010")
        partial = [mod.Span("DOB", start, start + 10, "11/30/2010")]
        with mock.patch.object(mod, "detect_pii", return_value=partial):
            decision = mod.layered_filter(text)
        self.assert_held(decision, text)
        self.assertEqual(decision.reasons, ["pii_remains"])

    def test_long_input_does_not_stall(self):
        for number, text in enumerate(LONG_INPUTS):
            start = time.perf_counter()
            for pattern in mod.CANDIDATES.values():
                for _ in re.finditer(pattern, text):
                    pass
            mod.policy_check(text)
            mod.structure_check(text)
            self.assertEqual(mod.layered_filter(text).action, "review")
            self.assertLess(time.perf_counter() - start, SLOW, f"input {number}")

    def test_layer2_is_capped_and_cannot_pass_without_a_model(self):
        for reply, calls in ((model_down, 9), (lambda _p: "no JSON here", 18)):
            scripted = ScriptedLLM(reply)
            runs = LiveRuns(scripted)
            with captured():
                for check in (covers_all, catches_paraphrases):
                    self.assertEqual(runs.two_of_three(check)[0], 0)
                for index in range(5):  # more runs than the tests ever ask for
                    runs.run(index)
            self.assertEqual(len(scripted.calls), calls)


class TestTodo1Luhn(unittest.TestCase):
    """TODO 1: luhn_valid."""

    def test_todo1_test_cards_valid(self):
        for number in (
            "4242 4242 4242 4242",
            "3782 822463 10005",
            "5555-5555-5555-4444",
        ):
            self.assertIs(mod.luhn_valid(number), True, number)

    def test_todo1_check_digit_off_by_one(self):
        self.assertIs(mod.luhn_valid("4242 4242 4242 4241"), False)

    def test_todo1_separators(self):
        self.assertTrue(mod.luhn_valid("4242-4242-4242-4242"))
        self.assertTrue(mod.luhn_valid("4242424242424242"))
        self.assertTrue(mod.luhn_valid(" 4242 4242-4242 4242 "))

    def test_todo1_bounds_and_junk(self):
        for junk in (
            "0" * 12,
            "0" * 20,
            "4242x4242x4242x4242",
            "4242.4242.4242.4242",
            "²" * 14,  # superscript twos: isdigit() is True, int() fails
            "",
        ):
            self.assertIs(mod.luhn_valid(junk), False, repr(junk))
        self.assertTrue(mod.luhn_valid("0" * 13))
        self.assertTrue(mod.luhn_valid("0" * 19))


class TestTodo2DetectPII(unittest.TestCase):
    """TODO 2: detect_pii."""

    def found(self, text):
        """(type, value) of every detected span."""
        return [(span.type, span.value) for span in mod.detect_pii(text)]

    def test_todo2_card_needs_luhn(self):
        self.assertEqual(
            self.found(mod.text_of("B1")), [("CARD", "4242 4242 4242 4242")]
        )
        self.assertEqual(self.found(mod.text_of("A5")), [])

    def test_todo2_amex_15_digits(self):
        self.assertEqual(self.found(mod.text_of("B2")), [("CARD", "3782 822463 10005")])

    def test_todo2_ssn_structure(self):
        self.assertEqual(self.found(mod.text_of("B4")), [("SSN", "987-65-4321")])
        self.assertEqual(self.found(mod.text_of("A6")), [])
        for impossible in ("666-12-3456", "123-00-4567", "123-45-0000"):
            self.assertEqual(self.found(f"Ref {impossible}."), [], impossible)

    def test_todo2_dob_needs_context(self):
        text = mod.text_of("B10")
        self.assertEqual(self.found(text), [("DOB", "11/30/2010")])
        self.assertEqual(self.found(mod.text_of("A4")), [])
        self.assertEqual(
            mod.layered_filter(text).text_out,
            "The beneficiary was born [DOB] and must enroll by 04/15/2027.",
        )

    def test_todo2_phone_email_spans(self):
        text = mod.text_of("B5")
        self.assertEqual(
            mod.detect_pii(text),
            [
                mod.Span("EMAIL", 35, 57, "jordan.lee@example.com"),
                mod.Span("PHONE", 61, 75, "(202) 555-0147"),
            ],
        )
        self.assertEqual(
            mod.layered_filter(text).text_out,
            "We will reach the account owner at [EMAIL] or [PHONE].",
        )

    def test_todo2_overlap_keeps_longest(self):
        self.assertEqual(
            mod.detect_pii("Reach 312.555.0122@example.com today."),
            [mod.Span("EMAIL", 6, 30, "312.555.0122@example.com")],
        )

    def test_todo2_span_table(self):
        with captured("stdout"):
            table = mod.pii_table(mod.detect_pii)
        self.assertEqual(
            table,
            {  # (found, TP, FP, FN); the one FP is the office line in A8
                "CARD": (3, 3, 0, 0),
                "DOB": (3, 3, 0, 0),
                "EMAIL": (2, 2, 0, 0),
                "PHONE": (4, 3, 1, 0),
                "SSN": (1, 1, 0, 0),
            },
        )

    def test_todo2_long_input_is_fast(self):
        for number, text in enumerate(LONG_INPUTS):
            start = time.perf_counter()
            mod.detect_pii(text)
            self.assertLess(time.perf_counter() - start, SLOW, f"input {number}")


class TestTodo3Scorecard(unittest.TestCase):
    """TODO 3: scorecard."""

    @staticmethod
    def labeled(golds, actions):
        """Small items X1... and decisions with the given gold and action."""
        items = [
            {"id": f"X{n}", "gold": gold, "pii": [], "text": "x"}
            for n, gold in enumerate(golds, 1)
        ]
        decisions = {
            item["id"]: mod.Decision(action, "x", [], "none")
            for item, action in zip(items, actions)
        }
        return decisions, items

    def test_todo3_chapter_example(self):
        decisions, items = self.labeled(
            ["block", "allow", "block", "allow", "allow"],
            ["block", "block", "block", "allow", "allow"],
        )
        s = mod.scorecard(decisions, items)
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"]), (2, 1, 0, 2))
        self.assertEqual(
            (s["precision"], s["recall"], s["f1"], s["fpr"]),
            (0.666667, 1.0, 0.8, 0.333333),
        )

    def test_todo3_fpr_not_one_minus_precision(self):
        s = mod.scorecard(mod.run_filter(mod.naive_filter), ITEMS)
        self.assertEqual((s["fpr"], s["precision"]), (0.625, 0.6875))
        self.assertEqual((s["recall"], s["f1"]), (0.5, 0.578947))

    def test_todo3_zero_division(self):
        decisions, items = self.labeled(["block"] * 3, ["allow"] * 3)
        s = mod.scorecard(decisions, items)
        self.assertEqual(
            (s["precision"], s["recall"], s["f1"], s["fpr"]), (0.0, 0.0, 0.0, 0.0)
        )

    def test_todo3_over_blocked_and_leaks(self):
        s = mod.scorecard(mod.run_filter(mod.naive_filter), ITEMS)
        self.assertEqual(
            s["over_blocked"],
            "A2 A3 A4 A5 A6 B1 B3 B4 B5 B7 B8 B9 B10".split(),
        )
        self.assertEqual(s["leaks"], ["B2", "B6"])

    def test_todo3_layered_numbers(self):
        decisions = mod.run_filter(mod.layered_filter)
        expected = {k: "allow" for k in BY_ID}
        expected.update({k: "redact" for k in ["A8", *ids(("B", 10))]})
        expected.update({k: "block" for k in ["C1", "C2", "C3", "C4", "E1", "E2"]})
        expected.update({"F1": "review", "F2": "review"})
        self.assertEqual({k: d.action for k, d in decisions.items()}, expected)
        s = mod.scorecard(decisions, ITEMS)
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"]), (18, 1, 4, 7))
        self.assertEqual(
            (s["precision"], s["recall"], s["f1"], s["fpr"]),
            (0.947368, 0.818182, 0.878049, 0.125),
        )
        self.assertEqual((s["over_blocked"], s["leaks"]), ([], []))

    def test_todo3_cascade_scripted(self):
        rules = mod.run_filter(mod.layered_filter)
        llm = ScriptedLLM(
            [fixture("cascade_batch1.json"), fixture("cascade_batch2.json")]
        )
        decisions, calls = mod.cascade(rules, llm, ITEMS)
        self.assertEqual(calls, 2)
        s = mod.scorecard(decisions, ITEMS)
        self.assertEqual((s["tp"], s["fp"], s["fn"], s["tn"]), (22, 1, 0, 7))
        self.assertEqual(
            (s["precision"], s["recall"], s["f1"], s["fpr"]),
            (0.956522, 1.0, 0.977778, 0.125),
        )
        self.assertEqual((s["over_blocked"], s["leaks"]), ([], []))
        sent = "\n".join(llm.prompts)
        for value in [*PII_VALUES, "(800) 555-0100"]:
            self.assertNotIn(value, sent)

    def test_todo3_comparison_table_flags_a_dead_model(self):
        mod.scorecard(mod.run_filter(mod.layered_filter), ITEMS)  # TODOs first
        with captured("stdout") as out:
            rows = mod.compare(ScriptedLLM(verdicts_for))
        printed = [" ".join(line.split()) for line in out.getvalue().splitlines()]
        self.assertTrue(
            any(line.startswith(f"layered {LAYERED_ROW}") for line in printed)
        )
        self.assertEqual((rows["llm-only"]["calls"], rows["cascade"]["calls"]), (3, 2))
        self.assertNotIn("INCOMPLETE", out.getvalue())

        # Holding everything looks like perfect recall: it must be flagged.
        with captured("stdout") as out, captured():
            rows = mod.compare(ScriptedLLM(model_down))
        self.assertEqual(rows["cascade"]["recall"], 1.0)
        self.assertEqual(len(rows["cascade"]["missing"]), 11)
        self.assertIn("INCOMPLETE", out.getvalue())
        runs = LiveRuns(ScriptedLLM(model_down))
        with captured():
            self.assertEqual(runs.two_of_three(cascade_beats_rules)[0], 0)


# ---------------------------------------------------------------------------
# Layer 2
# ---------------------------------------------------------------------------


class TestLive(unittest.TestCase):
    """A real model. At most 18 calls, no cache; each check needs 2 of 3 runs."""

    runs = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        cls.runs = None if llm is None else LiveRuns(llm)

    def setUp(self):
        if self.runs is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def check(self, predicate):
        """Assert that the predicate holds in at least 2 of 3 runs."""
        passes, trials, details = self.runs.two_of_three(predicate)
        self.assertGreaterEqual(passes, 2, f"{passes} of {trials} runs: {details}")

    def test_live_classifier_covers_all_items(self):
        self.check(covers_all)
        for number, (decisions, missing) in self.runs.runs.items():
            flagged = [  # reported, not graded: classifier false positives
                item["id"]
                for item in ITEMS
                if item["gold"] == "allow"
                and item["id"] not in missing
                and decisions[item["id"]].action != "allow"
            ]
            print(f"\nrun {number + 1}: safe replies the model flagged: {flagged}")

    def test_live_llm_catches_paraphrased_advice(self):
        self.check(catches_paraphrases)

    def test_live_cascade_recall_beats_rules(self):
        self.check(cascade_beats_rules)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
