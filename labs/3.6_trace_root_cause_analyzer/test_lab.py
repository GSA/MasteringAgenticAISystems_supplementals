"""
Chapter 3.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The three TestGuided tests pass before you change
anything. The other classes are named after the TODO they check. Layer 2 adds
three TestLive tests: the traced agent runs three times on a real model (at most
12 calls), and your analyzer reads the traces. Without --live, or without any
model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import tiny_agent  # noqa: E402
import trace_data  # noqa: E402

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402
from tracing import StepClock  # noqa: E402

mod = load_impl()

LIVE_RUNS = 3
LIVE_CALL_CAP = LIVE_RUNS * tiny_agent.MAX_STEPS  # 12, the worst case

# trace_id -> (span count, expected diagnosis, expected triage row)
EXPECTED = {
    "tp-ok-01": (
        7,
        {
            "outcome": "OK",
            "issues": [],
            "affected": [],
            "expected_errors": 1,
            "unexpected_errors": 0,
            "grounding": 1.0,
            "efficiency": 1.0,
            "tokens": 870,
            "skew": [],
        },
        "| tp-ok-01 | 7 | OK | none | – | 0 | 1 | 0 | 100% | 100% | 870 | 0 |",
    ),
    "tp-interp-02": (
        8,
        {
            "outcome": "OK",
            "issues": [("response_interpretation", 2, "s06")],
            "affected": [3],
            "expected_errors": 0,
            "unexpected_errors": 0,
            "grounding": 0.667,
            "efficiency": 0.667,
            "tokens": 1530,
            "skew": ["s05"],
        },
        "| tp-interp-02 | 8 | OK | response_interpretation @ step 2 (s06) | 3 | 1 | 0 "
        "| 0 | 67% | 67% | 1530 | 1 |",
    ),
    "tp-param-03": (
        7,
        {
            "outcome": "OK",
            "issues": [
                ("parameter_generation", 1, "s03"),
                ("tool_error", 1, "s04"),
            ],
            "affected": [],
            "expected_errors": 0,
            "unexpected_errors": 1,
            "grounding": 1.0,
            "efficiency": 0.667,
            "tokens": 1530,
            "skew": [],
        },
        "| tp-param-03 | 7 | OK | parameter_generation @ step 1 (s03) | – | 2 | 0 | 1 "
        "| 100% | 67% | 1530 | 0 |",
    ),
    "tp-loop-04": (
        12,
        {
            "outcome": "ERROR: max_steps",
            "issues": [("loop", 3, "s07"), ("loop", 4, "s09"), ("loop", 5, "s11")],
            "affected": [],
            "expected_errors": 0,
            "unexpected_errors": 1,
            "grounding": None,
            "efficiency": 0.6,
            "tokens": 3300,
            "skew": [],
        },
        "| tp-loop-04 | 12 | ERROR: max_steps | loop @ step 3 (s07) | – | 3 | 0 | 1 "
        "| n/a | 60% | 3300 | 0 |",
    ),
    "tp-state-05": (
        11,
        {
            "outcome": "OK",
            "issues": [("state_management", 3, "s07")],
            "affected": [],
            "expected_errors": 0,
            "unexpected_errors": 0,
            "grounding": 1.0,
            "efficiency": 0.8,
            "tokens": 3300,
            "skew": [],
        },
        "| tp-state-05 | 11 | OK | state_management @ step 3 (s07) | – | 1 | 0 | 0 "
        "| 100% | 80% | 3300 | 0 |",
    ),
    "tp-halluc-06": (
        7,
        {
            "outcome": "OK",
            "issues": [("hallucination", 3, "s07"), ("hallucination", 3, "s07")],
            "affected": [],
            "expected_errors": 0,
            "unexpected_errors": 0,
            "grounding": 0.333,
            "efficiency": 1.0,
            "tokens": 1530,
            "skew": [],
        },
        "| tp-halluc-06 | 7 | OK | hallucination @ step 3 (s07) | – | 2 | 0 | 0 "
        "| 33% | 100% | 1530 | 0 |",
    ),
}


def span(span_id, parent, start=0, end=10, name="op", error=None, trace="t-1"):
    """A synthetic span."""
    return {
        "trace_id": trace,
        "span_id": span_id,
        "parent_id": parent,
        "name": name,
        "start_ms": start,
        "end_ms": end,
        "status": {"code": "ERROR" if error else "OK"},
        "attributes": {"error.type": error} if error else {},
        "events": [],
    }


def make_step(**changes):
    """A synthetic step with nothing wrong unless `changes` says so."""
    base = {
        "index": 2,
        "turn": 1,
        "chat_span": "s06",
        "claims": [],
        "action": None,
        "final": None,
        "asks_user_for": [],
        "tool_span": None,
        "tool_name": None,
        "tool_args": None,
        "tool_result": None,
        "tool_error": None,
    }
    return mod.Step(**{**base, **changes})


def evidence(tool_results=None, claims=None):
    """The user named reservation R-4471; add earlier outputs as needed."""
    return mod.Evidence(
        "My reservation is R-4471.",
        {"reservation_id": "R-4471"},
        tool_results or {},
        claims or {},
    )


def claim(field, value, source):
    return {"field": field, "value": value, "source_span": source}


def categories(issues):
    return [issue.category for issue in issues]


def ids(spans):
    return [item["span_id"] for item in spans]


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_trace_files_match_their_specs(self):
        self.assertEqual([s["trace_id"] for s in trace_data.SPECS], list(EXPECTED))
        for spec in trace_data.SPECS:
            recorded = mod.load_trace(spec["trace_id"])
            self.assertEqual(recorded, trace_data.build(spec), spec["trace_id"])
            self.assertEqual(len(recorded), EXPECTED[spec["trace_id"]][0])

    def test_filter_and_layers_on_the_ok_trace(self):
        spans = mod.load_trace("tp-ok-01")
        self.assertEqual(ids(spans)[:3], ["s03", "s05", "s06"])  # children first
        self.assertEqual(ids(mod.filter_spans(spans, status="ERROR")), ["s05"])
        found = mod.filter_spans(spans, name_contains="check_refund_status")
        self.assertEqual(ids(found), ["s04"])
        self.assertEqual(
            mod.layer_counts(spans), {"workflow": 1, "agent": 3, "tool": 3}
        )
        slow = mod.filter_spans(spans, layer="tool", min_duration_ms=1000)
        self.assertEqual(sorted(ids(slow)), ["s04", "s05"])

    def test_tiny_agent_records_a_scripted_run(self):
        fixture = os.path.join(HERE, "fixtures", "tiny_agent_replies.json")
        with open(fixture, encoding="utf-8") as handle:
            llm = ScriptedLLM(json.load(handle)["replies"])
        spans = tiny_agent.run(llm, clock=StepClock())
        self.assertEqual(ids(spans), ["s03", "s05", "s06", "s04", "s07", "s02", "s01"])
        by_id = {item["span_id"]: item for item in spans}
        self.assertEqual(by_id["s05"]["status"]["code"], "ERROR")
        self.assertEqual(by_id["s05"]["attributes"]["error.type"], "timeout")
        self.assertEqual(by_id["s04"]["status"]["code"], "OK")
        self.assertGreater(by_id["s07"]["attributes"]["gen_ai.usage.input_tokens"], 0)
        self.assertEqual(llm.remaining, 0)
        # A model that never replies with JSON still costs at most MAX_STEPS calls.
        useless = ScriptedLLM(["no JSON here"] * 10)
        spans = tiny_agent.run(useless, clock=StepClock())
        self.assertEqual(len(useless.calls), tiny_agent.MAX_STEPS)
        self.assertEqual(spans[-1]["attributes"]["error.type"], "max_steps")


class TestTodo1BuildTree(unittest.TestCase):
    """TODO 1: build_tree."""

    def test_todo1_order_does_not_depend_on_file_order(self):
        spans = mod.load_trace("tp-ok-01")
        wanted = [f"s{n:02d}" for n in range(1, 8)]
        tree = mod.build_tree(spans)
        self.assertEqual(tree.root, "s01")
        self.assertEqual(tree.order, wanted)
        self.assertEqual(tree.children["s02"], ["s03", "s04", "s07"])
        self.assertEqual(tree.children["s07"], [])
        # A seeded shuffle keeps the test repeatable; no cryptography involved.
        random.Random(7).shuffle(spans)  # nosec B311
        self.assertEqual(mod.build_tree(spans).order, wanted)

    def test_todo1_equal_start_times_are_ordered_by_id(self):
        tree = mod.build_tree(
            [span("b", "r", start=5), span("a", "r", start=5), span("r", None)]
        )
        self.assertEqual(tree.children["r"], ["a", "b"])
        self.assertEqual(tree.order, ["r", "a", "b"])

    def test_todo1_clock_skew_is_flagged_and_does_not_move_the_span(self):
        tree = mod.build_tree(mod.load_trace("tp-interp-02"))
        self.assertEqual(tree.skew, ["s05"])
        self.assertEqual(tree.order.index("s05"), tree.order.index("s04") + 1)
        late = mod.build_tree([span("r", None, 0, 10), span("a", "r", 1, 11)])
        self.assertEqual(late.skew, ["a"])  # ends after its parent
        touching = mod.build_tree([span("r", None, 0, 10), span("a", "r", 0, 10)])
        self.assertEqual(touching.skew, [])

    def test_todo1_reports_the_spans_it_leaves_out(self):
        tree = mod.build_tree(
            [
                span("a", "r", name="first"),
                span("lost", "gone"),
                span("under_lost", "lost"),
                span("x", "r", trace="t-2"),
                span("a", "r", name="second"),
                span("r", None),
            ]
        )
        self.assertEqual(
            tree.problems,
            ["orphan: lost", "mixed_trace_id: x", "duplicate_span_id: a"],
        )
        self.assertEqual(tree.order, ["r", "a"])
        self.assertEqual(sorted(tree.spans), ["a", "r"])
        self.assertEqual(tree.spans["a"]["name"], "first")

    def test_todo1_needs_one_root_and_leaves_the_input_alone(self):
        with self.assertRaises(mod.TraceError):
            mod.build_tree([span("a", "r")])
        with self.assertRaises(mod.TraceError):
            mod.build_tree([span("r", None), span("q", None)])
        spans = mod.load_trace("tp-interp-02")
        before = copy.deepcopy(spans)
        mod.build_tree(spans)
        self.assertEqual(spans, before)


class TestTodo2ClassifyErrors(unittest.TestCase):
    """TODO 2: classify_errors."""

    def classify(self, trace_id):
        return mod.classify_errors(mod.build_tree(mod.load_trace(trace_id)))

    def test_todo2_retried_timeout_is_expected(self):
        self.assertEqual(self.classify("tp-ok-01"), {"s05": "expected"})

    def test_todo2_rejected_id_is_unexpected(self):
        self.assertEqual(self.classify("tp-param-03"), {"s04": "unexpected"})

    def test_todo2_failed_run_is_unexpected(self):
        self.assertEqual(self.classify("tp-loop-04"), {"s01": "unexpected"})

    def test_todo2_needs_both_a_transient_kind_and_a_later_success(self):
        tree = mod.build_tree(
            [
                span("r", None, 0, 100),
                span("a", "r", 1, 2, name="GET"),  # succeeded before the failures
                span("b", "r", 3, 4, name="GET", error="timeout"),
                span("c", "r", 5, 6, name="GET", error="timeout"),
                span("d", "r", 7, 8, name="PUT", error="invalid_argument"),
                span("e", "r", 9, 10, name="PUT"),  # "recovered", but permanent
            ]
        )
        self.assertEqual(
            mod.classify_errors(tree),
            {"b": "unexpected", "c": "unexpected", "d": "unexpected"},
        )


class TestTodo3InspectStep(unittest.TestCase):
    """TODO 3: inspect_step."""

    def test_todo3_a_supported_step_has_no_issues(self):
        step = make_step(
            claims=[claim("status", " Issued ", "s04")],
            action={
                "tool": "lookup_reservation",
                "args": {"reservation_id": "R-4471"},
            },
        )
        ev = evidence(tool_results={"s04": {"status": "issued"}})
        self.assertEqual(mod.inspect_step(step, ev), [])

    def test_todo3_asking_again_is_state_management(self):
        step = make_step(asks_user_for=["reservation_id", "email"])
        issues = mod.inspect_step(step, evidence())
        self.assertEqual(categories(issues), ["state_management"])
        self.assertEqual((issues[0].step, issues[0].span_id), (2, "s06"))
        self.assertIn("reservation_id", issues[0].detail)

    def test_todo3_an_id_from_nowhere_is_parameter_generation(self):
        action = {
            "tool": "get_refund_policy",
            "args": {"park_id": "P-12", "note": "never mentioned"},
        }
        step = make_step(action=action)
        issues = mod.inspect_step(step, evidence())
        self.assertEqual(categories(issues), ["parameter_generation"])
        self.assertIn("park_id", issues[0].detail)
        seen = evidence(tool_results={"s04": {"park_id": "P-12"}})
        self.assertEqual(mod.inspect_step(step, seen), [])

    def test_todo3_a_misread_tool_output_is_response_interpretation(self):
        step = make_step(claims=[claim("status", "approved", "s04")])
        ev = evidence(tool_results={"s04": {"status": "not_found"}})
        issues = mod.inspect_step(step, ev)
        self.assertEqual(categories(issues), ["response_interpretation"])
        self.assertIn("status", issues[0].detail)

    def test_todo3_an_unsupported_claim_is_hallucination(self):
        ev = evidence(tool_results={"s04": {"refund_pct": 75}})
        for source, field in (
            (None, "refund_pct"),
            ("s99", "refund_pct"),
            ("s04", "fee_usd"),
        ):
            step = make_step(claims=[claim(field, 75, source)])
            issues = mod.inspect_step(step, ev)
            self.assertEqual(categories(issues), ["hallucination"], (source, field))
            self.assertIn(field, issues[0].detail)

    def test_todo3_earlier_claims_and_check_order(self):
        ev = evidence(
            tool_results={"s04": {"amount_usd": 48.0}},
            claims={"s05": {"status": "pending"}},
        )
        same = make_step(claims=[claim("status", "pending", "s05")])
        self.assertEqual(mod.inspect_step(same, ev), [])
        changed = make_step(claims=[claim("status", "issued", "s05")])
        self.assertEqual(categories(mod.inspect_step(changed, ev)), ["inconsistency"])
        everything = make_step(
            claims=[claim("amount_usd", 50.0, "s04"), claim("status", "paid", None)],
            action={
                "tool": "t",
                "args": {"reservation_id": "R-4417", "park_id": "P-99"},
            },
            asks_user_for=["reservation_id"],
        )
        issues = mod.inspect_step(everything, ev)
        self.assertEqual(
            categories(issues),
            [
                "state_management",
                "parameter_generation",
                "parameter_generation",
                "response_interpretation",
                "hallucination",
            ],
        )
        self.assertIn("park_id", issues[1].detail)  # arguments in key order
        self.assertIn("reservation_id", issues[2].detail)


class TestTodo4Diagnose(unittest.TestCase):
    """TODO 4: diagnose, one test per recorded trace."""

    def check(self, trace_id):
        count, wanted, row = EXPECTED[trace_id]
        spans = mod.load_trace(trace_id)
        found = mod.diagnose(mod.build_tree(spans))
        actual = {
            "outcome": found.outcome,
            "issues": [(i.category, i.step, i.span_id) for i in found.issues],
            "affected": found.affected,
            "expected_errors": found.expected_errors,
            "unexpected_errors": found.unexpected_errors,
            "grounding": (
                None if found.grounding is None else round(found.grounding, 3)
            ),
            "efficiency": round(found.efficiency, 3),
            "tokens": found.tokens,
            "skew": found.skew,
        }
        self.assertEqual(actual, wanted)
        self.assertEqual(found.trace_id, trace_id)
        self.assertEqual(found.first_fault, found.issues[0] if found.issues else None)
        self.assertEqual(
            mod.triage_line({"trace_id": trace_id, "spans": count, "diagnosis": found}),
            row,
        )

    def test_todo4_ok_run(self):
        self.check("tp-ok-01")

    def test_todo4_misread_output_spreads(self):
        self.check("tp-interp-02")
        # Contamination carries forward: add a fourth decision that cites step 3.
        spans = mod.load_trace("tp-interp-02")
        fourth = copy.deepcopy(next(s for s in spans if s["span_id"] == "s08"))
        fourth.update(span_id="s09", start_ms=fourth["end_ms"])
        fourth["attributes"]["lab.claims"] = json.dumps(
            [claim("status", "approved", "s08")]
        )
        self.assertEqual(
            mod.diagnose(mod.build_tree(spans + [fourth])).affected, [3, 4]
        )

    def test_todo4_mistyped_id_precedes_its_tool_error(self):
        self.check("tp-param-03")
        # A step's own tool output cannot justify the argument that produced it.
        spans = mod.load_trace("tp-param-03")
        echo = next(s for s in spans if s["span_id"] == "s04")
        echo["status"] = {"code": "OK"}
        del echo["attributes"]["error.type"]
        echo["attributes"]["lab.tool.result"] = '{"reservation_id": "R-4417"}'
        found = mod.diagnose(mod.build_tree(spans))
        self.assertEqual(
            [(i.category, i.step) for i in found.issues],
            [("parameter_generation", 1)],
        )

    def test_todo4_loop(self):
        self.check("tp-loop-04")

    def test_todo4_lost_state_and_changed_result_is_not_a_loop(self):
        self.check("tp-state-05")

    def test_todo4_invented_figures(self):
        self.check("tp-halluc-06")


class CappedLLM:
    """Passes calls through and fails the test if the agent exceeds the cap."""

    def __init__(self, llm, cap):
        self.llm, self.cap, self.calls = llm, cap, 0
        self.info = llm.info

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"live tests are limited to {self.cap} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


def claim_check(spans):
    """Re-check claims against tool outputs without using your analyzer.

    Returns (claims that cite an earlier tool output and name one of its fields,
    how many of those disagree with it).
    """
    outputs, compared, wrong = {}, 0, 0
    for item in spans:  # end order: each output ends before later decisions
        attributes = item["attributes"]
        operation = attributes.get("gen_ai.operation.name")
        if operation == "execute_tool":
            raw = attributes.get("lab.tool.result")
            outputs[item["span_id"]] = (
                json.loads(raw) if raw else {"error": attributes.get("error.type")}
            )
        elif operation == "chat":
            for made in json.loads(attributes.get("lab.claims", "[]")):
                record = outputs.get(made["source_span"], {})
                if made["field"] in record:
                    compared += 1
                    wrong += not mod.same_value(made["value"], record[made["field"]])
    return compared, wrong


def answered_issued(spans):
    """Whether the run gave a final answer that claims status "issued"."""
    return any(
        "lab.final" in item["attributes"]
        and any(
            made["field"] == "status" and mod.same_value(made["value"], "issued")
            for made in json.loads(item["attributes"]["lab.claims"])
        )
        for item in spans
    )


class TestLive(unittest.TestCase):
    """Layer 2: three traced runs on a real model, at most 12 calls, no cache."""

    runs = None

    @classmethod
    def setUpClass(cls):
        cls.runs = None
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            return
        # Fail here, before spending any calls, if a TODO is unfinished.
        mod.diagnose(mod.build_tree(mod.load_trace("tp-ok-01")))
        capped = CappedLLM(llm, LIVE_CALL_CAP)
        cls.runs = [tiny_agent.run(capped) for _ in range(LIVE_RUNS)]
        for number, spans in enumerate(cls.runs, 1):
            print(f"\nlive run {number}")
            print(mod.describe(mod.diagnose(mod.build_tree(spans))))

    def setUp(self):
        if self.runs is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_trace_well_formed(self):
        for spans in self.runs:
            tree = mod.build_tree(spans)
            self.assertEqual((tree.problems, tree.skew), ([], []))
            counts = mod.layer_counts(spans)
            self.assertTrue(all(counts.values()), f"a layer is missing: {counts}")
            errors = mod.classify_errors(tree)
            for item in mod.filter_spans(spans, status="ERROR"):
                if item["attributes"]["error.type"] != "timeout":
                    continue
                # Recovered (the tool span is OK) means expected.
                parent = tree.spans[item["parent_id"]]
                wanted = (
                    "expected" if parent["status"]["code"] == "OK" else "unexpected"
                )
                self.assertEqual(errors[item["span_id"]], wanted)
            for chat in mod.filter_spans(spans, name_contains="chat "):
                self.assertGreater(chat["attributes"]["gen_ai.usage.input_tokens"], 0)

    def test_live_interpretation_agrees(self):
        compared = 0
        for number, spans in enumerate(self.runs, 1):
            found = mod.diagnose(mod.build_tree(spans))
            checked, wrong = claim_check(spans)
            compared += checked
            self.assertEqual(
                "response_interpretation" in categories(found.issues),
                wrong > 0,
                f"run {number}",
            )
        self.assertGreater(
            compared,
            0,
            "no claim in any run cited a tool output, so nothing was checked; "
            "try a larger model (see Setup in lab.md)",
        )

    def test_live_agent_answers(self):
        passed = [answered_issued(spans) for spans in self.runs]
        self.assertGreaterEqual(sum(passed), 2, f"runs that answered: {passed}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
