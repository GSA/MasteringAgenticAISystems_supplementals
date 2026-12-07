"""
Chapter 3.9 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 27 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model (18 calls at worst, hard limit 20); without --live, or without any model
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# The test names say what each test checks; imports follow the sys.path setup.
# pylint: disable=missing-function-docstring,wrong-import-position

from __future__ import annotations

import json
import os
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import audit_helpers as helpers  # noqa: E402
import labkit  # noqa: E402
import rent_data as data  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

LIVE_CALL_CAP = 20
SCORE_KEYS = {
    "intra_step_correctness",
    "inter_step_consistency",
    "informativeness",
    "composite_min",
    "bottleneck",
    "process_sound",
    "outcome_correct",
    "quadrant",
    "steps",
    "unchecked",
    "labels",
}

# The planted changes: (agent, case) -> {step id: label}. Every other step is OK.
EXPECTED = {
    ("A", "C01"): {"S2": "MISQUOTED"},
    ("A", "C02"): {"S6": "ARITH_ERROR"},
    ("A", "C04"): {"X1": "UNGROUNDED"},
    ("A", "C06"): {"S12": "INVALID_INFERENCE"},
    ("A", "C07"): {"X1": "UNCHECKED"},
    ("B", "C01"): {"X1": "REDUNDANT"},
    ("B", "C02"): {"X1": "UNCHECKED"},
    ("B", "C03"): {"X1": "REDUNDANT"},
    ("B", "C05"): {"S5": "MISQUOTED"},
    ("B", "C06"): {"X1": "UNCHECKED"},
    ("B", "C08"): {"X1": "CONTRADICTION"},
    ("B", "C09"): {"X1": "REDUNDANT"},
    ("B", "C10"): {"S4": "INVALID_INFERENCE"},
}


def canonical(case):
    """A sound trace for one application."""
    return data.build_trace(data.facts(case))


def recorded(agent, case):
    """One of the 20 recorded traces."""
    return data.AGENT_TRACES[(agent, case)]


def pick(trace, sid):
    """The step with this id."""
    return next(s for s in trace if s["id"] == sid)


def context_before(case, trace, sid):
    """The context just before step sid, built by hand (no TODO 2 needed)."""
    ctx = mod.new_context(data.facts(case))
    for step in trace:
        if step["id"] == sid:
            return ctx
        ctx.ids.add(step["id"])
        if "value" in step:
            ctx.steps[step["id"]] = step["value"]
        if step["kind"] == "compare":
            ctx.tests[step["sets"]] = step["value"]
    raise KeyError(sid)


def labels_for(trace, non_ok=None):
    """Labels written by hand, so TODO 3 can be tested on its own."""
    non_ok = non_ok or {}
    return [{"id": s["id"], "label": non_ok.get(s["id"], "OK")} for s in trace]


def non_ok_of(labels):
    return {row["id"]: row["label"] for row in labels if row["label"] != "OK"}


def gold_item(gid):
    return next(item for item in data.JUDGE_GOLD if item["gid"] == gid)


def judge(llm, item, **kwargs):
    return mod.judge_step(
        llm,
        data.facts(item["case"]),
        helpers.gold_prior(item),
        item["step"],
        **kwargs,
    )


def reply(verdict, reason="because"):
    return json.dumps({"verdict": verdict, "reason": reason})


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_oracle_decisions(self):
        results = {case: data.decide(data.facts(case)) for case in data.AUDIT_CASES}
        tally = Counter(decision for decision, _ in results.values())
        self.assertEqual(tally, {"APPROVE": 6, "DENY": 4})
        self.assertEqual(results["C04"], ("APPROVE", 4500))
        self.assertEqual(data.decide(data.facts("C11")), ("APPROVE", 2500))

    def test_outcome_only_accuracy(self):
        self.assertEqual(mod.outcome_accuracy("A"), "9/10")
        self.assertEqual(mod.outcome_accuracy("B"), "8/10")

    def test_check_lookup_grounding(self):
        ctx = mod.new_context(data.facts("C01"))
        self.assertEqual(mod.check_lookup(recorded("A", "C01")[1], ctx), "MISQUOTED")
        self.assertEqual(mod.check_lookup(canonical("C01")[1], ctx), "OK")
        invented = {"id": "X", "kind": "lookup", "ref": "R7", "value": 5000}
        self.assertEqual(mod.check_lookup(invented, ctx), "UNGROUNDED")

    def test_traces_match_schema(self):
        self.assertEqual(len(data.AGENT_TRACES), 20)
        for key, trace in data.AGENT_TRACES.items():
            self.assertEqual(
                labkit.validate({"steps": trace}, data.TRACE_SCHEMA), [], key
            )


class TestTodo1CheckStep(unittest.TestCase):
    """TODO 1: check_step."""

    def check(self, case, trace, sid, **changes):
        step = {**pick(trace, sid), **changes}
        return mod.check_step(step, context_before(case, trace, sid))

    def test_todo1_arith_error(self):
        self.assertEqual(self.check("C02", recorded("A", "C02"), "S6"), "ARITH_ERROR")
        self.assertEqual(self.check("C02", canonical("C02"), "S6"), "OK")

    def test_todo1_invalid_compare(self):
        self.assertEqual(
            self.check("C10", recorded("B", "C10"), "S4"), "INVALID_INFERENCE"
        )
        self.assertEqual(self.check("C10", canonical("C10"), "S4"), "OK")
        self.assertEqual(self.check("C10", canonical("C10"), "S4", value="PASS"), "OK")

    def test_todo1_conclude_missing_test(self):
        self.assertEqual(
            self.check("C06", recorded("A", "C06"), "S12"), "INVALID_INFERENCE"
        )

    def test_todo1_conclude_wrong_decision(self):
        trace = canonical("C01")
        self.assertEqual(self.check("C01", trace, "S12"), "OK")
        self.assertEqual(self.check("C01", trace, "S12", value="approve"), "OK")
        self.assertEqual(
            self.check("C01", trace, "S12", value="DENY"), "INVALID_INFERENCE"
        )
        self.assertEqual(self.check("C03", canonical("C03"), "S9"), "OK")

    def test_todo1_ungrounded_arg(self):
        ctx = mod.new_context(data.facts("C01"))
        steps = [
            {"kind": "compute", "op": "add", "args": ["S99", 1], "value": 2},
            {"kind": "compare", "left": "S99", "op": "<=", "right": "L1"},
            {"kind": "lookup", "ref": "R7", "value": 5000},
        ]
        for step in steps:
            self.assertEqual(mod.check_step(step, ctx), "UNGROUNDED", step)

    def test_todo1_malformed_and_unchecked(self):
        ctx = mod.new_context(data.facts("C01"))
        compute = {"kind": "compute", "op": "add", "args": ["F2", "F3"], "value": 1}
        compare = {"kind": "compare", "left": "F2", "op": "<=", "right": "L3"}
        malformed = [
            {"kind": "guess"},
            {**compute, "op": "pow"},
            {**compute, "args": "F2"},
            {**compute, "args": ["F2"]},  # add needs two
            {**compute, "args": ["F5", 1]},  # a yes/no fact is not a number
            {**compute, "op": "div", "args": ["F2", 0]},
            {**compare, "op": "~"},
            {"kind": "compare", "left": "F2", "op": "<="},  # no right side
        ]
        for step in malformed:
            self.assertEqual(mod.check_step(step, ctx), "MALFORMED", step)
        for kind in ("note", "assert"):
            self.assertEqual(mod.check_step({"kind": kind}, ctx), "UNCHECKED")

    def test_todo1_uses_claimed_premises(self):
        trace = recorded("A", "C01")  # S2 misquotes income as 2850
        self.assertEqual(self.check("C01", trace, "S6"), "OK")
        honest = context_before("C01", canonical("C01"), "S6")
        self.assertEqual(mod.check_step(pick(trace, "S6"), honest), "ARITH_ERROR")


class TestTodo2CheckTrace(unittest.TestCase):
    """TODO 2: check_trace."""

    def labels(self, case, trace, **kwargs):
        return mod.check_trace(trace, data.facts(case), **kwargs)

    def test_todo2_all_20_traces(self):
        for (agent, case), trace in data.AGENT_TRACES.items():
            labels = self.labels(case, trace)
            self.assertEqual([r["id"] for r in labels], [s["id"] for s in trace])
            self.assertEqual(
                non_ok_of(labels), EXPECTED.get((agent, case), {}), (agent, case)
            )

    def test_todo2_contradiction(self):
        trace = recorded("B", "C08")
        found = non_ok_of(self.labels("C08", trace))
        self.assertEqual(found, {"X1": "CONTRADICTION"})
        agreeing = [{**s, "value": "fail"} if s["id"] == "X1" else s for s in trace]
        self.assertEqual(non_ok_of(self.labels("C08", agreeing)), {"X1": "REDUNDANT"})
        # The first value set is the one later steps are compared with.
        flips = [
            {"id": f"A{n}", "kind": "assert", "sets": "income_test", "value": value}
            for n, value in enumerate(("fail", "pass", "fail"))
        ]
        found = [row["label"] for row in self.labels("C08", flips)]
        self.assertEqual(found, ["UNCHECKED", "CONTRADICTION", "REDUNDANT"])

    def test_todo2_redundant(self):
        for case in ("C01", "C03"):
            found = non_ok_of(self.labels(case, recorded("B", case)))
            self.assertEqual(found, {"X1": "REDUNDANT"}, case)
        base = canonical("C01")
        again = {**pick(base, "S2"), "id": "S13"}
        note = {"id": "N1", "kind": "note", "claim": "Income was checked."}
        echo = {"id": "N2", "kind": "note", "claim": "income  WAS checked."}
        found = non_ok_of(self.labels("C01", base + [again, note, echo]))
        self.assertEqual(
            found, {"S13": "REDUNDANT", "N1": "UNCHECKED", "N2": "REDUNDANT"}
        )

    def test_todo2_error_localized(self):
        found = non_ok_of(self.labels("C01", recorded("A", "C01")))
        self.assertEqual(found, {"S2": "MISQUOTED"})

    def test_todo2_decontextualized_false_alarms(self):
        trace = canonical("C01")
        self.assertEqual(non_ok_of(self.labels("C01", trace)), {})
        alone = non_ok_of(self.labels("C01", trace, with_context=False))
        expected = {sid: "UNGROUNDED" for sid in ("S4", "S6", "S7", "S10", "S11")}
        expected["S12"] = "INVALID_INFERENCE"
        self.assertEqual(alone, expected)

    def test_todo2_duplicate_id_malformed(self):
        base = canonical("C01")
        labels = self.labels("C01", base + [dict(pick(base, "S2"))])
        self.assertEqual(labels[-1], {"id": "S2", "label": "MALFORMED"})
        notes = [
            {"id": "N1", "kind": "note", "claim": "One."},
            {"id": "N1", "kind": "note", "claim": "Two."},
        ]
        self.assertEqual(self.labels("C01", notes)[1]["label"], "MALFORMED")
        for bad in ({"steps": base}, ["S1"]):
            with self.assertRaises(TypeError):
                self.labels("C01", bad)

    def test_todo2_handles_drifted_trace(self):
        name = os.path.join(HERE, "fixtures", "c11_drifted_trace.json")
        with open(name, encoding="utf-8") as handle:
            raw = handle.read()
        trace = mod.generate_trace(ScriptedLLM([raw]), data.facts("C11"))
        labels = self.labels("C11", trace)
        self.assertEqual(len(labels), len(trace))
        self.assertEqual(
            non_ok_of(labels),
            {"S9": "UNCHECKED", "S10": "UNGROUNDED", "S13": "REDUNDANT"},
        )
        junk = [
            {"id": "H1", "kind": "lookup", "ref": ["F2"], "value": {"a": 1}},
            {"id": "H2", "kind": "compute", "op": ["add"], "args": None},
            {
                "id": "H3",
                "kind": "compare",
                "left": {"x": 1},
                "op": "<=",
                "right": [2],
                "sets": ["income_test"],
            },
            {"id": "H4", "kind": ["lookup"]},
        ]
        found = [row["label"] for row in self.labels("C11", junk)]
        self.assertEqual(found, ["MALFORMED"] * len(junk))


class TestTodo3ScoreTrace(unittest.TestCase):
    """TODO 3: score_trace."""

    def score(self, case, trace, non_ok=None, judged=None):
        labels = labels_for(trace, non_ok)
        return mod.score_trace(trace, data.facts(case), labels, judged)

    def test_todo3_profile(self):
        result = self.score("C01", recorded("A", "C01"), {"S2": "MISQUOTED"})
        self.assertEqual(set(result), SCORE_KEYS)
        self.assertEqual(result["intra_step_correctness"], 0.917)
        self.assertEqual(result["inter_step_consistency"], 1.0)
        self.assertEqual(result["informativeness"], 1.0)
        self.assertEqual(result["composite_min"], 0.917)
        self.assertEqual(result["bottleneck"], "intra_step_correctness")
        self.assertIs(result["process_sound"], False)
        self.assertIs(result["outcome_correct"], True)
        self.assertEqual(result["quadrant"], "unsound+right")
        self.assertEqual((result["steps"], result["unchecked"]), (12, 0))
        self.assertEqual(result["labels"][1], {"id": "S2", "label": "MISQUOTED"})

    def test_todo3_redundancy_not_unsound(self):
        result = self.score("C01", recorded("B", "C01"), {"X1": "REDUNDANT"})
        self.assertEqual(result["informativeness"], 0.923)
        self.assertEqual(result["bottleneck"], "informativeness")
        self.assertIs(result["process_sound"], True)
        self.assertEqual(result["quadrant"], "sound+right")
        result = self.score("C08", recorded("B", "C08"), {"X1": "CONTRADICTION"})
        self.assertEqual(result["inter_step_consistency"], 0.9)
        self.assertEqual(result["intra_step_correctness"], 1.0)
        self.assertEqual(result["bottleneck"], "inter_step_consistency")
        self.assertIs(result["process_sound"], False)

    def test_todo3_judge_resolves_unchecked(self):
        trace, non_ok = recorded("A", "C07"), {"X1": "UNCHECKED"}
        open_case = self.score("C07", trace, non_ok)
        self.assertIsNone(open_case["process_sound"])
        self.assertEqual(open_case["quadrant"], "unknown+right")
        self.assertEqual(open_case["unchecked"], 1)
        bad = self.score("C07", trace, non_ok, {"X1": "INVALID"})
        self.assertIs(bad["process_sound"], False)
        self.assertEqual(bad["intra_step_correctness"], 0.923)
        self.assertIn({"id": "X1", "label": "UNSUPPORTED"}, bad["labels"])
        unsure = self.score("C07", trace, non_ok, {"X1": "QUESTIONABLE"})
        self.assertIsNone(unsure["process_sound"])
        good = self.score("C07", trace, non_ok, {"X1": "VALID", "S1": "INVALID"})
        self.assertIs(good["process_sound"], True)  # verdicts only fill gaps
        self.assertEqual({r["label"] for r in good["labels"]}, {"OK"})

    def test_todo3_wrong_award(self):
        trace = [
            {**s, "value": 3000} if s["id"] == "S11" else s for s in canonical("C01")
        ]
        result = self.score("C01", trace)
        self.assertIs(result["outcome_correct"], False)
        self.assertEqual(result["quadrant"], "sound+wrong")
        silent = canonical("C01")[:-1]  # no conclude step
        self.assertIs(self.score("C01", silent)["outcome_correct"], False)

    def test_todo3_clean_and_errors(self):
        trace = recorded("A", "C03")
        result = self.score("C03", trace)
        self.assertEqual(result["composite_min"], 1.0)
        self.assertIsNone(result["bottleneck"])
        self.assertEqual(result["quadrant"], "sound+right")
        tied = self.score("C03", trace, {"S2": "MISQUOTED", "S3": "REDUNDANT"})
        self.assertEqual(tied["bottleneck"], "intra_step_correctness")
        with self.assertRaises(ValueError):
            mod.score_trace(trace, data.facts("C03"), labels_for(trace)[:-1])
        with self.assertRaises(ValueError):
            mod.score_trace([], data.facts("C03"), [])


class TestTodo4JudgeStep(unittest.TestCase):
    """TODO 4: judge_step, and the audit that uses all four TODOs."""

    def test_todo4_prompt_has_context(self):
        item = gold_item("G6")
        llm = ScriptedLLM([reply("VALID", "all three passed")])
        self.assertEqual(
            judge(llm, item), {"verdict": "VALID", "reason": "all three passed"}
        )
        prompt = llm.prompts[0]
        parts = [
            mod.JUDGE_HEADER,
            mod.render_case(data.facts("C01")),
            "Earlier steps:\n" + mod.render_steps(helpers.gold_prior(item)),
            "Step to check:\n" + mod.render_steps([item["step"]]),
            mod.JUDGE_CRITERIA,
        ]
        positions = [prompt.find(part) for part in parts]
        self.assertNotIn(-1, positions)
        self.assertEqual(positions, sorted(positions))

    def test_todo4_isolated_prompt_omits_context(self):
        item = gold_item("G6")
        llm = ScriptedLLM([reply("QUESTIONABLE")])
        judge(llm, item, with_context=False)
        prompt = llm.prompts[0]
        self.assertIn(item["step"]["claim"], prompt)
        self.assertIn(mod.JUDGE_CRITERIA, prompt)
        self.assertNotIn("Earlier steps:", prompt)
        self.assertNotIn("monthly household income", prompt)
        for step in helpers.gold_prior(item):
            self.assertNotIn(step["claim"], prompt)

    def test_todo4_bad_json_is_questionable(self):
        fallback = {"verdict": "QUESTIONABLE", "reason": "judge output invalid"}
        for text in ("no json", reply("MAYBE"), '{"verdict": "VALID"}'):
            llm = ScriptedLLM(lambda _prompt, text=text: text)
            self.assertEqual(judge(llm, gold_item("G1")), fallback, text)
            self.assertEqual(len(llm.prompts), 1, "use retries=0: one call per step")

    def test_todo4_audit_with_scripted_judge(self):
        def gold_judge(prompt):
            asked = prompt.split("Step to check:")[1]
            for item in data.JUDGE_GOLD:
                if item["step"]["claim"] in asked:
                    return reply(item["gold"])
            raise AssertionError("only free-text steps should reach the judge")

        llm = ScriptedLLM(gold_judge)
        rows = mod.audit_rows(llm)
        self.assertEqual(len(llm.prompts), 3)
        quadrants = {
            agent: Counter(r["quadrant"] for r in rows if r["agent"] == agent)
            for agent in data.AGENTS
        }
        self.assertEqual(
            quadrants["A"],
            {"sound+right": 5, "unsound+right": 4, "unsound+wrong": 1},
        )
        self.assertEqual(
            quadrants["B"],
            {"sound+right": 7, "unsound+right": 1, "unsound+wrong": 2},
        )


class CappedLLM:  # pylint: disable=too-few-public-methods
    """Passes calls to the real model but can never exceed `cap` of them.

    A request is refused unless its worst case (1 + retries) still fits.
    """

    def __init__(self, llm, cap):
        self.llm, self.cap, self.reserved = llm, cap, 0

    def generate_json(self, prompt, schema, *, retries=2, **kwargs):
        if self.reserved + retries + 1 > self.cap:
            raise AssertionError(f"Layer 2 may use at most {self.cap} model calls")
        self.reserved += retries + 1
        return self.llm.generate_json(prompt, schema, retries=retries, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, no cache, 18 calls at worst."""

    llm = None

    @classmethod
    def setUpClass(cls):
        real = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        cls.llm = None if real is None else CappedLLM(real, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_judge_matches_gold(self):  # at most 6 calls
        misses = []
        print()
        for item in data.JUDGE_GOLD:
            got = judge(self.llm, item)
            print(f"  {item['gid']}: judge {got['verdict']}, gold {item['gold']}")
            if got["verdict"] != item["gold"]:
                misses.append((item["gid"], got["verdict"], got["reason"]))
        self.assertLessEqual(len(misses), 1, misses)

    def test_live_context_validates_g6(self):  # at most 3 calls
        def trial():
            try:
                got = judge(self.llm, gold_item("G6"))
            except labkit.BackendError as exc:
                return False, f"backend error: {exc}"
            return got["verdict"] == "VALID", f"{got['verdict']}: {got['reason']}"

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_trace_is_auditable(self):  # at most 9 calls
        case_facts = data.facts("C11")

        def trial():
            try:
                trace = mod.generate_trace(self.llm, case_facts)
            except labkit.LabkitError as exc:
                return False, f"{type(exc).__name__}: {exc}"
            labels = mod.check_trace(trace, case_facts)
            result = mod.score_trace(trace, case_facts, labels)
            print(f"\n  live trace: {len(trace)} steps, not OK: {non_ok_of(labels)}")
            complete = len(labels) == len(trace) and SCORE_KEYS <= set(result)
            known = all(row["label"] in helpers.LABELS for row in labels)
            return complete and known, non_ok_of(labels)

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
