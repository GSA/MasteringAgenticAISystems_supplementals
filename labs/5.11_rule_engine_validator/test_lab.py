"""
Chapter 5.11 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 29 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. TODO 2 needs TODO 1, and TODOs 3 and 4 need TODO 2.
Layer 2 adds two TestLive tests that ask a real model to translate the amendment
three times (at most 9 model calls). Without --live, or without any model
backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names describe each test, so the tests carry no separate docstrings.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit import extract_json  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import policy_data as data  # noqa: E402
import rules_kit as kit  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "amendment_reply.json"), "rb") as handle:
    REPLY = json.load(handle)["reply"]

LIVE_PROPOSALS = 3
JSON_RETRIES = 2  # so one proposal is at most 3 model calls, and 3 are at most 9
STATIC = ("unreachable", "redundant", "subsumed_conflict")

# A.8: why CASE_A was approved on an expedited basis.
CASE_A_DECISION = [
    "decision = 'approve_expedited' <- R07 (cycle 3): urgency='emergency', "
    "income_status='eligible', county_resident=True",
    "  note: R06 (cycle 6) proposed 'approve'; kept 'approve_expedited' from R07",
    "  urgency = 'emergency' <- R05 (cycle 1): shutoff_days=3",
    "    shutoff_days = 3 (input)",
    "  income_status = 'eligible' <- R02 (cycle 2): income_ratio_pct=120",
    "    income_ratio_pct = 120 (input)",
    "  county_resident = True (input)",
]
R08_NOTE = (
    "  note: R08 (cycle 4) proposed 'refer_review'; kept 'approve_expedited' from R07"
)

# The conflict sets used by TODO 1 (the hybrid run's cycles 3 and 4). By then R02
# and R05 have fired, so refraction keeps them off the agenda.
FIRED = {a.key for a in kit.activations(data.BASE_RULES, data.CASE_A, set())}
AGENDA3 = kit.activations(data.BASE_RULES, data.AGENDA3_WM, FIRED)
AGENDA4 = [a for a in AGENDA3 if a.rule.id != "R07"]


def order_of(result):
    """The rule ids in firing order."""
    return [f.rule_id for f in result.trace]


def clashes(result):
    """(attr, kept_by, rejected_by, cycle) for every contradiction."""
    return [(c.attr, c.kept_by, c.rejected_by, c.cycle) for c in result.contradictions]


def values(case):
    """A grid case as a tuple in GRID key order."""
    return tuple(case[key] for key in data.GRID)


def conflicts(findings):
    """(rules, count, example values) for every conflict finding."""
    return [
        (f.rules, f.count, values(f.example)) for f in findings if f.kind == "conflict"
    ]


def static_rows(findings):
    """(kind, rules) for the findings that need no cases."""
    return [(f.kind, f.rules) for f in findings if f.kind in STATIC]


def rule(rule_id, conditions, actions, priority=0, added="2024-07-01"):
    """A small synthetic rule: conditions and actions as tuples."""
    return kit.Rule(rule_id, tuple(conditions), tuple(actions), priority, added)


def validated(rules):
    """Your validator on the benefits grid."""
    return mod.validate(rules, data.INPUTS, data.GRID)


def reference_unreachable(rules):
    """Ids of rules with a condition no input and no action can satisfy."""
    made = {action for r in rules for action in r.actions}
    names = {attr for attr, _ in made}
    return {
        r.id
        for r in rules
        for attr, op, value in r.conditions
        if op != "missing"
        and attr not in data.INPUTS
        and (attr not in names or (op == "==" and (attr, value) not in made))
    }


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_guided_rule_base_loads(self):
        self.assertEqual(len(data.BASE_RULES), 12)
        self.assertEqual(len({r.id for r in data.BASE_RULES}), 12)
        for r in data.BASE_RULES:
            for _, op, _ in r.conditions:
                self.assertIn(op, kit.OPS)
            date.fromisoformat(r.added)
            self.assertTrue(r.text)
        self.assertEqual(len(data.INPUTS), 5)
        self.assertEqual(set(data.GRID), set(data.INPUTS))
        self.assertEqual(len(list(kit.grid_cases(data.GRID))), 96)

    def test_guided_agenda_case_a_cycle1(self):
        first = kit.activations(data.BASE_RULES, data.CASE_A, set())
        self.assertEqual([a.rule.id for a in first], ["R02", "R05"])
        self.assertEqual([a.rule.id for a in AGENDA3], ["R06", "R07", "R09", "R11"])
        unmarked = kit.activations(data.BASE_RULES, data.AGENDA3_WM, set())
        self.assertEqual(
            [a.rule.id for a in unmarked],
            ["R02", "R05", "R06", "R07", "R09", "R11"],
        )

    def test_guided_naive_engine_loops(self):
        ids, reason = kit.naive_run(data.BASE_RULES, data.CASE_A, max_cycles=10)
        self.assertEqual(ids, ["R02"] * 10)
        self.assertEqual(reason, "max_cycles")

    def test_guided_backward_chaining_case_b(self):
        goal = ("decision", "approve_expedited")
        proof = kit.prove(data.BASE_RULES, goal, data.INPUTS, data.CASE_B.get)
        self.assertTrue(proof.proven)
        self.assertEqual(proof.examined, ["R07", "R05", "R02"])
        self.assertEqual(
            proof.asked, ["shutoff_days", "income_ratio_pct", "county_resident"]
        )

    def test_guided_propose_rules_parses_fixture(self):
        llm = ScriptedLLM([REPLY])
        candidates, rejected = kit.propose_rules(llm)
        self.assertEqual([c.id for c in candidates], ["C1", "C2"])
        self.assertEqual([c.priority for c in candidates], [95, 50])
        self.assertEqual({c.added for c in candidates}, {"2026-12-01"})
        self.assertEqual(len(rejected), 1)
        self.assertIn("approx", rejected[0])
        self.assertEqual(len(llm.calls), 1)
        self.assertIn(data.AMENDMENT_TEXT, llm.prompts[0])


class TestTodo1Resolve(unittest.TestCase):
    """TODO 1: resolve."""

    def winners(self, strategy):
        """Winners on agendas 3 and 4, also with each list reversed."""
        found = []
        for agenda in (AGENDA3, AGENDA4):
            winner = mod.resolve(agenda, strategy).rule.id
            self.assertEqual(
                mod.resolve(list(reversed(agenda)), strategy).rule.id,
                winner,
                "ties must go to the lowest index, not to the first list item",
            )
            found.append(winner)
        return found

    def test_todo1_order_of_entry(self):
        self.assertEqual(self.winners("order"), ["R06", "R06"])

    def test_todo1_priority_with_index_tie(self):
        self.assertEqual(self.winners("priority"), ["R07", "R09"])

    def test_todo1_specificity(self):
        self.assertEqual(self.winners("specificity"), ["R07", "R11"])

    def test_todo1_recency(self):
        self.assertEqual(self.winners("recency"), ["R07", "R11"])

    def test_todo1_hybrid(self):
        self.assertEqual(self.winners("hybrid"), ["R07", "R11"])
        cond, act = [("x", "==", 1)], [("y", 1)]
        old = rule("OLD", cond, act, 5, "2024-01-01")
        new = rule("NEW", cond, act, 5, "2025-01-01")
        agenda = kit.activations([old, new], {"x": 1}, set())
        self.assertEqual(mod.resolve(agenda, "hybrid").rule.id, "NEW")
        twins = kit.activations([old, old], {"x": 1}, set())
        self.assertEqual(mod.resolve(twins, "hybrid").index, 0)

    def test_todo1_rejects_empty_and_unknown(self):
        with self.assertRaises(ValueError):
            mod.resolve([], "hybrid")
        with self.assertRaises(ValueError):
            mod.resolve(AGENDA3, "random")


class TestTodo2Run(unittest.TestCase):
    """TODO 2: run."""

    def test_todo2_case_a_hybrid_firing_order(self):
        result = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertEqual(order_of(result), "R05 R02 R07 R11 R09 R06".split())
        self.assertEqual([f.cycle for f in result.trace], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result.wm["decision"], "approve_expedited")
        self.assertEqual(result.wm["tier"], "priority")
        self.assertEqual(clashes(result), [("decision", "R07", "R06", 6)])
        only = result.contradictions[0]
        self.assertEqual((only.kept, only.proposed), ("approve_expedited", "approve"))
        self.assertEqual(result.stopped_reason, "quiescence")
        self.assertEqual(result.derived_by["decision"], "R07")
        self.assertEqual(result.trace[2].changed, {"decision": "approve_expedited"})

    def test_todo2_strategy_changes_outcome(self):
        expected = {
            "order": ("R02 R05 R06 R07 R09 R11", "approve"),
            "priority": ("R05 R02 R07 R09 R11 R06", "approve_expedited"),
            "specificity": ("R02 R11 R06 R09 R05 R07", "approve"),
            "recency": ("R05 R02 R07 R11 R06 R09", "approve_expedited"),
        }
        for strategy, (order, decision) in expected.items():
            result = mod.run(data.BASE_RULES, data.CASE_A, strategy)
            self.assertEqual(order_of(result), order.split(), strategy)
            self.assertEqual(result.wm["decision"], decision, strategy)
            self.assertEqual(result.wm["tier"], "priority", strategy)
            self.assertEqual(len(result.contradictions), 1, strategy)
            self.assertEqual(result.stopped_reason, "quiescence", strategy)

    def test_todo2_agenda_recorded(self):
        result = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertEqual(
            [f.agenda for f in result.trace],
            [
                ("R02", "R05"),
                ("R02",),
                ("R06", "R07", "R09", "R11"),
                ("R06", "R09", "R11"),
                ("R06", "R09"),
                ("R06",),
            ],
        )

    def test_todo2_refraction_and_cycle_limit(self):
        loop = rule("LOOP", [("x", "==", 1)], [("x", 1), ("y", 2)])
        result = mod.run([loop], {"x": 1})
        self.assertEqual(order_of(result), ["LOOP"])
        self.assertEqual(result.stopped_reason, "quiescence")
        self.assertEqual(result.wm, {"x": 1, "y": 2})
        short = mod.run(data.BASE_RULES, data.CASE_A, max_cycles=3)
        self.assertEqual(order_of(short), ["R05", "R02", "R07"])
        self.assertEqual(short.stopped_reason, "max_cycles")
        exact = mod.run(data.BASE_RULES, data.CASE_A, max_cycles=6)
        self.assertEqual(exact.stopped_reason, "quiescence")

    def test_todo2_contradiction_policies(self):
        full = "R05 R02 R07 R08 R10 R06".split()
        flag = mod.run(data.BASE_RULES, data.CASE_B)
        self.assertEqual(order_of(flag), full)
        self.assertEqual(flag.wm["decision"], "approve_expedited")
        self.assertNotIn("reason", flag.wm)  # an overruled rule applies nothing
        self.assertEqual(flag.wm["tier"], "standard")
        self.assertEqual(
            clashes(flag),
            [("decision", "R07", "R08", 4), ("decision", "R07", "R06", 6)],
        )
        self.assertEqual(flag.stopped_reason, "quiescence")

        over = mod.run(data.BASE_RULES, data.CASE_B, on_contradiction="overwrite")
        self.assertEqual(order_of(over), full)
        self.assertEqual(over.wm["decision"], "approve")
        self.assertEqual(over.wm["reason"], "overpayment_hold")
        self.assertEqual(
            clashes(over),
            [("decision", "R07", "R08", 4), ("decision", "R08", "R06", 6)],
        )

        halt = mod.run(data.BASE_RULES, data.CASE_B, on_contradiction="halt")
        self.assertEqual(order_of(halt), full[:4])
        self.assertEqual(halt.stopped_reason, "contradiction")
        self.assertEqual(halt.wm["decision"], "approve_expedited")
        self.assertNotIn("reason", halt.wm)
        self.assertEqual(len(halt.contradictions), 1)

        fixed_input = mod.run([rule("Z", [("x", "==", 1)], [("x", 2)])], {"x": 1})
        self.assertEqual(clashes(fixed_input), [("x", "INPUT", "Z", 1)])
        self.assertEqual(fixed_input.wm, {"x": 1})
        with self.assertRaises(ValueError):
            mod.run(data.BASE_RULES, data.CASE_B, on_contradiction="ignore")

    def test_todo2_no_session_contamination(self):
        rules, case = copy.deepcopy(data.BASE_RULES), copy.deepcopy(data.CASE_A)
        first = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertIsNot(first.wm, data.CASE_A)
        self.assertEqual(data.CASE_A, case)
        self.assertEqual(data.BASE_RULES, rules)
        second = mod.run(data.BASE_RULES, data.CASE_C)
        self.assertEqual(second.trace, [])
        self.assertNotIn("tier", second.wm)
        self.assertNotIn("decision", second.wm)

    def test_todo2_chapter_example(self):
        flag = mod.run(data.CHAPTER_RULES, data.CHAPTER_PATIENT, "priority")
        self.assertEqual(order_of(flag), ["Rule2", "Rule1", "Rule3", "Rule4"])
        self.assertEqual(
            [f.agenda for f in flag.trace],
            [
                ("Rule1", "Rule2"),
                ("Rule1", "Rule3", "Rule4"),
                ("Rule3", "Rule4"),
                ("Rule4",),
            ],
        )
        self.assertEqual(
            clashes(flag),
            [
                ("suspected_diagnosis", "Rule2", "Rule1", 2),
                ("confidence", "Rule2", "Rule1", 2),
            ],
        )
        over = mod.run(
            data.CHAPTER_RULES, data.CHAPTER_PATIENT, "priority", "overwrite"
        )
        self.assertEqual(order_of(over), ["Rule2", "Rule1"])
        self.assertEqual(over.wm["suspected_diagnosis"], "respiratory_infection")
        self.assertNotIn("recommend_action", over.wm)
        self.assertNotIn("recommend_medication", over.wm)


class TestTodo3Explain(unittest.TestCase):
    """TODO 3: explain."""

    def test_todo3_case_a_decision_exact(self):
        result = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertEqual(mod.explain(result, "decision"), CASE_A_DECISION)

    def test_todo3_case_b_lists_overruled_rules(self):
        flag = mod.run(data.BASE_RULES, data.CASE_B)
        expected = [CASE_A_DECISION[0], R08_NOTE, *CASE_A_DECISION[1:]]
        self.assertEqual(mod.explain(flag, "decision"), expected)
        over = mod.run(data.BASE_RULES, data.CASE_B, on_contradiction="overwrite")
        self.assertEqual(
            mod.explain(over, "decision")[:3],
            [
                "decision = 'approve' <- R06 (cycle 6): income_status='eligible', "
                "county_resident=True",
                "  note: R08 (cycle 4) replaced 'approve_expedited' from R07 "
                "with 'refer_review'",
                "  note: R06 (cycle 6) replaced 'refer_review' from R08 "
                "with 'approve'",
            ],
        )

    def test_todo3_input_and_unknown(self):
        result = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertEqual(
            mod.explain(result, "shutoff_days"), ["shutoff_days = 3 (input)"]
        )
        empty = mod.run(data.BASE_RULES, data.CASE_C)
        self.assertEqual(
            mod.explain(empty, "decision"),
            ["decision is unknown: no rule concluded it"],
        )
        refused = mod.run([rule("Z", [("x", "==", 1)], [("x", 2)])], {"x": 1})
        self.assertEqual(
            mod.explain(refused, "x"),
            ["x = 1 (input)", "  note: Z (cycle 1) proposed 2; kept 1 from INPUT"],
        )

    def test_todo3_tier_each_attr_once(self):
        result = mod.run(data.BASE_RULES, data.CASE_A)
        self.assertEqual(
            mod.explain(result, "tier"),
            [
                "tier = 'priority' <- R11 (cycle 4): has_vulnerable_member=True, "
                "income_status='eligible', county_resident=True",
                "  has_vulnerable_member = True (input)",
                *CASE_A_DECISION[4:6],
                "  county_resident = True (input)",
            ],
        )
        shared = [
            rule("A", [("x", "==", 1)], [("p", 1)]),
            rule("B", [("p", "==", 1), ("x", "==", 1)], [("q", 1)]),
        ]
        self.assertEqual(
            mod.explain(mod.run(shared, {"x": 1}), "q"),
            [
                "q = 1 <- B (cycle 2): p=1, x=1",
                "  p = 1 <- A (cycle 1): x=1",
                "    x = 1 (input)",
            ],
        )


class TestTodo4Validate(unittest.TestCase):
    """TODO 4: validate."""

    def test_todo4_static_findings_base(self):
        self.assertEqual(
            static_rows(validated(data.BASE_RULES)),
            [
                ("unreachable", ("R12",)),
                ("redundant", ("R09", "R11")),
                ("subsumed_conflict", ("R06", "R07")),
            ],
        )
        narrow = rule("NARROW", [("a", "==", 1), ("b", "==", 1)], [("d", "no")])
        broad = rule("BROAD", [("a", "==", 1)], [("d", "yes")])
        twin = rule("TWIN", broad.conditions, broad.actions)
        grid = {"a": [1], "b": [1]}
        found = mod.validate([narrow, broad, twin], {"a", "b"}, grid, "d")
        self.assertEqual(
            static_rows(found),
            [
                ("redundant", ("BROAD", "TWIN")),
                ("subsumed_conflict", ("BROAD", "NARROW")),
                ("subsumed_conflict", ("TWIN", "NARROW")),
            ],
        )

    def test_todo4_dynamic_conflicts_base(self):
        self.assertEqual(
            conflicts(validated(data.BASE_RULES)),
            [
                (("R01", "R08"), 6, (False, 120, True, 3, True)),
                (("R06", "R07"), 4, (True, 120, True, 3, False)),
                (("R06", "R08"), 4, (True, 120, True, 20, True)),
                (("R07", "R08"), 2, (True, 120, True, 3, True)),
            ],
        )

    def test_todo4_gap_base(self):
        found = validated(data.BASE_RULES)
        self.assertEqual(
            [f.kind for f in found],
            [*STATIC, "conflict", "conflict", "conflict", "conflict", "gap"],
        )
        gap = found[-1]
        self.assertEqual((gap.rules, gap.count), ((), 12))
        self.assertEqual(values(gap.example), (True, 150, True, 3, False))

    def test_todo4_boundary_fix_closes_gap(self):
        found = validated(data.fixed_rules())
        self.assertEqual(len(found), 7)
        self.assertNotIn("gap", [f.kind for f in found])
        self.assertEqual(static_rows(found), static_rows(validated(data.BASE_RULES)))
        self.assertEqual(
            conflicts(found),
            [
                (("R01", "R08"), 12, (False, 120, True, 3, True)),
                (("R06", "R07"), 8, (True, 120, True, 3, False)),
                (("R06", "R08"), 8, (True, 120, True, 20, True)),
                (("R07", "R08"), 4, (True, 120, True, 3, True)),
            ],
        )

    def test_todo4_value_level_unreachable(self):
        typo = rule("X1", [("decision", "==", "approved")], [("letter", "send")], 10)
        absent = rule("X2", [("waiver", "missing", None)], [("note", "none")], 10)
        found = validated(data.fixed_rules() + [typo, absent])
        self.assertEqual(
            [f.rules for f in found if f.kind == "unreachable"],
            [("R12",), ("X1",)],
        )

    def test_todo4_chapter_rules(self):
        found = mod.validate(
            data.CHAPTER_RULES,
            data.CHAPTER_INPUTS,
            data.CHAPTER_GRID,
            decision_attr="recommend_action",
        )
        self.assertIn(("subsumed_conflict", ("Rule1", "Rule2")), static_rows(found))
        counts = {f.rules: f.count for f in found if f.kind == "conflict"}
        self.assertEqual(counts.get(("Rule3", "Rule5")), 2)

    def test_todo4_recorded_amendment(self):
        candidates, _ = kit.parse_candidates(extract_json(REPLY))
        found = validated(data.fixed_rules() + candidates)
        self.assertEqual(static_rows(found), static_rows(validated(data.BASE_RULES)))
        self.assertNotIn("gap", [f.kind for f in found])
        self.assertEqual(
            conflicts(found),
            [
                (("C1", "R04"), 6, (True, 170, False, 3, False)),
                (("C1", "R06"), 10, (True, 120, True, 3, False)),
                (("C1", "R08"), 5, (True, 120, True, 3, True)),
                (("C2", "R03"), 12, (True, 170, True, 3, False)),
                (("R01", "R08"), 15, (False, 120, True, 3, True)),
                (("R06", "R08"), 10, (True, 120, True, 20, True)),
            ],
        )


class CappedLLM:
    """A hard limit for Layer 2: three proposals of at most three calls each."""

    def __init__(self, llm):
        self.llm = llm
        self.proposals = 0

    def generate_json(self, prompt, schema, *, retries=JSON_RETRIES, cache=False):
        """Pass one proposal on, never cached and with at most two repairs."""
        if self.proposals >= LIVE_PROPOSALS:
            raise AssertionError("Layer 2 call limit reached")
        self.proposals += 1
        return self.llm.generate_json(
            prompt, schema, retries=min(retries, JSON_RETRIES), cache=bool(cache)
        )


class TestLive(unittest.TestCase):
    """Layer 2: a real model translates the amendment three times, no cache."""

    proposals: list = []  # (candidates, rejected) pairs, filled only when live

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            return
        validated(data.BASE_RULES)  # unfinished TODOs stop here, before any call
        capped = CappedLLM(llm)
        cls.proposals = [
            kit.propose_rules(capped, cache=False) for _ in range(LIVE_PROPOSALS)
        ]

    def setUp(self):
        if not self.proposals:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_validator_handles_real_translations(self):
        parsed = [candidates for candidates, _ in self.proposals if candidates]
        rejected = [reasons for _, reasons in self.proposals]
        self.assertGreaterEqual(len(parsed), 2, f"rejected: {rejected}")
        for candidates in parsed:
            base = data.fixed_rules()
            rules = base + candidates
            before = copy.deepcopy(rules)
            found = validated(rules)
            self.assertEqual(found, validated(rules), "not deterministic")
            self.assertEqual(rules, before)
            self.assertEqual(base, data.fixed_rules())
            known = {r.id for r in rules} | {"INPUT"}
            for finding in found:
                self.assertLessEqual(set(finding.rules), known)
            ids = {c.id for c in candidates}
            flagged = {f.rules[0] for f in found if f.kind == "unreachable"}
            self.assertEqual(flagged & ids, reference_unreachable(rules) & ids)

    def test_live_amendment_conflicts_surface(self):
        surfaced = []
        for candidates, _ in self.proposals:
            ids = {c.id for c in candidates}
            found = validated(data.fixed_rules() + candidates) if ids else []
            surfaced.append(
                sorted(
                    f.rules
                    for f in found
                    if f.kind in ("conflict", "subsumed_conflict")
                    and ids & set(f.rules)
                )
            )
        print(f"\nconflicts naming a candidate, per proposal: {surfaced}")
        self.assertGreaterEqual(sum(1 for rows in surfaced if rows), 2, surfaced)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
