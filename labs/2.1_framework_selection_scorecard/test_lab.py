"""
Chapter 2.1 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 20 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 18 calls, 9 per test); without --live, or without any model backend,
they are reported as skipped.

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
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import selection_data as data  # noqa: E402
import spike  # noqa: E402

mod = load_impl()
P = data.PROJECTS

# A test-only profile that no framework fits well.
PROFILE_X = {
    "control_flow": "linear",
    "state": "structured_merge",
    "collaboration": "role_hierarchy",
    "deployment": "human_oversight",
    "determinism_required": False,
}
# P8 as it looks after a CYCLE_NEEDED spike.
CYCLIC_P8 = dict(P["P8"], control_flow="cyclic", state="structured_merge")

# id: (proposed, recommended, fit, runner-up, fit, flags, share, label, spike)
BOARD = {
    "P1": ("LangGraph", "LangChain", 1.0, "LangGraph", 0.625,
           ["OVER_ENGINEERING"], 1.0, "ROBUST", "LINEAR_CONFIRMED"),
    "P2": ("Semantic Kernel", "LangGraph", 1.0, "LangChain", 0.5,
           ["UNNECESSARY_ABSTRACTION"], 0.941, "ROBUST", "-"),
    "P3": ("AutoGen", "LangChain", 0.75, "LangGraph", 0.625,
           ["DETERMINISM_VIOLATION"], 0.89, "SENSITIVE", "-"),
    "P4": ("CrewAI", "LangGraph", 0.75, "LangChain", 0.25,
           ["FORCED_ITERATION"], 0.906, "ROBUST", "-"),
    "P5": ("Semantic Kernel", "Semantic Kernel", 0.75, "LangChain", 0.25,
           [], 0.867, "SENSITIVE", "-"),
    "P6": ("CrewAI", "CrewAI", 0.75, "LangChain", 0.25,
           [], 0.867, "SENSITIVE", "-"),
    "P7": ("AutoGen", "AutoGen", 1.0, "CrewAI", 0.125,
           [], 1.0, "ROBUST", "-"),
    "P8": ("LangChain", "LangGraph", 1.0, "LangChain", 0.5,
           ["CYCLES_AS_WORKAROUNDS"], 0.941, "ROBUST", "CYCLE_NEEDED"),
}  # fmt: skip
BOARD_KEYS = (
    "proposed",
    "recommended",
    "top_score",
    "runner_up",
    "runner_up_score",
    "flags",
    "share",
    "label",
    "verdict",
)


def recorded(name):
    """A ScriptedLLM that replays fixtures/<name>.json in order."""
    with open(os.path.join(HERE, "fixtures", f"{name}.json"), encoding="utf-8") as f:
        return ScriptedLLM(json.load(f))


def quietly(func, *args, **kwargs):
    """Call func and return (result, what it printed)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = func(*args, **kwargs)
    return result, buffer.getvalue()


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_matrix_cells_are_cited(self):
        cited = set()
        for dim in data.DIMENSIONS:
            for value, row in data.FIT[dim].items():
                self.assertEqual(list(row), data.FRAMEWORKS)
                self.assertTrue(set(row.values()) <= {0, 1, 2})
                cited |= {(dim, value, f) for f, fit in row.items() if fit}
        self.assertEqual(set(data.FIT_SOURCES), cited)
        for section, quote in data.FIT_SOURCES.values():
            self.assertTrue(section.strip() and quote.strip())
        self.assertEqual(list(data.MISMATCH_TEXT), data.MISMATCH_CODES)
        for project in P.values():
            for dim in data.DIMENSIONS:
                self.assertIn(project[dim], data.FIT[dim])
            self.assertIn(project["proposed"], data.FRAMEWORKS)

    def test_score_worked_example(self):
        value, printed = quietly(mod.score, P["P2"], "LangGraph", explain=True)
        self.assertEqual(value, 1.0)
        self.assertEqual(len(printed.splitlines()), 4)
        self.assertEqual(mod.score(P["P2"], "LangChain"), 0.5)

    def test_notice_check_rules(self):
        first = spike.NOTICE_ITEMS[0]
        self.assertEqual(
            spike.notice_check(first["source"], first),
            [
                "TOO_LONG: 75 words (limit 60)",
                "LONG_SENTENCE: sentence 1 has 75 words (limit 15)",
                "MISSING: '15 March 2027'",
                "BANNED: 'hereby'",
                "BANNED: 'pursuant'",
                "BANNED: 'shall'",
            ],
        )
        drafts = recorded("notice_cyclic")
        # "6:30 p.m. in Room 204" stays inside one 23-word sentence
        self.assertEqual(
            spike.notice_check(drafts.generate(""), first),
            ["LONG_SENTENCE: sentence 1 has 23 words (limit 15)"],
        )
        self.assertEqual(spike.notice_check(drafts.generate(""), first), [])

    def test_spike_cyclic_evidence(self):
        llm = recorded("notice_cyclic")
        evidence, printed = quietly(spike.run_spike, llm, "notice")
        self.assertEqual(
            (evidence.first_pass, evidence.final_pass, evidence.rounds),
            (1, 3, [2, 1, 2]),
        )
        self.assertEqual((evidence.calls, len(llm.prompts), llm.remaining), (5, 5, 0))
        self.assertIn("LONG_SENTENCE", llm.prompts[1])
        self.assertIn("N1 round 1 FAIL LONG_SENTENCE", printed)
        before = dict(P["P8"])
        profile, verdict = spike.apply_evidence(P["P8"], evidence)
        self.assertEqual(verdict, "CYCLE_NEEDED")
        self.assertEqual(
            (profile["control_flow"], profile["state"]),
            ("cyclic", "structured_merge"),
        )
        self.assertEqual(P["P8"], before)

    def test_spike_linear_and_unresolved(self):
        for fixture, kind, pid in (
            ("faq_ok", "faq", "P1"),
            ("notice_linear", "notice", "P8"),
        ):
            evidence, _ = quietly(spike.run_spike, recorded(fixture), kind)
            self.assertEqual(
                (evidence.first_pass, evidence.final_pass, evidence.calls), (3, 3, 3)
            )
            self.assertEqual(
                spike.apply_evidence(P[pid], evidence)[1], "LINEAR_CONFIRMED"
            )
        stubborn = ScriptedLLM(lambda _: "Pursuant to the code, the board shall meet.")
        evidence, _ = quietly(spike.run_spike, stubborn, "notice")
        self.assertEqual((evidence.final_pass, evidence.calls), (0, 9))
        profile, verdict = spike.apply_evidence(P["P8"], evidence)
        self.assertEqual((profile, verdict), (P["P8"], "UNRESOLVED"))


class TestTodo1Rank(unittest.TestCase):
    """TODO 1: rank."""

    def test_todo1_p1_order(self):
        self.assertEqual(
            mod.rank(P["P1"]),
            [
                ("LangChain", 1.0),
                ("LangGraph", 0.625),
                ("CrewAI", 0.125),
                ("AutoGen", 0.0),
                ("Semantic Kernel", 0.0),
            ],
        )

    def test_todo1_tie_break_simplest_first(self):
        self.assertEqual(
            mod.rank(PROFILE_X),
            [
                ("LangGraph", 0.375),
                ("CrewAI", 0.375),
                ("AutoGen", 0.375),
                ("LangChain", 0.25),
                ("Semantic Kernel", 0.0),
            ],
        )

    def test_todo1_veto_removes_autogen(self):
        ranked = mod.rank(P["P3"])
        self.assertEqual(len(ranked), 4)
        self.assertNotIn("AutoGen", [name for name, _ in ranked])
        self.assertEqual(mod.recommend(P["P7"]), "AutoGen")
        audited = dict(P["P7"], determinism_required=True)
        self.assertEqual(mod.rank(audited)[0], ("CrewAI", 0.125))
        self.assertEqual(mod.recommend(audited), "NO_FIT")

    def test_todo1_custom_weights(self):
        flow_heavy = dict(data.EQUAL_WEIGHTS, control_flow=3)
        self.assertEqual(
            mod.rank(P["P5"], flow_heavy)[:2],
            [("LangChain", 0.5), ("Semantic Kernel", 0.5)],
        )
        team_heavy = dict(data.EQUAL_WEIGHTS, collaboration=3)
        self.assertEqual(
            mod.rank(P["P4"], team_heavy)[:2],
            [("LangGraph", 0.5), ("CrewAI", 0.5)],
        )

    def test_todo1_bad_inputs_raise(self):
        with self.assertRaisesRegex(ValueError, "state"):
            mod.rank(dict(P["P1"], state="enormous"))
        missing_key = {d: 1 for d in data.DIMENSIONS[:3]}
        bad_weights = [
            missing_key,
            dict(data.EQUAL_WEIGHTS, state=-1),
            {d: 0 for d in data.DIMENSIONS},
            dict(data.EQUAL_WEIGHTS, state=True),
            dict(data.EQUAL_WEIGHTS, state="2"),
        ]
        for weights in bad_weights:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                mod.rank(P["P1"], weights)


class TestTodo2Audit(unittest.TestCase):
    """TODO 2: audit."""

    def test_todo2_over_engineering(self):
        self.assertEqual(mod.audit(P["P1"], "LangGraph"), ["OVER_ENGINEERING"])
        self.assertEqual(mod.audit(P["P3"], "LangGraph"), [])

    def test_todo2_unnecessary_abstraction(self):
        self.assertEqual(
            mod.audit(P["P2"], "Semantic Kernel"), ["UNNECESSARY_ABSTRACTION"]
        )
        self.assertEqual(mod.audit(P["P5"], "Semantic Kernel"), [])

    def test_todo2_cycles(self):
        self.assertEqual(mod.audit(P["P4"], "CrewAI"), ["FORCED_ITERATION"])
        self.assertEqual(mod.audit(CYCLIC_P8, "LangChain"), ["CYCLES_AS_WORKAROUNDS"])
        self.assertEqual(mod.audit(P["P6"], "CrewAI"), [])
        self.assertEqual(mod.audit(P["P8"], "LangChain"), [])

    def test_todo2_determinism(self):
        self.assertEqual(mod.audit(P["P3"], "AutoGen"), ["DETERMINISM_VIOLATION"])
        self.assertEqual(mod.audit(P["P7"], "AutoGen"), [])

    def test_todo2_recommended_never_flagged(self):
        # P8 is checked in its cyclic form, the one its recommendation fits.
        for pid, expected in BOARD.items():
            profile = CYCLIC_P8 if pid == "P8" else P[pid]
            name = expected[1]
            self.assertEqual(mod.audit(profile, name), [], f"{pid} {name}")
        with self.assertRaises(ValueError):
            mod.audit(P["P1"], "Haystack")


class TestTodo3Stability(unittest.TestCase):
    """TODO 3: weight_stability, then the whole board."""

    def test_todo3_p1_robust(self):
        self.assertEqual(
            mod.weight_stability(P["P1"]),
            {
                "winner": "LangChain",
                "share": 1.0,
                "n": 255,
                "others": {},
                "label": "ROBUST",
            },
        )

    def test_todo3_p3_sensitive(self):
        result = mod.weight_stability(P["P3"])
        self.assertEqual(
            (result["winner"], result["share"], result["label"]),
            ("LangChain", 0.89, "SENSITIVE"),
        )
        self.assertEqual(result["others"], {"CrewAI": 28})

    def test_todo3_p4_others(self):
        result = mod.weight_stability(P["P4"])
        self.assertEqual((result["share"], result["label"]), (0.906, "ROBUST"))
        self.assertEqual(
            list(result["others"].items()), [("CrewAI", 15), ("LangChain", 9)]
        )

    def test_todo3_x_fragile_and_levels(self):
        result = mod.weight_stability(PROFILE_X)
        self.assertEqual(
            (result["winner"], result["share"], result["label"]),
            ("LangGraph", 0.329, "FRAGILE"),
        )
        self.assertEqual(
            list(result["others"].items()),
            [("CrewAI", 75), ("AutoGen", 70), ("LangChain", 26)],
        )
        small = mod.weight_stability(PROFILE_X, levels=(0, 1))
        self.assertEqual((small["n"], small["share"]), (15, 0.4))

    def test_todo3_board_rows_with_fixture_evidence(self):
        # Call each TODO first, so an unfinished one is reported by name.
        mod.rank(P["P1"])
        mod.audit(P["P1"], "LangGraph")
        mod.weight_stability(P["P1"])
        faq, _ = quietly(spike.run_spike, recorded("faq_ok"), "faq")
        notice, _ = quietly(spike.run_spike, recorded("notice_cyclic"), "notice")
        rows, printed = quietly(mod.board_report, {"P1": faq, "P8": notice})
        self.assertNotIn("TODO", printed)
        self.assertEqual([r["id"] for r in rows], list(BOARD))
        for row in rows:
            with self.subTest(project=row["id"]):
                self.assertEqual(
                    tuple(row[key] for key in BOARD_KEYS), BOARD[row["id"]]
                )
        for expected in (
            "W1 P3, state weight 3: CrewAI 0.583, LangChain 0.500 -> CrewAI",
            "W2 P5, control_flow weight 3: LangChain 0.500, Semantic Kernel 0.500 "
            "-> LangChain",
            "W3 P6, deployment weight 3: LangChain 0.500, LangGraph 0.500, "
            "CrewAI 0.500 -> LangChain",
            "W4 P7, determinism required: NO_FIT (best CrewAI 0.125)",
        ):
            self.assertIn(expected, printed)


class CappedLLM:
    """A hard call limit for live tests: labkit's call_budget only warns at it."""

    def __init__(self, llm, limit):
        self.llm = llm
        self.limit = limit
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(f"more than {self.limit} model calls in one test")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 9 calls per test, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def fresh_spike(self, kind):
        capped = CappedLLM(self.llm, limit=9)
        print()
        evidence = spike.run_spike(capped, kind, max_rounds=3, cache=False)
        self.assertEqual(evidence.calls, sum(evidence.rounds))
        self.assertEqual(evidence.calls, capped.calls)
        self.assertLessEqual(evidence.calls, 9)
        return evidence

    def test_live_faq_spike(self):
        evidence = self.fresh_spike("faq")
        self.assertGreaterEqual(evidence.first_pass, 2, evidence.log)

    def test_live_notice_spike(self):
        evidence = self.fresh_spike("notice")
        self.assertGreaterEqual(evidence.final_pass, 2, evidence.log)
        self.assertGreaterEqual(evidence.final_pass, evidence.first_pass)
        verdict = spike.apply_evidence(P["P8"], evidence)[1]
        self.assertIn(verdict, ("CYCLE_NEEDED", "LINEAR_CONFIRMED"))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
