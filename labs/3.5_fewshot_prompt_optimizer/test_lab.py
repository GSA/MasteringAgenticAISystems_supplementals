"""
Chapter 3.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that make exactly 14
model calls (never more) with the cache off; without --live, or without any model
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

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring,import-error
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

import router_data as data  # noqa: E402

mod = load_impl()

LIVE_CALLS = 14  # zero_shot x6 + similar_curated x6 + zero_shot_rule on T3, T4
KEPT = [f"L{i:02d}" for i in range(1, 21)]

# TODO 2: a pool and a made-up scorer, so the rules can be checked exactly.
STUB_SCORES = [
    ("P3", 0.9),
    ("P4", 0.8),
    ("P2", 0.7),
    ("P1", 0.5),
    ("P5", 0.5),
    ("P6", 0.0),
]
STUB_LABELS = {
    "P1": "TECH",
    "P2": "ACCOUNT",
    "P3": "ACCOUNT",
    "P4": "ACCOUNT",
    "P5": "BILLING",
    "P6": "ESCALATE",
}

# TODO 3: (dev accuracy, mean prompt tokens) and test accuracy per configuration.
MAIN_DEV = {
    "zero_shot": (0.3333, 120.0),
    "zero_shot_rule": (0.6667, 140.0),
    "fixed_4": (0.5, 210.0),
    "similar_raw": (0.5, 215.0),
    "similar_curated": (1.0, 220.0),
}
MAIN_TEST = {"zero_shot": 0.5, "similar_curated": 0.8333}
SPLIT_DEV = [{"id": f"d{i}", "text": f"dev message {i}"} for i in range(1, 7)]
SPLIT_TEST = [{"id": f"t{i}", "text": f"test message {i}"} for i in range(1, 7)]


def record(log_id: str, text: str, label: str = "TECH", **changes: object) -> dict:
    """One crafted log record."""
    base = {
        "id": log_id,
        "text": text,
        "label": label,
        "resolved": True,
        "reassigned_to": None,
        "thumbs": None,
    }
    base.update(changes)
    return base


def curated_pool() -> list:
    """L01 to L20, built here so TODO 2 tests do not depend on TODO 1."""
    return [
        mod.Demo(r["id"], r["text"], r["label"]) for r in data.LOGS if r["id"] in KEPT
    ]


def stub_pool() -> list:
    return [mod.Demo(i, f"stub message {i}", label) for i, label in STUB_LABELS.items()]


def stub_scorer(_query: str, _pool: list) -> list:
    return list(STUB_SCORES)


def ids(demos: list) -> list:
    return [demo.id for demo in demos]


class Table:
    """An evaluate() that reads accuracy from a table and records every call."""

    def __init__(self, dev: dict, test: dict):
        self.dev, self.test = dev, test
        self.calls: list = []

    def __call__(self, config, items):
        split = "dev" if items[0]["id"].startswith("d") else "test"
        self.calls.append((split, config.name))
        if split == "dev":
            accuracy, tokens = self.dev[config.name]
        else:
            accuracy, tokens = self.test[config.name], self.dev[config.name][1]
        correct = round(accuracy * len(items))
        return mod.EvalResult(config.name, len(items), correct, accuracy, tokens, 0, [])

    def on(self, split: str) -> list:
        return [name for used, name in self.calls if used == split]


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_splits_disjoint_and_mirrored(self):
        self.assertEqual((len(data.DEV), len(data.TEST)), (6, 6))
        both = data.DEV + data.TEST
        self.assertEqual(len({item["id"] for item in both}), 12)
        self.assertEqual(len({mod.normalize(item["text"]) for item in both}), 12)
        expected = ["ACCOUNT", "ACCOUNT", "BILLING", "ESCALATE", "ESCALATE", "TECH"]
        for split in (data.DEV, data.TEST):
            self.assertEqual(sorted(item["label"] for item in split), expected)

    def test_prompt_builder_layout(self):
        plain, with_rule = mod.CANDIDATES[0], mod.CANDIDATES[1]
        self.assertNotIn(data.RULE_SENTENCE, mod.build_prompt(plain, "Hi", []))
        self.assertIn(data.RULE_SENTENCE, mod.build_prompt(with_rule, "Hi", []))
        self.assertTrue(
            mod.build_prompt(plain, "Hi", []).endswith(
                f"{data.REPLY_RULE}\nMessage: Hi\nQueue:"
            )
        )
        demos = [mod.Demo("a", "first one", "TECH"), mod.Demo("b", "next", "BILLING")]
        prompt = mod.build_prompt(plain, "Hi", demos)
        self.assertTrue(
            prompt.endswith(
                "\n\nExamples:\nMessage: first one\nQueue: TECH\n\n"
                "Message: next\nQueue: BILLING\n\nMessage: Hi\nQueue:"
            )
        )

    def test_parse_label(self):
        self.assertEqual(mod.parse_label("ACCOUNT"), "ACCOUNT")
        self.assertEqual(mod.parse_label("Queue: tech"), "TECH")
        self.assertEqual(mod.parse_label("BILLING or TECH"), "BILLING")
        self.assertIsNone(mod.parse_label("unsure"))
        self.assertIsNone(mod.parse_label("a technical question"))

    def test_scripted_zero_shot_eval(self):
        fixture = os.path.join(HERE, "fixtures", "zero_shot_dev.json")
        with open(fixture, encoding="utf-8") as handle:
            llm = ScriptedLLM(json.load(handle))
        capped = mod.CallCap(llm, limit=6)
        result = mod.make_evaluator(capped, {})(mod.CANDIDATES[0], data.DEV)
        self.assertEqual((result.n, result.correct, result.accuracy), (6, 2, 0.3333))
        self.assertEqual(result.parse_failures, 0)
        self.assertEqual(len(llm.prompts), 6)
        with self.assertRaises(mod.CallCapReached):  # the call limit holds
            capped.generate("one call too many")
        self.assertEqual(len(llm.prompts), 6)

    def test_winners_curse_table(self):
        expected = {
            6: ("V17", 1.0, 0.695, 0.3333, 0.73, 0.675),
            60: ("V10", 0.8, 0.715, 0.6333, 0.735, 0.695),
        }
        for n_dev, (name, dev, test, base_dev, base_test, mean) in expected.items():
            rows = mod.winners_curse_table(n_dev)
            self.assertEqual(len(rows), 20)
            self.assertEqual(max(rows, key=lambda row: row[1]), (name, dev, test))
            self.assertEqual(rows[0], ("V01", base_dev, base_test))
            self.assertAlmostEqual(sum(row[1] for row in rows) / 20, mean, places=3)

    def test_sft_records_format(self):
        demos = [mod.Demo("a", "one", "TECH"), mod.Demo("b", "two", "BILLING")]
        records = mod.to_sft_records(demos)
        self.assertEqual(len(records), 2)
        for demo, rec in zip(demos, records):
            self.assertEqual(
                [m["role"] for m in rec["messages"]], ["user", "assistant"]
            )
            self.assertIn(f"Message: {demo.text}", rec["messages"][0]["content"])
            self.assertEqual(rec["messages"][1]["content"], demo.label)
            self.assertEqual(rec["meta"], {"source_id": demo.id})


class TestTodo1CuratePool(unittest.TestCase):
    """TODO 1: curate_pool."""

    def test_todo1_counts_and_order(self):
        curation = mod.curate_pool(data.LOGS, data.DEV + data.TEST)
        self.assertEqual(ids(curation.pool), KEPT)
        self.assertEqual(curation.pool[0].label, "BILLING")
        self.assertEqual(curation.pool[0].text, data.LOGS[0]["text"])
        self.assertEqual(
            list(curation.rejected.items()),
            [
                ("leak", ["L32", "L33"]),
                ("reassigned", ["L21", "L22", "L23", "L24", "L25", "L26"]),
                ("unresolved", ["L27", "L28", "L29"]),
                ("duplicate", ["L30", "L31"]),
            ],
        )
        self.assertEqual(
            list(curation.label_counts.items()), [(q, 5) for q in data.LABELS]
        )
        empty = mod.curate_pool([], [])
        self.assertEqual(empty.rejected, {reason: [] for reason in mod.REASONS})
        self.assertEqual(empty.label_counts, {q: 0 for q in data.LABELS})

    def test_todo1_reason_priority(self):
        held_out = [{"id": "H1", "text": "Held out message."}]
        logs = [
            record("X0", "kept message"),
            record("X1", "HELD OUT message!", reassigned_to="BILLING", resolved=False),
            record("X2", "moved message", reassigned_to="BILLING", resolved=False),
            record("X3", "Kept message.", resolved=False),
            record("X4", "kept   message?"),
        ]
        curation = mod.curate_pool(logs, held_out)
        self.assertEqual(ids(curation.pool), ["X0"])
        self.assertEqual(
            curation.rejected,
            {
                "leak": ["X1"],
                "reassigned": ["X2"],
                "unresolved": ["X3"],
                "duplicate": ["X4"],
            },
        )

    def test_todo1_outcome_beats_thumbs(self):
        curation = mod.curate_pool(data.LOGS, data.DEV + data.TEST)
        for log_id in ("L21", "L22", "L24"):  # thumbs up, but staff moved them
            self.assertIn(log_id, curation.rejected["reassigned"])
        for log_id in ("L05", "L14"):  # thumbs down, but resolved in that queue
            self.assertIn(log_id, ids(curation.pool))

    def test_todo1_duplicate_keeps_first(self):
        logs = [
            record("A", "same words", resolved=False),
            record("B", "Same words!"),  # the first copy that is kept
            record("C", "same   words"),
        ]
        curation = mod.curate_pool(logs, [])
        self.assertEqual(ids(curation.pool), ["B"])
        self.assertEqual(curation.rejected["duplicate"], ["C"])
        self.assertEqual(curation.rejected["unresolved"], ["A"])

    def test_todo1_validates_and_does_not_mutate(self):
        broken = record("Z1", "a message")
        del broken["thumbs"]
        with self.assertRaises(ValueError) as caught:
            mod.curate_pool([record("Z0", "fine"), broken], [])
        self.assertEqual(str(caught.exception), "Z1: missing field 'thumbs'")
        with self.assertRaises(ValueError) as caught:
            mod.curate_pool([record("Z2", "a message", label="SALES")], [])
        self.assertEqual(str(caught.exception), "Z2: unknown label 'SALES'")
        # Fresh records of every kind, so an earlier test cannot hide a change.
        logs = [
            record("M1", "kept message"),
            record("M2", "moved message", reassigned_to="BILLING"),
            record("M3", "open message", resolved=False),
            record("M4", "Kept message!", thumbs="up"),
            record("M5", "held out"),
        ]
        held_out = [{"id": "H1", "text": "Held out."}]
        before = copy.deepcopy((logs, held_out))
        mod.curate_pool(logs, held_out)
        self.assertEqual((logs, held_out), before)


class TestTodo2SelectDemos(unittest.TestCase):
    """TODO 2: select_demos."""

    def pick(self, query="a new message", scorer=stub_scorer, **kwargs):
        return ids(mod.select_demos(query, stub_pool(), scorer=scorer, **kwargs))

    def test_todo2_most_similar_last(self):
        self.assertEqual(self.pick(), ["P5", "P1", "P4", "P3"])
        self.assertEqual(self.pick(k=1), ["P3"])
        self.assertEqual(self.pick(k=2), ["P4", "P3"])

    def test_todo2_label_cap(self):
        self.assertEqual(self.pick(max_per_label=1), ["P5", "P1", "P3"])
        three = ["P5", "P1", "P2", "P4", "P3"]
        self.assertEqual(self.pick(k=5, max_per_label=3), three)

    def test_todo2_skips_self_and_zero(self):
        self.assertEqual(self.pick("STUB MESSAGE p3!"), ["P5", "P1", "P2", "P4"])
        self.assertNotIn("P6", self.pick(k=6, max_per_label=6))

    def test_todo2_tie_break_and_errors(self):
        def backwards(query, pool):
            return stub_scorer(query, pool)[::-1]

        self.assertEqual(self.pick(scorer=backwards), self.pick())
        self.assertEqual(self.pick(k=3), ["P1", "P4", "P3"])  # P1 beats P5 by id
        for bad in ({"k": 0}, {"max_per_label": 0}):
            with self.assertRaises(ValueError):
                self.pick(**bad)
        self.assertEqual(mod.select_demos("anything", []), [])

    def test_todo2_bm25_properties(self):
        pool = curated_pool()
        for item_id, label in (("D3", "ACCOUNT"), ("D6", "ESCALATE")):
            query = next(d["text"] for d in data.DEV if d["id"] == item_id)
            picks = mod.select_demos(query, pool)
            self.assertEqual(picks[-1].label, label, item_id)
            self.assertLessEqual(len(picks), 4)
            for queue in data.LABELS:
                self.assertLessEqual(sum(d.label == queue for d in picks), 2, item_id)


class TestTodo3Optimize(unittest.TestCase):
    """TODO 3: optimize."""

    def search(self, table, dev=None, test=None, **kwargs):
        return mod.optimize(
            mod.CANDIDATES, dev or SPLIT_DEV, test or SPLIT_TEST, table, **kwargs
        )

    def test_todo3_selects_on_dev_and_touches_test_twice(self):
        table = Table(MAIN_DEV, MAIN_TEST)
        report = self.search(table)
        names = [config.name for config in mod.CANDIDATES]
        self.assertEqual(table.on("dev"), names)
        self.assertEqual(table.on("test"), ["zero_shot", "similar_curated"])
        self.assertEqual(
            [split for split, _ in table.calls], ["dev"] * 5 + ["test"] * 2
        )
        self.assertEqual(report.winner, "similar_curated")
        self.assertEqual(list(report.dev), names)
        self.assertEqual(sorted(report.test), ["similar_curated", "zero_shot"])
        self.assertEqual(report.gain, 0.3333)
        self.assertEqual(report.optimism_gap, 0.1667)
        self.assertIs(report.overfit_warning, False)

    def test_todo3_tie_break_tokens_then_order(self):
        tied = dict(MAIN_DEV, zero_shot_rule=(1.0, 140.0))
        test = dict(MAIN_TEST, zero_shot_rule=0.6667)
        self.assertEqual(self.search(Table(tied, test)).winner, "zero_shot_rule")
        cheaper = dict(MAIN_DEV, zero_shot_rule=(1.0, 300.0))
        self.assertEqual(self.search(Table(cheaper, test)).winner, "similar_curated")
        equal = dict(MAIN_DEV, zero_shot_rule=(1.0, 220.0))
        self.assertEqual(self.search(Table(equal, test)).winner, "zero_shot_rule")

    def test_todo3_overlap_raises(self):
        table = Table(MAIN_DEV, MAIN_TEST)
        same_id = SPLIT_TEST + [{"id": "d2", "text": "something else"}]
        with self.assertRaises(ValueError) as caught:
            self.search(table, test=same_id)
        self.assertEqual(str(caught.exception), "dev/test overlap: d2")
        same_text = SPLIT_TEST + [
            {"id": "t8", "text": "DEV message, 5!"},
            {"id": "t9", "text": "Dev Message 3."},
        ]
        with self.assertRaises(ValueError) as caught:
            self.search(table, test=same_text)
        self.assertEqual(str(caught.exception), "dev/test overlap: d3, d5")
        self.assertEqual(table.calls, [])

    def test_todo3_gap_rounding_and_curse(self):
        dev = dict(MAIN_DEV, similar_curated=(0.8, 220.0))
        report = self.search(Table(dev, {"zero_shot": 0.5, "similar_curated": 0.6}))
        self.assertEqual(report.optimism_gap, 0.2)
        self.assertIs(report.overfit_warning, False)
        expected = {6: ("V17", 0.305, -0.035, True), 60: ("V10", 0.085, -0.02, False)}
        for n_dev, (winner, gap, gain, warning) in expected.items():
            candidates, sim_dev, sim_test, evaluate = mod.curse_setup(n_dev)
            report = mod.optimize(
                candidates, sim_dev, sim_test, evaluate, baseline="V01"
            )
            self.assertEqual(
                (report.winner, report.optimism_gap, report.gain),
                (winner, gap, gain),
            )
            self.assertIs(report.overfit_warning, warning)

    def test_todo3_winner_is_baseline_test_once(self):
        dev = dict(MAIN_DEV, zero_shot=(1.0, 120.0))
        table = Table(dev, {"zero_shot": 0.6667})
        report = self.search(table)
        self.assertEqual(report.winner, "zero_shot")
        self.assertEqual(table.on("test"), ["zero_shot"])
        self.assertEqual(report.gain, 0.0)
        self.assertIs(report.overfit_warning, True)  # 100% dev, 66.7% test

    def test_todo3_bad_baseline_raises(self):
        table = Table(MAIN_DEV, MAIN_TEST)
        with self.assertRaises(ValueError) as caught:
            self.search(table, baseline="nope")
        self.assertEqual(str(caught.exception), "baseline 'nope' not among candidates")
        self.assertEqual(table.calls, [])


class TestLive(unittest.TestCase):
    """Layer 2: a real model, exactly 14 calls, no cache.

    All calls happen once, in setUpClass. A call that fails raises there, so no
    test in this class can run, or pass, without all 14 replies.
    """

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            return  # setUp() reports each test as skipped
        # Run your TODO 1 and TODO 2 before any call, so unfinished code costs nothing.
        pools = mod.build_pools(mod.curate_pool(data.LOGS, data.DEV + data.TEST))
        for item in data.TEST:
            mod.select_demos(item["text"], pools["curated"])
        model = mod.CallCap(llm, limit=LIVE_CALLS)
        evaluate = mod.make_evaluator(model, pools, cache=False)
        by_name = {config.name: config for config in mod.CANDIDATES}
        logins = [item for item in data.TEST if item["id"] in ("T3", "T4")]
        cls.results = {
            name: evaluate(by_name[name], items)
            for name, items in (
                ("zero_shot", data.TEST),
                ("similar_curated", data.TEST),
                ("zero_shot_rule", logins),
            )
        }
        for result in cls.results.values():
            print(
                f"\nlive {result.name}: {result.correct}/{result.n} "
                f"{[(i, p) for i, _, p, _ in result.rows]}"
            )

    def setUp(self):
        if not self.results:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_similar_beats_zero_shot(self):
        zero = self.results["zero_shot"]
        similar = self.results["similar_curated"]
        # An unreadable baseline reply must not count as a win for the examples.
        self.assertEqual((zero.parse_failures, similar.parse_failures), (0, 0))
        self.assertGreaterEqual(similar.correct, 5, similar.rows)
        self.assertGreater(similar.correct, zero.correct, zero.rows)

    def test_live_rule_sentence_fixes_login_items(self):
        rows = self.results["zero_shot_rule"].rows
        self.assertEqual(
            [(item_id, pred) for item_id, _, pred, _ in rows],
            [("T3", "ACCOUNT"), ("T4", "ACCOUNT")],
        )

    def test_live_replies_parse(self):
        rows = [row for result in self.results.values() for row in result.rows]
        self.assertEqual(len(rows), LIVE_CALLS)
        self.assertEqual([row for row in rows if row[2] is None], [])


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
