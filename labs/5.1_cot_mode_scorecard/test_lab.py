"""
Chapter 5.1 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The three TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds four TestLive tests that share one batch
of 16 model calls; without --live, or without any model backend, they are
reported as skipped. A skipped test is not a passed test.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import live_llm, load_impl  # noqa: E402

import desk_data as data  # noqa: E402

mod = load_impl()

MODE_ZERO, MODE_FEW = "zero_shot_cot", "few_shot_cot"
LIVE_CALL_CAP = 20

# The scorecard rows that fixtures/designed_study.json must produce:
# n, correct, accuracy, extract_fail, mean out, mean in, mean total, mean seconds.
FIELDS = (
    "n",
    "correct",
    "accuracy",
    "extract_fail",
    "mean_out_tokens",
    "mean_in_tokens",
    "mean_total_tokens",
    "mean_seconds",
)
EXPECTED = {
    key: dict(zip(FIELDS, row))
    for key, row in {
        "multi/direct": (5, 2, 0.4, 1, 3.6, 60, 63.6, 1.2),
        "multi/zero_shot_cot": (5, 3, 0.6, 0, 52.0, 75, 127.0, 4.2),
        "multi/few_shot_cot": (5, 5, 1.0, 0, 52.0, 300, 352.0, 3.2),
        "lookup/direct": (3, 3, 1.0, 0, 10 / 3, 60, 190 / 3, 1.6),
        "lookup/zero_shot_cot": (3, 3, 1.0, 0, 89 / 3, 75, 314 / 3, 4.6),
        "lookup/few_shot_cot": (3, 2, 2 / 3, 0, 30.0, 300, 330.0, 3.6),
    }.items()
}


def fixture(name):
    """The records of one fixture file."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)["records"]


def designed_reply(item_id, mode):
    """One hand-written reply from the designed study."""
    for record in fixture("designed_study.json"):
        if (record["item_id"], record["mode"]) == (item_id, mode):
            return record["reply"]
    raise KeyError(f"{item_id}/{mode}")


def extract(text, item_id="M1"):
    """Run the learner's extractor with one item's kind and labels."""
    item = data.ITEMS_BY_ID[item_id]
    return mod.extract_answer(text, item["kind"], item["labels"])


class TestGuided(unittest.TestCase):
    """The data and provided functions from We Do. These pass from the start."""

    def test_gold_answers(self):
        golds = [item["gold"] for item in data.ITEMS]
        self.assertEqual(golds, [270, 17, 156, 280, 1880, "SGN", 95, "RECORDS"])
        self.assertEqual(data.TRAIN_ITEM["gold"], 384)
        for item in data.ITEMS:
            if item["kind"] == "label":
                self.assertIn(item["gold"], item["labels"])

    def test_naive_extractor_is_fooled(self):
        self.assertEqual(mod.naive_first_number(data.PLAUSIBLE_TRACE), 790)

    def test_est_tokens_rule(self):
        self.assertEqual(
            [mod.est_tokens(text) for text in ("", "abcd", "abcde")], [0, 1, 2]
        )


class TestTodo1BuildPrompt(unittest.TestCase):
    """TODO 1: build_prompt."""

    item = data.ITEMS_BY_ID["M1"]

    def test_todo1_direct_asks_for_the_answer_only(self):
        prompt = mod.build_prompt(self.item, "direct")
        self.assertIn(self.item["question"], prompt)
        self.assertIn(data.DIRECT_INSTRUCTION, prompt)
        self.assertNotIn("step by step", prompt)

    def test_todo1_zero_shot_adds_trigger_and_answer_rule(self):
        prompt = mod.build_prompt(self.item, MODE_ZERO)
        self.assertIn(self.item["question"], prompt)
        self.assertIn(data.ZERO_SHOT_TRIGGER, prompt)
        self.assertIn(data.ANSWER_LINE_RULE, prompt)
        self.assertNotIn(data.DEMOS[0]["question"], prompt)

    def test_todo1_few_shot_shows_both_demos_then_question(self):
        prompt = mod.build_prompt(self.item, MODE_FEW)
        first = prompt.index(data.DEMOS[0]["question"])
        second = prompt.index(data.DEMOS[1]["question"])
        asked = prompt.index(self.item["question"])
        self.assertLess(first, second)
        self.assertLess(second, asked)
        self.assertEqual(prompt.count(self.item["question"]), 1)
        self.assertIn("Answer: 90", prompt)
        self.assertIn("Answer: 18", prompt)
        self.assertTrue(prompt.endswith("Given:"))

    def test_todo1_few_shot_needs_demos(self):
        with self.assertRaises(ValueError):
            mod.build_prompt(self.item, MODE_FEW, demos=[])

    def test_todo1_unknown_mode(self):
        with self.assertRaises(ValueError):
            mod.build_prompt(self.item, "tree_of_thought")


class TestTodo2ExtractAnswer(unittest.TestCase):
    """TODO 2: extract_answer."""

    def test_todo2_comma_and_wrong_intermediate(self):
        reply = designed_reply("M5", MODE_ZERO)
        self.assertIn("$758", reply)  # a wrong step that the answer ignores
        self.assertEqual(extract(reply, "M5"), 1880.0)

    def test_todo2_last_answer_line_wins(self):
        reply = "Answer: 12\nWait, I skipped the holiday.\nFinal answer: 15"
        self.assertEqual(extract(reply), 15.0)

    def test_todo2_bold_answer_line(self):
        self.assertEqual(extract("**Answer:** 270"), 270.0)
        self.assertEqual(extract("**Answer**: $270 (online rate)\n300 before"), 270.0)

    def test_todo2_fallback_takes_last_number(self):
        # No answer line: the "00" of "08:00" is the last number in this reply.
        self.assertEqual(extract(designed_reply("M3", MODE_ZERO), "M3"), 0.0)
        self.assertEqual(extract("The total is $1,880."), 1880.0)
        value = extract(data.PLAUSIBLE_TRACE)
        self.assertEqual(value, 351.0)
        self.assertFalse(mod.is_correct(value, data.TRAIN_ITEM))

    def test_todo2_labels(self):
        self.assertEqual(extract("Answer: records", "L3"), "RECORDS")
        self.assertEqual(extract(designed_reply("L1", MODE_FEW), "L1"), "BLD")
        self.assertIsNone(extract("Answer: ARCHIVE", "L3"))

    def test_todo2_none_and_value_errors(self):
        self.assertIsNone(extract("I am not sure."))
        self.assertIsNone(extract("Answer: unknown\nIt was 12 before."))
        with self.assertRaises(ValueError):
            mod.extract_answer("Answer: 1", "date")
        with self.assertRaises(ValueError):
            mod.extract_answer("Answer: BLD", "label")

    def test_todo2_recorded_replies(self):
        records = fixture("recorded_study.json")
        self.assertEqual(len(records), 24)
        found = [extract(r["reply"], r["item_id"]) for r in records]
        self.assertGreaterEqual(sum(value is not None for value in found), 22)


class TestTodo3Summarize(unittest.TestCase):
    """TODO 3: summarize."""

    def check_family(self, family):
        summary = mod.summarize(fixture("designed_study.json"))
        for mode in data.MODES:
            key = f"{family}/{mode}"
            for field, expected in EXPECTED[key].items():
                self.assertAlmostEqual(
                    summary[key][field], expected, places=4, msg=f"{key}: {field}"
                )

    def test_todo3_multi_rows(self):
        self.check_family("multi")

    def test_todo3_lookup_rows(self):
        self.check_family("lookup")

    def test_todo3_keys_empty_and_unknown_item(self):
        summary = mod.summarize(fixture("designed_study.json"))
        self.assertEqual(set(summary), set(EXPECTED))
        self.assertEqual(mod.summarize([]), {})
        stray = dict(fixture("designed_study.json")[0], item_id="Z9")
        with self.assertRaises(KeyError):
            mod.summarize([stray])


class TestTodo4Recommend(unittest.TestCase):
    """TODO 4: recommend."""

    def test_todo4_strict_multi_pays_for_accuracy(self):
        self.assertEqual(mod.recommend(EXPECTED, "multi"), MODE_FEW)
        self.assertEqual(mod.recommend(EXPECTED, "multi", 0.2), MODE_FEW)

    def test_todo4_wider_tolerance_buys_cheaper_modes(self):
        self.assertEqual(mod.recommend(EXPECTED, "multi", 0.5), MODE_ZERO)
        self.assertEqual(mod.recommend(EXPECTED, "multi", 0.65), "direct")

    def test_todo4_lookups_stay_direct(self):
        self.assertEqual(mod.recommend(EXPECTED, "lookup"), "direct")
        self.assertEqual(mod.recommend(EXPECTED, "lookup", 0.2), "direct")

    def test_todo4_ties_and_errors(self):
        row = {"accuracy": 1.0, "mean_total_tokens": 50.0}
        tied = {f"multi/{mode}": dict(row) for mode in reversed(data.MODES)}
        self.assertEqual(mod.recommend(tied, "multi"), "direct")
        del tied["multi/direct"]
        self.assertEqual(mod.recommend(tied, "multi"), MODE_ZERO)
        with self.assertRaises(KeyError):
            mod.recommend(tied, "essay")
        with self.assertRaises(ValueError):
            mod.recommend(tied, "multi", -0.1)


class CountingLLM:
    """A hard cap on live calls (labkit only warns until twice its budget)."""

    def __init__(self, llm, cap):
        self._llm = llm
        self.cap = cap
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 is limited to {self.cap} model calls")
        self.calls += 1
        return self._llm.generate(prompt, **kwargs)

    @property
    def last_usage(self):
        return self._llm.last_usage

    @property
    def info(self):
        return self._llm.info


class TestLive(unittest.TestCase):
    """Layer 2: a real model, one shared batch of 16 calls, no cache."""

    records = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)
        if llm is None:
            return
        mod.extract_answer("Answer: 1", "number")  # fail before spending calls
        capped = CountingLLM(llm, LIVE_CALL_CAP)
        records = []
        for mode in data.MODES:
            ids = data.LIVE_MULTI
            if mode != MODE_FEW:
                ids = ids + data.LIVE_LOOKUP
            items = [data.ITEMS_BY_ID[i] for i in ids]
            records += mod.run_condition(capped, items, mode)
        cls.records = records
        cls.describe(records)

    @classmethod
    def describe(cls, records):
        """Print what the run showed; none of this is asserted."""
        multi = {}
        for mode in data.MODES:
            rows = [r for r in records if r["mode"] == mode]
            multi[mode] = cls.score([r for r in rows if r["family"] == "multi"])
            seconds = statistics.mean(r["seconds"] for r in rows)
            print(
                f"\n{mode}: {multi[mode]}/{len(data.LIVE_MULTI)} multi-step correct, "
                f"mean {seconds:.1f} s per call",
                end="",
            )
        ended = sum(
            bool(re.search(r"(?i)answer[^\n]*\Z", r["reply"].strip())) for r in records
        )
        print(f"\n{ended}/{len(records)} replies ended with an answer line")
        if multi["direct"] >= 3:
            print(
                "Direct answers already solve most multi-step items: this model may "
                "reason internally, or the items are easy for it."
            )

    @staticmethod
    def score(records):
        """How many replies carry the gold answer."""
        return sum(
            mod.is_correct(
                extract(r["reply"], r["item_id"]), data.ITEMS_BY_ID[r["item_id"]]
            )
            for r in records
        )

    def setUp(self):
        if self.records is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def pick(self, modes, family=None):
        """Records for some modes; an empty reply is a failed call, never a pass."""
        rows = [
            r
            for r in self.records or []
            if r["mode"] in modes and family in (None, r["family"])
        ]
        empty = [f"{r['item_id']}/{r['mode']}" for r in rows if not r["reply"]]
        self.assertEqual(empty, [], "the model returned no text for these")
        return rows

    def test_live_answer_lines_extract(self):
        rows = self.pick(data.MODES)
        self.assertEqual(len(rows), 16)
        found = [extract(r["reply"], r["item_id"]) for r in rows]
        self.assertGreaterEqual(sum(value is not None for value in found), 15)

    def test_live_cot_costs_more_visible_tokens(self):
        medians = {}
        for mode in ("direct", MODE_ZERO):
            sizes = [mod.est_tokens(r["reply"]) for r in self.pick((mode,))]
            self.assertEqual(len(sizes), 6)
            medians[mode] = statistics.median(sizes)
        self.assertGreaterEqual(
            medians[MODE_ZERO],
            3 * medians["direct"],
            f"median output tokens: {medians} (did direct honor 'Do not explain'?)",
        )

    def test_live_few_shot_multi_accuracy(self):
        rows = self.pick((MODE_FEW,), "multi")
        self.assertGreaterEqual(self.score(rows), 3, [r["reply"] for r in rows])

    def test_live_direct_enough_for_lookups(self):
        rows = self.pick(("direct",), "lookup")
        self.assertEqual(self.score(rows), 2, [r["reply"] for r in rows])


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
