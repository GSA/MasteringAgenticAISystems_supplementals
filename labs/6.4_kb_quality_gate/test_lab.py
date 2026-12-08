"""
Chapter 6.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that share 6 model
calls; without --live, or without any model backend, they are reported as
skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# pylint: disable=missing-function-docstring,wrong-import-position

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

from kb_snapshot import DOCS, GOLDEN, NOW, POLICY, SUITE  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()
KB = {doc["id"]: doc for doc in DOCS}
QUESTION = {item["gid"]: item["question"] for item in GOLDEN}
LIVE_GIDS = ("G1", "G2", "G3")

with open(os.path.join(HERE, "fixtures", "answers.json"), encoding="utf-8") as handle:
    REPLIES = json.load(handle)["replies"]

PROFILE = {
    "n": 20,
    "by_source": {"policy_cms": 7, "faq_wiki": 7, "legacy_export": 6},
    "by_topic": {
        "fees": 4,
        "appeals": 2,
        "hours": 2,
        "contact": 2,
        "documents": 4,
        "eligibility": 5,
        "renewals": 1,
    },
    "filled": {
        "title": 20,
        "source": 20,
        "topic": 20,
        "body": 20,
        "published": 20,
        "updated": 19,
        "expires": 1,
        "owner_email": 20,
    },
    "non_iso_dates": {"published": ["KB-11"], "updated": []},
    "fact_variants": {
        "late_fee": (3, 2),
        "appeal_window_days": (2, 2),
        "office_hours": (2, 2),
        "contact_phone": (2, 1),
        "renewal_fee": (1, 1),
        "residency_proof": (1, 1),
    },
}

# (gid, top 3 passages, top-1 value, passes)
RAW_SMOKE = [
    ("G1", ["KB-02", "KB-04", "KB-03"], 45.0, False),
    ("G2", ["KB-06", "KB-05", "KB-13"], 60.0, False),
    ("G3", ["KB-08", "KB-09", "KB-07"], "10:00 am - 2:00 pm", False),
    ("G4", ["KB-18", "KB-13", "KB-09"], "lease or utility bill", True),
]
GATED_SMOKE = [
    ("G1", ["KB-01"], 60.0, True),
    ("G2", ["KB-05", "KB-13"], 30.0, True),
    ("G3", ["KB-07", "KB-09", "KB-01"], "8:00 am - 4:30 pm", True),
    ("G4", ["KB-18", "KB-13", "KB-09"], "lease or utility bill", True),
]

# (rule_id, field, severity) for every document that has a per-document finding
PER_DOC = {
    "KB-08": [("T1", "expires", "ERROR")],
    "KB-11": [("V2", "published", "ERROR")],
    "KB-12": [("C1", "updated", "ERROR")],
    "KB-13": [("V3", "owner_email", "WARNING")],
    "KB-14": [("C2", "body", "WARNING")],
    "KB-15": [("A2", "fact:renewal_fee", "ERROR")],
    "KB-16": [("V4", "updated", "ERROR")],
    "KB-17": [("V5", "updated", "ERROR")],
    "KB-19": [("T1", "updated", "ERROR")],
}

# (doc_id, rule_id, severity, field) over all 20 documents (profiling mode)
CROSS_ALL = [
    ("KB-01", "K1", "WARNING", "fact:late_fee"),
    ("KB-02", "U1", "ERROR", "body"),
    ("KB-03", "U1", "ERROR", "body"),
    ("KB-04", "K1", "ERROR", "fact:late_fee"),
    ("KB-05", "K1", "WARNING", "fact:appeal_window_days"),
    ("KB-06", "K1", "ERROR", "fact:appeal_window_days"),
    ("KB-07", "K1", "WARNING", "fact:office_hours"),
    ("KB-08", "K1", "ERROR", "fact:office_hours"),
]

ACTIONS = {
    "accept": ["KB-07", "KB-09", "KB-10", "KB-18", "KB-20"],
    "accept_flagged": ["KB-01", "KB-05", "KB-13", "KB-14"],
    "fixed": ["KB-11"],
    "reject": ["KB-02", "KB-03", "KB-12", "KB-16", "KB-17"],
    "quarantine": ["KB-04", "KB-06", "KB-08", "KB-15", "KB-19"],
}
INDEXED = sorted(ACTIONS["accept"] + ACTIONS["accept_flagged"] + ACTIONS["fixed"])

METRICS = [
    "completeness_pct",
    "validity_pct",
    "duplicate_rate_pct",
    "timeliness_pct",
    "open_conflicts",
    "smoke_accuracy_pct",
    "topic_coverage",
]
RAW_CARD = [
    (95.0, "FAIL"),
    (85.0, "FAIL"),
    (10.0, "FAIL"),
    (90.0, "FAIL"),
    (3, "FAIL"),
    (25.0, "FAIL"),
    (7, "PASS"),
]
GATED_CARD = [
    (100.0, "PASS"),
    (100.0, "PASS"),
    (0.0, "PASS"),
    (100.0, "PASS"),
    (0, "PASS"),
    (100.0, "PASS"),
    (6, "FAIL"),
]


def keys(findings):
    """(rule_id, field) for each finding, in order."""
    return [(f.rule_id, f.field) for f in findings]


def smoke(docs):
    """Smoke-test rows as tuples."""
    return [
        (r["gid"], r["top_ids"], r["top1_value"], r["pass"])
        for r in mod.smoke_test(docs)
    ]


def card(rows):
    """Scorecard rows as (value, status), checking the metric order too."""
    if [r["metric"] for r in rows] != METRICS:
        raise AssertionError(f"scorecard metrics are wrong or out of order: {rows}")
    return [(r["value"], r["status"]) for r in rows]


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_amplification(self):
        self.assertEqual(mod.p_at_least_one(0.05, 10), 0.401263)
        self.assertEqual(mod.p_at_least_one(0.55, 3), 0.908875)

    def test_profile_counts(self):
        self.assertEqual(mod.profile(DOCS), PROFILE)

    def test_raw_smoke_test(self):
        self.assertEqual(smoke(DOCS), RAW_SMOKE)
        self.assertEqual(
            mod.search(QUESTION["G1"], DOCS, k=4),
            [
                ("KB-02", 0.938114),
                ("KB-04", 0.938114),
                ("KB-03", 0.926524),
                ("KB-01", 0.29487),
            ],
        )
        self.assertEqual(
            mod.search(QUESTION["G3"], DOCS),
            [("KB-08", 0.730954), ("KB-09", 0.284744), ("KB-07", 0.284636)],
        )
        self.assertFalse(any(row[3] for row in smoke([])))  # empty index: no passes

    def test_check_required_example(self):
        found = mod.check_required(KB["KB-12"], SUITE[0])
        self.assertEqual(len(found), 1)
        finding = found[0]
        self.assertEqual(
            (finding.rule_id, finding.dimension, finding.severity, finding.field),
            ("C1", "completeness", "ERROR", "updated"),
        )

    def test_answer_prompt_and_checker(self):
        llm = ScriptedLLM([REPLIES[0]["text"]])
        result = mod.answer(llm, "G1", DOCS)
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("[KB-02]", llm.prompts[0])
        self.assertIn(QUESTION["G1"], llm.prompts[0])
        self.assertEqual(result["context_ids"], ["KB-02", "KB-04", "KB-03"])
        self.assertTrue(result["has_stale"])
        for reply in REPLIES:
            flags = mod.check_answer(reply["gid"], reply["text"])
            self.assertEqual(
                flags,
                {
                    "has_current": reply["has_current"],
                    "has_stale": reply["has_stale"],
                },
                reply["name"],
            )
        # An unreadable reply states nothing, and an empty index asks nothing.
        nothing = {"has_current": False, "has_stale": False}
        for unreadable in ("", None, 60, "NOT FOUND"):
            self.assertEqual(mod.check_answer("G1", unreadable), nothing)
        silent = mod.answer(ScriptedLLM([]), "G1", [])
        self.assertEqual((silent["answer"], silent["context_ids"]), ("NOT FOUND", []))
        self.assertFalse(silent["has_current"])


class TestTodo1CheckDoc(unittest.TestCase):
    """TODO 1: check_doc."""

    def test_todo1_clean_docs_empty(self):
        for doc_id in ("KB-01", "KB-18"):
            self.assertEqual(mod.check_doc(KB[doc_id], SUITE, NOW), [], doc_id)
        with self.assertRaises(ValueError):
            mod.check_doc(KB["KB-01"], [], NOW)  # nothing checked is not "clean"
        unknown = dict(SUITE[1], kind="spell_check")
        with self.assertRaises(ValueError):
            mod.check_doc(KB["KB-01"], [unknown], NOW)

    def test_todo1_collects_all_errors(self):
        broken = dict(
            KB["KB-18"],
            title=None,
            topic="   ",
            body="Bring your ID",
            owner_email="x@y",
        )
        self.assertEqual(
            keys(mod.check_doc(broken, SUITE, NOW)),
            [("C1", "title"), ("C1", "topic"), ("C2", "body"), ("V3", "owner_email")],
        )

    def test_todo1_pattern_fixable_flag(self):
        (date_format,) = mod.check_doc(KB["KB-11"], SUITE, NOW)
        self.assertEqual((date_format.rule_id, date_format.fixable), ("V2", True))
        (email,) = mod.check_doc(KB["KB-13"], SUITE, NOW)
        self.assertEqual((email.rule_id, email.fixable), ("V3", False))

    def test_todo1_range_after_fact(self):
        for doc_id in ("KB-15", "KB-16", "KB-17"):
            found = mod.check_doc(KB[doc_id], SUITE, NOW)
            self.assertEqual(
                [(f.rule_id, f.field, f.severity) for f in found], PER_DOC[doc_id]
            )
        at_limit = dict(KB["KB-01"], facts={"late_fee": "$500"})
        self.assertEqual(mod.check_doc(at_limit, SUITE, NOW), [])
        # Over the limit, negative, unreadable, and infinite must all be flagged.
        for stated in ("$501", "-$60", "to be decided", "", "$" + "9" * 400):
            doc = dict(KB["KB-01"], facts={"late_fee": stated})
            self.assertEqual(
                keys(mod.check_doc(doc, SUITE, NOW)),
                [("A1", "fact:late_fee")],
                stated[:20],
            )

    def test_todo1_freshness_boundaries(self):
        self.assertEqual(mod.check_doc(KB["KB-20"], SUITE, NOW), [])  # day 180
        (stale,) = mod.check_doc(KB["KB-20"], SUITE, date(2026, 12, 2))
        self.assertIn("age 181", stale.message)
        (expired,) = mod.check_doc(KB["KB-08"], SUITE, NOW)
        self.assertEqual((expired.rule_id, expired.field), ("T1", "expires"))
        self.assertEqual(mod.check_doc(KB["KB-08"], SUITE, date(2026, 11, 30)), [])
        (old,) = mod.check_doc(KB["KB-19"], SUITE, NOW)
        self.assertIn("age 659", old.message)
        both = dict(KB["KB-19"], expires="2026-01-01")
        self.assertEqual(
            keys(mod.check_doc(both, SUITE, NOW)),
            [("T1", "expires"), ("T1", "updated")],
        )
        # Dates that cannot be read never count as fresh.
        vague = dict(KB["KB-18"], expires="next Friday")
        self.assertEqual(keys(mod.check_doc(vague, SUITE, NOW)), [("T1", "expires")])
        impossible = dict(KB["KB-18"], updated="2026-02-30")
        self.assertEqual(
            keys(mod.check_doc(impossible, SUITE, NOW)), [("T1", "updated")]
        )
        # An unknown sensitivity gets the strictest age limit (320 days > 180).
        unlabeled = dict(KB["KB-14"], sensitivity=None)
        self.assertIn(("T1", "updated"), keys(mod.check_doc(unlabeled, SUITE, NOW)))

    def test_todo1_pinned_table(self):
        messages = {}
        for doc in DOCS:
            found = mod.check_doc(doc, SUITE, NOW)
            self.assertEqual(
                [(f.rule_id, f.field, f.severity) for f in found],
                PER_DOC.get(doc["id"], []),
                doc["id"],
            )
            for finding in found:
                self.assertEqual(finding.doc_id, doc["id"])
                messages[doc["id"]] = finding.message
        self.assertEqual(messages["KB-08"], "expired on 2026-11-30")
        self.assertEqual(messages["KB-14"], "8 words < 20")
        self.assertEqual(messages["KB-19"], "age 659 days > 180")


class TestTodo2CrossDoc(unittest.TestCase):
    """TODO 2: cross_doc_findings."""

    def test_todo2_exact_ignores_case_space(self):
        (finding,) = mod.cross_doc_findings([KB["KB-02"], KB["KB-04"]])
        self.assertEqual(
            (finding.doc_id, finding.rule_id, finding.dimension, finding.severity),
            ("KB-02", "U1", "uniqueness", "ERROR"),
        )
        self.assertEqual(finding.message, "exact duplicate of KB-04 (similarity 1.000)")

    def test_todo2_fuzzy_threshold(self):
        fees = DOCS[:4]
        (near,) = [f for f in mod.cross_doc_findings(fees) if f.doc_id == "KB-03"]
        self.assertEqual(near.message, "fuzzy duplicate of KB-04 (similarity 0.984)")
        strict = mod.cross_doc_findings(fees, threshold=0.99)
        self.assertEqual(
            [(f.rule_id, f.severity) for f in strict if f.doc_id == "KB-03"],
            [("K1", "ERROR")],
        )
        (winner,) = [f for f in strict if f.doc_id == "KB-01"]
        self.assertIn("KB-04, KB-03", winner.message)
        other_topic = dict(KB["KB-03"], topic="parking")
        found = mod.cross_doc_findings([other_topic, KB["KB-04"]])
        self.assertNotIn("U1", [f.rule_id for f in found])

    def test_todo2_canonical_highest_authority(self):
        found = mod.cross_doc_findings(DOCS[:4])
        duplicates = {f.doc_id: f.message for f in found if f.rule_id == "U1"}
        self.assertEqual(sorted(duplicates), ["KB-02", "KB-03"])
        for message in duplicates.values():
            self.assertIn("duplicate of KB-04", message)
        undated = dict(KB["KB-04"], id="KB-00", updated=None)
        order = [d["id"] for d in mod.canonical_order([undated, KB["KB-04"]])]
        self.assertEqual(order, ["KB-04", "KB-00"])  # no date is not "newest"

    def test_todo2_conflict_loser_and_winner(self):
        winner, loser = mod.cross_doc_findings([KB["KB-06"], KB["KB-05"]])
        self.assertEqual((winner.doc_id, winner.severity), ("KB-05", "WARNING"))
        self.assertEqual((loser.doc_id, loser.severity), ("KB-06", "ERROR"))
        self.assertEqual(
            loser.message,
            "conflicts with KB-05 on appeal_window_days: 60.0 vs 30.0",
        )
        self.assertEqual(
            winner.message,
            "won conflict on appeal_window_days against KB-06; confirm",
        )

    def test_todo2_format_variant_no_conflict(self):
        self.assertEqual(mod.cross_doc_findings([KB["KB-09"], KB["KB-10"]]), [])

    def test_todo2_pinned_table(self):
        found = mod.cross_doc_findings(DOCS)
        self.assertEqual(
            [(f.doc_id, f.rule_id, f.severity, f.field) for f in found], CROSS_ALL
        )
        for first, second, expected in (
            ("KB-02", "KB-03", 0.983957),
            ("KB-01", "KB-02", 0.366935),
            ("KB-09", "KB-10", 0.257669),
        ):
            score = mod.similarity(KB[first]["body"], KB[second]["body"])
            self.assertEqual(score, expected)


class TestTodo3Decide(unittest.TestCase):
    """TODO 3: decide_actions, then the whole gate."""

    @staticmethod
    def finding(dimension, severity="ERROR", fixable=False, doc_id="KB-01"):
        return mod.Finding(
            doc_id, "X1", dimension, severity, "body", "test finding", fixable
        )

    def act(self, *findings):
        return mod.decide_actions(list(findings), ["KB-01"])["KB-01"]

    def test_todo3_no_findings_accept(self):
        self.assertEqual(
            mod.decide_actions([], ["KB-01", "KB-02"]),
            {"KB-01": "accept", "KB-02": "accept"},
        )

    def test_todo3_warning_only_flagged(self):
        self.assertEqual(
            self.act(self.finding("completeness", "WARNING")), "accept_flagged"
        )

    def test_todo3_all_fixable_fix(self):
        fixable = self.finding("validity", fixable=True)
        warning = self.finding("completeness", "WARNING")
        self.assertEqual(self.act(fixable, warning), "fix")
        self.assertEqual(self.act(fixable, self.finding("accuracy")), "quarantine")

    def test_todo3_reject_beats_quarantine(self):
        invalid, stale = self.finding("validity"), self.finding("timeliness")
        self.assertEqual(self.act(invalid, stale), "reject")
        self.assertEqual(self.act(stale, invalid), "reject")
        self.assertEqual(self.act(stale), "quarantine")

    def test_todo3_unknown_inputs_raise(self):
        bad_inputs = (
            self.finding("validity", doc_id="KB-99"),
            self.finding("tone"),
            self.finding("validity", severity="error"),  # not silently accepted
        )
        for bad in bad_inputs:
            with self.assertRaises(ValueError):
                mod.decide_actions([bad], ["KB-01"])
        lenient = dict(POLICY, accuracy="accept")
        with self.assertRaises(ValueError):
            mod.decide_actions([self.finding("accuracy")], ["KB-01"], policy=lenient)

    def test_todo3_pinned_gate_and_scorecards(self):
        result = mod.run_gate()
        by_action = {}
        for doc_id in sorted(result["actions"]):
            by_action.setdefault(result["actions"][doc_id], []).append(doc_id)
        self.assertEqual(by_action, ACTIONS)
        indexed = result["indexed"]
        self.assertEqual([d["id"] for d in indexed], INDEXED)
        (income,) = [d for d in indexed if d["id"] == "KB-11"]
        self.assertEqual(income["published"], "2025-03-03")
        self.assertEqual(KB["KB-11"]["published"], "March 3, 2025")  # input untouched
        self.assertEqual(card(mod.scorecard(DOCS)), RAW_CARD)
        self.assertEqual(card(mod.scorecard(indexed)), GATED_CARD)
        self.assertEqual(smoke(indexed), GATED_SMOKE)
        for question, expected in (
            ("G1", [0.446476]),
            ("G2", [0.216254, 0.123661]),
            ("G3", [0.400257, 0.299533, 0.111269]),
            ("G4", [0.330522, 0.235861, 0.116913]),
        ):
            scores = [s for _, s in mod.search(QUESTION[question], indexed)]
            self.assertEqual(scores, expected, question)

        # A date the auto-fix cannot read keeps the document out of the index.
        vague = dict(KB["KB-11"], published="spring 2025")
        stuck = mod.run_gate([vague])
        self.assertEqual(stuck["actions"], {"KB-11": "reject"})
        self.assertEqual(stuck["indexed"], [])
        # Nothing to check, a missing metric, or a non-number never passes.
        self.assertEqual(mod.run_gate([])["indexed"], [])
        self.assertEqual(mod.failing_metrics(mod.scorecard([])), METRICS)
        gated = mod.scorecard(indexed)
        self.assertEqual(mod.failing_metrics(gated), ["topic_coverage"])
        self.assertEqual(
            mod.failing_metrics(gated[1:]), ["completeness_pct", "topic_coverage"]
        )
        for junk in (math.nan, math.inf, None):
            forged = [dict(gated[0], value=junk)] + gated[1:]
            self.assertIn("completeness_pct", mod.failing_metrics(forged))


class CappedLLM:  # pylint: disable=too-few-public-methods
    """Counts live calls and refuses to go past the cap."""

    def __init__(self, llm, cap):
        self.llm = llm
        self.cap = cap
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.cap:
            raise AssertionError(f"live call cap of {self.cap} reached")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, exactly 6 calls shared by both tests, no cache."""

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        llm = live_llm(needs={"text"}, call_budget=10)
        if llm is None:
            return
        indexed = mod.run_gate()["indexed"]  # unfinished TODOs fail before any call
        capped = CappedLLM(llm, 2 * len(LIVE_GIDS))
        for name, docs in (("raw", DOCS), ("gated", indexed)):
            for gid in LIVE_GIDS:
                cls.results[name, gid] = mod.answer(capped, gid, docs)

    def setUp(self):
        if not self.results:
            self.skipTest("Layer 2 needs --live and a model backend")

    def replies(self, name):
        rows = [self.results[name, gid] for gid in LIVE_GIDS]
        for row in rows:
            print(f"\n{name} {row['gid']}: {row['answer']!r}")
        return rows

    def test_live_raw_context_misleads(self):
        rows = self.replies("raw")
        stale = sum(r["has_stale"] for r in rows)
        self.assertGreaterEqual(stale, 2, f"stale value in {stale} of 3 raw answers")

    def test_live_gated_context_correct(self):
        rows = self.replies("gated")
        clean = sum(r["has_current"] and not r["has_stale"] for r in rows)
        self.assertGreaterEqual(clean, 2, f"{clean} of 3 gated answers were correct")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
