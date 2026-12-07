"""
Chapter 5.8 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 15 calls, no cache); without --live, or without a model backend, they
are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from collections import Counter
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
import desk_data as data  # noqa: E402
from labkit.errors import JSONError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()
FIXTURES = data.load_fixtures()
TODAY = data.TODAY
PASSWORD = ("password_policy", "min_length_chars")
VPN = ("vpn_client", "min_version")
LOCKOUT = ("account_lockout", "lockout_minutes")
LIVE_CALL_LIMIT = 15  # 3 trials x 3 extractions, plus 3 trials x 2 answers


def fact(key, value, valid_from, sid):
    """One Fact for a (subject, attribute) key."""
    return mod.Fact(*key, value, valid_from, sid)


def gold():
    """The expected store, built directly so TODO 2 and 3 do not need TODO 1."""
    return mod.FactStore.from_tuples(data.EXPECTED_RECORDS)


def records(store, key):
    """The records for one key as short tuples."""
    return [
        (r.value, r.valid_to, list(r.sources), r.status) for r in store.history(*key)
    ]


def quiet(func, *args):
    """Call a printing helper without cluttering the test output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_similarity_returns_contradictions(self):
        hits = quiet(mod.show_similarity, data.QUESTIONS["Q1"]["text"])
        ids = {sid for sid, _score in hits}
        self.assertEqual(ids, {"S1", "S2", "S3", "S4"})
        claimed = {
            f.value
            for sid in ids
            for f in mod.to_facts(sid, FIXTURES[sid])[0]
            if (f.subject, f.attribute) == PASSWORD
        }
        self.assertEqual(claimed, {12, 14, 16})
        # lab.md relies on this: word matching never finds the 20-minute bulletin.
        lockout = mod.chunks_prompt(data.QUESTIONS["Q4"]["text"])
        self.assertIn("lasts 30 minutes", lockout)
        self.assertNotIn("after 20 minutes", lockout)

    def test_resolve_subject(self):
        cases = {
            "Staff passwords": "password_policy",
            "minimum password length": "password_policy",
            "password_policy": "password_policy",
            "locked accounts": "account_lockout",
            "the VPN client version": "vpn_client",
            "laptops": None,
            "account lockout after password failures": None,
            "printer": None,
        }
        for mention, expected in cases.items():
            self.assertEqual(mod.resolve_subject(mention), expected, mention)

    def test_parse_value(self):
        number, version = "min_length_chars", "min_version"
        self.assertEqual(mod.parse_value(number, "12 characters"), 12)
        self.assertEqual(mod.parse_value(number, 14), 14)
        self.assertEqual(mod.parse_value(version, "v4.2"), "4.2")
        self.assertEqual(mod.parse_value(version, 5), "5.0")
        self.assertEqual(mod.parse_value(version, "4.2.0"), "4.2")
        for attribute, raw in ((number, True), (version, "latest"), (number, None)):
            with self.assertRaises(ValueError):
                mod.parse_value(attribute, raw)

    def test_to_facts_fixture_counts(self):
        facts, problems = [], []
        for sid, extraction in FIXTURES.items():
            found, issues = mod.to_facts(sid, extraction)
            facts += found
            problems += issues
        self.assertEqual(sum(len(e["facts"]) for e in FIXTURES.values()), 15)
        self.assertEqual(len(facts), 14)
        self.assertEqual(problems, ["S2: unresolved subject 'laptops'"])
        s5 = mod.to_facts("S5", FIXTURES["S5"])[0][0]
        self.assertEqual(s5.valid_from, date(2026, 3, 2))  # published 2026-02-02
        undated = [f for f in facts if f.source_id == "S4"]
        undated += [f for f in facts if f.source_id == "S2" and f.value == "4.2"]
        for found in undated:  # no effective date: the publication date is used
            self.assertEqual(
                found.valid_from, data.SOURCES[found.source_id]["published"]
            )
        item = dict(FIXTURES["S5"]["facts"][0], effective_date="March 2")
        found, issues = mod.to_facts("S5", {"facts": [item]})
        self.assertEqual(found[0].valid_from, date(2026, 2, 2))
        self.assertIn("bad effective_date", issues[0])

    def test_naive_latest_is_wrong(self):
        rows = mod.naive_rows(FIXTURES)
        self.assertEqual(len(rows), 14)
        self.assertEqual(mod.naive_latest(rows, *PASSWORD), 16)  # the chat recap

    def test_chunks_prompt_scripted(self):
        llm = ScriptedLLM(["14 characters (S3, published June 16, 2025)."])
        reply = mod.answer(llm, "Q1", "chunks", mod.FactStore())
        self.assertEqual(len(llm.prompts), 1)
        prompt = llm.prompts[0]
        self.assertIn("Today is 2026-06-01", prompt)
        self.assertEqual(prompt.count(" | published "), 3)
        titles = [data.SOURCES[s]["title"] for s in ("S1", "S2", "S3", "S4")]
        self.assertTrue(any(title in prompt for title in titles))
        # The publication date "June 16" must not count as the answer 16.
        self.assertTrue(mod.check_answer("Q1", reply))
        self.assertFalse(mod.check_answer("Q1", "The minimum is 16 characters."))
        self.assertFalse(mod.check_answer("Q4", "A lockout lasts 30 minutes."))
        for qid in data.QUESTIONS:
            self.assertFalse(mod.check_answer(qid, ""))


class TestTodo1Upsert(unittest.TestCase):
    """TODO 1: upsert."""

    def setUp(self):
        self.store = mod.FactStore()

    def add(self, key, value, valid_from, sid, sources=None):
        return mod.upsert(
            self.store, fact(key, value, valid_from, sid), sources or data.SOURCES
        )

    def s1_password(self):
        return self.add(PASSWORD, 12, date(2024, 1, 15), "S1")

    def test_todo1_insert(self):
        self.assertEqual(self.s1_password(), "inserted")
        self.assertEqual(records(self.store, PASSWORD), [(12, None, ["S1"], "current")])

    def test_todo1_corroborate_merges_sources(self):
        self.s1_password()
        outcome = self.add(PASSWORD, 12, date(2024, 4, 2), "S2")
        self.assertEqual(outcome, "corroborated")
        self.assertEqual(
            records(self.store, PASSWORD), [(12, None, ["S1", "S2"], "current")]
        )
        self.assertEqual(self.store.records[0].valid_from, date(2024, 1, 15))

    def test_todo1_supersede_closes_interval(self):
        self.s1_password()
        outcome = self.add(PASSWORD, 14, date(2025, 7, 1), "S3")
        self.assertEqual(outcome, "superseded")
        self.assertEqual(
            records(self.store, PASSWORD),
            [
                (12, date(2025, 7, 1), ["S1"], "superseded"),
                (14, None, ["S3"], "current"),
            ],
        )

    def test_todo1_lower_reputation_rejected(self):
        self.s1_password()
        self.add(PASSWORD, 14, date(2025, 7, 1), "S3")
        outcome = self.add(PASSWORD, 16, date(2025, 8, 20), "S4")
        self.assertEqual(outcome, "rejected")
        self.assertEqual(
            records(self.store, PASSWORD)[1:],
            [(14, None, ["S3"], "current"), (16, None, ["S4"], "rejected")],
        )
        # Compare with the best source on the open record, not the latest one.
        self.add(PASSWORD, 14, date(2025, 7, 1), "S2")  # the FAQ corroborates
        outcome = self.add(PASSWORD, 18, date(2026, 1, 5), "S2")
        self.assertEqual(outcome, "rejected")
        self.assertEqual(
            [r.value for r in self.store.open_records(*PASSWORD)],
            [14],
        )

    def test_todo1_same_date_disputed_then_resolved(self):
        self.add(LOCKOUT, 15, date(2024, 1, 15), "S1")
        self.add(LOCKOUT, 30, date(2026, 4, 1), "S6")
        outcome = self.add(LOCKOUT, 20, date(2026, 4, 1), "S7")
        self.assertEqual(outcome, "disputed")
        open_now = self.store.open_records(*LOCKOUT)
        self.assertEqual([r.value for r in open_now], [30, 20])
        self.assertEqual({r.status for r in open_now}, {"disputed"})
        t8 = {
            "title": "Test-only notice",
            "kind": "notice",
            "reputation": 0.9,
            "published": date(2026, 5, 1),
            "text": "",
        }
        outcome = self.add(
            LOCKOUT, 25, date(2026, 5, 1), "T8", {**data.SOURCES, "T8": t8}
        )
        self.assertEqual(outcome, "superseded")
        self.assertEqual(
            records(self.store, LOCKOUT)[1:],
            [
                (30, date(2026, 5, 1), ["S6"], "disputed"),
                (20, date(2026, 5, 1), ["S7"], "disputed"),
                (25, None, ["T8"], "current"),
            ],
        )

    def test_todo1_out_of_order_raises(self):
        self.s1_password()
        self.add(PASSWORD, 14, date(2025, 7, 1), "S3")
        before = records(self.store, PASSWORD)
        with self.assertRaisesRegex(
            ValueError, "out-of-order fact for password_policy.min_length_chars"
        ):
            self.add(PASSWORD, 13, date(2024, 1, 15), "S1")
        self.assertEqual(records(self.store, PASSWORD), before)
        # An old document that confirms the current value still counts.
        outcome = self.add(PASSWORD, 14, date(2024, 1, 15), "S5")
        self.assertEqual(outcome, "corroborated")

    def test_todo1_build_store_matches_gold(self):
        store, outcomes, problems = mod.build_store(FIXTURES)
        self.assertEqual(
            Counter(outcomes),
            Counter(inserted=5, corroborated=2, superseded=4, rejected=2, disputed=1),
        )
        self.assertEqual(len(problems), 1)
        self.assertEqual(
            tuple(r.as_tuple() for r in store.records), data.EXPECTED_RECORDS
        )
        self.assertEqual(sum(store.last_diff.values()), 0)

    def test_todo1_rerun_is_idempotent(self):
        store = mod.build_store(FIXTURES)[0]
        _, outcomes, _ = mod.build_store(FIXTURES, store=store)
        self.assertEqual(outcomes, ["duplicate"] * 14)
        self.assertEqual(
            tuple(r.as_tuple() for r in store.records), data.EXPECTED_RECORDS
        )


class TestTodo2AsOf(unittest.TestCase):
    """TODO 2: as_of."""

    def ask(self, key, when, store=None):
        return mod.as_of(store or gold(), *key, when)

    def test_todo2_current(self):
        self.assertEqual(
            self.ask(PASSWORD, TODAY),
            {
                "status": "current",
                "value": 14,
                "values": [14],
                "sources": ["S3"],
                "valid_from": date(2025, 7, 1),
                "valid_to": None,
            },
        )

    def test_todo2_history_and_boundary(self):
        before = self.ask(PASSWORD, date(2025, 6, 30))
        self.assertEqual(
            (before["status"], before["value"], before["sources"]),
            ("superseded", 12, ["S1", "S2"]),
        )
        self.assertEqual(before["valid_to"], date(2025, 7, 1))
        self.assertEqual(self.ask(PASSWORD, date(2025, 7, 1))["value"], 14)

    def test_todo2_published_not_effective(self):
        self.assertEqual(self.ask(VPN, date(2026, 2, 15))["value"], "4.2")
        self.assertEqual(self.ask(VPN, date(2026, 3, 1))["value"], "4.2")
        self.assertEqual(self.ask(VPN, date(2026, 3, 2))["value"], "5.0")

    def test_todo2_rejected_never_returned(self):
        result = self.ask(PASSWORD, date(2025, 9, 1))
        self.assertEqual((result["value"], result["values"]), (14, [14]))

    def test_todo2_disputed_and_unknown(self):
        now = self.ask(LOCKOUT, TODAY)
        self.assertEqual(
            now,
            {
                "status": "disputed",
                "value": None,
                "values": [20, 30],
                "sources": ["S6", "S7"],
                "valid_from": date(2026, 4, 1),
                "valid_to": None,
            },
        )
        self.assertEqual(self.ask(LOCKOUT, date(2026, 3, 31))["value"], 15)
        early = self.ask(("developer_laptop", "refresh_years"), date(2023, 12, 31))
        self.assertEqual(
            early,
            {
                "status": "unknown",
                "value": None,
                "values": [],
                "sources": [],
                "valid_from": None,
                "valid_to": None,
            },
        )
        # A dispute that was later settled still shows as a dispute for its time.
        start, end = date(2026, 4, 1), date(2026, 5, 1)
        settled = mod.FactStore.from_tuples(
            [
                (*LOCKOUT, 30, start, end, ["S6"], "disputed"),
                (*LOCKOUT, 20, start, end, ["S7"], "disputed"),
                (*LOCKOUT, 25, end, None, ["S6"], "current"),
            ]
        )
        past = self.ask(LOCKOUT, date(2026, 4, 15), settled)
        self.assertEqual((past["status"], past["valid_to"]), ("disputed", end))
        self.assertEqual(self.ask(LOCKOUT, end, settled)["value"], 25)

    def test_todo2_facts_prompt_has_provenance(self):
        llm = ScriptedLLM(["ok", "ok"])
        mod.answer(llm, "Q1", "facts", gold())
        mod.answer(llm, "Q4", "facts", gold())
        first, fourth = llm.prompts
        self.assertIn(
            "FACT password_policy.min_length_chars = 14 | status current | valid "
            "2025-07-01 to open | sources: S3 ITP-2025-06 IT Policy Update "
            "(policy, reputation 0.9)",
            first,
        )
        self.assertNotIn("16", first)
        self.assertIn(
            "FACT account_lockout.lockout_minutes DISPUTED | values 20; 30 | valid "
            "from 2026-04-01 | sources: S6 SEC-N-2026-04 Security Office Notice "
            "(notice, 0.9); S7 SD-B-2026-04 Service Desk Bulletin (notice, 0.9) | "
            "needs review",
            fourth,
        )


class TestTodo3Stale(unittest.TestCase):
    """TODO 3: stale_facts."""

    def test_todo3_default(self):
        self.assertEqual(
            mod.stale_facts(gold(), TODAY),
            [("standard_laptop", "refresh_years", 868)],
        )

    def test_todo3_threshold_and_order(self):
        self.assertEqual(
            mod.stale_facts(gold(), TODAY, max_age_days=300),
            [
                ("standard_laptop", "refresh_years", 868),
                ("developer_laptop", "refresh_years", 350),
                ("password_policy", "min_length_chars", 350),
            ],
        )
        self.assertEqual(mod.stale_facts(gold(), TODAY, max_age_days=868), [])
        # The newest of a record's sources decides its age.
        two = mod.FactStore.from_tuples(
            [(*PASSWORD, 14, date(2025, 7, 1), None, ["S3", "S1"], "current")]
        )
        self.assertEqual(mod.stale_facts(two, TODAY, 0), [(*PASSWORD, 350)])

    def test_todo3_excludes_and_validates(self):
        everything = mod.stale_facts(gold(), TODAY, max_age_days=0)
        self.assertEqual(
            everything,
            [
                ("standard_laptop", "refresh_years", 868),
                ("developer_laptop", "refresh_years", 350),
                ("password_policy", "min_length_chars", 350),
                ("vpn_client", "min_version", 119),
            ],
        )
        self.assertEqual(mod.stale_facts(mod.FactStore(), TODAY), [])
        with self.assertRaises(ValueError):
            mod.stale_facts(gold(), TODAY, max_age_days=-1)


class CappedLLM:
    """Counts model calls so that Layer 2 can never pass its limit."""

    def __init__(self, llm, limit):
        self.llm, self.limit, self.calls = llm, limit, 0

    def _count(self):
        if self.calls >= self.limit:
            raise AssertionError(f"Layer 2 stops at {self.limit} model calls")
        self.calls += 1

    def generate(self, prompt, **kwargs):
        self._count()
        return self.llm.generate(prompt, **kwargs)

    def generate_json(self, prompt, schema, **kwargs):
        self._count()
        kwargs["retries"] = 0  # one call per extraction, no repair prompt
        return self.llm.generate_json(prompt, schema, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 15 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=20)
        cls.llm = None if model is None else CappedLLM(model, LIVE_CALL_LIMIT)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def extraction_trial(self):
        extractions = dict(FIXTURES)
        try:
            for sid in ("S3", "S4", "S5"):
                extractions[sid] = mod.extract_facts(self.llm, sid, retries=0)
        except JSONError as exc:
            return False, f"no usable JSON: {exc}"
        store = mod.build_store(extractions)[0]
        seen = {
            "password today": mod.as_of(store, *PASSWORD, TODAY)["value"],
            "VPN on 2026-02-15": mod.as_of(store, *VPN, date(2026, 2, 15))["value"],
            "VPN today": mod.as_of(store, *VPN, TODAY)["value"],
        }
        sixteen = any(r.value == 16 for r in store.open_records(*PASSWORD))
        ok = list(seen.values()) == [14, "4.2", "5.0"] and not sixteen
        return ok, {**seen, "16 is open": sixteen, "diff": store.last_diff}

    def test_live_extraction_builds_correct_store(self):
        mod.as_of(mod.build_store(FIXTURES)[0], *PASSWORD, TODAY)  # TODOs first
        passes, runs, details = at_least(2, 3, self.extraction_trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_fact_answers(self):
        store = gold()
        mod.as_of(store, *PASSWORD, TODAY)  # TODO 2 first, before any call

        def trial():
            replies = {q: mod.answer(self.llm, q, "facts", store) for q in ("Q2", "Q4")}
            ok = all(mod.check_answer(q, text) for q, text in replies.items())
            return ok, replies

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
