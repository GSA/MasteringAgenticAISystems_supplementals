"""
Chapter 5.7 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that call a real
model: at most 12 calls even when every trial fails; without --live, or without
any model backend, they are reported as skipped.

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
from dataclasses import replace
from datetime import timedelta
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
import incident_data as data  # noqa: E402
import recall_tools  # noqa: E402
from labkit.errors import JSONError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()
NOW = data.NOW
INCIDENT = data.INCIDENT
CONTEXT = data.CONTEXT
STORE = sorted(data.EPISODES, key=lambda e: (e.ts, e.id))
BY_ID = {e.id: e for e in STORE}
CLUSTER = [BY_ID[i] for i in data.REFLECT_CLUSTER]
TRACES = {t["id"]: dict(t) for t in data.NEW_TRACES}
CONDITIONS = ("none", "similarity_only", "full")

# Layer 2's worst case: three trials of 2 calls, then 3 calls, then 3 calls.
LIVE_CAP = 12


def stub_rel(_query: str, eps: Any) -> dict:
    """The fixed relevance values, in place of the text matcher."""
    return {e.id: data.REL_FIXTURE[e.id] for e in eps}


def ids(scored: Any) -> list:
    return [s.episode.id for s in scored]


def ranked(weights: tuple) -> list:
    return mod.score_episodes(STORE, data.REL_FIXTURE, NOW, weights=weights)


class CappedLLM:  # pylint: disable=too-few-public-methods
    """A hard call cap for Layer 2. labkit's call_budget only warns when passed.

    JSON repair retries are switched off, so one request is exactly one model
    call, and a reply that does not fit the schema is a failed trial.
    """

    def __init__(self, llm: Any, cap: int = LIVE_CAP):
        self._llm = llm
        self.cap = cap
        self.calls = 0

    def generate_json(self, prompt: str, schema: dict, **kwargs: Any) -> Any:
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 is capped at {self.cap} model calls")
        self.calls += 1
        kwargs["retries"] = 0
        return self._llm.generate_json(prompt, schema, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_store_has_14_past_episodes(self):
        store = mod.load_store()
        self.assertEqual(len(store), 14)
        self.assertEqual(len({e.id for e in store}), 14)
        self.assertTrue(all(e.ts < NOW for e in store))
        self.assertEqual(store, STORE)

    def test_tfidf_relevance_lexical_properties(self):
        rel = mod.tfidf_relevance(INCIDENT, STORE)
        self.assertEqual(set(rel), set(BY_ID))
        self.assertEqual(rel["E07"], 0.0)  # no word in common
        self.assertIn(max(rel, key=lambda i: rel[i]), {"E01", "E02"})
        self.assertGreater(rel["E04"], rel["E08"])

    def test_triage_prompt_renders_memory_and_menu(self):
        prompt = mod.build_triage_prompt(INCIDENT, [BY_ID["E04"]])
        self.assertEqual(len(data.CHECKS), 6)
        for name in data.CHECKS:
            self.assertIn(f"- {name}: ", prompt)
        self.assertIn("[E04 | 2026-11-26 | v2/test | resolved in 6 min]", prompt)
        self.assertIn("Checks tried: check_firewall_allowlist", prompt)
        empty = mod.build_triage_prompt(INCIDENT, None)
        self.assertIn("No past episodes available.", empty)

    def test_reflection_check_flags_unknown_ids(self):
        bad = recall_tools.load_fixture("reflection_bad.json")["reply"]
        problems = mod.check_reflection(bad, CLUSTER)
        self.assertTrue(any("E99" in p for p in problems), problems)
        good = {"lesson": "Check the firewall first.", "evidence": ["E03", "E04"]}
        self.assertEqual(mod.check_reflection(good, CLUSTER), [])
        vague = {"lesson": "Be careful.", "evidence": ["E03", "E03"]}
        self.assertEqual(len(mod.check_reflection(vague, CLUSTER)), 2)


class TestTodo1Significance(unittest.TestCase):
    """TODO 1: significance."""

    def test_todo1_routine_session_is_not_significant(self):
        self.assertEqual(mod.significance(TRACES["T1"]), [])

    def test_todo1_all_reasons_in_order(self):
        self.assertEqual(
            mod.significance(TRACES["T2"]),
            [
                "outcome_differs_from_prediction",
                "multiple_attempts",
                "explicit_feedback",
            ],
        )

    def test_todo1_feedback_alone_is_enough(self):
        self.assertEqual(mod.significance(TRACES["T3"]), ["explicit_feedback"])
        no_guess = {**TRACES["T1"], "predicted_cause": None}
        self.assertEqual(mod.significance(no_guess), [])

    def test_todo1_rejects_bad_input(self):
        for change in ({"attempts": 0}, {"attempts": "2"}, {"attempts": None}):
            with self.assertRaises(ValueError, msg=str(change)):
                mod.significance({**TRACES["T1"], **change})
        with self.assertRaises(ValueError):
            mod.significance({**TRACES["T1"], "root_cause": ""})
        missing = {k: v for k, v in TRACES["T1"].items() if k != "root_cause"}
        with self.assertRaises(ValueError):
            mod.significance(missing)

    def test_todo1_ingest_stores_only_significant_traces(self):
        reply = recall_tools.load_fixture("importance_ok.json")["reply"]
        llm = ScriptedLLM([json.dumps(reply)])
        ratings = mod.rate_importance(llm, data.NEW_TRACES)
        self.assertEqual(ratings, data.IMPORTANCE_FIXTURE)
        new_store = mod.ingest(STORE, data.NEW_TRACES, ratings, NOW)
        old_size = len(STORE)
        added = new_store[old_size:]
        self.assertEqual(
            [(e.id, e.importance, e.ts) for e in added],
            [("T2", 8, NOW), ("T3", 5, NOW)],
        )
        self.assertEqual(new_store[:old_size], STORE)


class TestTodo2Score(unittest.TestCase):
    """TODO 2: score_episodes."""

    def test_todo2_signals_for_e04(self):
        e04 = next(s for s in ranked((0.7, 0.2, 0.1)) if s.episode.id == "E04")
        self.assertAlmostEqual(e04.relevance, 0.8226, places=3)
        self.assertAlmostEqual(e04.recency, 0.7807, places=3)
        self.assertAlmostEqual(e04.importance, 0.7, places=3)
        self.assertAlmostEqual(e04.total, 0.8019, places=3)

    def test_todo2_default_top_three(self):
        scored = ranked((0.7, 0.2, 0.1))
        self.assertEqual(len(scored), 14)
        self.assertEqual(ids(scored)[:3], ["E04", "E01", "E03"])
        for s, total in zip(scored, (0.8019, 0.7600, 0.7379, 0.6710)):
            self.assertAlmostEqual(s.total, total, places=3)

    def test_todo2_similarity_only_weights(self):
        self.assertEqual(ids(ranked((1, 0, 0)))[:3], ["E01", "E02", "E04"])

    def test_todo2_recency_heavy_weights(self):
        scored = ranked((0.3, 0.6, 0.1))[:3]
        self.assertEqual(ids(scored), ["E04", "E06", "E03"])
        for s, total in zip(scored, (0.7852, 0.6699, 0.6603)):
            self.assertAlmostEqual(s.total, total, places=3)

    def test_todo2_zero_relevance_and_tie_order(self):
        scored = mod.score_episodes(STORE, {}, NOW, weights=(1, 0, 0))
        self.assertTrue(all(s.relevance == 0 and s.total == 0 for s in scored))
        # Every total ties, so the newer episode comes first.
        self.assertEqual(ids(scored)[:3], ["E07", "E06", "E04"])
        twins = [replace(BY_ID["E04"], id=name) for name in ("B", "A")]
        self.assertEqual(ids(mod.score_episodes(twins, {}, NOW)), ["A", "B"])
        # Relevance is divided by the best CANDIDATE, not the best in `rel`.
        two = [BY_ID["E03"], BY_ID["E04"]]
        best = mod.score_episodes(two, data.REL_FIXTURE, NOW, weights=(1, 0, 0))
        self.assertEqual((ids(best)[0], best[0].relevance), ("E04", 1.0))
        self.assertEqual(mod.score_episodes([], {}, NOW), [])

    def test_todo2_rejects_bad_input(self):
        future = replace(BY_ID["E04"], ts=NOW + timedelta(minutes=1))
        cases = {
            "future episode": ([future], {}),
            "negative weight": (STORE, {"weights": (0.7, -0.1, 0.1)}),
            "all-zero weights": (STORE, {"weights": (0, 0, 0)}),
            "zero half-life": (STORE, {"half_life_days": 0}),
            "importance 0": ([replace(BY_ID["E04"], importance=0)], {}),
            "importance 11": ([replace(BY_ID["E04"], importance=11)], {}),
        }
        for name, (episodes, kwargs) in cases.items():
            with self.assertRaises(ValueError, msg=name):
                mod.score_episodes(episodes, data.REL_FIXTURE, NOW, **kwargs)


class TestTodo3Retrieve(unittest.TestCase):
    """TODO 3: retrieve."""

    @staticmethod
    def get(**kwargs):
        kwargs.setdefault("rel_fn", stub_rel)
        return mod.retrieve(STORE, INCIDENT, CONTEXT, NOW, **kwargs)

    def test_todo3_default_retrieval(self):
        found = self.get()
        self.assertEqual(ids(found), ["E04", "E03", "E12"])
        # Scored among the filtered candidates, so the best of them is 1.0.
        self.assertAlmostEqual(found[0].total, 0.9261, places=3)

    def test_todo3_filter_and_floor_remove_records(self):
        found = ids(self.get(k=20, token_budget=10_000))
        self.assertEqual(len(found), 10)
        self.assertFalse({"E01", "E02", "E05", "E07"} & set(found), found)

    def test_todo3_floor_applies_before_recency_wins(self):
        found = self.get(weights=(0, 1, 0))
        self.assertEqual(ids(found), ["E06", "E04", "E11"])  # E07 is newer

    def test_todo3_budget_skips_what_does_not_fit(self):
        sizes = {"A": 200, "B": 300, "C": 100}  # tokens
        rel = {"A": 0.9, "B": 0.8, "C": 0.7}
        eps = [
            replace(BY_ID["E04"], id=name, summary="x" * (tokens * 4))
            for name, tokens in sizes.items()
        ]

        def pick(**kwargs):
            return ids(
                mod.retrieve(eps, "q", {}, NOW, rel_fn=lambda _q, _e: rel, **kwargs)
            )

        self.assertEqual(pick(token_budget=350), ["A", "C"])
        self.assertEqual(pick(token_budget=500), ["A", "B"])
        self.assertEqual(pick(token_budget=600, k=1), ["A"])

    def test_todo3_rejects_bad_limits(self):
        for kwargs in ({"k": 0}, {"token_budget": 0}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                self.get(**kwargs)

    def test_todo3_real_text_matching(self):
        full = ids(mod.retrieve(STORE, INCIDENT, CONTEXT, NOW))
        self.assertLessEqual({"E03", "E04"}, set(full))
        self.assertFalse({"E01", "E02", "E05", "E07"} & set(full), full)
        similar = ids(
            mod.retrieve(STORE, INCIDENT, {}, NOW, weights=(1, 0, 0), min_rel=0.0)
        )
        self.assertLessEqual({"E01", "E02"}, set(similar))
        unfiltered = ids(mod.retrieve(STORE, INCIDENT, {}, NOW))
        self.assertIn("E01", unfiltered)  # scoring alone keeps the obsolete one

    def test_todo3_compare_prompts_use_retrieval(self):
        mod.retrieve(STORE, INCIDENT, CONTEXT, NOW)  # surfaces an unfinished TODO
        replies = recall_tools.load_fixture("triage_replies.json")["replies"]
        llm = ScriptedLLM([json.dumps(replies[c]) for c in CONDITIONS])
        with contextlib.redirect_stdout(io.StringIO()):
            rows = mod.compare_first_checks(llm)
        self.assertEqual([r["condition"] for r in rows], list(CONDITIONS))
        self.assertEqual([r["position"] for r in rows], [3, 2, 1])
        prompts = dict(zip(CONDITIONS, llm.prompts))
        self.assertIn("No past episodes available.", prompts["none"])
        self.assertIn("[E01 ", prompts["similarity_only"])
        self.assertIn("[E04 ", prompts["full"])
        self.assertNotIn("[E01 ", prompts["full"])


class TestTodo4Consolidate(unittest.TestCase):
    """TODO 4: consolidate."""

    MERGED = "C-stale_cache-flush_cdn_cache"

    def test_todo4_fourteen_become_eleven(self):
        before = list(STORE)
        result = mod.consolidate(before)
        self.assertEqual(len(result), 11)
        self.assertEqual(result, sorted(result, key=lambda e: (e.ts, e.id)))
        self.assertEqual(before, STORE, "do not change the input list")

    def test_todo4_representative_record(self):
        merged = next(e for e in mod.consolidate(STORE) if e.id == self.MERGED)
        self.assertEqual((merged.count, merged.success_rate), (4, 0.75))
        self.assertEqual((merged.minutes, merged.importance), (6.0, 2))
        self.assertEqual(merged.source_ids, ("E08", "E09", "E10", "E11"))
        self.assertEqual(merged.ts, BY_ID["E11"].ts)
        self.assertEqual(
            merged.summary,
            BY_ID["E11"].summary + " [occurred 4 times; resolved 75%; mean 6.0 min]",
        )

    def test_todo4_other_episodes_pass_through(self):
        result = {e.id: e for e in mod.consolidate(STORE)}
        for name in ("E01", "E03", "E06", "E07"):
            self.assertEqual(result[name], BY_ID[name])
        for name in ("E08", "E09", "E10", "E11"):
            self.assertNotIn(name, result)

    def test_todo4_small_groups_are_kept(self):
        self.assertEqual(mod.consolidate(STORE, min_group=5), STORE)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 12 calls, nothing cached."""

    llm: Any = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        cls.llm = CappedLLM(llm) if llm is not None else None

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def two_of_three(self, label, trial):
        """Run up to three trials. An unusable reply is a failed trial."""

        def checked():
            try:
                return trial()
            except (JSONError, ValueError) as exc:
                return False, f"unusable reply: {exc}"

        passes, runs, details = at_least(2, 3, checked)
        print(f"\n{label}: {passes} of {runs} trials passed: {details}")
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_memory_moves_root_cause_check_first(self):
        found = mod.retrieve(STORE, INCIDENT, CONTEXT, NOW)
        # Check the memories before spending calls on them.
        self.assertLessEqual({"E03", "E04"}, set(ids(found)))

        def position(memories):
            reply = mod.first_checks(self.llm, INCIDENT, memories)
            return mod.position_of(reply["checks"], data.TRUE_CHECK)

        def trial():
            # First with memory is also never later than without it; the
            # no-memory position is printed so you can see whether it moved.
            full, none = position(found), position(None)
            return full == 1, {"full": full, "none": none}

        self.two_of_three("allowlist position", trial)

    def test_live_importance_rates_failure_above_routine(self):
        def trial():
            ratings = mod.rate_importance(self.llm, data.NEW_TRACES)
            return ratings["T2"] > ratings["T1"], ratings

        self.two_of_three("importance ratings", trial)

    def test_live_reflection_is_grounded(self):
        def trial():
            result = mod.reflect(self.llm, CLUSTER)
            problems = mod.check_reflection(result, CLUSTER)
            return not problems, problems or result

        self.two_of_three("reflection", trial)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
