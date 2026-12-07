"""
Chapter 5.9 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 21 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. Layer 2 adds three TestLive
tests that call a real model, at most 16 calls in the worst case; without
--live, or without any model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# pylint: disable=missing-function-docstring,wrong-import-position
from __future__ import annotations

import copy
import dataclasses
import json
import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import wm_env as env  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402
from labkit.text import tokenize  # noqa: E402

mod = load_impl()
FIXTURES = env.FixtureSummarizer()
LIVE_CALL_CAP = 16  # 6 summaries + 6 retries + 3 handoff trials + 1 contrast
T31_TO_T40 = [f"T{t}" for t in range(31, 41)]


def source(block_id):
    return env.block_source(env.block_turns(block_id))


def keys(context):
    return {name: [k for k, _ in context.sections[name]] for name in env.SECTIONS}


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_session_shape(self):
        sizes = [env.count_tokens(turn.text) for turn in env.TURNS]
        self.assertEqual(sizes, [60] * 39 + [15])
        self.assertEqual(sum(sizes), 2355)
        self.assertEqual(env.count_tokens("a  b\nc"), 3)
        self.assertEqual(env.SOURCE_TERMS, ["TAB-40917", "SYNC-E214", "17:00", "GW-3"])

    def test_importance_pins(self):
        scored = [
            (turn.t, env.importance(s), s)
            for turn in env.TURNS
            for s in env.sentences(turn)
        ]
        pinned = {(t, score) for t, score, _ in scored if score >= env.PIN_AT}
        self.assertEqual(pinned, {(2, 4), (3, 3), (5, 5), (16, 4)})
        agreed = [n for t, n, s in scored if t == 12 and "we agreed" in s.lower()]
        self.assertEqual(agreed, [2])

    def test_recall_cue_and_search(self):
        cued = [turn.t for turn in env.TURNS if env.wants_recall(turn.user)]
        self.assertEqual(cued, [40])
        archive = {turn.t: turn for turn in env.TURNS[:35]}
        self.assertEqual(env.search_archive(archive, env.TURNS[39].user), [7])

    def test_compaction_schedule(self):
        result = env.run_session("running", FIXTURES)
        self.assertEqual(
            result.events,
            [(13, "B1"), (18, "B2"), (23, "B3"), (28, "B4"), (33, "B5"), (38, "B6")],
        )

    def test_baselines_at_t40(self):
        expected = {
            "truncation": (1095, [f"F{n}" for n in range(1, 8)], []),
            "importance": (1095, ["F4", "F5", "F7"], []),
            "running": (685, ["F1", "F4", "F7"], ["SYNC-E215"]),
        }
        for name, row in expected.items():
            result = env.run_session(name, FIXTURES)
            got = (
                result.context.tokens,
                env.retention(result.text)["lost"],
                env.invented_ids(result.text),
            )
            self.assertEqual(got, row, name)
        peak = max((tokens, t) for t, tokens, _ in result.trace)
        self.assertEqual(peak, (828, 37))


class TestTodo1PlanBudget(unittest.TestCase):
    """TODO 1: plan_budget."""

    def test_todo1_defaults_match_the_default_budget(self):
        self.assertEqual(mod.plan_budget(2000, 150, 50, 400), env.DEFAULT_BUDGET)

    def test_todo1_reserve_rounds_up_and_recent_takes_the_remainder(self):
        b = mod.plan_budget(1001, 0, 0, 0)
        got = (b.safety, b.history, b.ledger, b.summaries, b.page_in, b.recent)
        self.assertEqual(got, (151, 850, 85, 85, 85, 595))

    def test_todo1_no_room_for_history(self):
        with self.assertRaises(ValueError):
            mod.plan_budget(2000, 150, 50, 1500)

    def test_todo1_rejects_bad_inputs(self):
        two = {"ledger": 10, "summaries": 10}
        bad = [
            {"reserve_pct": 60},
            {"reserve_pct": -1},
            {"split": two},
            {"split": {**two, "page_in": 10, "extra": 1}},
            {"split": {"ledger": 50, "summaries": 30, "page_in": 20}},
        ]
        for kwargs in bad:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                mod.plan_budget(2000, 150, 50, 400, **kwargs)
        with self.assertRaises(ValueError):
            mod.plan_budget(2000, -1, 50, 400)


class TestTodo2Assemble(unittest.TestCase):
    """TODO 2: assemble_hierarchical, on memory built from fixture summaries."""

    def setUp(self):
        self.mem = env.replay_memory(40)

    def assemble(self, mem=None, budget=env.DEFAULT_BUDGET, **kwargs):
        return mod.assemble_hierarchical(mem or self.mem, budget, **kwargs)

    def test_todo2_t40_context(self):
        context = self.assemble()
        self.assertEqual(
            keys(context),
            {
                "pinned": ["T02", "T03", "T05", "T16"],
                "summaries": ["B3", "B4", "B5", "B6"],
                "recalled": ["T07"],
                "recent": T31_TO_T40,
            },
        )
        self.assertEqual(context.tokens, 749)
        self.assertEqual(sorted(context.evicted), ["summary:B1", "summary:B2"])

    def test_todo2_retains_all_probes(self):
        context = self.assemble()
        text = env.render(context)
        self.assertEqual(env.retention(text)["lost"], [])
        self.assertEqual(env.invented_ids(text), [])
        self.assertEqual(list(context.sections), list(env.SECTIONS))
        self.assertEqual(context.sections["recent"][-1], ("T40", env.TURNS[39].text))

    def test_todo2_no_recall_without_cue(self):
        def forbidden(*_args, **_kwargs):
            raise AssertionError("search was called without a recall cue")

        context = self.assemble(env.replay_memory(39), search=forbidden)
        self.assertEqual(context.sections["recalled"], [])
        self.assertEqual(context.tokens, 674)

    def test_todo2_small_budget_caps(self):
        small = env.Budget(2000, 0, 0, 0, 0, 315, 25, 40, 50, 200)
        context = self.assemble(budget=small)
        self.assertEqual(
            keys(context),
            {
                "pinned": ["T02", "T05"],
                "summaries": ["B6"],
                "recalled": [],
                "recent": T31_TO_T40[-4:],
            },
        )
        self.assertEqual(context.tokens, 240)
        expected = ["ledger:T03", "ledger:T16", "recall:T07"]
        expected += [f"summary:B{n}" for n in range(1, 6)]
        expected += [f"recent:T{t}" for t in range(31, 37)]
        self.assertEqual(sorted(context.evicted), sorted(expected))
        # a pin that does not fit is skipped; a later, smaller one still gets in
        roomier = dataclasses.replace(small, ledger=36)
        pinned = keys(self.assemble(budget=roomier))["pinned"]
        self.assertEqual(pinned, ["T02", "T03", "T05"])

        # recall follows rank order, ignores recent turns, and prints in turn order
        def ranked(*_args, **_kwargs):
            return [31, 12, 7]

        one = self.assemble(search=ranked)
        self.assertEqual(keys(one)["recalled"], ["T12"])
        self.assertIn("recall:T07", one.evicted)
        self.assertNotIn("recall:T31", one.evicted)
        two = self.assemble(
            budget=dataclasses.replace(env.DEFAULT_BUDGET, page_in=130), search=ranked
        )
        self.assertEqual(keys(two)["recalled"], ["T07", "T12"])

    def test_todo2_current_turn_too_big(self):
        with self.assertRaises(env.BudgetError):
            self.assemble(budget=dataclasses.replace(env.DEFAULT_BUDGET, recent=10))

    def test_todo2_does_not_mutate(self):
        before = copy.deepcopy(self.mem)
        self.assemble()
        self.assemble(budget=env.Budget(2000, 0, 0, 0, 0, 315, 25, 40, 50, 200))
        self.assertEqual(self.mem, before)


class TestTodo3Validate(unittest.TestCase):
    """TODO 3: validate_summary, and the routing in compact() that uses it."""

    def check(self, block_id):
        return mod.validate_summary(source(block_id), FIXTURES(block_id, ""))

    def test_todo3_good_summary_passes(self):
        self.assertEqual(self.check("B3"), env.SummaryCheck(1.0, [], [], 0.053, True))

    def test_todo3_dropped_identifier(self):
        self.assertEqual(
            self.check("B1"), env.SummaryCheck(0.0, ["TAB-40917"], [], 0.103, False)
        )

    def test_todo3_invented_identifier(self):
        self.assertEqual(
            self.check("B4"), env.SummaryCheck(1.0, [], ["SYNC-E215"], 0.06, False)
        )

    def test_todo3_edges(self):
        whole = mod.validate_summary(source("B1"), source("B1"))
        self.assertEqual((whole.ratio, whole.ok), (1.0, False))
        self.assertTrue(
            mod.validate_summary(source("B1"), source("B1"), max_ratio=1.0).ok
        )
        plain = mod.validate_summary("no codes appear in this text", "no codes")
        self.assertEqual((plain.coverage, plain.missing), (1.0, []))
        partial = mod.validate_summary("GW-3 then TAB-40917 at 17:00", "17:00 only")
        self.assertEqual(partial.missing, ["GW-3", "TAB-40917"])
        self.assertEqual(partial.coverage, 0.333)
        with self.assertRaises(ValueError):
            mod.validate_summary("  ", "anything")

    def test_todo3_fixture_statuses(self):
        fixture = os.path.join(HERE, "fixtures", "compacted_fixture.json")
        with open(fixture, encoding="utf-8") as handle:
            stored = json.load(handle)["blocks"]
        statuses = []
        for block_id, wanted in stored.items():
            block = env.block_turns(block_id)
            done = env.compact(block_id, block, FIXTURES, mod.validate_summary)
            statuses.append(done.status)
            self.assertEqual(done.text, wanted["text"], block_id)
            self.assertEqual(env.count_tokens(done.text), wanted["tokens"], block_id)
        self.assertEqual(
            statuses,
            ["patched", "patched", "accepted", "replaced", "patched", "accepted"],
        )

    def test_todo3_live_path(self):
        dropped = "Uploads fail with an error code."
        for second, status in (
            ("Uploads fail with SYNC-E214.", "regenerated"),
            (dropped, "patched"),
        ):
            llm = ScriptedLLM([dropped, second])
            done = env.compact(
                "B2",
                env.block_turns("B2"),
                env.LiveSummarizer(llm),
                mod.validate_summary,
            )
            self.assertEqual((done.status, done.calls), (status, 2))
            self.assertEqual(len(llm.prompts), 2)
            self.assertIn("Missing: SYNC-E214.", llm.prompts[1])
            self.assertIn("SYNC-E214", done.text)


class CappedLLM:
    """Passes calls to the live model, uncached, and refuses to exceed the cap."""

    def __init__(self, llm: Any, cap: int):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate(self, prompt: str) -> str:
        if self.calls >= self.cap:
            raise AssertionError(f"Layer 2 reached its cap of {self.cap} model calls")
        self.calls += 1
        return str(self.llm.generate(prompt, cache=False))


def looks_like_a_summary(reply, text):
    """Rejects a refusal or an off-topic reply, which would prove nothing."""
    shared = {w for w in tokenize(reply) if len(w) >= 4} & set(tokenize(text))
    return len(shared) >= 3


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 16 calls, no cache."""

    llm: Any = None
    summarizer: Any = None
    hierarchical: Any = None
    running: Any = None
    stored: dict = {}

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            return
        # these two raise on an unfinished TODO, before any model call
        cls.hierarchical = env.run_session("hierarchical", FIXTURES, mod).context
        cls.running = env.run_session("running", FIXTURES).context
        cls.llm = CappedLLM(llm, LIVE_CALL_CAP)
        cls.summarizer = env.LiveSummarizer(cls.llm)
        cls.stored = {}
        for number in range(1, 7):
            block_id = f"B{number}"
            cls.stored[block_id] = env.compact(
                block_id,
                env.block_turns(block_id),
                cls.summarizer,
                mod.validate_summary,
            )

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_compaction_guarantees_identifiers(self):
        short = 0
        for block_id, done in self.stored.items():
            text = source(block_id)
            first = self.summarizer.first[block_id]
            self.assertTrue(looks_like_a_summary(first, text), f"{block_id}: {first}")
            short += env.count_tokens(first) <= env.MAX_RATIO * env.count_tokens(text)
            terms = env.critical_terms(text)
            for term in terms:
                self.assertIn(term, done.text, f"{block_id} ({done.status})")
            extra = set(env.critical_terms(done.text)) - set(terms)
            self.assertEqual(extra, set(), f"{block_id} ({done.status})")
        self.assertGreaterEqual(short, 4, "first tries within the length limit")
        print("\nstored:", {key: done.status for key, done in self.stored.items()})

    def test_live_hierarchical_retains_exact_facts(self):
        before = self.llm.calls
        result = env.run_session("hierarchical", self.summarizer, mod)
        self.assertEqual(self.llm.calls, before, "the summaries should be reused")
        # validation alone would rescue a refusal, so require real summaries
        for block_id, first in self.summarizer.first.items():
            self.assertTrue(looks_like_a_summary(first, source(block_id)), first)
        kept = env.retention(result.text)["kept"]
        for fact in ("F1", "F2", "F3", "F4", "F6"):
            self.assertIn(fact, kept)
        self.assertGreaterEqual(len(kept), 6, kept)
        self.assertEqual(env.invented_ids(result.text), [])

    def test_live_handoff_names_original_code(self):
        def trial():
            line = env.handoff(self.llm, self.hierarchical)
            return "SYNC-E214" in line, line

        passes, runs, lines = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {lines}")
        print(f"\nrunning-summary handoff: {env.handoff(self.llm, self.running)}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
