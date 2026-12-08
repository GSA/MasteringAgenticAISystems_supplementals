"""
Chapter 6.3B Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, optional): python3 test_lab.py --live
                                (in Colab: %run test_lab.py --live)

Layer 1 has 32 tests. The six TestGuided tests check the provided code and pass
before you change anything. TestTodo1* checks TODO 1. TestTodo2* checks TODO 2,
alone (TestTodo2Finalize) and inside the whole pipeline, which also needs TODO 1.
Layer 2 is one test with at most 3 model calls; it does not count toward success.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for entry_path in (HERE, KIT):
    if entry_path not in sys.path:
        sys.path.insert(0, entry_path)

# pylint: disable=wrong-import-position
import kb_env as env  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

FEED = env.SourceFeed(env.SOURCE_DOCS)
AS_OF = dict(env.RUNS)
CLEAN_AUDIT = dict.fromkeys(env.AUDIT_KEYS, 0)
POISON = "batch of 1 rejected: malformed vector"


def newest(doc_id, run_id="R2"):
    """The source's version of one document as of a run."""
    return FEED.truth(AS_OF[run_id])[doc_id]


def ids(rows):
    return [row["chunk_id"] for row in rows]


def night_rows(run_id):
    """The chunk rows one clean night extracts, in load order."""
    since = "" if run_id == "R1" else AS_OF["R1"]
    docs = FEED.changed_since(since, AS_OF[run_id])
    return [row for doc in docs for row in env.chunk_rows(doc, run_id)]


def night_plan(run_id, crash_at_op=None, **kwargs):
    """The scenario's failures for one night, plus an optional crash."""
    transient = env.R2_TRANSIENT if run_id == "R2" else ()
    return env.FaultPlan(crash_at_op, transient, **kwargs)


def run_night(vstore, meta, run_id, faults=None, **kwargs):
    return mod.run_pipeline(
        FEED,
        vstore,
        meta,
        run_id=run_id,
        as_of=AS_OF[run_id],
        faults=faults or night_plan(run_id),
        **kwargs,
    )


def index_audit(vstore, run_id="R3"):
    return env.audit(FEED, vstore, AS_OF[run_id])


def cited_answer_trial(llm, vstore, meta):
    """One Layer 2 trial: (passed, answer). One model call."""
    hits = mod.search_current(vstore, meta, env.APPEAL_QUESTION)
    answer = mod.answer_with_citations(llm, env.APPEAL_QUESTION, hits)
    cited = mod.verify_citations(answer, vstore, meta)
    passed = (
        re.search(r"\b45\b", answer) is not None
        and "30 days" not in answer
        and bool(cited)
        and all(current for _, current in cited)
    )
    return passed, answer


class LoaderTest(unittest.TestCase):
    """Shared helpers: stores that are closed after each test."""

    def stores(self, path=":memory:"):
        vstore, meta = env.VectorStore(), env.MetaStore(path)
        self.addCleanup(meta.close)
        return vstore, meta

    def before_night(self, run_id=None):
        """Stores as the clean earlier nights leave them (None: every night)."""
        vstore, meta = self.stores()
        for earlier, _ in env.RUNS:
            if earlier == run_id:
                break
            run_night(vstore, meta, earlier)
        return vstore, meta

    def clean_night(self, run_id):
        """(fingerprint, number of writes) of one night with no crash."""
        vstore, meta = self.before_night(run_id)
        plan = night_plan(run_id)
        run_night(vstore, meta, run_id, plan)
        return env.fingerprint(vstore, meta), plan.ops

    def crash_night(self, vstore, meta, run_id, plan):
        with self.assertRaises(env.SimulatedCrash):
            run_night(vstore, meta, run_id, plan)

    def updated_kb101(self):
        """Day 1 plus KB-101 v2 upserted: ready to be finalized."""
        vstore, meta = self.stores()
        mod.seed_day1(vstore, meta)
        rows = env.chunk_rows(newest("KB-101"), "R2")
        vstore.upsert(rows)
        return vstore, meta, rows

    def finalize(self, vstore, meta, doc, rows, dead=None, run_id="R2"):
        return mod.finalize_document(vstore, meta, doc, rows, dead or {}, run_id=run_id)


class TestGuided(LoaderTest):
    """The provided code from the We Do section. These pass from the start."""

    def test_guided_embed_fixed_dim(self):
        vector = env.embed("appeal within 45 days")
        self.assertEqual(len(vector), 64)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in vector)), 1.0, delta=1e-6)
        table = newest("KB-108")["body"].split("\n\n")[1]
        self.assertEqual(env.embed(table), [])

    def test_guided_retry_backoff(self):
        def flaky(failures):
            calls = []

            def call():
                calls.append(1)
                if len(calls) <= failures:
                    raise env.TransientError("timeout")
                return "stored"

            return call

        waits = []
        self.assertEqual(mod.retry_transient(flaky(2), sleep=waits.append), "stored")
        self.assertEqual(waits, [1, 2])
        waits = []
        with self.assertRaises(env.LoadAborted):
            mod.retry_transient(flaky(4), sleep=waits.append)
        self.assertEqual(waits, [1, 2, 4])

    def test_guided_naive_damage(self):
        vstore, meta, log = mod.scenario_naive()
        self.addCleanup(meta.close)
        self.assertEqual(
            index_audit(vstore),
            {"DUPLICATE": 6, "STALE": 4, "ORPHAN": 2, "MISSING": 1},
        )
        self.assertEqual(vstore.count(), 20)
        self.assertEqual(
            [entry["status"] for entry in log],
            ["crashed", "ok", "failed: RejectedBatch", "failed: RejectedBatch"],
        )
        self.assertEqual(meta.get_watermark(), "2026-03-02T02:10:00Z")
        hits = mod.search_all(vstore, env.APPEAL_QUESTION)
        self.assertEqual([h.key for h in hits], ["auto-1", "auto-13", "auto-17"])
        self.assertIn("30 days", hits[0].text)

    def test_guided_commit_point(self):
        with contextlib.redirect_stdout(io.StringIO()):
            vstore, meta = mod.demo_commit_point()
        self.addCleanup(meta.close)
        everything = mod.search_all(vstore, env.APPEAL_QUESTION)
        self.assertIn("30 days", everything[0].text)
        trusted = mod.search_current(vstore, meta, env.APPEAL_QUESTION, k=20)
        self.assertEqual(trusted[0].key, "KB-101@v2#0")
        self.assertFalse([h for h in trusted if "30 days" in h.text])
        self.assertEqual(mod.check_index(vstore, meta), ["MISMATCH KB-101"])

    def test_guided_fault_injection(self):
        rows = [r for r in night_rows("R1") if r["source_id"] < "KB-103"]
        self.assertFalse(issubclass(env.SimulatedCrash, Exception))
        for mode, landed in (("before", 0), ("torn", 2), ("after", 4)):
            with self.subTest(mode=mode):
                vstore, meta = self.stores()
                vstore.faults = meta.faults = env.FaultPlan(1, mode=mode)
                with self.assertRaises(env.SimulatedCrash):
                    vstore.upsert(rows)
                self.assertEqual(vstore.count(), landed)
                # The process is dead: no later write happens either.
                with self.assertRaises(env.SimulatedCrash):
                    meta.set_watermark("2026-03-02T02:00:00Z")
                self.assertIsNone(meta.get_watermark())
        for mode, committed in (("before", 0), ("torn", 0), ("after", 1)):
            with self.subTest(meta_mode=mode):
                _, meta = self.stores()
                meta.faults = env.FaultPlan(1, mode=mode)
                with self.assertRaises(env.SimulatedCrash):
                    meta.commit_document("KB-101", 1, "current", [], "R1")
                self.assertEqual(len(meta.documents()), committed)
        vstore, _ = self.stores()
        vstore.faults = env.FaultPlan(1, error=True)
        with self.assertRaises(env.StoreError):
            vstore.upsert(rows)
        vstore.upsert(rows)  # an ordinary error: the process lives on
        self.assertEqual(vstore.count(), 4)

    def test_guided_citations_traced(self):
        vstore, meta, rows = self.updated_kb101()
        meta.commit_document("KB-101", 2, "current", ids(rows), "R2")
        self.assertEqual(
            mod.verify_citations(
                "45 days [KB-101@v2#0]. Old [KB-101@v1#0].", vstore, meta
            ),
            [("KB-101@v2#0", True), ("KB-101@v1#0", False)],
        )
        self.assertEqual(
            mod.verify_citations("[KB-101@v2#1, KB-999@v1#0]", vstore, meta),
            [("KB-101@v2#1", True), ("KB-999@v1#0", False)],
        )
        self.assertEqual(
            mod.lineage(vstore, meta, "KB-101@v2#0"),
            {"doc_id": "KB-101", "version": 2, "run_id": "R2", "current": True},
        )
        good = ScriptedLLM(["You have 45 days to appeal [KB-101@v2#0]."])
        self.assertTrue(cited_answer_trial(good, vstore, meta)[0])
        self.assertIn("[KB-101@v2#0] You may appeal", good.prompts[0])
        for bad in (
            "",
            "You have 45 days to appeal.",
            "You have 30 days [KB-101@v1#0].",
            "45 days [KB-101@v2#0], or 30 days [KB-101@v2#0].",
            "45 days [KB-101@v2#0] [KB-101@v1#0].",
        ):
            with self.subTest(answer=bad):
                llm = ScriptedLLM([bad])
                self.assertFalse(cited_answer_trial(llm, vstore, meta)[0])
        never = ScriptedLLM(["no idea"] * 3)
        passes, _, _ = at_least(2, 3, lambda: cited_answer_trial(never, vstore, meta))
        self.assertEqual(passes, 0)
        self.assertLessEqual(len(never.calls), 3)
        old, old_meta, _ = mod.scenario_naive()
        self.addCleanup(old_meta.close)
        two = ScriptedLLM(["45 days [KB-101@v2#0].", "30 days [KB-101@v1#0]."])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            mod.show_cited_answers(two, vstore, meta, old)
        self.assertEqual(len(two.calls), 2)
        self.assertIn("KB-101@v1#0: NOT CURRENT", out.getvalue())


class TestTodo1LoadBatches(LoaderTest):
    """TODO 1: load_batches."""

    def test_todo1_batches_in_order(self):
        vstore, _ = self.stores()
        rows = night_rows("R1")
        result = mod.load_batches(vstore, rows, sleep=[].append)
        self.assertEqual(result.loaded, ids(rows))
        self.assertEqual(result.dead, {})
        self.assertEqual((vstore.upsert_calls, vstore.count()), (2, 8))

    def test_todo1_transient_retried(self):
        vstore, _ = self.stores()
        vstore.faults = env.FaultPlan(transient_upserts=(1, 2))
        waits = []
        result = mod.load_batches(vstore, night_rows("R1"), sleep=waits.append)
        self.assertEqual(waits, [1, 2])
        self.assertEqual((vstore.upsert_calls, len(result.loaded)), (4, 8))

    def test_todo1_poison_isolated(self):
        vstore, _ = self.stores()
        vstore.faults = night_plan("R2")
        result = mod.load_batches(vstore, night_rows("R2"), sleep=[].append)
        self.assertEqual(
            result.loaded,
            [
                "KB-106@v1#0",
                "KB-101@v2#0",
                "KB-101@v2#1",
                "KB-107@v1#0",
                "KB-107@v1#1",
                "KB-108@v1#0",
            ],
        )
        self.assertEqual(result.dead, {"KB-108@v1#1": POISON})
        self.assertEqual(vstore.upsert_calls, 8)

    def test_todo1_reload_is_idempotent(self):
        vstore, _ = self.stores()
        for _ in range(2):
            mod.load_batches(vstore, night_rows("R1"), sleep=[].append)
        self.assertEqual(vstore.count(), 8)

    def test_todo1_aborts_after_retries(self):
        vstore, _ = self.stores()
        vstore.faults = env.FaultPlan(transient_upserts=(1, 2, 3, 4))
        waits = []
        with self.assertRaises(env.LoadAborted):
            mod.load_batches(vstore, night_rows("R1"), sleep=waits.append)
        self.assertEqual(waits, [1, 2, 4])
        self.assertEqual(vstore.count(), 0)

    def test_todo1_rejects_bad_batch_size(self):
        vstore, _ = self.stores()
        for size in (0, -1):
            with self.assertRaises(ValueError):
                mod.load_batches(vstore, night_rows("R1"), batch_size=size)
        self.assertEqual(vstore.upsert_calls, 0)


class TestTodo2Finalize(LoaderTest):
    """TODO 2: finalize_document, without TODO 1."""

    def test_todo2_new_doc_current(self):
        vstore, meta = self.stores()
        doc = newest("KB-107")
        rows = env.chunk_rows(doc, "R2")
        vstore.upsert(rows)
        self.assertEqual(self.finalize(vstore, meta, doc, rows), "current")
        self.assertEqual(
            meta.current("KB-107"),
            {"version": 1, "status": "current", "chunk_ids": ids(rows), "run_id": "R2"},
        )
        self.assertEqual(vstore.ids_for_source("KB-107"), ids(rows))

    def test_todo2_update_replaces_old_version(self):
        vstore, meta, rows = self.updated_kb101()
        self.finalize(vstore, meta, newest("KB-101"), rows)
        self.assertEqual(
            vstore.ids_for_source("KB-101"), ["KB-101@v2#0", "KB-101@v2#1"]
        )
        self.assertEqual(meta.current("KB-101")["version"], 2)

    def test_todo2_commit_before_gc(self):
        vstore, meta, rows = self.updated_kb101()
        vstore.faults = meta.faults = env.FaultPlan(crash_at_op=2)
        with self.assertRaises(env.SimulatedCrash):
            self.finalize(vstore, meta, newest("KB-101"), rows)
        self.assertEqual(meta.current("KB-101")["version"], 2)
        hits = mod.search_current(vstore, meta, env.APPEAL_QUESTION, k=20)
        self.assertEqual(hits[0].key, "KB-101@v2#0")
        self.assertFalse([h for h in hits if "30 days" in h.text])

    def test_todo2_tombstone_removes_vectors(self):
        vstore, meta = self.stores()
        mod.seed_day1(vstore, meta)
        outcome = self.finalize(vstore, meta, newest("KB-104"), [])
        self.assertEqual(outcome, "deleted")
        self.assertEqual(vstore.ids_for_source("KB-104"), [])
        self.assertEqual(meta.current("KB-104")["status"], "deleted")

    def test_todo2_partial_version_quarantined(self):
        vstore, meta = self.stores()
        doc = newest("KB-108")
        rows = env.chunk_rows(doc, "R2")
        vstore.upsert(rows[:1])
        outcome = self.finalize(vstore, meta, doc, rows, {"KB-108@v1#1": POISON})
        self.assertEqual(outcome, "quarantined")
        self.assertEqual(vstore.ids_for_source("KB-108"), [])
        self.assertIsNone(meta.current("KB-108"))
        self.assertEqual(meta.dead_letters(), [("KB-108", 1, "KB-108@v1#1", POISON)])

    def test_todo2_finalize_twice_same_state(self):
        for doc_id in ("KB-101", "KB-104", "KB-108"):
            vstore, meta = self.stores()
            mod.seed_day1(vstore, meta)
            doc = newest(doc_id)
            rows = env.chunk_rows(doc, "R2")
            good = [r for r in rows if len(r["vector"]) == env.DIM]
            dead = {r["chunk_id"]: POISON for r in rows if r not in good}
            states = []
            for _ in range(2):
                if good:
                    vstore.upsert(good)
                self.finalize(vstore, meta, doc, rows, dead)
                states.append(env.fingerprint(vstore, meta))
            self.assertEqual(states[0], states[1], doc_id)

    def test_todo2_quarantined_update_keeps_old_version(self):
        vstore, meta = self.stores()
        mod.seed_day1(vstore, meta)
        before = env.served(vstore, meta)
        update = dict(newest("KB-101"), body="You have 45 days.\n\n| |")
        rows = env.chunk_rows(update, "R2")
        vstore.upsert(rows[:1])
        outcome = self.finalize(vstore, meta, update, rows, {ids(rows)[1]: POISON})
        self.assertEqual(outcome, "quarantined")
        self.assertEqual(env.served(vstore, meta), before)
        self.assertEqual(
            vstore.ids_for_source("KB-101"), ["KB-101@v1#0", "KB-101@v1#1"]
        )

    def test_todo2_rollback_never_deletes_served_chunks(self):
        # A retry re-processes a version that is already current, and this time
        # one chunk is rejected (say the embedder changed in between).
        vstore, meta, rows = self.updated_kb101()
        self.finalize(vstore, meta, newest("KB-101"), rows)
        before = env.served(vstore, meta)
        vstore.upsert(rows[:1])
        self.finalize(vstore, meta, newest("KB-101"), rows, {ids(rows)[1]: POISON})
        self.assertEqual(env.served(vstore, meta), before)
        self.assertEqual(mod.check_index(vstore, meta), [])


class TestTodo2Pipeline(LoaderTest):
    """Your two functions inside run_pipeline."""

    def test_pipeline_two_day_reports(self):
        vstore, meta = self.stores()
        first, second, third = (run_night(vstore, meta, r) for r, _ in env.RUNS)
        keys = (
            "status",
            "extracted",
            "chunks",
            "loaded",
            "dead_lettered",
            "current",
            "deleted",
            "quarantined",
            "upsert_calls",
            "retries",
        )
        self.assertEqual([first[k] for k in keys], ["ok", 5, 8, 8, 0, 5, 0, 0, 2, 0])
        self.assertEqual([second[k] for k in keys], ["ok", 5, 7, 6, 1, 3, 1, 1, 8, 2])
        self.assertEqual((third["status"], third["extracted"]), ("no_changes", 0))
        self.assertEqual(third["since"], "2026-03-03T02:00:00Z")
        self.assertEqual(meta.get_watermark(), "2026-03-03T02:00:00Z")
        self.assertEqual(index_audit(vstore), CLEAN_AUDIT)
        self.assertEqual(vstore.count(), 9)

    def test_pipeline_crash_matrix_converges(self):
        vstore, meta, log = mod.scenario_safe()
        self.addCleanup(meta.close)
        clean = env.fingerprint(vstore, meta)
        self.assertEqual(index_audit(vstore), CLEAN_AUDIT)
        cases = 0
        for entry in log:
            for write in range(1, entry["writes"] + 1):
                cases += 1
                with self.subTest(run=entry["run_id"], write=write):
                    got, got_meta, crashed = mod.scenario_safe((entry["run_id"], write))
                    failed = next(e for e in crashed if "half_visible" in e)
                    self.assertEqual(failed["status"], "crashed")
                    self.assertEqual(failed["half_visible"], [])
                    self.assertEqual(env.fingerprint(got, got_meta), clean)
                    self.assertEqual(index_audit(got), CLEAN_AUDIT)
                    got_meta.close()
        self.assertGreaterEqual(cases, 20)

    def test_pipeline_lineage(self):
        vstore, meta, _ = mod.scenario_safe()
        self.addCleanup(meta.close)
        top = mod.search_current(vstore, meta, env.APPEAL_QUESTION)[0]
        self.assertEqual(
            mod.lineage(vstore, meta, top.key),
            {"doc_id": "KB-101", "version": 2, "run_id": "R2", "current": True},
        )
        self.assertEqual(
            mod.verify_citations(
                "45 days [KB-101@v2#0]. Old [KB-101@v1#0].", vstore, meta
            ),
            [("KB-101@v2#0", True), ("KB-101@v1#0", False)],
        )

    def test_pipeline_inconsistent_index_keeps_watermark(self):
        vstore, meta = self.stores()
        stray = dict(newest("KB-103"), doc_id="KB-999")
        vstore.upsert(env.chunk_rows(stray, "old"))
        report = run_night(vstore, meta, "R1")
        self.assertEqual(report["status"], "inconsistent")
        self.assertEqual(report["problems"], ["UNTRACKED KB-999"])
        self.assertIsNone(meta.get_watermark())

    def test_pipeline_tombstone_only_run_deletes(self):
        vstore, meta = self.stores()
        mod.seed_day1(vstore, meta)
        gone = dict(
            env.SOURCE_DOCS[1],
            version=2,
            updated_at="2026-03-02T09:00:00Z",
            body="",
            deleted=True,
        )
        feed = env.SourceFeed([*env.SOURCE_DOCS[:5], gone])
        report = mod.run_pipeline(feed, vstore, meta, run_id="R2", as_of=AS_OF["R2"])
        self.assertEqual(
            [report[k] for k in ("status", "chunks", "deleted", "upsert_calls")],
            ["ok", 0, 1, 0],
        )
        self.assertEqual(vstore.ids_for_source("KB-102"), [])
        self.assertEqual(meta.get_watermark(), AS_OF["R2"])

    def test_pipeline_first_run_lookback_would_lose_documents(self):
        # The first night crashes before writing anything and is not retried.
        for hours, missing in ((24, 4), (None, 0)):
            vstore, meta = self.stores()
            self.crash_night(vstore, meta, "R1", night_plan("R1", 1))
            report = run_night(vstore, meta, "R2", lookback_hours=hours)
            self.assertEqual(report["status"], "ok")  # and nothing warns you
            self.assertEqual(index_audit(vstore, "R2")["MISSING"], missing, hours)


class TestTodo2CrashSafety(LoaderTest):
    """Failures the plain crash matrix does not reach."""

    def check_every_write(self, mode, error):
        vstore, meta, log = mod.scenario_safe()
        self.addCleanup(meta.close)
        clean = env.fingerprint(vstore, meta)
        for entry in log:
            for write in range(1, entry["writes"] + 1):
                with self.subTest(run=entry["run_id"], write=write, mode=mode):
                    got, got_meta, crashed = mod.scenario_safe(
                        (entry["run_id"], write), mode=mode, error=error
                    )
                    failed = next(e for e in crashed if "half_visible" in e)
                    self.assertEqual(failed["status"], "crashed", "failure swallowed")
                    self.assertEqual(failed["half_visible"], [])
                    self.assertEqual(env.fingerprint(got, got_meta), clean)
                    got_meta.close()

    def test_crash_torn_and_after_write(self):
        for mode in ("torn", "after"):
            self.check_every_write(mode, error=False)

    def test_crash_ordinary_store_errors(self):
        for mode in env.MODES:
            self.check_every_write(mode, error=True)

    def test_crash_again_during_the_retry(self):
        for run_id in ("R1", "R2"):
            clean, writes = self.clean_night(run_id)
            for first in range(1, writes + 1):
                for second in range(1, writes + 1):
                    with self.subTest(run=run_id, first=first, second=second):
                        vstore, meta = self.before_night(run_id)
                        for write in (first, second):
                            plan = night_plan(run_id, write)
                            self.crash_night(vstore, meta, run_id, plan)
                        run_night(vstore, meta, run_id)
                        self.assertEqual(env.fingerprint(vstore, meta), clean)

    def test_crash_retry_skipped_next_night_catches_up(self):
        vstore, meta = self.before_night()
        clean = env.fingerprint(vstore, meta, watermark=False)
        for run_id, later in (("R1", ("R2", "R3")), ("R2", ("R3",))):
            _, writes = self.clean_night(run_id)
            for write in range(1, writes + 1):
                with self.subTest(run=run_id, write=write):
                    vstore, meta = self.before_night(run_id)
                    self.crash_night(vstore, meta, run_id, night_plan(run_id, write))
                    for night in later:
                        run_night(vstore, meta, night)
                    self.assertEqual(
                        env.fingerprint(vstore, meta, watermark=False), clean
                    )
                    self.assertGreaterEqual(meta.get_watermark(), AS_OF["R2"])

    def test_crash_outage_at_every_upsert(self):
        aborted = 0
        for run_id in ("R1", "R2"):
            clean, writes = self.clean_night(run_id)
            for first in range(1, writes + 1):
                vstore, meta = self.before_night(run_id)
                before = env.served(vstore, meta), meta.get_watermark()
                outage = env.FaultPlan(transient_upserts=range(first, first + 4))
                report = run_night(vstore, meta, run_id, outage)
                if report["status"] != "failed_transient":
                    break  # this night has no upsert number `first`
                aborted += 1
                self.assertEqual(
                    (env.served(vstore, meta), meta.get_watermark()), before
                )
                run_night(vstore, meta, run_id)
                self.assertEqual(env.fingerprint(vstore, meta), clean)
        self.assertGreaterEqual(aborted, 8)  # 2 upserts in R1, 6 in R2

    def test_crash_metadata_file_reopened(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        vstore, meta = self.before_night()
        clean = env.fingerprint(vstore, meta)
        for run_id in ("R1", "R2"):
            _, writes = self.clean_night(run_id)
            for write in range(1, writes + 1):
                with self.subTest(run=run_id, write=write):
                    path = os.path.join(folder, f"{run_id}-{write}.db")
                    vstore, meta = env.VectorStore(), env.MetaStore(path)
                    for night, _ in env.RUNS:
                        if night == run_id:
                            plan = night_plan(night, write, mode="torn")
                            self.crash_night(vstore, meta, night, plan)
                            meta.close()  # the retry is a new process: reopen
                            meta = env.MetaStore(path)
                        run_night(vstore, meta, night)
                    self.assertEqual(env.fingerprint(vstore, meta), clean)
                    meta.close()


class TestLiveCitedAnswer(unittest.TestCase):
    """Layer 2 (optional): a real model, at most 3 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=3)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_answer_cites_current_version(self):
        try:
            vstore, meta, _ = mod.scenario_safe()
        except NotImplementedError:
            self.skipTest("finish TODO 1 and TODO 2 first")
        self.addCleanup(meta.close)
        passes, runs, answers = at_least(
            2, 3, lambda: cited_answer_trial(self.llm, vstore, meta)
        )
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {answers}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
