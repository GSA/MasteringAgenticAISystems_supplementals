"""
Chapter 4.6 Lab: self-check.

Layer 1 (offline, always):        python3 test_lab.py
Layer 2 (optional, real model):   python3 test_lab.py --live
                                  (in Colab: %run test_lab.py --live)

Layer 1 has 16 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. Layer 2 is one optional test
that asks a model to word the decision (at most 3 calls); without --live, or
without any model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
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

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

import ledger_data as data  # noqa: E402

mod = load_impl()

LEDGER_SHA256 = "6069d548f7f1f0d9b211aace585d170c05ec8687d02a74b4e9a70b2642c5d3f1"
IDS = [f"E{n:02d}" for n in range(1, 23)]
HELPDESK = data.MODELS["helpdesk-8b"]
WINNERS = ["E03", "E07", "E18"]


def budget_of(record):
    """The learner's memory budget for a record on the GPU it was run on."""
    return mod.memory_budget(
        data.MODELS[record["model"]], record, data.GPUS[record["gpu"]]
    )


def run(scenario, **changes):
    """The learner's recommendation for one workload, optionally changed."""
    need = dataclasses.replace(data.SCENARIOS[scenario], **changes)
    return mod.recommend(mod.load_ledger(), need)


class TestGuided(unittest.TestCase):
    """The provided data and functions. These pass from the start."""

    def test_ledger_integrity(self):
        records = mod.load_ledger()
        self.assertEqual([r["id"] for r in records], IDS)
        dump = json.dumps(records, indent=1, sort_keys=True).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(dump).hexdigest(),
            LEDGER_SHA256,
            "data/ledger.json was changed; restore it before trusting any result",
        )

    def test_weights_gb_matches_chapter_examples(self):
        self.assertEqual(mod.weights_gb(7, "fp32"), 28.0)
        self.assertEqual(mod.weights_gb(70, "fp32"), 280.0)
        self.assertEqual(mod.weights_gb(70, "fp16", tp=4), 35.0)
        with self.assertRaises(ValueError):
            mod.weights_gb(7, "fp12")

    def test_deploy_blockers_dev_to_prod(self):
        blockers = mod.deploy_blockers(mod.rec("E04"), "ampere-80")
        self.assertEqual(
            blockers,
            [
                "built for sm89, cannot run on sm80; rebuild on the target GPU",
                "fp8 needs sm89+; target is sm80",
            ],
        )
        self.assertEqual(mod.deploy_blockers(mod.rec("E09"), "ampere-80"), [])
        self.assertEqual(len(mod.deploy_blockers(mod.rec("E10"), "ada-48")), 1)

    def test_show_ledger_prints_all_rows(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mod.show_ledger(mod.load_ledger())
        rows = [line for line in out.getvalue().splitlines() if line.startswith("E")]
        self.assertEqual([line.split()[0] for line in rows], IDS)
        self.assertIn("SYNTHETIC", out.getvalue())


class TestTodo1MemoryBudget(unittest.TestCase):
    """TODO 1: kv_bytes_per_token and memory_budget."""

    def test_todo1_kv_bytes_gqa(self):
        self.assertEqual(mod.kv_bytes_per_token(HELPDESK, "fp16"), 131072)
        self.assertEqual(mod.kv_bytes_per_token(HELPDESK, "fp8"), 65536)
        self.assertEqual(mod.kv_bytes_per_token(HELPDESK, "fp16", tp=2), 65536)

    def test_todo1_chapter_kv_claim(self):
        per_request = mod.kv_bytes_per_token(data.CLAIM_7B_MHA, "fp16") * 2048
        self.assertEqual(per_request, 1_073_741_824)
        self.assertLess(per_request, 2 * data.GB)

    def test_todo1_e01_budget(self):
        budget = budget_of(mod.rec("E01"))
        self.assertEqual(budget.weights_gb_per_gpu, 16.0)
        self.assertAlmostEqual(budget.kv_pool_gb, 26.1, delta=0.01)
        self.assertEqual(budget.kv_bytes_per_token, 131072)
        self.assertEqual(budget.max_seqs_at_max_len, 48)
        self.assertEqual(budget.concurrency, 64)
        self.assertEqual(budget.verdict, "fits")

    def test_todo1_contiguous_reserves_max_len(self):
        whole = mod.rec("E02")
        self.assertEqual(budget_of(whole).concurrency, 24)
        self.assertEqual(budget_of(mod.rec("E01")).concurrency, 64)
        # A configuration the ledger never ran: E02 with paging switched on.
        self.assertEqual(budget_of(dict(whole, paged_kv=True)).concurrency, 64)

    def test_todo1_reproduces_every_ledger_verdict(self):
        records = mod.load_ledger()
        budgets = {r["id"]: budget_of(r) for r in records}
        verdicts = {"ok": "fits", "unsupported_precision": "fits"}
        for record in records:
            budget = budgets[record["id"]]
            with self.subTest(record=record["id"]):
                status = record["status"]
                self.assertEqual(budget.verdict, verdicts.get(status, status))
                if status != "ok":
                    continue
                self.assertEqual(budget.concurrency, record["concurrency"])
                self.assertEqual(
                    budget.max_seqs_at_max_len, record["max_seqs_at_max_len"]
                )
                self.assertAlmostEqual(
                    budget.kv_pool_gb, record["kv_pool_gb"], delta=0.01
                )
        self.assertEqual(budgets["E14"].kv_pool_gb, 0)
        self.assertEqual(budgets["E14"].concurrency, 0)

    def test_todo1_bad_tp_raises(self):
        with self.assertRaises(ValueError):
            mod.kv_bytes_per_token(HELPDESK, "fp16", tp=3)
        with self.assertRaises(ValueError):
            budget_of(dict(mod.rec("E01"), tp=3))
        with self.assertRaises(ValueError):
            mod.kv_bytes_per_token(HELPDESK, "fp12")


class TestTodo2Recommend(unittest.TestCase):
    """TODO 2: recommend."""

    def assert_only(self, reasons, kind):
        self.assertTrue(reasons, f"expected a {kind} reason")
        for reason in reasons:
            self.assertTrue(reason.startswith(kind + ":"), reason)

    def test_todo2_interactive_picks_e03(self):
        result = run("interactive_helpdesk")
        self.assertEqual(result.best, "E03")
        self.assertEqual(result.ranked, ["E03"])
        self.assert_only(result.rejections["E04"], "latency")
        # A value equal to a limit passes: E03 has p95 16.9 ms and drop 0.6 pp.
        exact = run("interactive_helpdesk", max_p95_itl_ms=16.9, max_acc_drop_pp=0.6)
        self.assertEqual(exact.best, "E03")

    def test_todo2_batch_picks_e07_not_e08(self):
        result = run("overnight_batch")
        self.assertEqual(result.best, "E07")
        self.assertEqual(result.ranked, ["E07", "E04", "E01"])
        self.assert_only(result.rejections["E08"], "accuracy")

    def test_todo2_policy_picks_e18(self):
        result = run("policy_review")
        self.assertEqual(result.best, "E18")
        self.assertEqual(result.ranked, ["E18", "E16"])
        self.assertEqual(result.rejections["E14"], ["memory: oom"])
        self.assertEqual(result.rejections["E19"], ["memory: kv_insufficient"])
        # Ranked per GPU: E17 (1 GPU) beats E16 (4 GPUs) despite less in total.
        relaxed = run("policy_review", min_concurrency=30)
        self.assertEqual(relaxed.ranked, ["E18", "E17", "E16"])

    def test_todo2_portability_rejects_other_arch(self):
        result = run("interactive_helpdesk")
        for record_id in IDS[8:13]:  # E09 to E13
            self.assert_only(result.rejections[record_id], "blocked")
        # A blocked record gets no other reason, even one that also ran out of memory.
        moved = run("policy_review", gpu="ampere-80")
        self.assert_only(moved.rejections["E14"], "blocked")

    def test_todo2_every_candidate_accounted(self):
        records = mod.load_ledger()
        results = {name: run(name) for name in data.SCENARIOS}
        for name, result in results.items():
            model = data.SCENARIOS[name].model
            expected = {r["id"] for r in records if r["model"] == model}
            with self.subTest(scenario=name):
                self.assertEqual(set(result.ranked) | set(result.rejections), expected)
                self.assertFalse(set(result.ranked) & set(result.rejections))
                self.assertTrue(all(result.rejections.values()))

    def test_todo2_no_survivor_returns_none(self):
        result = run("interactive_helpdesk", max_p95_itl_ms=5.0)
        self.assertIsNone(result.best)
        self.assertEqual(result.ranked, [])


class TestLive(unittest.TestCase):
    """Layer 2 (optional): a real model words the decision. At most 3 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=6)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend (optional)")

    def test_live_memo_names_winners(self):
        # Your recommender must be right before any model call is spent.
        self.assertEqual([run(name).best for name in data.SCENARIOS], WINNERS)
        table = mod.compare()

        def trial():
            memo = mod.draft_memo(self.llm, table)
            return mod.memo_names(memo, WINNERS), memo[:200]

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
