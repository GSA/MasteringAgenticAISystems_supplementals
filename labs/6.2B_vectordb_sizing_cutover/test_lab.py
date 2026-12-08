"""
Chapter 6.2B Lab: self-check.

Run `python3 test_lab.py`. It is offline, deterministic, and calls no model.

There are 21 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. This lab has no Layer 2: `--live` prints a note and
runs the same tests. A 22nd test, TestLive, only records that and is always
skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check, and "TODO n" names the learner's worklist.
# pylint: disable=missing-function-docstring,fixme

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,wrong-import-order,import-error
import kb_env  # noqa: E402
import vstore  # noqa: E402
from labkit.testing import load_impl  # noqa: E402

mod = load_impl()

# Recorded from the seeded data in kb_env.py.
BASELINE_RECALL = 0.8550  # kb_v1 after the edits, queried with its own model
PATCHED_RECALL = 0.0575  # kb_v1, 400 chunks, queried with embed-v1-patched
RECALL_NO_DUAL = 0.9525  # kb_v2 after a backfill without dual writes
RECALL_DUAL = 0.9550  # kb_v2 after a backfill with dual writes
P95_MS = 45.1  # synthetic load test

MEMORY_3_NODES = (
    "MEMORY: 37.99 GiB per node during dual-run > 28.80 GiB (90% of 32.00 GiB)"
)
NEW = {"d400", "d401", "d402", "d403", "d404", "d405"}
RETRACTED = {"d010", "d050", "d123"}
LIVE_NOTE = "No Layer 2: this lab makes no model calls; Layer 1 is the Self-Check."

TOY = (
    ("qA", "a b", ["a", "x", "b", "y"]),
    ("qB", "c d e f g", ["c", "x", "y", "d"]),
    (
        "qC",
        " ".join(f"r{i:02d}" for i in range(12)),
        ["r00", "r01", "r02", "r03", "r04", "x1", "x2", "x3", "x4", "x5", "r05"],
    ),
)


def golden(qid, relevant):
    return mod.GoldenQuery(qid, (), frozenset(relevant.split()))


def returns(results):
    """A search function that always answers with the same list."""
    return lambda qid, latent, k: list(results)


def gate_inputs(**changes):
    """Inputs that pass every check; keyword arguments override candidate values."""
    baseline = {"collection": "kb_v1", "recall": 0.855}
    candidate = {
        "collection": "kb_v2",
        "collection_model": "embed-v2",
        "query_model": "embed-v2",
        "recall": 0.955,
        "missing_ids": [],
        "extra_ids": [],
        "p95_ms": 45.1,
    }
    candidate.update(changes)
    capacity = {"dual_run_node_bytes": 800, "node_limit_bytes": 1000}
    return baseline, candidate, capacity


def codes(result):
    return [reason.split(":")[0] for reason in result.reasons]


def migrated(dual_write):
    """A fresh baseline store after a rehearsal into kb_v2."""
    store = mod.build_baseline()
    done = vstore.run_migration(
        store, "kb", "kb_v2", "embed-v2", kb_env.EVENTS, dual_write
    )
    return store, done


def recall_through(store, target):
    search = vstore.Retriever(store, target, kb_env.MODELS).search
    return mod.golden_recall(search, kb_env.golden_set(store.ids("kb")))


class TestGuided(unittest.TestCase):
    """We Do: provided code. These pass before you write anything."""

    def test_idempotent_create_and_conflict(self):
        store = mod.build_baseline()
        first = store.create_collection("kb_v1", 24, "embed-v1")
        self.assertIs(store.create_collection("kb_v1", 24, "embed-v1"), first)
        self.assertEqual(store.count("kb"), 400)
        for dims, model in (
            (32, "embed-v2"),
            (32, "embed-v1"),
            (24, "embed-v1-patched"),
        ):
            with self.assertRaises(vstore.SchemaConflict):
                store.create_collection("kb_v1", dims, model)

    def test_wrong_model_loud_or_silent(self):
        store = mod.build_baseline()
        topic, latent = kb_env.QUERIES["q01"]

        def hits(retriever):
            found = retriever.search("q01", latent, 10)
            self.assertEqual(len(found), 10)
            return sum(kb_env.TOPIC[doc_id] == topic for doc_id in found)

        loud = vstore.FixedRetriever(store, "kb", kb_env.MODELS["embed-v2"])
        with self.assertRaisesRegex(
            vstore.DimensionMismatch, "kb_v1 expects 24 dims, got 32"
        ):
            loud.search("q01", latent, 10)
        patched = kb_env.MODELS["embed-v1-patched"]
        self.assertLessEqual(hits(vstore.FixedRetriever(store, "kb", patched)), 2)
        self.assertGreaterEqual(hits(vstore.Retriever(store, "kb", kb_env.MODELS)), 8)
        with self.assertRaises(vstore.UnknownModel):
            vstore.Retriever(store, "kb", {}).search("q01", latent, 10)

    def test_migration_parity(self):
        _, without = migrated(dual_write=False)
        self.assertEqual(set(without["missing_ids"]), NEW)
        self.assertEqual(set(without["extra_ids"]), RETRACTED)
        self.assertEqual((without["source_count"], without["target_count"]), (402, 399))
        _, with_dual = migrated(dual_write=True)
        self.assertEqual((with_dual["missing_ids"], with_dual["extra_ids"]), ([], []))
        self.assertEqual(
            (with_dual["source_count"], with_dual["target_count"]), (402, 402)
        )

    def test_alias_swap_rollback(self):
        store = mod.build_baseline()
        store.create_collection("kb_v2", 32, "embed-v2")
        with self.assertRaises(vstore.InUse):
            store.drop_collection("kb_v1")
        self.assertEqual(store.set_alias("kb", "kb_v2"), "kb_v1")
        self.assertEqual(store.resolve("kb"), "kb_v2")
        for name in ("kb_v2", "kb"):
            with self.assertRaises(vstore.InUse):
                store.drop_collection(name)
        self.assertEqual(store.set_alias("kb", "kb_v1"), "kb_v2")
        self.assertEqual(store.count("kb"), 400)
        store.drop_collection("kb_v2")


class TestTodo1EstimateMemory(unittest.TestCase):
    """TODO 1: estimate_memory."""

    def test_todo1_vendor_example(self):
        got = mod.estimate_memory(1_000_000, 384, 64)
        self.assertEqual(
            got,
            {
                "vector_bytes": 1_536_000_000,
                "graph_bytes": 640_000_000,
                "total_bytes": 2_176_000_000,
                "per_node_bytes": 2_176_000_000,
            },
        )

    def test_todo1_chapter_case(self):
        got = mod.estimate_memory(10_000_000, 768, 16)
        self.assertEqual(got["per_node_bytes"], 32_320_000_000)
        self.assertIsInstance(got["per_node_bytes"], int)

    def test_todo1_replicas_and_nodes(self):
        got = mod.estimate_memory(8_000_000, 1024, 24, replication_factor=2, nodes=3)
        self.assertEqual(got["total_bytes"], 69_376_000_000)
        self.assertEqual(got["per_node_bytes"], 23_125_333_334)
        self.assertEqual(mod.capacity_for(3)["dual_run_node_bytes"], 40_789_333_334)
        self.assertEqual(mod.capacity_for(4)["dual_run_node_bytes"], 30_592_000_000)

    def test_todo1_invalid_inputs_raise(self):
        for args, kwargs in (
            ((-1, 768, 16), {}),
            ((10, 0, 16), {}),
            ((10, 768, 0), {}),
            ((10, 768, 16), {"bytes_per_dim": 0}),
            ((10, 768, 16), {"bytes_per_connection": -1}),
            ((10, 768, 16), {"replication_factor": 0}),
            ((10, 768, 16), {"nodes": 0}),
            ((10, 768, 16), {"replication_factor": 3, "nodes": 2}),
        ):
            with self.assertRaises(ValueError, msg=f"{args} {kwargs}"):
                mod.estimate_memory(*args, **kwargs)

    def test_todo1_zero_vectors(self):
        got = mod.estimate_memory(0, 768, 16, replication_factor=2, nodes=3)
        self.assertEqual(set(got.values()), {0})
        self.assertEqual(len(got), 4)


class TestTodo2GoldenRecall(unittest.TestCase):
    """TODO 2: golden_recall."""

    def test_todo2_toy_set(self):
        answers = {qid: results for qid, _, results in TOY}
        queries = [golden(qid, relevant) for qid, relevant, _ in TOY]
        got = mod.golden_recall(lambda qid, latent, k: answers[qid], queries)
        self.assertEqual(got, 0.6333)

    def test_todo2_duplicates_count_once(self):
        got = mod.golden_recall(returns(["a", "a", "a"]), [golden("q", "a b")])
        self.assertEqual(got, 0.5)

    def test_todo2_only_top_k_counts(self):
        query = [golden("q", "a b c")]
        search = returns(["x", "y", "a", "b", "c"])
        self.assertEqual(mod.golden_recall(search, query, k=2), 0.0)
        self.assertEqual(mod.golden_recall(search, query, k=3), 0.3333)
        self.assertEqual(mod.golden_recall(search, query, k=5), 1.0)

    def test_todo2_errors(self):
        with self.assertRaises(ValueError):
            mod.golden_recall(returns([]), [])
        with self.assertRaises(ValueError):
            mod.golden_recall(returns([]), [golden("q", "a")], k=0)
        with self.assertRaisesRegex(ValueError, "q07"):
            mod.golden_recall(returns([]), [golden("q07", "")])

    def test_todo2_baseline_and_silent_change(self):
        store, _ = migrated(dual_write=True)
        self.assertEqual(recall_through(store, "kb"), BASELINE_RECALL)
        store = mod.build_baseline()
        patched = vstore.FixedRetriever(store, "kb", kb_env.MODELS["embed-v1-patched"])
        got = mod.golden_recall(patched.search, kb_env.golden_set(store.ids("kb")))
        self.assertLessEqual(got, 0.15)
        self.assertEqual(got, PATCHED_RECALL)


class TestTodo3CutoverGate(unittest.TestCase):
    """TODO 3: cutover_gate."""

    def test_todo3_clean_candidate_swaps(self):
        result = mod.cutover_gate(*gate_inputs())
        self.assertIsInstance(result, mod.GateResult)
        self.assertEqual((result.decision, result.reasons), ("SWAP", []))

    def test_todo3_each_failure_has_its_code(self):
        for code, changes in (
            ("MODEL_MISMATCH", {"query_model": "embed-v1"}),
            ("MISSING_IDS", {"missing_ids": ["d400"]}),
            ("EXTRA_IDS", {"extra_ids": {"d010"}}),
            ("RECALL_DROP", {"recall": 0.81}),
            ("P95_MS", {"p95_ms": 240.0}),
        ):
            result = mod.cutover_gate(*gate_inputs(**changes))
            self.assertEqual((result.decision, codes(result)), ("HOLD", [code]))
        baseline, candidate, capacity = gate_inputs()
        capacity["dual_run_node_bytes"] = 950
        result = mod.cutover_gate(baseline, candidate, capacity)
        self.assertEqual((result.decision, codes(result)), ("HOLD", ["MEMORY"]))

    def test_todo3_all_six_in_order(self):
        baseline, candidate, capacity = gate_inputs(
            query_model="embed-v1",
            missing_ids=["d400"],
            extra_ids=["d010"],
            recall=0.81,
            p95_ms=240,
        )
        capacity["dual_run_node_bytes"] = 950
        result = mod.cutover_gate(baseline, candidate, capacity)
        self.assertEqual(
            codes(result),
            [
                "MODEL_MISMATCH",
                "MISSING_IDS",
                "EXTRA_IDS",
                "RECALL_DROP",
                "P95_MS",
                "MEMORY",
            ],
        )
        self.assertEqual(
            result.reasons[0],
            "MODEL_MISMATCH: kb_v2 holds embed-v2 vectors but queries use embed-v1",
        )
        self.assertEqual(
            result.reasons[3], "RECALL_DROP: 0.8550 -> 0.8100 (drop 0.0450 > 0.02)"
        )
        self.assertEqual(result.reasons[4], "P95_MS: 240.0 > 200.0")

    def test_todo3_boundaries_pass(self):
        # Exactly at each limit: recall down 0.02, p95 200 ms, memory 90%.
        baseline, candidate, capacity = gate_inputs(recall=0.835, p95_ms=200.0)
        capacity["dual_run_node_bytes"] = 900
        self.assertEqual(mod.cutover_gate(baseline, candidate, capacity).reasons, [])
        # One step past each limit.
        baseline, candidate, capacity = gate_inputs(recall=0.8349, p95_ms=200.1)
        capacity["dual_run_node_bytes"] = 901
        self.assertEqual(
            codes(mod.cutover_gate(baseline, candidate, capacity)),
            ["RECALL_DROP", "P95_MS", "MEMORY"],
        )
        # The limits are parameters.
        result = mod.cutover_gate(
            *gate_inputs(recall=0.81, p95_ms=240.0),
            max_recall_drop=0.05,
            max_p95_ms=250.0,
            max_mem_ratio=0.75,
        )
        self.assertEqual(codes(result), ["MEMORY"])

    def test_todo3_parity_reasons(self):
        baseline, candidate, capacity = gate_inputs(
            missing_ids=sorted(NEW, reverse=True), extra_ids=set(RETRACTED)
        )
        self.assertEqual(
            mod.cutover_gate(baseline, candidate, capacity).reasons,
            [
                "MISSING_IDS: 6 (d400, d401, d402, ...)",
                "EXTRA_IDS: 3 (d010, d050, d123)",
            ],
        )

    def test_todo3_missing_or_unreadable_never_passes(self):
        for position, section in enumerate(("baseline", "candidate", "capacity")):
            for key in gate_inputs()[position]:
                inputs = gate_inputs()
                del inputs[position][key]
                note = f"{section}['{key}'] is missing"
                with self.assertRaisesRegex(ValueError, key, msg=note):
                    mod.cutover_gate(*inputs)
        nan = float("nan")
        for position, key, value in (
            (0, "recall", None),
            (0, "recall", nan),
            (1, "recall", "0.99"),
            (1, "recall", 1.2),
            (1, "p95_ms", nan),
            (1, "p95_ms", None),
            (1, "p95_ms", 0),
            (1, "missing_ids", None),
            (1, "extra_ids", ""),
            (1, "query_model", None),
            (2, "dual_run_node_bytes", nan),
            (2, "node_limit_bytes", float("inf")),
        ):
            inputs = gate_inputs()
            inputs[position][key] = value
            with self.assertRaisesRegex(ValueError, key, msg=f"{key} = {value!r}"):
                mod.cutover_gate(*inputs)
        for limits in (
            {"max_mem_ratio": 0},
            {"max_mem_ratio": 1.1},
            {"max_mem_ratio": nan},
            {"max_recall_drop": nan},
            {"max_p95_ms": nan},
        ):
            with self.assertRaises(ValueError, msg=f"{limits}"):
                mod.cutover_gate(*gate_inputs(), **limits)

    def test_todo3_scenarios_abc(self):
        expected = {
            "A": (
                "HOLD",
                RECALL_NO_DUAL,
                [
                    "MISSING_IDS: 6 (d400, d401, d402, ...)",
                    "EXTRA_IDS: 3 (d010, d050, d123)",
                    MEMORY_3_NODES,
                ],
            ),
            "B": ("HOLD", RECALL_DUAL, [MEMORY_3_NODES]),
            "C": ("SWAP", RECALL_DUAL, []),
        }
        for name, (decision, recall, reasons) in expected.items():
            scenario = mod.SCENARIOS[name]
            store, _ = migrated(scenario["dual_write"])
            today = recall_through(store, "kb")
            self.assertEqual(today, BASELINE_RECALL)
            candidate = mod.candidate_metrics(store, "kb", scenario)
            self.assertEqual(
                (candidate["recall"], candidate["p95_ms"]), (recall, P95_MS), name
            )
            result = mod.cutover_gate(
                {"collection": "kb_v1", "recall": today},
                candidate,
                mod.capacity_for(scenario["nodes"]),
            )
            self.assertEqual(
                (result.decision, result.reasons), (decision, reasons), name
            )
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            mod.cutover_report()
        for line in (
            "alias kb: kb_v1 -> kb_v2",
            f"recall through the alias after the swap: {RECALL_DUAL:.4f}",
            "rollback rehearsed: alias kb -> kb_v1",
        ):
            self.assertIn(line, printed.getvalue())
        self.assertEqual(printed.getvalue().count("SWAP"), 1)


class TestLive(unittest.TestCase):
    """This lab has no Layer 2."""

    def test_live_not_applicable(self):
        self.skipTest(LIVE_NOTE)


if __name__ == "__main__":
    if "--live" in sys.argv:
        print(LIVE_NOTE, flush=True)
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
