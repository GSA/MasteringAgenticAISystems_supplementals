"""
Chapter 1.5A Lab: self-check.

Layer 1 (offline, always):      python3 test_lab.py
Layer 2 (optional, real model): python3 test_lab.py --live
                                (in Colab: %run test_lab.py --live)

Layer 1 has 21 tests. The three TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks, so a FAIL or ERROR
line tells you which TODO to revisit. Layer 2 is one optional test that uses a
real model (2 calls; it can never make more than 4). Without --live, or without
any model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any, List

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for entry in (HERE, KIT):
    if entry not in sys.path:
        sys.path.insert(0, entry)

# pylint: disable=wrong-import-position
from labkit.testing import live_llm, load_impl  # noqa: E402

# isort: split
import permit_env as env  # noqa: E402

mod = load_impl()

LIVE_CALL_CAP = 4
P101_FIELDS = {
    "applicant": "Bayview Bakery LLC",
    "parcel_id": "PCL-2041",
    "est_cost": 18500,
}


def fake_clock():
    """A clock that returns 1000, 1001, 1002, ..."""
    return itertools.count(1000).__next__


def p101_extracted() -> dict:
    """P-101 as it looks after extraction."""
    state = env.new_state("P-101")
    state.update(
        stage="VALIDATING",
        text=env.DOCS["P-101"],
        line_count=5,
        permit_type="building",
        fields=dict(P101_FIELDS),
    )
    return state


def node_returning(event: str, update: dict) -> dict:
    """A node table whose INGESTING node gives a fixed answer."""
    return {"INGESTING": lambda state: (event, update)}


class TempDirTestCase(unittest.TestCase):
    """Gives each test its own empty folder for checkpoints."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.folder)

    def path(self, doc_id: str) -> str:
        return os.path.join(self.folder, f"{doc_id}.json")

    def saved(self, doc_id: str) -> dict:
        with open(self.path(doc_id), encoding="utf-8") as handle:
            return json.load(handle)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_guided_transition_table_paths(self):
        paths = env.list_paths(env.TRANSITIONS)
        self.assertEqual(len(env.TRANSITIONS), 9)
        self.assertEqual(len(paths), 5)
        for path in paths:
            self.assertEqual(path[0], "INGESTING")
            self.assertIn(path[-1], env.TERMINAL)
            if "STORING" in path:
                self.assertEqual(path[path.index("STORING") - 1], "VALIDATING")

    def test_guided_restart_duplicates(self):
        result = mod.run_batch(mod, "restart", show=False)
        self.assertEqual(result["classify"], 7)
        self.assertEqual(result["nodes"], 30)
        self.assertEqual(result["records"], 4)
        self.assertEqual(result["copies"], {"P-104": 2})
        self.assertEqual(result["outcomes"], env.EXPECTED_OUTCOMES)
        self.assertFalse(result["pass"])

    def test_guided_records_ack_lost(self):
        records = env.RecordsService(ack_lost_once={"P-104"})
        record = {"doc_id": "P-104", "permit_type": "building", "fields": {}}
        with self.assertRaises(env.TransientError):
            records.put(record, idempotency_key="k1")
        self.assertEqual(len(records.rows), 1)  # saved before the timeout
        self.assertEqual(records.put(record, idempotency_key="k1"), "R-001")
        self.assertEqual(len(records.rows), 1)


class TestTodo1ApplyUpdate(unittest.TestCase):
    """TODO 1: apply_update."""

    def apply(self, state: dict, update: dict) -> dict:
        return mod.apply_update(state, update, env.PERMIT_SCHEMA)

    def test_todo1_replaces_and_returns_new(self):
        state = env.new_state("P-101")
        before = copy.deepcopy(state)
        result = self.apply(state, {"text": "abc", "line_count": 1})
        self.assertEqual((result["text"], result["line_count"]), ("abc", 1))
        self.assertEqual(result["doc_id"], "P-101")
        self.assertEqual(state, before)
        self.assertIsNot(result, state)
        unchanged = self.apply(state, {})
        self.assertEqual(unchanged, state)
        self.assertIsNot(unchanged, state)

    def test_todo1_deep_independence(self):
        state = env.new_state("P-101")
        update = {"fields": {"tags": ["new"]}}
        result = self.apply(state, update)
        result["errors"].append("changed later")
        self.assertEqual(state["errors"], [], "result shares a list with state")
        result["fields"]["tags"].append("result")
        self.assertEqual(update["fields"]["tags"], ["new"])
        update["fields"]["tags"].append("update")
        self.assertEqual(result["fields"]["tags"], ["new", "result"])

    def test_todo1_unknown_field(self):
        state = env.new_state("P-101")
        with self.assertRaisesRegex(env.SchemaError, "'permit_tpye'"):
            self.apply(state, {"permit_tpye": "building"})
        self.assertNotIn("permit_tpye", state)

    def test_todo1_wrong_type(self):
        with self.assertRaises(env.SchemaError) as caught:
            self.apply(env.new_state("P-101"), {"line_count": "5"})
        for word in ("line_count", "int", "str"):
            self.assertIn(word, str(caught.exception))

    def test_todo1_bool_is_not_int(self):
        with self.assertRaises(env.SchemaError):
            self.apply(env.new_state("P-101"), {"line_count": True})


class TestTodo2Step(unittest.TestCase):
    """TODO 2: step."""

    def setUp(self):
        self.state = env.new_state("P-101")
        self.before = copy.deepcopy(self.state)
        self.log: List[dict] = []

    def step(self, nodes: dict, state: Any = None) -> dict:
        return mod.step(
            self.state if state is None else state,
            nodes,
            env.TRANSITIONS,
            env.PERMIT_SCHEMA,
            self.log,
            fake_clock(),
        )

    def assert_nothing_happened(self):
        self.assertEqual(self.state, self.before)
        self.assertEqual(self.log, [])

    def test_todo2_transition_and_log(self):
        nodes, _ = env.make_nodes(env.RecordsService())
        result = self.step(nodes)
        self.assertEqual(result["stage"], "CLASSIFYING")
        self.assertEqual(result["line_count"], 5)
        self.assertEqual(self.state, self.before)
        self.assertEqual(
            self.log,
            [
                {
                    "seq": 1,
                    "from": "INGESTING",
                    "event": "file_ready",
                    "to": "CLASSIFYING",
                    "changed": ["line_count", "text"],
                    "ts": 1000,
                }
            ],
        )

    def test_todo2_invalid_event(self):
        with self.assertRaisesRegex(
            env.InvalidTransition, "no transition from INGESTING on 'stored'"
        ):
            self.step(node_returning("stored", {}))
        self.assert_nothing_happened()
        with self.assertRaises(env.SchemaError):  # a bad update logs nothing either
            self.step(node_returning("file_ready", {"colour": "red"}))
        self.assert_nothing_happened()

    def test_todo2_node_cannot_set_stage(self):
        with self.assertRaisesRegex(env.InvalidTransition, "may not set stage"):
            self.step(node_returning("file_ready", {"stage": "DONE"}))
        self.assert_nothing_happened()

    def test_todo2_node_error_leaves_state(self):
        def vandal(state):
            state["errors"].append("half-done")
            state["stage"] = "DONE"
            raise env.TransientError("boom")

        with self.assertRaisesRegex(env.TransientError, "boom"):
            self.step({"INGESTING": vandal})
        self.assert_nothing_happened()

    def test_todo2_terminal_stage_rejected(self):
        nodes, counts = env.make_nodes(env.RecordsService())
        for stage in sorted(env.TERMINAL):
            with self.assertRaises(env.InvalidTransition):
                self.step(nodes, state=dict(self.state, stage=stage))
        self.assertEqual(sum(counts.values()), 0)
        self.assertEqual(self.log, [])


class TestTodo3Run(TempDirTestCase):
    """TODO 3: run."""

    def run_doc(self, doc_id: str, nodes: dict) -> Any:
        return mod.run(doc_id, nodes, self.path(doc_id), clock=fake_clock())

    def test_todo3_clean_run(self):
        nodes, _ = env.make_nodes(env.RecordsService())
        result = self.run_doc("P-101", nodes)
        self.assertEqual((result.status, result.resumed), ("done", False))
        self.assertEqual(len(result.log), 5)
        self.assertEqual(self.saved("P-101")["state"]["stage"], "DONE")
        self.assertEqual(self.saved("P-101")["log"], result.log)
        self.assertEqual(os.listdir(self.folder), ["P-101.json"])

    def test_todo3_manual_review_paths(self):
        nodes, _ = env.make_nodes(env.RecordsService())
        for doc_id, transitions in (("P-103", 4), ("P-105", 2)):
            result = self.run_doc(doc_id, nodes)
            self.assertEqual(result.status, "manual_review", doc_id)
            self.assertEqual(len(result.log), transitions, doc_id)

    def test_todo3_resume_after_ack_lost(self):
        records = env.RecordsService(ack_lost_once={"P-104"})
        nodes, counts = env.make_nodes(records)
        first = self.run_doc("P-104", nodes)
        self.assertEqual((first.status, first.resumed), ("failed", False))
        self.assertIn("ack lost", first.error)
        self.assertEqual(first.state["stage"], "STORING")
        self.assertEqual(self.saved("P-104")["state"]["stage"], "STORING")
        self.assertEqual(len(self.saved("P-104")["log"]), 4)
        second = self.run_doc("P-104", nodes)
        self.assertEqual((second.status, second.resumed), ("done", True))
        self.assertEqual(counts["CLASSIFYING"], 1)
        self.assertEqual(counts["STORING"], 2)
        self.assertEqual(second.log[-1]["seq"], 5)

    def test_todo3_finished_rerun_is_noop(self):
        nodes, counts = env.make_nodes(env.RecordsService())
        self.run_doc("P-101", nodes)
        counts.clear()
        again = self.run_doc("P-101", nodes)
        self.assertEqual((again.status, again.resumed), ("done", True))
        self.assertEqual(sum(counts.values()), 0)
        self.assertEqual(len(again.log), 5)
        with self.assertRaises(ValueError):  # this checkpoint belongs to P-101
            mod.run("P-102", nodes, self.path("P-101"))

    def test_todo3_non_transient_propagates(self):
        def broken(state):
            raise ValueError("a bug, not a timeout")

        nodes, _ = env.make_nodes(env.RecordsService())
        nodes["CLASSIFYING"] = broken
        with self.assertRaisesRegex(ValueError, "a bug"):
            self.run_doc("P-101", nodes)
        self.assertEqual(self.saved("P-101")["state"]["stage"], "CLASSIFYING")


class TestTodo4IdempotencyKey(unittest.TestCase):
    """TODO 4: idempotency_key."""

    def test_todo4_exact_value(self):
        self.assertEqual(
            mod.idempotency_key(p101_extracted()), "permit:P-101:3d845fc8f203"
        )

    def test_todo4_stability(self):
        state = p101_extracted()
        key = mod.idempotency_key(state)
        later = dict(state, stage="STORING", record_id="R-009", errors=["x"])
        self.assertEqual(mod.idempotency_key(later), key)
        reordered = dict(reversed(list(P101_FIELDS.items())))
        self.assertEqual(mod.idempotency_key(dict(state, fields=reordered)), key)
        costlier = dict(P101_FIELDS, est_cost=18501)
        self.assertNotEqual(mod.idempotency_key(dict(state, fields=costlier)), key)
        self.assertNotEqual(mod.idempotency_key(dict(state, doc_id="P-999")), key)

    def test_todo4_no_duplicates_end_to_end(self):
        keyed = mod.run_batch(mod, "resume_key", show=False)
        self.assertEqual((keyed["records"], keyed["duplicates"]), (3, 0))
        self.assertTrue(keyed["pass"])
        unkeyed = mod.run_batch(mod, "resume_no_key", show=False)
        self.assertEqual(unkeyed["duplicates"], 1)


class CappedLLM:
    """Passes calls to the real model and refuses any call past the cap."""

    def __init__(self, llm: Any, cap: int):
        self.llm, self.cap = llm, cap
        self.calls = 0
        self.replies: List[str] = []

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls >= self.cap:
            raise AssertionError(f"live call cap of {self.cap} reached")
        self.calls += 1
        self.replies.append(self.llm.generate(prompt, **kwargs))
        return self.replies[-1]


class TestLiveOptional(TempDirTestCase):
    """Layer 2, optional: resume keeps the label a real model gave."""

    llm: Any = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        super().setUp()

    def test_live_resume_reuses_model_label(self):
        model = CappedLLM(self.llm, LIVE_CALL_CAP)
        records = env.RecordsService(ack_lost_once={"P-101", "P-104"})
        nodes, _ = env.make_nodes(records, classifier=mod.llm_classifier(model))
        for doc_id in ("P-101", "P-104"):
            calls_before = model.calls
            first = mod.run(doc_id, nodes, self.path(doc_id))
            label = self.saved(doc_id)["state"]["permit_type"]
            second = mod.run(doc_id, nodes, self.path(doc_id))
            self.assertEqual(model.calls - calls_before, 1, f"{doc_id}: model calls")
            self.assertIn(label, ("building", "vendor", "unknown"))
            self.assertEqual(second.state["permit_type"], label)
            # Only a building label leads to the filing whose reply is lost.
            self.assertEqual(
                (first.status, second.status, second.resumed),
                ("failed", "done", True),
                f"{doc_id}: the model replied {model.replies[-1]!r}",
            )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
