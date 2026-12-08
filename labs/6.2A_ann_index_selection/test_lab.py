"""
Chapter 6.2A lab: self-check (offline, standard library only, no model).

    python3 test_lab.py

The four TestGuided tests pass before you change anything. Every other test is
named after the TODO it checks, so a FAIL or ERROR line tells you which TODO to
revisit. There is no Layer 2: this lab calls no model.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest
from statistics import fmean

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names say what each test checks, so the methods carry no docstrings.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit.testing import load_impl  # noqa: E402

import vectors_data as data  # noqa: E402
from hnsw_index import HNSWIndex  # noqa: E402
from report_tools import built_index  # noqa: E402

mod = load_impl()

NO_LAYER_2 = "No Layer 2 in this lab: every objective is verified offline."
METRICS = ("cosine", "dot", "l2")
TRUTH_0 = [180, 240, 1940, 620, 500, 980, 200, 1020, 1100, 1074]
TRUTH_1 = [1627, 1267, 907, 287, 307, 927, 1867, 1547, 603, 667]
TRUTH_49 = [1594, 863, 1063, 1763, 3, 403, 903, 1003, 343, 454]
EF10_IDS = [180, 240, 620, 500, 980, 200, 1020, 1500, 1574, 540]
TOY = [[1, 0], [0, 2], [3, 3], [-1, 0]]

# Measured on the lab's vectors: (graph bytes/vector, [(ef, recall, distances)]).
SWEEP = {
    4: (
        30.5,
        [
            (10, 0.516, 100.4),
            (20, 0.658, 142.2),
            (40, 0.822, 220.1),
            (80, 0.93, 363.4),
            (160, 0.982, 617.1),
        ],
    ),
    8: (
        52.7,
        [
            (10, 0.724, 160.7),
            (20, 0.854, 238.5),
            (40, 0.954, 374.2),
            (80, 0.992, 606.3),
            (160, 1.0, 966.8),
        ],
    ),
    16: (
        91.4,
        [
            (10, 0.868, 243.7),
            (20, 0.948, 371.0),
            (40, 0.996, 585.9),
            (80, 1.0, 911.8),
            (160, 1.0, 1334.5),
        ],
    ),
}


def row(m, ef, recall, dists, memory):
    """One sweep row in the format of TODO 3."""
    return {
        "M": m,
        "ef": ef,
        "recall": recall,
        "dists_per_query": dists,
        "graph_bytes_per_vector": memory,
    }


ROWS_REF = [
    row(m, ef, recall, dists, memory)
    for m, (memory, points) in SWEEP.items()
    for ef, recall, dists in points
]


class FakeIndex:
    """Answers from a table keyed by (first query value, ef), and counts calls."""

    def __init__(self, table, size=100, graph_bytes=5270):
        self.M = 8  # pylint: disable=invalid-name
        self.calls = 0
        self._table = table
        self._size = size
        self._graph_bytes = graph_bytes

    def __len__(self):
        return self._size

    def graph_bytes(self):
        """Total link memory."""
        return self._graph_bytes

    def search(self, query, k, ef):
        """(ids, distance count) from the table."""
        if k != 2:
            raise AssertionError(f"search was called with k={k}, expected 2")
        self.calls += 1
        ids, cost = self._table[(query[0], ef)]
        return list(ids), cost


TABLE = {
    (1.0, 2): ([1, 9], 10),
    (1.0, 4): ([1, 2], 20),
    (2.0, 2): ([5, 9], 30),
    (2.0, 4): ([3, 9], 40),
}


class TestGuided(unittest.TestCase):
    """The provided data and index. These pass from the start."""

    def test_corpus_is_seeded(self):
        docs, queries = data.make_corpus()
        self.assertEqual((len(docs), len(queries)), (2000, 50))
        self.assertEqual({len(v) for v in docs + queries}, {32})
        self.assertEqual(
            [round(x, 6) for x in docs[0][:3]], [2.851774, -2.103467, -0.106867]
        )
        self.assertEqual(
            [round(x, 6) for x in queries[0][:3]], [1.548577, 0.13002, -0.126106]
        )
        lengths = [data.norm(v) for v in docs]
        self.assertAlmostEqual(lengths[0], 7.541195, places=6)
        self.assertEqual(round(min(lengths), 4), 2.6358)
        self.assertEqual(round(fmean(lengths), 3), 8.053)
        self.assertEqual(round(max(lengths), 4), 16.2255)

    def test_truth_file_matches_rule(self):
        truth = data.load_truth()
        self.assertEqual(len(truth), 50)
        for ids in truth:
            self.assertEqual(len(set(ids)), 10)
            self.assertTrue(all(0 <= i < 2000 for i in ids))
        self.assertEqual((truth[0], truth[1], truth[49]), (TRUTH_0, TRUTH_1, TRUTH_49))

    def test_hnsw_small_build_is_deterministic(self):
        docs = data.normalized_corpus()[0][:300]
        first = HNSWIndex(M=8).build(docs)
        second = HNSWIndex(M=8).build(docs)
        self.assertEqual(first.links, second.links)
        self.assertEqual(
            (first.graph_bytes(), first.top_layer, first.entry, first.dist_count),
            (14788, 2, 52, 77842),
        )

    def test_hnsw_reference_point(self):
        index = built_index(8)[0]
        query = data.normalized_corpus()[1][0]
        self.assertEqual(index.layer_sizes(), [2000, 234, 34, 2, 2])
        self.assertEqual(index.search(query, 10, 10), (EF10_IDS, 153))
        self.assertEqual(index.search(query, 10, 40), (TRUTH_0, 360))
        with self.assertRaises(ValueError):
            index.search(query, k=10, ef=5)


class TestTodo1ExactSearch(unittest.TestCase):
    """TODO 1: exact_search."""

    def test_todo1_three_metrics_on_toy_vectors(self):
        self.assertEqual(mod.exact_search(TOY, [1, 1], 4), [2, 0, 1, 3])
        self.assertEqual(mod.exact_search(TOY, [1, 1], 4, "cosine"), [2, 0, 1, 3])
        self.assertEqual(mod.exact_search(TOY, [1, 1], 4, "dot"), [2, 1, 0, 3])
        self.assertEqual(mod.exact_search(TOY, [1, 1], 4, "l2"), [0, 1, 3, 2])

    def test_todo1_ties_and_zero_vectors(self):
        tied = [[1, 1], [1, 1], [2, 0]]
        self.assertEqual(mod.exact_search(tied, [1, 1], 2, "dot"), [0, 1])
        with_zero = [[-1, 0], [0, 0], [1, 0]]  # the zero vector scores 0.0
        self.assertEqual(mod.exact_search(with_zero, [1, 0], 3), [2, 1, 0])
        self.assertEqual(mod.exact_search(with_zero, [0, 0], 3), [0, 1, 2])

    def test_todo1_normalized_metrics_agree(self):
        docs, queries = data.normalized_corpus()
        for number, (query, truth) in enumerate(zip(queries, data.load_truth())):
            cosine = mod.exact_search(docs, query, 10, "cosine")
            self.assertEqual(cosine, truth, f"query {number}: cosine order")
            for metric in ("dot", "l2"):
                other = mod.exact_search(docs, query, 10, metric)
                self.assertEqual(set(other), set(truth), f"query {number}: {metric}")

    def test_todo1_raw_vectors_dot_favors_long_ones(self):
        docs, queries = data.make_corpus()
        lengths = [data.norm(v) for v in docs]
        overlap, dot_lengths = [], []
        for query in queries:
            cosine = mod.exact_search(docs, query, 10, "cosine")
            by_dot = mod.exact_search(docs, query, 10, "dot")
            overlap.append(len(set(cosine) & set(by_dot)) / 10)
            dot_lengths.append(fmean(lengths[i] for i in by_dot))
        self.assertAlmostEqual(fmean(overlap), 0.376, delta=0.0005)
        self.assertAlmostEqual(fmean(dot_lengths), 12.413, delta=0.001)

    def test_todo1_errors_and_large_k(self):
        self.assertEqual(mod.exact_search(TOY, [1, 1], 99, "dot"), [2, 1, 0, 3])
        for bad in (
            (TOY, [1, 1], 2, "manhattan"),
            (TOY, [1, 1], 0, "cosine"),
            (TOY, [1, 1, 1], 2, "cosine"),
        ):
            with self.subTest(arguments=bad[1:]), self.assertRaises(ValueError):
                mod.exact_search(*bad)


class TestTodo2Recall(unittest.TestCase):
    """TODO 2: recall_at_k."""

    def test_todo2_query_zero_at_ef10(self):
        self.assertAlmostEqual(mod.recall_at_k(EF10_IDS, TRUTH_0, 10), 0.7)
        self.assertAlmostEqual(mod.recall_at_k(TRUTH_0[::-1], TRUTH_0, 10), 1.0)
        self.assertAlmostEqual(mod.recall_at_k([9, 8, 1, 2], [1, 2, 3, 4], 2), 0.0)

    def test_todo2_short_lists_and_duplicates(self):
        self.assertAlmostEqual(mod.recall_at_k([1, 2], [1, 2, 3, 4], 4), 0.5)
        self.assertAlmostEqual(mod.recall_at_k([1, 1, 2, 2], [1, 2, 3, 4], 4), 0.5)
        self.assertAlmostEqual(mod.recall_at_k([], [1, 2], 2), 0.0)

    def test_todo2_errors(self):
        with self.assertRaises(ValueError):
            mod.recall_at_k([1], [1], 0)
        with self.assertRaises(ValueError):
            mod.recall_at_k([1, 2, 3], [1, 2], 3)


class TestTodo3Sweep(unittest.TestCase):
    """TODO 3: sweep."""

    QUERIES = [[1.0], [2.0]]
    TRUTH = [[1, 2], [3, 4]]

    def test_todo3_rows_in_ef_order(self):
        index = FakeIndex(TABLE)
        rows = mod.sweep(index, self.QUERIES, self.TRUTH, 2, [4, 2])
        self.assertEqual(
            rows, [row(8, 4, 0.75, 30.0, 52.7), row(8, 2, 0.25, 20.0, 52.7)]
        )
        self.assertEqual(index.calls, 4)

    def test_todo3_rounds_the_means(self):
        table = {
            (1.0, 2): ([1, 2], 10),
            (2.0, 2): ([3, 4], 10),
            (3.0, 2): ([9, 8], 11),
        }
        index = FakeIndex(table, size=3, graph_bytes=100)
        truth = [[1, 2], [3, 4], [5, 6]]
        rows = mod.sweep(index, [[1.0], [2.0], [3.0]], truth, 2, [2])
        self.assertEqual(rows, [row(8, 2, 0.667, 10.3, 33.3)])

    def test_todo3_rejects_small_ef_before_searching(self):
        index = FakeIndex(TABLE)
        with self.assertRaises(ValueError):
            mod.sweep(index, self.QUERIES, self.TRUTH, 2, [4, 1])
        self.assertEqual(index.calls, 0)

    def test_todo3_rejects_mismatch_and_empty(self):
        index = FakeIndex(TABLE)
        with self.assertRaises(ValueError):
            mod.sweep(index, self.QUERIES, self.TRUTH[:1], 2, [2])
        with self.assertRaises(ValueError):
            mod.sweep(index, [], [], 2, [2])
        self.assertEqual(index.calls, 0)


class TestTodo4PlanIndex(unittest.TestCase):
    """TODO 4: plan_index, on the measured sweep."""

    def assert_flat(self, plan, n_vectors, reason):
        """The whole flat-search answer."""
        self.assertIn(reason, plan["reason"])
        self.assertEqual(
            {key: value for key, value in plan.items() if key != "reason"},
            {
                "index": "flat",
                "M": None,
                "ef": {},
                "weighted_dists_per_query": float(n_vectors),
                "graph_bytes_per_vector": 0.0,
            },
        )

    def test_todo4_reference_plan(self):
        for rows, cap in ((ROWS_REF, None), (ROWS_REF[::-1], 52.7)):
            plan = mod.plan_index(rows, data.QUERY_CLASSES, 2000, cap)
            self.assertTrue(plan.pop("reason"))
            self.assertEqual(
                plan,
                {
                    "index": "hnsw",
                    "M": 8,
                    "ef": {"autocomplete": 20, "standard": 40, "compliance": 80},
                    "weighted_dists_per_query": 304.4,
                    "graph_bytes_per_vector": 52.7,
                },
            )

    def test_todo4_stricter_target_and_ties(self):
        strict = dict(data.QUERY_CLASSES, compliance={"target": 1.0, "share": 0.05})
        plan = mod.plan_index(ROWS_REF, strict, 2000)
        self.assertEqual((plan["M"], plan["ef"]["compliance"]), (8, 160))
        self.assertEqual(plan["weighted_dists_per_query"], 322.4)
        one = {"all": {"target": 0.9, "share": 1.0}}
        same_cost_ef = [row(8, 20, 0.95, 100.0, 50.0), row(8, 10, 0.95, 100.0, 50.0)]
        self.assertEqual(mod.plan_index(same_cost_ef, one, 2000)["ef"], {"all": 10})
        less_memory = [row(8, 10, 0.95, 100.0, 50.0), row(16, 10, 0.95, 100.0, 40.0)]
        self.assertEqual(mod.plan_index(less_memory, one, 2000)["M"], 16)
        smaller_m = [row(16, 10, 0.95, 100.0, 50.0), row(8, 10, 0.95, 100.0, 50.0)]
        self.assertEqual(mod.plan_index(smaller_m, one, 2000)["M"], 8)

    def test_todo4_no_feasible_m_means_flat(self):
        capped = mod.plan_index(ROWS_REF, data.QUERY_CLASSES, 2000, 40.0)
        self.assert_flat(capped, 2000, "no feasible M")
        only_m4 = [r for r in ROWS_REF if r["M"] == 4]
        plan = mod.plan_index(only_m4, data.QUERY_CLASSES, 2000)
        self.assert_flat(plan, 2000, "no feasible M")

    def test_todo4_small_collection_means_flat(self):
        plan = mod.plan_index(ROWS_REF, data.QUERY_CLASSES, 300)
        self.assert_flat(plan, 300, "flat is cheaper")
        bigger = mod.plan_index(ROWS_REF, data.QUERY_CLASSES, 305)
        self.assertEqual(bigger["index"], "hnsw")
        one = {"all": {"target": 0.9, "share": 1.0}}
        break_even = mod.plan_index([row(8, 10, 0.95, 100.0, 50.0)], one, 100)
        self.assert_flat(break_even, 100, "flat is cheaper")

    def test_todo4_rejects_bad_classes(self):
        short = {"a": {"target": 0.9, "share": 0.9}}
        with self.assertRaises(ValueError):
            mod.plan_index(ROWS_REF, short, 2000)
        for target in (0, 1.2):
            classes = {"a": {"target": target, "share": 1.0}}
            with self.subTest(target=target), self.assertRaises(ValueError):
                mod.plan_index(ROWS_REF, classes, 2000)


if __name__ == "__main__":
    if "--live" in sys.argv:
        print(NO_LAYER_2, flush=True)
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
