"""
Chapter 7.6 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. Layer 2 is one optional test
that calls a real model (at most 9 calls); without --live, or without any model
backend, it is reported as skipped.

The tests carry their own copy of the A100 80GB placement rules (SPEC) and check
your answers against it, including many layouts that must be rejected.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# The test names say what each test checks, so they carry no docstrings.
# pylint: disable=missing-function-docstring,duplicate-code
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import os
import random
import sys
import unittest
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.errors import BackendError, JSONError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import fleet_data as data  # noqa: E402

mod = load_impl()

# Independent copy of the A100 80GB rules:
# name -> (memory slices, compute slices, max instances, allowed starts, GiB)
SPEC = {
    "1g.10gb": (1, 1, 7, (0, 1, 2, 3, 4, 5, 6), 9.50),
    "1g.10gb+me": (1, 1, 1, (0, 1, 2, 3, 4, 5, 6), 9.50),
    "1g.20gb": (2, 1, 4, (0, 2, 4, 6), 19.50),
    "2g.20gb": (2, 2, 3, (0, 2, 4), 19.50),
    "3g.40gb": (4, 3, 2, (0, 4), 39.25),
    "4g.40gb": (4, 4, 1, (0,), 39.25),
    "7g.80gb": (8, 7, 1, (0,), 79.00),
}
S1, S1ME, S1M, S2, S3, S4, S7 = SPEC  # short names for the seven profiles
CHAPTER_REQUEST = [S2, S1, S3]
LIVE_TRIALS = 3
CALLS_PER_TRIAL = 3  # one request plus two JSON repairs

FLEET_GPUS = [
    [(S7, 0, "W14")],
    [(S4, 0, "W08"), (S3, 4, "W06")],
    [(S2, 0, "W04"), (S2, 2, "W05"), (S3, 4, "W07")],
    [
        (S1, 0, "W01"),
        (S1, 1, "W02"),
        (S1, 2, "W10"),
        (S1, 3, "W11"),
        (S1, 4, "W12"),
        (S1ME, 5, "W09"),
        (S1M, 6, "W03"),
    ],
    [(S1, 0, "W13")],
    [],
]


def oracle_valid(layout):
    """True only if a layout obeys every placement, memory and count rule."""
    slices, compute = [], 0
    for name, start in layout:
        if name not in SPEC or start not in SPEC[name][3]:
            return False
        slices.extend(range(start, start + SPEC[name][0]))
        compute += SPEC[name][1]
    counts = Counter(name for name, _ in layout)
    return (
        len(slices) == len(set(slices))
        and all(0 <= k < 8 for k in slices)
        and compute <= 7
        and all(counts[name] <= SPEC[name][2] for name in counts)
    )


def all_valid_layouts():
    """Every valid layout of one GPU, found by exhaustive enumeration."""
    found = []

    def extend(layout, first_free):
        found.append(layout)
        for start in range(first_free, 8):
            for name, rules in SPEC.items():
                candidate = layout + [(name, start)]
                if start in rules[3] and oracle_valid(candidate):
                    extend(candidate, start + rules[0])

    extend([], 0)
    return found


VALID = all_valid_layouts()
FEASIBLE = {tuple(sorted(name for name, _ in layout)) for layout in VALID}


def oracle_pick(w):
    """The profile pick_profile must choose, computed from SPEC."""
    fits = [
        (rules[0], rules[1], name)
        for name, rules in SPEC.items()
        if name.endswith("+me") == w.needs_media
        and rules[4] >= w.need_gib
        and rules[1] >= w.min_compute
    ]
    return min(fits)[2] if fits else None


def names(rows):
    """Profile names of one GPU's rows."""
    return [row[0] for row in rows]


def live_trial(llm):
    """One Layer 2 trial: (passed, detail). A backend error is never a pass."""
    try:
        layout = mod.ask_model_layout(llm, CHAPTER_REQUEST, with_table=True)
    except JSONError as exc:
        return False, f"unusable reply: {exc}"
    problems = mod.judge_proposal(CHAPTER_REQUEST, layout)
    passed = (
        not problems
        and oracle_valid(layout)
        and sorted(name for name, _ in layout) == sorted(CHAPTER_REQUEST)
    )
    return passed, problems or layout


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_profiles_parse(self):
        table = mod.load_profiles()
        self.assertEqual(list(table), list(SPEC))
        for name, (size, compute, most, starts, gib) in SPEC.items():
            p = table[name]
            self.assertEqual(
                (p.mem_slices, p.compute, p.max_count, p.starts, p.mem_gib),
                (size, compute, most, starts, gib),
                name,
            )
        self.assertEqual(table[S1].id, 19)

    def test_pick_profile_rightsizes(self):
        by_id = {w.id: w for w in data.FLEET + [data.W99]}
        expected = {
            "W03": S1M,
            "W04": S2,
            "W07": S3,
            "W09": S1ME,
            "W14": S7,
            "W99": None,
        }
        for wid, profile in expected.items():
            self.assertEqual(mod.pick_profile(by_id[wid]), profile, wid)
        self.assertAlmostEqual(mod.weights_gib(7, "int8"), 6.52, delta=0.01)
        self.assertEqual(by_id["W04"].need_gib, 12.45)
        for w in data.FLEET + data.TIERS + data.FULL_CLUSTER:
            self.assertEqual(mod.pick_profile(w), oracle_pick(w), w.id)
        for w in data.FLEET:  # no need sits within 1.2 GiB of a profile limit
            if w.isolation == "hardware":
                gap = min(abs(w.need_gib - rules[4]) for rules in SPEC.values())
                self.assertGreaterEqual(gap, 1.2, w.id)

    def test_naive_first_fit_fragments(self):
        self.assertEqual(mod.naive_first_fit([S1, S4]), (None, S4))
        self.assertEqual(mod.naive_first_fit([S4, S1]), ([(S4, 0), (S1, 4)], None))
        self.assertEqual(mod.naive_first_fit([S1ME, S1ME]), (None, S1ME))
        for size in range(1, 4):
            for requests in itertools.product(SPEC, repeat=size):
                layout, _ = mod.naive_first_fit(list(requests))
                self.assertTrue(layout is None or oracle_valid(layout), requests)

    def test_advertise_strategies(self):
        uniform = [[S1] * 7] * 8
        self.assertEqual(mod.advertise(uniform, "single"), {"nvidia.com/gpu": 56})
        self.assertEqual(
            mod.advertise(uniform, "mixed"), {"nvidia.com/mig-1g.10gb": 56}
        )
        two_geometries = [[S1] * 7, [S2, S2, S3]]
        for node in (two_geometries, [[S1] * 7, None], [[S1] * 7, []]):
            with self.assertRaises(ValueError):
                mod.advertise(node, "single")
        for strategy in ("none", "single"):
            self.assertEqual(
                mod.advertise([None, None], strategy), {"nvidia.com/gpu": 2}
            )
        self.assertEqual(
            mod.advertise([[S1ME], None], "mixed"),
            {"nvidia.com/mig-1g.10gb.me": 1, "nvidia.com/gpu": 1},
        )
        with self.assertRaises(ValueError):
            mod.advertise([["3g.39gb"]], "mixed")
        with self.assertRaises(ValueError):
            mod.advertise(uniform, "none")


class TestTodo1Validate(unittest.TestCase):
    """TODO 1: validate_layout."""

    def test_todo1_valid_layouts(self):
        for layout in (
            [(S2, 0), (S2, 2), (S3, 4)],
            [(S4, 0), (S3, 4)],
            [(S1, k) for k in range(7)],
            [],
        ):
            self.assertEqual(mod.validate_layout(layout), [], layout)

    def test_todo1_unknown_profile(self):
        self.assertEqual(
            mod.validate_layout([("3g.39gb", 0)]), ["unknown profile '3g.39gb'"]
        )

    def test_todo1_bad_start(self):
        self.assertEqual(
            mod.validate_layout([(S2, 6), (S3, 2)]),
            [
                "2g.20gb cannot start at slice 6; allowed starts [0, 2, 4]",
                "3g.40gb cannot start at slice 2; allowed starts [0, 4]",
            ],
        )

    def test_todo1_overlap(self):
        self.assertEqual(
            mod.validate_layout([(S4, 0), (S1, 3)]),
            ["4g.40gb@0 overlaps 1g.10gb@3 on memory slices [3]"],
        )

    def test_todo1_limits(self):
        self.assertEqual(
            mod.validate_layout([(S1, k) for k in range(7)] + [(S1, 0)]),
            [
                "1g.10gb@0 overlaps 1g.10gb@0 on memory slices [0]",
                "compute slices 8 > 7",
                "1g.10gb count 8 > max 7",
            ],
        )
        self.assertEqual(
            mod.validate_layout([(S1ME, 0), (S1ME, 1)]),
            ["1g.10gb+me count 2 > max 1"],
        )

    def test_todo1_never_accepts_a_broken_layout(self):
        rng = random.Random(76)  # seeded test data  # nosec B311
        items = [(name, start) for name in SPEC for start in range(-1, 9)]
        layouts = [list(pair) for pair in itertools.product(items, repeat=2)]
        layouts += VALID
        layouts += [rng.choice(VALID) + [rng.choice(items)] for _ in range(4000)]
        layouts += [rng.sample(items, rng.randint(3, 8)) for _ in range(2000)]
        for layout in layouts:
            self.assertEqual(
                mod.validate_layout(layout) == [], oracle_valid(layout), layout
            )

    def test_todo1_model_proposals_are_judged(self):
        good = [(S3, 0), (S2, 4), (S1, 6)]
        self.assertEqual(mod.judge_proposal(CHAPTER_REQUEST, good), [])
        for bad in (
            [],  # nothing to overlap, but not what was asked for
            [(S3, 0), (S2, 4)],
            [(S3, 0), (S2, 2), (S1, 6)],
            [(S3, 4), (S2, 0), (S1, 1)],
            [("3g.39gb", 0), (S2, 4), (S1, 6)],
        ):
            self.assertNotEqual(mod.judge_proposal(CHAPTER_REQUEST, bad), [], bad)

        reply = (
            '{"layout": [{"profile": "3g.40gb", "start": 0}, '
            '{"profile": "2g.20gb", "start": 4}, '
            '{"profile": "1g.10gb", "start": 6.0}]}'
        )
        llm = ScriptedLLM([reply])
        self.assertEqual(live_trial(llm), (True, good))

        # The call cap: every trial failing, with both JSON repairs used up.
        llm = ScriptedLLM(["no JSON here"] * 20)
        passes, runs, _ = at_least(1, LIVE_TRIALS, lambda: live_trial(llm))
        self.assertEqual((passes, runs), (0, LIVE_TRIALS))
        self.assertEqual(len(llm.calls), LIVE_TRIALS * CALLS_PER_TRIAL)

        def unavailable(_prompt):
            raise BackendError("service down", "scripted", retryable=True)

        with self.assertRaises(BackendError):
            at_least(1, LIVE_TRIALS, lambda: live_trial(ScriptedLLM(unavailable)))


class TestTodo2Place(unittest.TestCase):
    """TODO 2: place."""

    def test_todo2_order_independent(self):
        for requests in ([S1, S4], [S4, S1]):
            self.assertEqual(mod.place(requests), [(S4, 0), (S1, 4)])
        base = [S1, S1, S2, S3]
        first = mod.place(base)
        self.assertIsNotNone(first)
        for requests in itertools.permutations(base):
            self.assertEqual(mod.place(list(requests)), first, requests)

    def test_todo2_canonical_layouts(self):
        cases = [
            (CHAPTER_REQUEST, [(S3, 0), (S2, 4), (S1, 6)]),
            ([S2] * 3 + [S1], [(S2, 0), (S2, 2), (S2, 4), (S1, 6)]),
            ([S1M] * 4, [(S1M, 0), (S1M, 2), (S1M, 4), (S1M, 6)]),
            ([S1M, S4], [(S4, 0), (S1M, 4)]),
            ([S1] * 5 + [S2], [(S2, 0)] + [(S1, k) for k in range(2, 7)]),
            ([S3, S4], [(S4, 0), (S3, 4)]),
            ([S3] + [S1] * 4, [(S1, 0), (S1, 1), (S1, 2), (S1, 3), (S3, 4)]),
            ([], []),
        ]
        for requests, expected in cases:
            self.assertEqual(mod.place(list(requests)), expected, requests)

    def test_todo2_infeasible_returns_none(self):
        for requests in (
            [S3, S3, S1],
            [S1] * 8,
            [S1ME, S1ME],
            [S1] * 6 + [S2],
            [S1] * 50,  # the search must stay bounded
        ):
            self.assertIsNone(mod.place(requests), requests)

    def test_todo2_results_validate(self):
        sweep = [
            CHAPTER_REQUEST,
            [S2] * 3 + [S1],
            [S1M] * 4,
            [S1M, S4],
            [S1] * 5 + [S2],
            [S3, S4],
            [S3, S3, S1],
            [S1] * 8,
            [S1ME] * 2,
            [S1] * 6 + [S2],
            [S7],
            [S1ME, S1, S1M, S2],
        ]
        for requests in sweep:
            layout = mod.place(list(requests))
            if layout is not None:
                self.assertEqual(mod.validate_layout(layout), [], requests)
                self.assertTrue(oracle_valid(layout), requests)

    def test_todo2_agrees_with_exhaustive_search(self):
        cases = {
            combo
            for size in range(1, 5)
            for combo in itertools.combinations_with_replacement(sorted(SPEC), size)
        }
        for combo in sorted(cases | (FEASIBLE - {()})):
            layout = mod.place(list(reversed(combo)))
            if combo not in FEASIBLE:
                self.assertIsNone(layout, combo)
                continue
            self.assertIsNotNone(layout, combo)
            self.assertTrue(oracle_valid(layout), (combo, layout))
            self.assertEqual(sorted(name for name, _ in layout), list(combo))
            self.assertEqual(layout, sorted(layout, key=lambda x: (x[1], x[0])))

    def test_todo2_unknown_raises(self):
        for requests in (["5g.50gb"], [S1] * 8 + ["3g.39gb"]):
            with self.assertRaises(ValueError):
                mod.place(requests)


class TestTodo3PlanFleet(unittest.TestCase):
    """TODO 3: plan_fleet, and the checks that use it."""

    def assert_plan_obeys_rules(self, plan, workloads, n_gpus, reserve):
        """Independent audit of a plan against SPEC."""
        by_id = {w.id: w for w in workloads}
        self.assertEqual(len(plan.gpus), n_gpus)
        placed = [wid for rows in plan.gpus for _, _, wid in rows]
        self.assertEqual(
            sorted(placed + list(plan.unplaced) + plan.timesliced), sorted(by_id)
        )
        self.assertEqual(
            plan.timesliced, [w.id for w in workloads if w.isolation == "none"]
        )
        packable = max(0, n_gpus - reserve)
        for gpu, rows in enumerate(plan.gpus):
            if gpu >= packable:
                self.assertEqual(rows, [], "a reserved GPU must stay empty")
            self.assertTrue(oracle_valid([(n, s) for n, s, _ in rows]), rows)
            self.assertEqual([s for _, s, _ in rows], sorted(s for _, s, _ in rows))
            for name, _, wid in rows:
                self.assertEqual(name, oracle_pick(by_id[wid]), wid)
        for wid, reason in plan.unplaced.items():
            profile = oracle_pick(by_id[wid])
            if profile is None:
                self.assertEqual(reason, "no profile fits")
                continue
            self.assertEqual(reason, "no capacity")
            for rows in plan.gpus[:packable]:
                self.assertNotIn(tuple(sorted(names(rows) + [profile])), FEASIBLE)
        used = sum(SPEC[n][1] for rows in plan.gpus for n, _, _ in rows)
        self.assertEqual(plan.utilization, round(used / (7 * n_gpus), 3))

    def test_todo3_fleet_six_gpus(self):
        plan = mod.plan_fleet(data.FLEET, 6)
        self.assertEqual(plan.gpus, FLEET_GPUS)
        self.assertEqual(plan.unplaced, {})
        self.assertEqual(plan.timesliced, ["W15", "W16"])
        self.assertAlmostEqual(plan.utilization, 0.69, places=3)
        self.assert_plan_obeys_rules(plan, data.FLEET, 6, 1)

    def test_todo3_reserve_gpu_stays_empty(self):
        self.assertEqual(mod.plan_fleet(data.FLEET, 6).gpus[5], [])
        self.assertEqual(mod.plan_fleet(data.FLEET, 5).unplaced, {"W13": "no capacity"})
        self.assertEqual(mod.min_gpus(data.FLEET), 6)
        self.assertEqual(mod.plan_fleet(data.FLEET, 7, reserve=2).gpus[5:], [[], []])
        for n_gpus, reserve in ((0, 1), (6, -1)):
            with self.assertRaises(ValueError):
                mod.plan_fleet(data.FLEET, n_gpus, reserve=reserve)

    def test_todo3_no_profile_fits(self):
        plan = mod.plan_fleet(data.FLEET + [data.W99], 6)
        self.assertEqual(plan.unplaced, {"W99": "no profile fits"})
        self.assertEqual(plan.gpus, FLEET_GPUS)

    def test_todo3_timeslice_never_on_mig(self):
        plan = mod.plan_fleet(data.FLEET, 6)
        on_mig = {wid for rows in plan.gpus for _, _, wid in rows}
        self.assertFalse(on_mig & {"W15", "W16"})

    def test_todo3_chapter_tiers_need_13(self):
        self.assertEqual(mod.capacity(data.CHAPTER_TIER_CONFIG), {S3: 4, S2: 9, S1: 35})
        self.assertEqual(mod.min_gpus(data.TIERS, reserve=0), 13)
        self.assertEqual(mod.min_gpus(data.TIERS), 14)
        plan = mod.plan_fleet(data.TIERS, 13, reserve=0)
        self.assertAlmostEqual(plan.utilization, 0.934, places=3)
        expected = (
            [[S3, S3]] * 2
            + [[S2, S2, S3]]
            + [[S2, S2, S2, S1]] * 4
            + [[S2] + [S1] * 5]
            + [[S1] * 7] * 4
            + [[S1] * 3]
        )
        self.assertEqual([names(rows) for rows in plan.gpus], expected)
        self.assert_plan_obeys_rules(plan, data.TIERS, 13, 0)

    def test_todo3_full_cluster_cases(self):
        plan = mod.plan_fleet(data.FULL_CLUSTER, 3, reserve=0)
        self.assertEqual(plan.unplaced, {"T20": "no capacity"})
        self.assertEqual(plan.utilization, 1.0)
        self.assertEqual(mod.min_gpus(data.FULL_CLUSTER, reserve=0), 4)
        self.assertEqual(mod.min_gpus(data.FIFTY, reserve=0), 8)
        self.assertIsNone(mod.min_gpus(data.FIFTY, reserve=0, limit=7))

    def test_todo3_random_fleets_obey_rules(self):
        rng = random.Random(7606)  # seeded test data  # nosec B311
        for _ in range(150):
            workloads = [
                data.Workload(
                    f"R{i:02d}",
                    "random",
                    rng.choice([0.3, 1, 3, 7, 8, 13, 34, 70]),
                    rng.choice(sorted(data.BYTES)),
                    rng.choice([0.5, 2.0, 5.0, 8.0, 12.0]),
                    rng.choice([1, 1, 1, 2, 3, 4, 7]),
                    rng.choice(["hardware"] * 5 + ["none"]),
                    needs_media=rng.random() < 0.1,
                )
                for i in range(rng.randint(1, 18))
            ]
            n_gpus, reserve = rng.randint(1, 8), rng.randint(0, 2)
            plan = mod.plan_fleet(workloads, n_gpus, reserve=reserve)
            self.assert_plan_obeys_rules(plan, workloads, n_gpus, reserve)

    def test_todo3_plan_checker_catches_broken_plans(self):
        good = mod.plan_fleet(data.FLEET, 6)
        self.assertEqual(mod.check_plan(good, data.FLEET), [])

        def broken(change, expected):
            plan = copy.deepcopy(good)
            change(plan)
            problems = mod.check_plan(plan, data.FLEET)
            self.assertTrue(any(expected in p for p in problems), (expected, problems))

        broken(lambda p: p.gpus[1].append((S1, 0, "W13")), "overlaps")
        broken(lambda p: p.gpus[4].__setitem__(0, (S1, 7, "W13")), "cannot start")
        broken(lambda p: p.gpus[1].__setitem__(0, (S1, 0, "W08")), "GiB")
        broken(lambda p: p.gpus[3].__setitem__(5, (S1, 5, "W09")), "media engine")
        broken(lambda p: p.gpus[2].__setitem__(0, (S1M, 0, "W04")), "compute slices")
        broken(lambda p: p.gpus[5].append((S1, 0, "W15")), "time-sliced pool")
        broken(lambda p: p.gpus[5].append((S1, 0, "W13")), "appears 2 times")
        broken(lambda p: p.gpus[4].clear(), "W13 appears 0 times")

        def share_isolated(plan):
            plan.gpus[4].clear()
            plan.timesliced.append("W13")

        broken(share_isolated, "needs hardware isolation")

        def use_the_spare(plan):
            plan.gpus[5].extend(plan.gpus[4])
            plan.gpus[4].clear()
            plan.gpus[4].append((S1, 0, "W99"))

        broken(use_the_spare, "reserve is 1")
        big = data.Workload("BIG", "huge-batch", 70, "fp16", 10.0, 1, "none")
        plan = mod.plan_fleet(data.FLEET + [big], 6)
        self.assertIn(
            "BIG is too big for one time-sliced GPU",
            mod.check_plan(plan, data.FLEET + [big]),
        )

    def test_todo3_compare_prints_the_self_check_lines(self):
        mod.plan_fleet(data.FLEET, 6)  # raises until TODO 3 is written
        mod.validate_layout([])  # raises until TODO 1 is written
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            mod.compare()
        report = buffer.getvalue()
        self.assertNotIn("TODO", report)
        for line in (
            "Plan check: PASS",
            "With MIG: 6 GPUs (1 spare) + 1 time-sliced = 7",
            "Dedicated: 14 (one GPU per isolated workload, no spare) + "
            "1 time-sliced = 15",
            "Packer needs 13 GPUs (14 with a spare), not 10.",
            "NO LAYOUT on 3 GPUs; 4 needed",
            "50 starter tenants: 8 GPUs",
            "nvidia.com/mig-1g.10gb.me: 1",
        ):
            self.assertIn(line, report)


class TestLive(unittest.TestCase):
    """Layer 2 (optional): a real model proposes, your validator decides.

    At most 3 trials of at most 3 calls each: 9 model calls, no cache.
    """

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=12)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_model_layout_is_checked(self):
        mod.validate_layout([])  # spend no calls until TODO 1 is written
        passes, runs, details = at_least(1, LIVE_TRIALS, lambda: live_trial(self.llm))
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
