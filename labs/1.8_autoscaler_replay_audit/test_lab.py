"""
Chapter 1.8 Lab: self-check.

Layer 1 (offline, always):              python3 test_lab.py
Layer 2 (real model, optional, ungraded): python3 test_lab.py --live
                                        (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 is one TestLive test that asks a real model to
review the draft manifest (at most 9 calls: 3 trials of 1 call plus 2 JSON
repairs). Without --live, or without a model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit import JSONError  # noqa: E402
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

Q, G, R, C = mod.Q, mod.G, mod.R, mod.C
TARGETS = [(Q, 800.0), (G, 75.0), (R, 50.0)]
HPA = "HorizontalPodAutoscaler"
DRAFT_RULES = ["R1", "R3", "R4", "R5", "R7", "R8"]
# breach minutes, pod-minutes, cost, scale events, reversals, peak pods
REPLAY = {
    "static_peak": (0, 4800, 480.0, 0, 0, 20),
    "cpu_only": (165, 720, 72.0, 0, 0, 3),
    "gpu_only": (25, 2233, 223.3, 21, 1, 19),
    "symmetric": (41, 2354, 235.4, 64, 25, 20),
    "reference": (13, 2385, 238.5, 22, 3, 20),
    "draft": (163, 2536, 253.6, 126, 85, 36),
}


def totals(result):
    """The six numbers of one replay, in REPLAY's order."""
    keys = (
        "breach_minutes",
        "pod_minutes",
        "cost_usd",
        "scale_events",
        "reversals",
        "peak_pods",
    )
    return tuple(result[key] for key in keys)


def spec_of(objects, kind):
    """The spec of one object in a manifest."""
    return mod.find(objects, kind)["spec"]


def behavior_of(name):
    """The scaling behavior of one variant."""
    return mod.policy_from_hpa(mod.find(mod.variant(name), HPA))[3]


def rules(objects, *args):
    """The rule IDs that the learner's audit reports."""
    return [finding.rule for finding in mod.audit(objects, *args)]


def desired(ready, total, observed, targets=None):
    """desired_replicas with the reference targets and bounds 3..20."""
    return mod.desired_replicas(ready, total, observed, targets or TARGETS, 3, 20)


def step(total, history, behavior=None, max_r=20):
    """next_replicas with the reference behavior and bounds 3..20."""
    behavior = behavior or behavior_of("reference")
    return mod.next_replicas(total, history, behavior, 3, max_r)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_trace_shape(self):
        trace = mod.traffic_trace()
        self.assertEqual(len(trace), 240)
        minutes = (0, 50, 59, 60, 63, 120, 129, 190, 219, 239)
        self.assertEqual(
            [trace[t] for t in minutes],
            [60, 78, 240, 240, 160, 256, 760, 738, 100, 100],
        )
        self.assertEqual(sum(trace), 81840)

    def test_observe_snapshots(self):
        cases = {
            (240, 6): (800, 75, 40.0, 40),
            (160, 6): (229, 50, 26.7, 33),
            (760, 14): (1800, 97, 54.3, 45),
            (60, 3): (133, 38, 20.0, 30),
        }
        for args, expected in cases.items():
            seen = mod.observe(*args)
            self.assertEqual((seen[Q], seen[G], seen[R], seen[C]), expected, args)

    def test_static_peak_replay(self):
        result = mod.simulate(mod.variant("static_peak"))
        self.assertEqual(totals(result), REPLAY["static_peak"])

    def test_policy_from_reference(self):
        hpa = mod.find(mod.variant("reference"), HPA)
        min_r, max_r, targets, behavior = mod.policy_from_hpa(hpa)
        self.assertEqual((min_r, max_r, targets), (3, 20, TARGETS))
        self.assertEqual(behavior["scaleDown"]["stabilizationWindowSeconds"], 300)

    def test_provided_checks_draft(self):
        draft = [f.rule for f in mod.provided_checks(mod.variant("draft"))]
        self.assertEqual(draft, ["R3", "R8"])
        self.assertEqual(mod.provided_checks(mod.variant("reference")), [])


class TestTodo1DesiredReplicas(unittest.TestCase):
    """TODO 1: desired_replicas."""

    def test_todo1_formula_single_metric(self):
        self.assertEqual(desired(4, 4, {Q: 1600}), (8, Q))
        self.assertEqual(desired(6, 6, {Q: 960}), (8, Q))  # 7.2 rounds up
        # Only the 4 ready pods produced the reading, not all 7.
        self.assertEqual(desired(4, 7, {Q: 1600}), (8, Q))
        # 15 x 155/75 is 31.000000000000004 in floating point: still 31 pods.
        exact = mod.desired_replicas(15, 15, {R: 155.0}, [(R, 75.0)], 3, 40)
        self.assertEqual(exact, (31, R))

    def test_todo1_tolerance_holds_total(self):
        self.assertEqual(desired(4, 7, {Q: 840}), (7, Q))
        self.assertEqual(desired(4, 7, {Q: 760}), (7, Q))

    def test_todo1_multi_metric_max_and_driver(self):
        self.assertEqual(desired(6, 6, {Q: 229, G: 50, R: 26.7}), (4, G))
        # A tie goes to the metric listed first.
        self.assertEqual(desired(4, 4, {G: 150, Q: 1600}), (8, Q))

    def test_todo1_clamps(self):
        self.assertEqual(desired(14, 14, {Q: 1800}), (20, Q))
        self.assertEqual(desired(3, 3, {G: 10}), (3, G))

    def test_todo1_edge_cases(self):
        self.assertEqual(desired(0, 5, {Q: 1}), (5, "no_ready_pods"))
        self.assertEqual(desired(0, 25, {Q: 1}), (20, "no_ready_pods"))
        self.assertEqual(desired(5, 5, {}), (5, "no_metrics"))
        self.assertEqual(desired(1, 1, {C: 40}), (3, "no_metrics"))
        with self.assertRaises(ValueError):
            mod.desired_replicas(3, 3, {Q: 800}, [], 3, 20)


class TestTodo2NextReplicas(unittest.TestCase):
    """TODO 2: next_replicas (reference behavior unless stated)."""

    def test_todo2_up_stabilization_waits_one_tick(self):
        self.assertEqual(step(6, [6, 9]), 6)
        self.assertEqual(step(6, [6, 9, 14]), 9)

    def test_todo2_up_rate_limit_select_max(self):
        self.assertEqual(step(3, [20, 20]), 7)  # 4 pods beats 100% of 3
        self.assertEqual(step(9, [20, 20]), 18)  # 100% of 9 beats 4 pods
        cautious = behavior_of("reference")
        cautious["scaleUp"]["selectPolicy"] = "Min"
        self.assertEqual(step(3, [20, 20], cautious), 6)
        self.assertEqual(step(9, [20, 20], cautious), 13)

    def test_todo2_down_stabilization_holds(self):
        self.assertEqual(step(6, [6, 4, 4, 4, 4, 4]), 6)
        self.assertEqual(step(6, [4] * 6), 5)

    def test_todo2_down_percent_rounds_up(self):
        self.assertEqual(step(20, [4] * 6), 18)
        self.assertEqual(step(15, [4] * 6), 13)  # 10% of 15 removes 2
        two = behavior_of("reference")
        two["scaleDown"]["policies"].append({"type": "Pods", "value": 4})
        self.assertEqual(step(20, [4] * 6, two), 16)  # Max: the larger step
        two["scaleDown"]["selectPolicy"] = "Min"
        self.assertEqual(step(20, [4] * 6, two), 18)

    def test_todo2_disabled_and_symmetric(self):
        frozen = behavior_of("reference")
        frozen["scaleDown"]["selectPolicy"] = "Disabled"
        self.assertEqual(step(6, [4] * 6, frozen), 6)
        frozen["scaleUp"]["selectPolicy"] = "Disabled"
        self.assertEqual(step(6, [12, 12], frozen), 6)
        self.assertEqual(step(6, [4], behavior_of("symmetric")), 4)

    def test_todo2_short_history_and_bounds(self):
        self.assertEqual(step(6, [12]), 12)
        self.assertEqual(step(6, [12], max_r=10), 10)
        self.assertEqual(step(3, [1] * 6), 3)

    def test_todo2_replay_matches_reference_numbers(self):
        replayed = {name: totals(mod.simulate(mod.variant(name))) for name in REPLAY}
        self.assertEqual(replayed, REPLAY)


class TestTodo3Audit(unittest.TestCase):
    """TODO 3: audit."""

    def test_todo3_reference_clean(self):
        self.assertEqual(mod.audit(mod.variant("reference")), [])

    def test_todo3_draft_six_findings(self):
        findings = mod.audit(mod.variant("draft"))
        self.assertEqual([f.rule for f in findings], DRAFT_RULES)
        for finding in findings:
            self.assertEqual(finding.name, mod.RULES[finding.rule][0])
            self.assertTrue(finding.target and finding.message)

    def test_todo3_budget_message(self):
        found = {f.rule: f.message for f in mod.audit(mod.variant("draft"))}
        self.assertIn("$432,000", found["R5"])
        richer = mod.AuditContext(monthly_budget_usd=432000.0)  # equal passes
        self.assertNotIn("R5", rules(mod.variant("draft"), richer))

    def test_todo3_liveness_boundary(self):
        objects = mod.variant("reference")
        box = spec_of(objects, "Deployment")["template"]["spec"]["containers"][0]
        probe = box["livenessProbe"]
        probe.update(initialDelaySeconds=150, periodSeconds=10, failureThreshold=3)
        self.assertNotIn("R1", rules(objects))  # 180 s is enough for 180 s
        probe["initialDelaySeconds"] = 149
        self.assertIn("R1", rules(objects))
        box["livenessProbe"] = {"httpGet": probe["httpGet"]}  # all defaults: 30 s
        self.assertIn("R1", rules(objects))
        self.assertNotIn("R1", rules(objects, mod.AuditContext(model_load_s=30)))

    def test_todo3_variants_flagged(self):
        expected = {
            "cpu_only": ["R6"],
            "gpu_only": ["R6"],
            "symmetric": ["R7"],
            "static_peak": [],
        }
        for name, found in expected.items():
            self.assertEqual(rules(mod.variant(name)), found, name)

    def test_todo3_defaults(self):
        objects = mod.variant("reference")
        del spec_of(objects, HPA)["minReplicas"]  # default 1
        del spec_of(objects, HPA)["behavior"]  # windows 0 s up, 300 s down
        self.assertEqual(rules(objects), ["R4"])
        spec_of(objects, HPA)["behavior"] = {
            "scaleUp": {"stabilizationWindowSeconds": 300}
        }
        self.assertEqual(rules(objects), ["R4", "R7"])
        for kind in (HPA, "Deployment"):
            with self.assertRaises(ValueError):
                mod.audit([o for o in mod.variant("draft") if o["kind"] != kind])


class TestLive(unittest.TestCase):
    """Layer 2 (ungraded): a real model reviews the draft. At most 9 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=12)  # cache off

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_second_reviewer(self):
        draft = mod.variant("draft")

        def trial():
            try:
                review = mod.second_review(self.llm, draft)
            except JSONError as exc:  # a failed trial; backend errors propagate
                return False, f"no valid JSON: {exc}"
            named = sorted({item["rule"] for item in review} & set(DRAFT_RULES))
            return len(named) >= 3, named

        passes, runs, details = at_least(2, 3, trial)
        print(f"\nrules the model named from the draft's six: {details}")
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
