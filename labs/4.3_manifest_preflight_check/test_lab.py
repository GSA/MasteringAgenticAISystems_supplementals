"""
Chapter 4.3 Lab: self-check.

Layer 1 (offline, always):                python3 test_lab.py
Layer 2 (real model, optional, ungraded): python3 test_lab.py --live
                                          (in Colab: %run test_lab.py --live)

Layer 1 has 21 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit (the TODO 3 tests also need TODO 1 and TODO 2).
Layer 2 is one TestLive test that asks a real model to review the draft bundle
(at most 9 calls: 3 trials of 1 call plus 2 JSON repairs). Without --live, or
without a model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import unittest
from collections import Counter
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,import-error
from labkit import JSONError  # noqa: E402
from labkit.testing import at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

GPU = "nvidia.com/gpu"
EXPERT = "Deployment/policy-expert"
# lint(draft): (rule, object, message)
DRAFT_FINDINGS = [
    ("K2", "Service/policy-expert", "selector matches 0 pods"),
    ("K4", EXPERT, "policy-expert: 'memory' request 16Gi exceeds limit 12Gi"),
    ("K4", EXPERT, "policy-expert: 'nvidia.com/gpu' request without limit"),
    ("K6", EXPERT, "policy-expert: no readinessProbe"),
    (
        "K7",
        EXPERT,
        "policy-expert: restart loop, 6 restarts in 900 s at load 240 s",
    ),
    ("K8", EXPERT, "Recreate stops all 3 pods before starting new ones"),
    ("K9", EXPERT, "policy-expert: not least-privilege"),
]
COMPARE = [
    ("chapter", 150, "CrashLoopBackOff", 6, "none", 540, 30),
    ("chapter", 240, "CrashLoopBackOff", 6, "none", 540, 30),
    ("long_delay", 150, "Ready", 0, 150, 0, 110),
    ("long_delay", 240, "CrashLoopBackOff", 4, "none", 0, 110),
    ("startup", 150, "Ready", 0, 150, 0, 20),
    ("startup", 240, "Ready", 0, 240, 0, 20),
]


def fresh_draft():
    """A fresh copy of the draft bundle."""
    return mod.load_bundle(mod.DRAFT_PATH)


def one(objs, kind, name):
    """The single object of this kind and name."""
    return mod.find(objs, kind, name)[0]


def box_of(objs, kind, name):
    """The first container of a workload."""
    return mod.containers(one(objs, kind, name))[0]


def found(objs):
    """provided_findings() as (rule, object, message) tuples."""
    return [tuple(finding) for finding in mod.provided_findings(objs)]


def with_rollout(rolling=None):
    """The draft with a RollingUpdate strategy on policy-expert."""
    objs = fresh_draft()
    strategy = {"type": "RollingUpdate"}
    if rolling is not None:
        strategy["rollingUpdate"] = rolling
    one(objs, "Deployment", "policy-expert")["spec"]["strategy"] = strategy
    return objs


def resources(requests=None, limits=None):
    """A container with the given GPU settings on top of valid CPU and memory."""
    base = {"cpu": "1", "memory": "1Gi"}
    return {
        "resources": {
            "requests": {**base, **(requests or {})},
            "limits": {**base, **(limits or {})},
        }
    }


def summary(run):
    """(state, restarts, first serving second, broken-traffic seconds)."""
    return (run.state, run.restarts, run.first_serving_at, run.broken_traffic_s)


def sim(design, load, **kwargs):
    """The learner's simulator on one of the three DESIGNS."""
    return mod.simulate_pod(mod.DESIGNS[design], load, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_parse_quantity(self):
        cases = {"500m": 0.5, "1Gi": 1073741824.0, 2: 2.0, "2": 2.0}
        for text, value in cases.items():
            self.assertEqual(mod.parse_quantity(text), value, text)
        self.assertEqual(mod.parse_quantity("1024Mi"), mod.parse_quantity("1Gi"))
        for bad in ("abc", True, "", "1Gib", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                mod.parse_quantity(bad)

    def test_bundle_shape(self):
        objs = fresh_draft()
        self.assertEqual(len(objs), 9)
        self.assertEqual(
            Counter(obj["kind"] for obj in objs),
            {
                "Deployment": 2,
                "Service": 3,
                "StatefulSet": 1,
                "HorizontalPodAutoscaler": 1,
                "PersistentVolumeClaim": 1,
                "ResourceQuota": 1,
            },
        )
        for obj in objs:
            self.assertEqual(obj["metadata"]["namespace"], "grantdesk")
        self.assertIn("kind: Deployment", mod.to_yaml(objs[1]))

    def test_provided_findings_draft(self):
        rules = [finding.rule for finding in mod.provided_findings(fresh_draft())]
        self.assertEqual(rules, ["K2", "K6", "K8", "K9"])

    def test_provided_findings_variants(self):
        objs = fresh_draft()
        del one(objs, "Deployment", "coordinator")["spec"]["selector"]
        self.assertIn(
            ("K1", "Deployment/coordinator", "missing required field 'selector'"),
            found(objs),
        )
        objs = fresh_draft()
        hpa = one(objs, "HorizontalPodAutoscaler", "policy-expert")["spec"]
        hpa["scaleTargetRef"]["name"] = "policy-expert-agent"
        self.assertIn(
            ("K3", "HorizontalPodAutoscaler/policy-expert"),
            [item[:2] for item in found(objs)],
        )
        objs = fresh_draft()
        claim = one(objs, "PersistentVolumeClaim", "model-cache")
        claim["spec"]["accessModes"] = ["ReadWriteOnce"]
        self.assertIn(("K10", EXPERT), [item[:2] for item in found(objs)])

        quota = "ResourceQuota/grantdesk-quota"
        gpu_key = f"requests.{GPU}"
        default = found(with_rollout())
        self.assertIn(
            ("K5", quota, "requests.memory: peak 167Gi > quota 160Gi"), default
        )
        self.assertIn(("K5", quota, f"{gpu_key}: peak 10 > quota 8"), default)
        surge_one = found(with_rollout({"maxSurge": 1, "maxUnavailable": 0}))
        self.assertEqual(
            [item for item in surge_one if item[0] == "K5"],
            [("K5", quota, f"{gpu_key}: peak 9 > quota 8")],
        )
        for rolling, message in (
            ((0, 2), "rollout can drop to 1 serving pods"),
            ((0, 0), "maxSurge and maxUnavailable are both 0"),
        ):
            surge, down = rolling
            objs = with_rollout({"maxSurge": surge, "maxUnavailable": down})
            self.assertIn(("K8", EXPERT, message), found(objs))

    def test_quota_totals(self):
        self.assertEqual(
            mod.quota_usage(fresh_draft()),
            {
                "requests.cpu": 18.5,
                "requests.memory": 135.0 * 2**30,
                f"requests.{GPU}": 8.0,
            },
        )


class TestTodo1CheckResources(unittest.TestCase):
    """TODO 1: check_resources."""

    def test_todo1_missing_all_in_order(self):
        expected = [
            "'cpu' request missing",
            "'cpu' limit missing",
            "'memory' request missing",
            "'memory' limit missing",
        ]
        self.assertEqual(mod.check_resources({}), expected)
        self.assertEqual(mod.check_resources({"resources": {}}), expected)

    def test_todo1_request_exceeds_limit_units(self):
        self.assertEqual(
            mod.check_resources(resources(requests={"cpu": "1500m"})),
            ["'cpu' request 1500m exceeds limit 1"],
        )
        same = resources(requests={"memory": "1024Mi"})
        self.assertEqual(mod.check_resources(same), [])

    def test_todo1_gpu_request_without_limit(self):
        self.assertEqual(
            mod.check_resources(box_of(fresh_draft(), "Deployment", "policy-expert")),
            [
                "'memory' request 16Gi exceeds limit 12Gi",
                "'nvidia.com/gpu' request without limit",
            ],
        )

    def test_todo1_gpu_equal_and_whole(self):
        unequal = resources(requests={GPU: 1}, limits={GPU: 2})
        self.assertEqual(
            mod.check_resources(unequal),
            ["'nvidia.com/gpu' request must equal limit"],
        )
        half = resources(limits={GPU: "0.5"})
        self.assertEqual(
            mod.check_resources(half), ["'nvidia.com/gpu' must be a whole number"]
        )
        self.assertEqual(mod.check_resources(resources(limits={GPU: 1})), [])

    def test_todo1_valid_containers_clean(self):
        objs = fresh_draft()
        for kind, name in (
            ("Deployment", "coordinator"),
            ("StatefulSet", "vector-store"),
        ):
            self.assertEqual(mod.check_resources(box_of(objs, kind, name)), [], name)


class TestTodo2SimulatePod(unittest.TestCase):
    """TODO 2: simulate_pod."""

    def test_todo2_chapter_probe_loops(self):
        run = sim("chapter", 240)
        self.assertEqual(
            run.events[:4],
            [(0, "start"), (0, "ready"), (90, "kill:liveness"), (100, "start")],
        )
        for load in (150, 240):
            self.assertEqual(
                summary(sim("chapter", load)), ("CrashLoopBackOff", 6, None, 540)
            )

    def test_todo2_backoff_doubles_and_caps(self):
        run = sim("chapter", 240, horizon_s=3000)
        starts = [t for t, label in run.events if label == "start"]
        self.assertEqual(
            starts,
            [0, 100, 210, 340, 510, 760, 1150, 1540, 1930, 2320, 2710],
        )
        self.assertEqual(run.restarts, 11)

    def test_todo2_startup_probe_rescues(self):
        self.assertEqual(
            sim("startup", 240).events,
            [(0, "start"), (240, "startup-ok"), (240, "ready")],
        )
        for load in (150, 240):
            self.assertEqual(summary(sim("startup", load)), ("Ready", 0, load, 0))
        too_slow = sim("startup", 300)
        self.assertEqual(too_slow.events[:2], [(0, "start"), (290, "kill:startup")])

    def test_todo2_long_delay_brittle(self):
        self.assertEqual(summary(sim("long_delay", 150)), ("Ready", 0, 150, 0))
        self.assertEqual(
            summary(sim("long_delay", 240)), ("CrashLoopBackOff", 4, None, 0)
        )

    def test_todo2_no_readiness_serves_too_early(self):
        liveness_only = {"liveness": {"initialDelaySeconds": 200, "periodSeconds": 10}}
        run = mod.simulate_pod(liveness_only, 150)
        self.assertEqual(summary(run), ("Ready", 0, 150, 150))
        objs = fresh_draft()
        for kind, name, load, ready_at in (
            ("Deployment", "coordinator", 8, 10),
            ("StatefulSet", "vector-store", 32, 35),
        ):
            probes = mod.probes_of(box_of(objs, kind, name))
            run = mod.simulate_pod(probes, load)
            self.assertEqual(summary(run), ("Ready", 0, ready_at, 0), name)

    def test_todo2_hang_detection(self):
        for design, killed_at in (
            ("chapter", 120),
            ("long_delay", 200),
            ("startup", 110),
        ):
            run = sim(design, 60, hang_at_s=90)
            first = next(t for t, label in run.events if label.startswith("kill"))
            self.assertEqual(first, killed_at, design)
        self.assertEqual(
            sim("startup", 60, hang_at_s=90).events[:6],
            [
                (0, "start"),
                (60, "startup-ok"),
                (60, "ready"),
                (100, "unready"),
                (110, "kill:liveness"),
                (120, "start"),
            ],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mod.compare_probe_designs(), COMPARE)

    def test_todo2_validation(self):
        with self.assertRaises(ValueError):
            sim("startup", -1)
        with self.assertRaises(ValueError):
            sim("startup", 10, horizon_s=0)
        for field in ("periodSeconds", "failureThreshold"):
            with self.assertRaises(ValueError, msg=field):
                mod.simulate_pod({"liveness": {field: 0}}, 10)
        # A probe that is absent or None is no probe at all.
        run = mod.simulate_pod({"startup": None, "liveness": None}, 5)
        self.assertEqual(summary(run), ("Ready", 0, 5, 5))


class TestTodo3FixBundle(unittest.TestCase):
    """TODO 3: fix_bundle."""

    def test_todo3_lint_clean(self):
        self.assertEqual(mod.lint(mod.fix_bundle(fresh_draft())), [])
        self.assertEqual([tuple(f) for f in mod.lint(fresh_draft())], DRAFT_FINDINGS)

    def test_todo3_preserves_bundle(self):
        before = fresh_draft()
        original = copy.deepcopy(before)
        fixed = mod.fix_bundle(before)
        self.assertEqual(before, original, "fix_bundle must not change its input")

        def identity(objs):
            return [(o["kind"], o["metadata"]["name"]) for o in objs]

        def images(objs):
            return [
                (box["name"], box["image"])
                for workload in objs
                if workload["kind"] in ("Deployment", "StatefulSet")
                for box in mod.containers(workload)
            ]

        self.assertEqual(identity(fixed), identity(original))
        self.assertEqual(images(fixed), images(original))
        self.assertEqual(
            one(fixed, "ResourceQuota", "grantdesk-quota"),
            one(original, "ResourceQuota", "grantdesk-quota"),
        )
        hpa = one(fixed, "HorizontalPodAutoscaler", "policy-expert")["spec"]
        self.assertEqual((hpa["minReplicas"], hpa["maxReplicas"]), (3, 8))
        self.assertEqual(
            one(fixed, "Deployment", "policy-expert")["spec"]["replicas"], 3
        )
        limits = box_of(fixed, "Deployment", "policy-expert")["resources"]["limits"]
        self.assertEqual(mod.parse_quantity(limits[GPU]), 1)

    def test_todo3_startup_probe_fast_liveness(self):
        box = box_of(mod.fix_bundle(fresh_draft()), "Deployment", "policy-expert")
        self.assertIn("startupProbe", box)
        self.assertIn("livenessProbe", box)
        live = box["livenessProbe"]
        window = live.get("periodSeconds", 10) * live.get("failureThreshold", 3)
        self.assertLessEqual(window, 60, "a hang must still be caught fast")
        run = mod.simulate_pod(mod.probes_of(box), 240)
        self.assertEqual((run.state, run.restarts), ("Ready", 0))

    def test_todo3_rollout_respects_gpu_quota(self):
        fixed = mod.fix_bundle(fresh_draft())
        strategy = one(fixed, "Deployment", "policy-expert")["spec"]["strategy"]
        self.assertEqual(strategy["type"], "RollingUpdate")
        rolling = strategy.get("rollingUpdate", {})
        resolve = mod.resolve_int_or_percent
        # Surge counts from the autoscaler maximum, unavailable from its minimum.
        surge = resolve(rolling.get("maxSurge"), "25%", True, 8)
        down = resolve(rolling.get("maxUnavailable"), "25%", False, 3)
        self.assertEqual(surge, 0)
        self.assertGreaterEqual(down, 1)


class TestLive(unittest.TestCase):
    """Layer 2 (ungraded): a real model reviews the draft. At most 9 calls."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=12)  # cache off

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_llm_reviewer(self):
        pairs = {(rule, obj) for rule, obj, _ in DRAFT_FINDINGS}
        findings = [mod.Finding(*item) for item in DRAFT_FINDINGS]

        def trial():
            try:
                review = mod.llm_review(self.llm, fresh_draft())
            except JSONError as exc:  # a failed trial; backend errors propagate
                return False, f"no valid JSON: {exc}"
            matched = mod.score_review(findings, review)["matched"]
            return len(matched) >= 3, f"{len(matched)} of {len(pairs)}"

        with mock.patch.dict(os.environ, {"LABKIT_CACHE": "0"}):
            passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
