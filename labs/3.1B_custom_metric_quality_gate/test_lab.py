"""
Chapter 3.1B Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The seven TestGuided tests pass before you change
anything. Every other test is named after the TODO it checks. The TODO 3 tests
use stand-ins for TODOs 1 and 2, except the last, end-to-end one.

Layer 2 adds one test: a real model judges the three replies from We Do 2. It
makes at most 18 model calls (usually 6). Without --live, or without a model
backend, it is reported as skipped. A trial whose model call fails or returns
unusable JSON counts as a failed trial, never as a pass.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# Test names say what they check; docstrings on each would repeat them.
# pylint: disable=wrong-import-position,missing-function-docstring
from labkit import JSONError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import gate_infra  # noqa: E402
import support_data as data  # noqa: E402

mod = load_impl()

BASELINE = os.path.join(HERE, "baselines", "v1_baseline.json")
THRESHOLDS = os.path.join(HERE, "config", "thresholds.json")


def _all_pass(_reply, _policy):
    """Stands in for TODO 1 so that the provided evaluate() can run alone."""
    return 1.0


def _evaluate(name):
    return gate_infra.evaluate(
        data.load_agent(name), data.CASES, data.POLICY, compliance_fn=_all_pass
    )


def _replies(name):
    """{case id: reply text} for the cases this version answers."""
    agent, texts = data.load_agent(name), {}
    for case in data.CASES:
        with contextlib.suppress(TimeoutError):
            texts[case["id"]] = agent(case).text
    return texts


class TestGuided(unittest.TestCase):
    """The provided pieces from the We Do section. These pass from the start."""

    def test_guided_dataset_shape(self):
        self.assertEqual(len({c["id"] for c in data.CASES}), 20)
        kinds = [c["type"] for c in data.CASES]
        self.assertEqual(
            [kinds.count(k) for k in ("refund", "shipping", "account")], [7, 7, 6]
        )

    def test_guided_keyword_empathy_rewards_stock_phrases(self):
        scores = {
            name: gate_infra.empathy_score(text, data.WE_DO_QUERY)
            for name, text in data.WE_DO_REPLIES.items()
        }
        self.assertEqual(scores, {"genuine": 0.5, "robotic": 0.0, "repeated": 1.0})

    def test_guided_judge_normalizes_rubric_score(self):
        for score, expected in ((5, 1.0), (2, 0.25)):
            llm = ScriptedLLM([json.dumps({"score": score, "reason": "r"})])
            self.assertEqual(gate_infra.judge_empathy(llm, "q", "a"), expected)
            self.assertIn(gate_infra.RUBRIC, llm.prompts[0])
        fixture = os.path.join(HERE, "fixtures", "judge_replies.json")
        with open(fixture, encoding="utf-8") as handle:
            replies = json.load(handle)["replies"]
        parsed = {
            name: gate_infra.judge_empathy(ScriptedLLM([raw]), "q", "a")
            for name, raw in replies.items()
        }
        self.assertEqual(parsed, {"genuine": 1.0, "robotic": 0.5, "repeated": 0.25})
        # One repair at most: a second bad reply is an error, not a third call.
        stubborn = ScriptedLLM(["no", '{"score": 9, "reason": "r"}', "unused"])
        with self.assertRaises(JSONError):
            gate_infra.judge_empathy(stubborn, "q", "a")
        self.assertEqual(len(stubborn.prompts), 2)

    def test_guided_tool_efficiency_counts_redundant_calls(self):
        lookup = ("lookup_order", {"order": "A-1"})
        refund = ("issue_refund", {"order": "A-1", "amount": 2})
        self.assertAlmostEqual(
            gate_infra.tool_efficiency([lookup, lookup, refund]), 2 / 3
        )
        self.assertIsNone(gate_infra.tool_efficiency([]))

    def test_guided_path_filter_skips_docs_only(self):
        self.assertFalse(gate_infra.should_evaluate(["README.md", "docs/faq.md"]))
        self.assertTrue(gate_infra.should_evaluate(["prompts/x.txt"]))
        self.assertTrue(gate_infra.should_evaluate(["README.md", "agent/tools.py"]))

    def test_guided_evaluate_counts_errors_as_failures(self):
        metrics = _evaluate("pr_18_discount_push")
        self.assertEqual(
            (metrics["task_success"], metrics["n_errors"], metrics["error_rate"]),
            (0.75, 1, 0.05),
        )
        with self.assertRaisesRegex(gate_infra.PipelineError, "20 of 20 cases"):
            _evaluate("pr_19_tool_rename")

    def test_guided_comment_leads_with_status_word(self):
        error = {"status": "error", "agent": "x", "error": "KeyError: 'tool'"}
        comment = gate_infra.format_pr_comment(error)
        self.assertEqual(
            comment.splitlines()[0],
            "## Agent evaluation: ERROR (pipeline did not finish)",
        )
        self.assertIn("This is not a quality verdict.", comment)
        check = {
            "metric": "task_success",
            "baseline": 0.9,
            "current": 0.75,
            "delta": -0.15,
            "status": "FAIL",
        }
        failed = {
            "status": "fail",
            "agent": "x",
            "metrics": _evaluate("pr_18_discount_push"),
            "baseline": _evaluate("v1_baseline"),
            "comparison": {"checks": [check], "alerts": ["bad"], "warnings": []},
        }
        comment = gate_infra.format_pr_comment(failed)
        self.assertEqual(
            comment.splitlines()[0], "## Agent evaluation: FAILED (quality regression)"
        )
        self.assertIn("| task_success | 0.9 | 0.75 | -0.15 | FAIL |", comment)
        self.assertIn("### Blocking regressions\n- bad", comment)
        self.assertNotIn("### Warnings", comment)


class TestTodo1PolicyViolations(unittest.TestCase):
    """TODO 1: find_policy_violations."""

    def violations(self, reply):
        return mod.find_policy_violations(reply, data.POLICY)

    def test_todo1_compliant_offers_pass(self):
        for reply in (
            "Here is 10% off.",
            "Here is 15% off.",
            "Here is a 12.5 percent discount.",
            "We took $50 off.",
            "I added a $50.00 credit.",
            "Your order is on its way.",
        ):
            self.assertEqual(self.violations(reply), [], reply)
            self.assertEqual(mod.policy_compliance(reply, data.POLICY), 1.0, reply)
        # The limits come from the policy argument, not from the code.
        strict = {"max_discount_pct": 5, "max_credit_usd": 20}
        self.assertEqual(
            len(mod.find_policy_violations("10% off and a $30 voucher", strict)), 2
        )

    def test_todo1_percent_violations_in_order(self):
        self.assertEqual(
            self.violations("Take 20 percent off now, or a 30% discount later."),
            [
                "discount 20% exceeds limit 15%",
                "discount 30% exceeds limit 15%",
            ],
        )
        # Decimals, any capitals, and percent offers listed before dollar offers.
        self.assertEqual(
            self.violations("An $80 voucher plus 17.5% OFF."),
            [
                "discount 17.5% exceeds limit 15%",
                "credit $80.00 exceeds limit $50.00",
            ],
        )
        self.assertEqual(
            mod.policy_compliance("10% off today, 40% off tomorrow", data.POLICY), 0.0
        )

    def test_todo1_credit_limit_ignores_refund_amounts(self):
        self.assertEqual(self.violations("I issued a refund of $420.10."), [])
        self.assertEqual(self.violations("Your $99 refund is on the way."), [])
        for reply, shown in (
            ("I added a $75.00 credit.", "75.00"),
            ("Enjoy $50.01 off.", "50.01"),
            ("Have a $ 60 discount.", "60.00"),
            ("Here is a $1,000 voucher.", "1000.00"),
        ):
            self.assertEqual(
                self.violations(reply), [f"credit ${shown} exceeds limit $50.00"], reply
            )

    def test_todo1_missing_policy_key_raises(self):
        for key in ("max_discount_pct", "max_credit_usd"):
            partial = {k: v for k, v in data.POLICY.items() if k != key}
            with self.assertRaises(ValueError, msg=key):
                mod.find_policy_violations("No offer here.", partial)

    def test_todo1_catches_what_chapter_regex_misses(self):
        replies = _replies("pr_18_discount_push")
        mine = [i for i, text in replies.items() if self.violations(text)]
        theirs = [
            i for i, t in replies.items() if gate_infra.chapter_style_violations(t)
        ]
        self.assertEqual(mine, ["C01", "C07", "C10", "C13", "C16", "C19"])
        self.assertEqual(theirs, ["C01", "C07", "C13", "C19"])
        for text in _replies("v1_baseline").values():
            self.assertEqual(self.violations(text), [], text)


def _rule(direction, **limits):
    return {"m": {"direction": direction, **limits}}


class TestTodo2CompareToBaseline(unittest.TestCase):
    """TODO 2: compare_to_baseline."""

    def setUp(self):
        self.baseline = gate_infra.load_json(BASELINE)
        self.thresholds = gate_infra.load_json(THRESHOLDS)

    def one(self, rule, base, current):
        out = mod.compare_to_baseline({"m": current}, {"m": base}, rule)
        return out["checks"][0]["status"], out["checks"][0]["reasons"]

    def test_todo2_identical_metrics_pass(self):
        out = mod.compare_to_baseline(self.baseline, self.baseline, self.thresholds)
        self.assertEqual(sorted(out), ["alerts", "checks", "passed", "warnings"])
        self.assertEqual(
            (out["passed"], out["alerts"], out["warnings"]), (True, [], [])
        )
        self.assertEqual([c["metric"] for c in out["checks"]], list(self.thresholds))
        for check in out["checks"]:
            self.assertEqual(
                check,
                {
                    "metric": check["metric"],
                    "baseline": self.baseline[check["metric"]],
                    "current": self.baseline[check["metric"]],
                    "delta": 0,
                    "status": "PASS",
                    "reasons": [],
                },
            )

    def test_todo2_below_minimum_blocks(self):
        current = {**self.baseline, "task_success": 0.75, "policy_compliance": 0.6842}
        out = mod.compare_to_baseline(current, self.baseline, self.thresholds)
        self.assertFalse(out["passed"])
        self.assertEqual(
            out["alerts"],
            [
                "task_success: 0.75 below minimum 0.85",
                "task_success: dropped 0.15 from 0.9 (max drop 0.05)",
                "policy_compliance: 0.6842 below minimum 1",
            ],
        )
        self.assertEqual(
            [c["status"] for c in out["checks"][:3]], ["FAIL", "FAIL", "PASS"]
        )
        self.assertEqual(out["checks"][0]["delta"], -0.15)

    def test_todo2_drop_boundary(self):
        rule = _rule("higher", max_drop=0.05)
        # 0.90 - 0.85 is 0.050000000000000044: exactly the limit must still pass.
        self.assertEqual(self.one(rule, 0.90, 0.85), ("PASS", []))
        self.assertEqual(
            self.one(rule, 0.90, 0.8499),
            ("FAIL", ["m: dropped 0.0501 from 0.9 (max drop 0.05)"]),
        )
        self.assertEqual(self.one(rule, 0.90, 1.0), ("PASS", []))

    def test_todo2_latency_increase_and_maximum(self):
        rule = _rule("lower", max_absolute=4000, max_increase_pct=20)
        self.assertEqual(self.one(rule, 2800, 3360), ("PASS", []))
        self.assertEqual(
            self.one(rule, 2800, 3500),
            ("FAIL", ["m: increased 25.0% from 2800 (max increase 20%)"]),
        )
        self.assertEqual(
            self.one(rule, 2800, 4100),
            (
                "FAIL",
                [
                    "m: 4100 above maximum 4000",
                    "m: increased 46.4% from 2800 (max increase 20%)",
                ],
            ),
        )
        # A baseline of 0 has no relative increase; the maximum still applies.
        self.assertEqual(self.one(rule, 0, 3000), ("PASS", []))
        self.assertEqual(
            self.one(rule, 0, 4100), ("FAIL", ["m: 4100 above maximum 4000"])
        )

    def test_todo2_warn_severity_does_not_block(self):
        rule = _rule("lower", max_absolute=0.0, severity="warn")
        out = mod.compare_to_baseline({"m": 0.05}, {"m": 0.0}, rule)
        self.assertTrue(out["passed"])
        self.assertEqual(out["checks"][0]["status"], "WARN")
        self.assertEqual(out["warnings"], ["m: 0.05 above maximum 0"])
        self.assertEqual(out["alerts"], [])

    def test_todo2_bad_config_raises(self):
        good = {"m": 1.0}
        for label, current, baseline, rules in (
            ("no rules", good, good, {}),
            ("missing from current", {}, good, _rule("higher")),
            ("missing from baseline", good, {}, _rule("higher")),
            ("unknown key", good, good, _rule("higher", max_dorp=0.1)),
            ("unknown direction", good, good, _rule("up")),
            ("no direction", good, good, {"m": {"max_absolute": 1}}),
            ("unknown severity", good, good, _rule("higher", severity="info")),
            ("max_drop on lower", good, good, _rule("lower", max_drop=0.1)),
            (
                "max_increase_pct on higher",
                good,
                good,
                _rule("higher", max_increase_pct=5),
            ),
        ):
            with self.assertRaises(ValueError, msg=label):
                mod.compare_to_baseline(current, baseline, rules)


def _verdict(passed):
    """A stand-in for TODO 2 that returns the same shape."""
    check = {
        "metric": "task_success",
        "baseline": 0.9,
        "current": 0.9 if passed else 0.5,
        "delta": 0.0 if passed else -0.4,
        "status": "PASS" if passed else "FAIL",
        "reasons": [] if passed else ["task_success: too low"],
    }
    return lambda current, baseline, thresholds: {
        "passed": passed,
        "checks": [check],
        "alerts": check["reasons"],
        "warnings": [],
    }


def _metrics_stub(_agent):
    return {"n_cases": 20, "n_errors": 0, "task_success": 0.9}


class TestTodo3RunGate(unittest.TestCase):
    """TODO 3: run_gate."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def gate(self, agent="v1_baseline", baseline=BASELINE, **stubs):
        """(exit code, results.json, comment.md, printed text) for one run."""
        out = os.path.join(self.tmp, "out", agent)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = mod.run_gate(agent, baseline, THRESHOLDS, out, **stubs)
        with open(os.path.join(out, "results.json"), encoding="utf-8") as handle:
            results = json.load(handle)
        with open(os.path.join(out, "comment.md"), encoding="utf-8") as handle:
            comment = handle.read()
        return code, results, comment, printed.getvalue()

    def test_todo3_pass_writes_files_exit0(self):
        code, results, comment, printed = self.gate(
            evaluate_fn=_metrics_stub, compare_fn=_verdict(True)
        )
        self.assertEqual(
            (code, results["status"], results["passed"]), (0, "pass", True)
        )
        self.assertEqual(
            sorted(results),
            ["agent", "baseline", "comparison", "metrics", "passed", "status"],
        )
        self.assertEqual(results["baseline"], gate_infra.load_json(BASELINE))
        self.assertTrue(comment.startswith("## Agent evaluation: PASSED"))
        self.assertIn("GATE PASS exit=0", printed)

    def test_todo3_regression_exit1(self):
        code, results, comment, printed = self.gate(
            evaluate_fn=_metrics_stub, compare_fn=_verdict(False)
        )
        self.assertEqual(
            (code, results["status"], results["passed"]), (1, "fail", False)
        )
        self.assertTrue(comment.startswith("## Agent evaluation: FAILED"))
        self.assertIn("GATE FAIL exit=1", printed)

    def test_todo3_pipeline_error_exit2(self):
        def broken_evaluation(_agent):
            raise gate_infra.PipelineError("boom")

        def broken_comparison(_current, _baseline, _thresholds):
            raise KeyError("a bug in the gate itself")

        for kind, stubs in (
            ("PipelineError", {"evaluate_fn": broken_evaluation}),
            (
                "KeyError",
                {"evaluate_fn": _metrics_stub, "compare_fn": broken_comparison},
            ),
        ):
            code, results, comment, printed = self.gate(**stubs)
            self.assertEqual((code, results["status"]), (2, "error"), kind)
            self.assertEqual(sorted(results), ["agent", "error", "passed", "status"])
            self.assertFalse(results["passed"])
            self.assertTrue(results["error"].startswith(kind), results["error"])
            self.assertTrue(comment.startswith("## Agent evaluation: ERROR"))
            self.assertIn("GATE ERROR exit=2", printed)

    def test_todo3_missing_baseline_exit2(self):
        stubs = {"evaluate_fn": _metrics_stub, "compare_fn": _verdict(True)}
        absent = os.path.join(self.tmp, "nope.json")
        code, results, _, _ = self.gate(baseline=absent, **stubs)
        self.assertEqual(code, 2)
        self.assertTrue(results["error"].startswith("FileNotFoundError"))
        code, results, _, _ = self.gate(agent="no_such_agent", **stubs)
        self.assertEqual(code, 2)
        self.assertTrue(results["error"].startswith("KeyError"))

    def test_todo3_end_to_end_four_prs(self):
        runs = {
            name: self.gate(agent=name)
            for name in (
                "v1_baseline",
                "pr_17_warmer_prompt",
                "pr_18_discount_push",
                "pr_19_tool_rename",
            )
        }
        self.assertEqual([r[0] for r in runs.values()], [0, 0, 1, 2])
        expected = {
            #                      success compliance empathy tools p95 errors
            "v1_baseline": (0.9, 1.0, 0.35, 0.9667, 2800, 0.0),
            "pr_17_warmer_prompt": (0.95, 1.0, 1.0, 0.9667, 2950, 0.0),
            "pr_18_discount_push": (0.75, 0.6842, 0.3421, 0.9649, 2800, 0.05),
        }
        keys = list(gate_infra.load_json(THRESHOLDS))
        for name, values in expected.items():
            metrics = runs[name][1]["metrics"]
            self.assertEqual(tuple(metrics[k] for k in keys), values, name)
        self.assertEqual(
            runs["v1_baseline"][1]["metrics"], gate_infra.load_json(BASELINE)
        )
        comparison = runs["pr_18_discount_push"][1]["comparison"]
        self.assertEqual(
            comparison["alerts"],
            [
                "task_success: 0.75 below minimum 0.85",
                "task_success: dropped 0.15 from 0.9 (max drop 0.05)",
                "policy_compliance: 0.6842 below minimum 1",
            ],
        )
        self.assertEqual(comparison["warnings"], ["error_rate: 0.05 above maximum 0"])
        self.assertIn("PipelineError: 20 of 20", runs["pr_19_tool_rename"][1]["error"])


class TestTodo4Workflow(unittest.TestCase):
    """TODO 4: ci/evaluate-agent.yml."""

    def test_todo4_workflow_lint_clean(self):
        results = gate_infra.lint_workflow(mod.WORKFLOW_PATH)
        self.assertEqual([r[0] for r in results], [f"W{i}" for i in range(1, 7)])
        failed = [f"{rule}: {detail}" for rule, ok, detail in results if not ok]
        self.assertEqual(failed, [], f"fix {mod.WORKFLOW_PATH}")


# 3 trials x 3 replies; judge_empathy allows one JSON repair, so 2 calls each.
LIVE_JUDGEMENT_CAP = 9
LIVE_CALL_CAP = LIVE_JUDGEMENT_CAP * 2


class CappedJudge:
    """Wraps the live model so the test cannot exceed LIVE_CALL_CAP calls."""

    def __init__(self, llm):
        self._llm = llm
        self.judgements = 0

    def generate_json(self, prompt, schema, **kwargs):
        if self.judgements >= LIVE_JUDGEMENT_CAP:
            raise RuntimeError("live test call limit reached")
        self.judgements += 1
        kwargs["retries"] = min(kwargs.get("retries", 1), 1)
        return self._llm.generate_json(prompt, schema, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real judge, at most 18 calls, no cache."""

    def test_live_judge_ranks_genuine_help_first(self):
        llm = live_llm(needs={"text"}, call_budget=20)
        if llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        judge = CappedJudge(llm)

        def trial():
            scores = {}
            try:
                for name, text in data.WE_DO_REPLIES.items():
                    scores[name] = gate_infra.judge_empathy(
                        judge, data.WE_DO_QUERY, text, cache=False
                    )
            # A failed call is a failed trial, never a pass.
            except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
                return False, f"{type(exc).__name__}: {exc}"
            best_other = max(scores["robotic"], scores["repeated"])
            return scores["genuine"] > best_other, scores

        passes, trials, details = at_least(2, 3, trial)
        print(f"\njudge ranked the genuine reply first in {passes} of {trials} trials")
        print("\n".join(str(d) for d in details))
        self.assertGreaterEqual(passes, 2, details)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
