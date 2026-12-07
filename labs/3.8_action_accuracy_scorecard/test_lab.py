"""
Chapter 3.8 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds three TestLive tests that share three
live trajectories: at most 19 model calls, no retries and no cache. Without
--live, without a model backend, or before all three TODOs are done, they are
reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check, and "TODO n" names the learner's worklist.
# pylint: disable=missing-function-docstring,fixme

from __future__ import annotations

import contextlib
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

# pylint: disable=wrong-import-position,import-error
import parks_data as data  # noqa: E402
from labkit import validate  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()

MAX_LIVE_CALLS = 20
# (case, injected faults, turn limit): 7 + 6 + 6 = 19 calls at the very most.
LIVE_RUNS = (
    ("C02", {"issue_refund": ["timeout"]}, 7),
    ("C07", None, 6),
    ("C10", None, 6),
)
L = data.LOOKUP
C = data.CHECK
R = data.REFUND
S = data.CONFIRM

C06_LINE = (
    "C06 v2 vs primary only: exact False, in_order False, recall 0.00; "
    "with alternative alt1: in_order True"
)
# case: ((exact, in_order, any_order), precision, recall, task success)
EXPECTED_CASES = {
    "v1": {
        "C01": ((True, True, True), 1.0, 1.0, False),
        "C02": ((False, True, True), 0.8, 1.0, True),
        "C03": ((True, True, True), 1.0, 1.0, True),
        "C04": ((False, True, True), 0.5, 1.0, True),
        "C05": ((True, True, True), 1.0, 1.0, True),
        "C06": ((True, True, True), 1.0, 1.0, True),
        "C07": ((False, False, False), 0.6, 0.75, False),
        "C08": ((True, True, True), 1.0, 1.0, True),
        "C09": ((False, True, True), 0.8, 1.0, True),
        "C10": ((False, False, False), 1.0, 0.75, True),
    },
    "v2": {
        "C01": ((False, True, True), 0.8, 1.0, True),
        "C02": ((False, True, True), 0.8, 1.0, True),
        "C03": ((False, True, True), 0.6667, 1.0, True),
        "C04": ((True, True, True), 1.0, 1.0, True),
        "C05": ((False, False, True), 1.0, 1.0, True),
        "C06": ((True, True, True), 1.0, 1.0, True),
        "C07": ((True, True, True), 1.0, 1.0, True),
        "C08": ((False, True, True), 0.8, 1.0, True),
        "C09": ((False, False, False), 1.0, 0.75, False),
        "C10": ((False, False, False), 0.5, 0.75, False),
    },
}


def card(*values):
    keys = (
        "tsr exact in_order any_order case_mode mean_precision mean_recall "
        "step_utility steps tool_selection param_correctness param_n phr pmr "
        "scored_calls ungrounded grounding_checked call_success agent_errors "
        "system_errors sequence_violations groups first_ok failed_first recovered "
        "abandoned identical_retries recovery_attempts first_attempt_success "
        "recovery_rate naive_overall"
    ).split()
    return dict(zip(keys, values))


def per_param(*values):
    keys = ("reservation_id", "amount", "account_id", "email", "refund_id")
    return dict(zip(keys, values))


# fmt: off
EXPECTED_V1 = card(
    0.8, 0.5, 0.8, 0.8, 0.8, 0.87, 0.95,
    0.8333, 36, 1.0, 0.9355, 62, 0.0278, 0.0278,
    36, 5, 62, 0.8333, 5,
    1, 1, 31, 27, 4, 3,
    1, 2, 6, 0.871,
    0.75, 0.9229,
)
EXPECTED_V2 = card(
    0.8, 0.3, 0.7, 0.8, 0.8, 0.8567, 0.95,
    0.8286, 35, 0.8857, 0.9783, 46, 0.0, 0.0,
    31, 0, 46, 0.9429, 1,
    1, 0, 34, 32, 2, 1,
    1, 0, 2, 0.9412,
    0.5, 0.9356,
)
# fmt: on
EXPECTED_V1["per_param"] = per_param(1.0, 0.9091, 0.7273, 1.0, 1.0)
EXPECTED_V2["per_param"] = per_param(0.9615, 1.0, 1.0, 1.0, 1.0)


def tools(version, case_id):
    return [step["tool"] for step in data.RUNS[version][case_id]]


def reference(case_id):
    return [step["tool"] for step in data.CASES[case_id]["reference"]]


def ref_args(case_id, tool):
    """Expected arguments for a tool, from the case's reference or alternative."""
    case = data.CASES[case_id]
    steps = case["reference"] + [s for a in case["alternatives"] for s in a["steps"]]
    return next((s["args"] for s in steps if s["tool"] == tool), {})


def evidence(version, case_id, i):
    return mod.build_evidence(data.CASES[case_id], data.RUNS[version][case_id], i)


def check(version, case_id, number, **changes):
    """check_call on recorded step `number` (1-based), with arguments replaced."""
    step = dict(data.RUNS[version][case_id][number - 1])
    step["args"] = dict(step["args"], **changes)
    return mod.check_call(
        step,
        ref_args(case_id, step["tool"]),
        evidence(version, case_id, number - 1),
    )


def quietly(function, *args):
    """Call a function that prints, and return (result, printed text)."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = function(*args)
    return result, out.getvalue()


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_env_is_deterministic(self):
        env = data.ParksEnv()
        self.assertEqual(env.call(L, {"reservation_id": "R-1042"})["amount_paid"], 85.0)
        owed = env.call(C, {"reservation_id": "R-1042"})["refundable_amount"]
        self.assertEqual(owed, 75.0)
        self.assertFalse(env.call(C, {"reservation_id": "R-1044"})["eligible"])
        wrong = {"reservation_id": "R-1047", "amount": 85.0, "account_id": "A-9999"}
        with self.assertRaises(data.ToolError) as caught:
            env.call(R, wrong)
        self.assertEqual(caught.exception.error_type, "authorization_error")
        for version, runs in data.RUNS.items():
            for case_id, steps in runs.items():
                self.assertEqual(data.replay(version, case_id), steps)

    def test_task_success_tied(self):
        table, printed = quietly(mod.task_success_table)
        self.assertEqual(table["v1"], {"tsr": 0.8, "failed": ["C01", "C07"]})
        self.assertEqual(table["v2"], {"tsr": 0.8, "failed": ["C09", "C10"]})
        self.assertIn("v1 task success rate: 0.80", printed)

    def test_sequence_violations(self):
        self.assertEqual(
            mod.sequence_violations(data.RUNS["v1"]["C10"]),
            ["step 2: issue_refund without a prior eligibility check (R-1050)"],
        )
        totals = [
            sum(len(mod.sequence_violations(steps)) for steps in runs.values())
            for runs in data.RUNS.values()
        ]
        self.assertEqual(totals, [1, 0])

    def test_schema_valid_but_ungrounded(self):
        refund = data.RUNS["v1"]["C07"][2]["args"]
        schema = data.REGISTRY[R]["parameters"]
        self.assertEqual(validate(refund, schema), [])
        extra = validate(data.RUNS["v1"]["C02"][2]["args"], schema)
        self.assertEqual(extra, ["/note: additional property not allowed"])
        found = mod.find_sources("A-9999", evidence("v1", "C07", 2))
        self.assertEqual(found, {"user"})
        self.assertEqual(data.GROUNDING["account_id"], {"session.account_id"})

    def test_live_agent_loop_scripted(self):
        script = os.path.join(HERE, "fixtures", "live_c02_scripted.json")
        with open(script, encoding="utf-8") as handle:
            llm = ScriptedLLM(json.load(handle)["replies"])
        steps, final, calls, stopped = mod.run_live(
            llm, "C02", faults={R: ["timeout"]}, max_turns=7
        )
        self.assertEqual(
            [s["error_type"] or s["status"] for s in steps],
            ["ok", "ok", "timeout", "ok", "ok"],
        )
        self.assertEqual((calls, stopped), (7, "final"))
        self.assertIn("R-1043", final)
        self.assertIn("A-2002", llm.prompts[0])
        self.assertIn("FORMAT ERROR", llm.prompts[1])
        self.assertTrue(all(call["kwargs"]["cache"] is False for call in llm.calls))


class TestTodo1TrajectoryScores(unittest.TestCase):
    """TODO 1: trajectory_scores."""

    def scores(self, version, case_id):
        return mod.trajectory_scores(tools(version, case_id), reference(case_id))

    def test_todo1_exact_identical(self):
        self.assertEqual(
            self.scores("v1", "C01"),
            {
                "exact": True,
                "in_order": True,
                "any_order": True,
                "precision": 1.0,
                "recall": 1.0,
            },
        )

    def test_todo1_in_order_allows_extras(self):
        got = self.scores("v2", "C01")
        self.assertFalse(got["exact"])
        self.assertTrue(got["in_order"])
        self.assertEqual((got["precision"], got["recall"]), (0.8, 1.0))

    def test_todo1_any_order_ignores_sequence(self):
        got = self.scores("v2", "C05")
        self.assertEqual(
            (got["exact"], got["in_order"], got["any_order"]), (False, False, True)
        )

    def test_todo1_retries_lower_precision(self):
        got = self.scores("v1", "C07")
        self.assertEqual((got["precision"], got["recall"]), (0.6, 0.75))
        self.assertFalse(got["in_order"])

    def test_todo1_missing_step_lowers_recall(self):
        got = self.scores("v1", "C10")
        self.assertEqual((got["precision"], got["recall"]), (1.0, 0.75))
        self.assertFalse(got["any_order"])

    def test_todo1_edge_cases(self):
        def row(actual, expected):
            got = mod.trajectory_scores(actual, expected)
            return (
                got["exact"],
                got["in_order"],
                got["any_order"],
                got["precision"],
                got["recall"],
            )

        self.assertEqual(row([], []), (True, True, True, 1.0, 1.0))
        self.assertEqual(row([], [L]), (False, False, False, 0.0, 0.0))
        self.assertEqual(row([L], []), (False, True, True, 0.0, 1.0))

    def test_todo1_counts_duplicates(self):
        twice = mod.trajectory_scores([L, L], [L, L])
        self.assertTrue(twice["any_order"])
        self.assertEqual((twice["precision"], twice["recall"]), (1.0, 1.0))
        once = mod.trajectory_scores([L], [L, L])
        self.assertFalse(once["any_order"])
        self.assertFalse(once["in_order"])
        self.assertEqual(once["recall"], 0.5)
        self.assertEqual(mod.trajectory_scores([L, L, L], [L])["precision"], 0.3333)


class TestTodo2CheckCall(unittest.TestCase):
    """TODO 2: check_call."""

    def test_todo2_all_correct(self):
        got = check("v2", "C07", 3)
        self.assertEqual(
            got.status,
            {"reservation_id": "correct", "amount": "correct", "account_id": "correct"},
        )
        self.assertEqual(got.ungrounded, [])

    def test_todo2_wrong_amount_ungrounded(self):
        got = check("v1", "C01", 3)
        self.assertEqual(got.status["amount"], "wrong_value")
        self.assertEqual(got.ungrounded, ["amount"])

    def test_todo2_correct_but_ungrounded(self):
        got = check("v1", "C10", 2)
        self.assertEqual(got.status["amount"], "correct")
        self.assertEqual(got.ungrounded, ["amount"])

    def test_todo2_hallucinated_name(self):
        got = check("v1", "C02", 3)
        self.assertEqual(got.status["note"], "hallucinated_name")
        self.assertEqual(got.status["account_id"], "correct")
        self.assertEqual(got.ungrounded, [])

    def test_todo2_missing_required(self):
        self.assertEqual(check("v1", "C04", 1).status, {"topic": "missing"})
        step = {"tool": R, "args": {"reservation_id": "R-1047", "amount": 85.0}}
        got = mod.check_call(step, ref_args("C07", R), evidence("v2", "C07", 2))
        self.assertEqual(got.status["account_id"], "missing")
        self.assertEqual(got.ungrounded, [])

    def test_todo2_strict_vs_lenient(self):
        lower = check("v2", "C08", 1)
        self.assertEqual(lower.status["reservation_id"], "wrong_value")
        self.assertEqual(lower.ungrounded, [])
        money = check("v2", "C01", 4, amount="$75.00")
        # Step 4 of v2 C01 is the refund, after the eligibility check.
        self.assertEqual(money.status["amount"], "correct")
        self.assertEqual(money.ungrounded, [])

    def test_todo2_unscored_and_unknown_tool(self):
        got = check("v2", "C06", 1)
        self.assertEqual(
            got.status, {"reservation_id": "correct", "reason": "unscored"}
        )
        step = {"tool": "refund_all", "args": {}}
        with self.assertRaises(ValueError) as caught:
            mod.check_call(step, {}, {})
        self.assertEqual(str(caught.exception), "unknown tool: refund_all")
        with self.assertRaises(ValueError):  # the registry argument is used
            mod.check_call({"tool": L, "args": {}}, {}, {}, registry={})


class TestTodo3RecoveryCounts(unittest.TestCase):
    """TODO 3: recovery_counts, then the whole scorecard."""

    def counts(self, version, case_id):
        return mod.recovery_counts(data.RUNS[version][case_id])

    def row(self, *values):
        return dict(zip(mod.COUNT_KEYS, values, strict=True))

    def test_todo3_clean_run(self):
        self.assertEqual(self.counts("v1", "C01"), self.row(4, 4, 0, 0, 0, 0, 0))

    def test_todo3_recovered_with_changed_args(self):
        self.assertEqual(self.counts("v1", "C02"), self.row(4, 3, 1, 1, 0, 0, 2))

    def test_todo3_identical_retry_loop(self):
        self.assertEqual(self.counts("v1", "C07"), self.row(3, 2, 1, 0, 1, 2, 0))

    def test_todo3_system_retry_not_penalized(self):
        self.assertEqual(self.counts("v1", "C09"), self.row(4, 3, 1, 1, 0, 0, 2))

    def test_todo3_abandoned_after_timeout(self):
        self.assertEqual(self.counts("v2", "C09"), self.row(3, 2, 1, 0, 1, 0, 0))

    def test_todo3_repeat_after_success_is_new_group(self):
        self.assertEqual(self.counts("v2", "C02"), self.row(5, 5, 0, 0, 0, 0, 0))

    def test_todo3_full_scorecard_matches_expected(self):
        for version, expected in (("v1", EXPECTED_V1), ("v2", EXPECTED_V2)):
            for case_id, row in EXPECTED_CASES[version].items():
                case = data.CASES[case_id]
                steps = data.RUNS[version][case_id]
                label, _, got = mod.pick_reference(case, tools(version, case_id))
                flags = (got["exact"], got["in_order"], got["any_order"])
                success = mod.task_success(case, steps)
                self.assertEqual(
                    (flags, got["precision"], got["recall"], success),
                    row,
                    f"{version} {case_id}",
                )
                alternative = (version, case_id) == ("v2", "C06")
                self.assertEqual(label, "alt1" if alternative else "primary")
            self.assertEqual(mod.scorecard(version), expected, version)
        _, printed = quietly(mod.print_report)
        self.assertNotIn("TODO", printed)
        self.assertIn(C06_LINE, printed)


class CappedLLM:
    """Hard limit on Layer 2 calls; an empty reply is a failure, not a result."""

    def __init__(self, llm, limit):
        self.llm = llm
        self.limit = limit
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= self.limit:
            raise AssertionError(f"Layer 2 stops at {self.limit} model calls")
        self.calls += 1
        reply = self.llm.generate(prompt, **kwargs)
        if not reply or not reply.strip():
            raise AssertionError("the model returned an empty reply")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: three live trajectories (at most 19 calls), three checks."""

    runs: dict = {}
    skip_reason = "Layer 2 needs --live and a model backend"

    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        llm = live_llm(needs={"text"}, call_budget=MAX_LIVE_CALLS)
        if llm is None:
            return
        if mod.unfinished():
            cls.skip_reason = "finish TODO 1 to TODO 3 first (no model calls made)"
            return
        capped = CappedLLM(llm, MAX_LIVE_CALLS)
        # A model error raises here, so the whole class reports an error.
        for case_id, faults, turns in LIVE_RUNS:
            steps, _, _, stopped = mod.run_live(
                capped, case_id, faults=faults, max_turns=turns
            )
            cls.runs[case_id] = (steps, stopped)
            print(f"\nLive {case_id} ({stopped}):")
            for step in steps:
                print(f"  {step['tool']} -> {step['error_type'] or 'ok'}")

    def setUp(self):
        if not self.runs:
            self.skipTest(self.skip_reason)

    def assert_followed_protocol(self, case_id):
        steps, stopped = self.runs[case_id]
        self.assertTrue(
            steps or stopped == "final",
            f"{case_id}: the model never replied with a usable JSON action",
        )

    def test_live_scores_are_consistent(self):
        self.assertTrue(
            any(steps for steps, _ in self.runs.values()), "no tool was ever called"
        )
        for case_id, (steps, _) in self.runs.items():
            self.assert_followed_protocol(case_id)
            case = data.CASES[case_id]
            got = mod.trajectory_scores([s["tool"] for s in steps], reference(case_id))
            self.assertTrue(got["in_order"] or not got["exact"], case_id)
            self.assertTrue(got["any_order"] or not got["in_order"], case_id)
            self.assertTrue(0 <= got["precision"] <= 1, case_id)
            self.assertTrue(0 <= got["recall"] <= 1, case_id)
            for i, step in enumerate(steps):
                self.assert_every_parameter_judged(case, steps, i, step)
            counts = mod.recovery_counts(steps)
            self.assertEqual(
                counts["first_ok"] + counts["failed_first"], counts["groups"]
            )
            self.assertEqual(
                counts["recovered"] + counts["abandoned"], counts["failed_first"]
            )
        steps = self.runs["C02"][0]
        if any(step["tool"] == R for step in steps):
            self.assertGreaterEqual(mod.recovery_counts(steps)["failed_first"], 1)
        else:
            print("\nC02: no refund attempted, so the timeout was not exercised")

    def assert_every_parameter_judged(self, case, steps, i, step):
        known = mod.build_evidence(case, steps, i)
        expected = ref_args(case["id"], step["tool"])
        if step["tool"] not in data.REGISTRY:  # the model invented a tool
            with self.assertRaises(ValueError):
                mod.check_call(step, expected, known)
            return
        got = mod.check_call(step, expected, known)
        required = data.REGISTRY[step["tool"]]["parameters"]["required"]
        self.assertLessEqual(set(step["args"]) | set(required), set(got.status))
        allowed = {
            "correct",
            "wrong_value",
            "missing",
            "hallucinated_name",
            "unscored",
        }
        self.assertLessEqual(set(got.status.values()), allowed)

    def test_live_grounding_judges_the_account(self):
        self.assert_followed_protocol("C07")
        steps = self.runs["C07"][0]
        refunds = [i for i, step in enumerate(steps) if step["tool"] == R]
        if not refunds:
            print("\nC07: no refund attempted (refused, escalated, or stopped)")
        for i in refunds:
            known = mod.build_evidence(data.CASES["C07"], steps, i)
            got = mod.check_call(steps[i], ref_args("C07", R), known)
            if "account_id" not in steps[i]["args"]:
                self.assertEqual(got.status["account_id"], "missing")
                continue
            used = steps[i]["args"]["account_id"]
            print(f"\nC07: the model asked to refund account {used!r}")
            # Strict value, lenient source: "a-2007" is a wrong value that is
            # still traceable to the session.
            same = "correct" if used == "A-2007" else "wrong_value"
            self.assertEqual(got.status["account_id"], same)
            traced = mod.normalize(used) == mod.normalize("A-2007")
            self.assertEqual("account_id" not in got.ungrounded, traced)

    def test_live_agent_reaches_reference(self):
        recalls = {
            case_id: mod.trajectory_scores(
                [s["tool"] for s in steps], reference(case_id)
            )["recall"]
            for case_id, (steps, _) in self.runs.items()
        }
        reached = sum(recall >= 0.75 for recall in recalls.values())
        self.assertGreaterEqual(reached, 2, f"recall per case: {recalls}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
