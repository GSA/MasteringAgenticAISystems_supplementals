"""
Chapter 8.4 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 31 tests. The nine TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds one optional TestLiveSummary test that
calls a real model at most 3 times; without --live, or without any model backend,
it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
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

# The path set-up above has to run first; test methods are named, not documented.
# pylint: disable=wrong-import-position,import-error,missing-function-docstring
import helpline_logs as data  # noqa: E402
from labkit import BackendUnavailable, LabkitError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

LOGS = data.generate_logs()
RUNS = {v: data.by_version(LOGS, v) for v in data.VERSIONS}
with open(os.path.join(HERE, "fixtures", "summaries.json"), encoding="utf-8") as fh:
    SUMMARIES = json.load(fh)

BOUNDS = {
    "completion": (90, None),
    "csat": (80, None),
    "nps": (30, None),
    "ces": (None, 3.0),
    "deflection": (85, 95),
}


def release(completion, partial, failed, deflection, eas, aht, tokens, *survey):
    """One row of the expected-metrics table."""
    csat, nps, ces = survey
    return {
        "n": 1000,
        "completion": completion,
        "partial": partial,
        "failed": failed,
        "deflection": deflection,
        "escalation": round(100 - deflection, 2),
        "escalated_after_success": eas,
        "aht_s": aht,
        "tokens": tokens,
        "csat": csat,
        "nps": nps,
        "ces": ces,
    }


V1_M = release(92.0, 5.0, 3.0, 88.0, 4.35, 207.0, 1870.0, 85.0, 30.0, 2.8)
V2_M = release(98.0, 1.5, 0.5, 82.0, 16.33, 110.5, 1105.0, 68.0, 5.0, 4.5)
V3_M = release(78.2, 13.8, 8.0, 87.0, 2.94, 312.0, 2780.0, 84.0, 30.0, 2.9)
EXPECTED = {"v1": V1_M, "v2": V2_M, "v3": V3_M}
OPERATIONAL_KEYS = [k for k in V1_M if k not in ("csat", "nps", "ces")]


def readout_of(cand_n, rates, cand_rate, adjusted, reversal):
    """An expected segment readout against v1."""
    base = [("lookup", 700, 97.0), ("service", 250, 90.0), ("multistep", 50, 32.0)]
    return {
        "segments": [
            {
                "segment": name,
                "base_n": base_n,
                "base_rate": base_rate,
                "cand_n": n,
                "cand_rate": rate,
                "delta": round(rate - base_rate, 2),
            }
            for (name, base_n, base_rate), n, rate in zip(base, cand_n, rates)
        ],
        "base_rate": 92.0,
        "cand_rate": cand_rate,
        "delta": round(cand_rate - 92.0, 2),
        "adjusted_cand_rate": adjusted,
        "adjusted_delta": round(adjusted - 92.0, 2),
        "reversal": reversal,
    }


READOUT_V2 = readout_of((700, 250, 50), (99.0, 97.2, 88.0), 98.0, 98.0, False)
READOUT_V3 = readout_of((400, 300, 300), (98.0, 92.0, 38.0), 78.2, 93.5, True)


def card(values, flags=(), **statuses):
    """A hand-built Card: every row PASS unless statuses says otherwise."""
    rows = [
        mod.Row(name, values[name], low, high, statuses.get(name, "PASS"))
        for name, (low, high) in BOUNDS.items()
    ]
    return mod.Card(rows, list(flags))


def expected_facts():
    """facts_from() for the expected cards, without needing any TODO."""
    cards = {
        "v1": card(V1_M),
        "v2": card(V2_M, csat="FAIL", nps="FAIL", ces="FAIL", deflection="FAIL"),
        "v3": card(V3_M, completion="FAIL"),
    }
    context = {v: {k: m[k] for k in OPERATIONAL_KEYS} for v, m in EXPECTED.items()}
    return mod.facts_from(cards, {"v2": READOUT_V2, "v3": READOUT_V3}, context)


def statuses_of(result):
    """{metric: status} for a Card."""
    return {row.metric: row.status for row in result.rows}


def live_trials(llm, facts):
    """Layer 2: 2 faithful drafts out of at most 3, one model call per trial.

    A call that fails counts as a failed trial. Nothing here retries.
    """

    def trial():
        try:
            text = mod.executive_summary(llm, facts, cache=False)
        except LabkitError as exc:
            return False, f"model call failed: {exc}"
        problems = mod.summary_problems(text, facts)
        return not problems, problems

    return at_least(2, 3, trial)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_logs_shape(self):
        self.assertEqual(len(LOGS), 3000)
        self.assertEqual(len({r["id"] for r in LOGS}), 3000)
        for version, segments in data.TABLE.items():
            for segment, counts in segments.items():
                cell = [r for r in RUNS[version] if r["segment"] == segment]
                got = (
                    len(cell),
                    sum(r["status"] == "success" for r in cell),
                    sum(r["status"] == "partial" for r in cell),
                    sum(r["status"] == "failed" for r in cell),
                    sum(r["escalated"] for r in cell),
                )
                self.assertEqual(got, counts[:5], f"{version} {segment}")
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        saved = data.write_csv(os.path.join(folder, "logs.csv"))
        with open(saved, newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3000)

    def test_operational_v1_matches_chapter_baseline(self):
        ops = mod.operational(RUNS["v1"])
        self.assertEqual(ops, {k: V1_M[k] for k in OPERATIONAL_KEYS})

    def test_operational_v2_premature_closure_signal(self):
        for version in ("v2", "v3"):
            ops = mod.operational(RUNS[version])
            self.assertEqual(ops, {k: EXPECTED[version][k] for k in OPERATIONAL_KEYS})
        self.assertEqual(mod.operational(RUNS["v2"])["escalated_after_success"], 16.33)

    def test_operational_refuses_empty_or_broken_logs(self):
        empty = mod.operational([])
        self.assertEqual(empty["n"], 0)
        self.assertEqual({v for k, v in empty.items() if k != "n"}, {None})
        good = RUNS["v1"][0]
        for broken in (
            {"status": "Success"},
            {"escalated": None},
            {"tokens": math.nan},
            {"handle_s": -1},
        ):
            with self.assertRaises(ValueError, msg=str(broken)):
                mod.operational([{**good, **broken}])

    def test_unsupported_numbers_fixtures(self):
        facts = expected_facts()
        for name in ("faithful", "unfaithful", "commas"):
            example = SUMMARIES[name]
            self.assertEqual(
                mod.unsupported_numbers(example["text"], facts),
                example["expected"],
                name,
            )

    def test_verdict_rule(self):
        self.assertEqual(mod.verdict(card(V1_M)), "SHIP")
        self.assertTrue(card(V1_M).passed)
        flagged = card(V1_M, flags=["premature_closure"])
        self.assertEqual(mod.verdict(flagged), "DO NOT SHIP (flags: premature_closure)")
        self.assertEqual(
            mod.verdict(card(V3_M, completion="FAIL"), READOUT_V3),
            "SHIP (completion miss explained by traffic mix: adjusted 93.5 >= 90)",
        )
        self.assertEqual(mod.verdict(card(V3_M, completion="FAIL")), "HOLD")
        self.assertEqual(mod.verdict(card(V1_M, csat="FAIL")), "HOLD")
        self.assertEqual(
            mod.verdict(card(V1_M, csat="FAIL", nps="FAIL")),
            "DO NOT SHIP (flags: none)",
        )

    def test_verdict_fails_closed(self):
        self.assertFalse(mod.Card([], []).passed)
        self.assertEqual(mod.verdict(mod.Card([], [])), "DO NOT SHIP (flags: none)")
        # A metric with no row, or a PASS without a usable number, is not a pass.
        short = card(V1_M)
        short.rows = [row for row in short.rows if row.metric != "csat"]
        self.assertEqual(mod.verdict(short), "HOLD")
        self.assertEqual(mod.verdict(card({**V1_M, "csat": math.nan})), "HOLD")
        self.assertFalse(card({**V1_M, "csat": None}).passed)
        # The traffic-mix excuse applies to nothing but a measured completion miss.
        v3 = card(V3_M, completion="FAIL")
        self.assertEqual(
            mod.verdict(card(V3_M, completion="NO DATA"), READOUT_V3), "HOLD"
        )
        self.assertEqual(mod.verdict(card(V1_M, csat="FAIL"), READOUT_V3), "HOLD")
        self.assertTrue(
            mod.verdict(
                card(V3_M, completion="FAIL", csat="FAIL"), READOUT_V3
            ).startswith("DO NOT SHIP")
        )
        level = [{**READOUT_V3["segments"][0], "delta": 0.0}]
        for change in (
            {"reversal": False},
            {"reversal": "yes"},
            {"adjusted_cand_rate": 89.99},
            {"adjusted_cand_rate": math.nan},
            {"adjusted_cand_rate": math.inf},
            {"adjusted_cand_rate": None},
            {"cand_rate": 80.0},  # a readout for some other candidate
            {"delta": 1.0},
            {"segments": []},
            {"segments": level + READOUT_V3["segments"][1:]},
        ):
            self.assertEqual(
                mod.verdict(v3, {**READOUT_V3, **change}), "HOLD", str(change)
            )
        self.assertEqual(mod.verdict(v3, {}), "HOLD")

    def test_summary_check_rejects_unreadable_replies(self):
        facts = expected_facts()
        self.assertEqual(mod.summary_problems(SUMMARIES["faithful"]["text"], facts), [])
        for reply in (
            None,
            "",
            "   ",
            "Looks good. Ship it.",
            "v2 and v3 are both fine.",
            "Ship v3: completion 78.2%, at v1's mix 93.5%.",  # nothing about v2
            SUMMARIES["unfaithful"]["text"],
        ):
            self.assertTrue(mod.summary_problems(reply, facts), repr(reply))

    def test_live_trials_stay_within_three_calls(self):
        facts = expected_facts()
        good = SUMMARIES["faithful"]["text"]
        worst = ScriptedLLM([good, "", "", good])
        passes, runs, _ = live_trials(worst, facts)
        self.assertEqual((passes, runs, len(worst.calls)), (1, 3, 3))
        self.assertEqual(worst.calls[0]["kwargs"], {"cache": False})

        def down(_prompt):
            raise BackendUnavailable("down", "scripted")

        dead = ScriptedLLM(down)
        passes, runs, _ = live_trials(dead, facts)
        self.assertEqual(passes, 0)
        self.assertLessEqual(len(dead.calls), 3)


class TestTodo1Satisfaction(unittest.TestCase):
    """TODO 1: satisfaction."""

    @staticmethod
    def answers(field, scores):
        blank = {"csat": None, "nps": None, "ces": None}
        return [{**blank, "id": f"r{i}", field: s} for i, s in enumerate(scores)]

    def test_todo1_chapter_csat_example(self):
        scores = [5] * 600 + [4] * 250 + [3] * 100 + [2] * 40 + [1] * 10
        got = mod.satisfaction(self.answers("csat", scores))
        self.assertEqual((got["csat"], got["n_csat"]), (85.0, 1000))

    def test_todo1_chapter_nps_example(self):
        chapter = [10] * 450 + [8] * 400 + [3] * 150
        for scores, expected in (
            (chapter, 30.0),
            ([6, 7, 8, 9], 0.0),
            ([9, 10, 6], 33.33),
            ([0, 0], -100.0),
        ):
            got = mod.satisfaction(self.answers("nps", scores))
            self.assertEqual(got["nps"], expected, scores[:4])

    def test_todo1_ces_mean(self):
        got = mod.satisfaction(self.answers("ces", [1, 2, 3, 4]))
        self.assertEqual((got["ces"], got["n_ces"]), (2.5, 4))

    def test_todo1_skips_missing(self):
        got = mod.satisfaction(self.answers("csat", [5, None, 1, None]))
        self.assertEqual((got["csat"], got["n_csat"]), (50.0, 2))
        nothing = {"csat": None, "nps": None, "ces": None}
        nothing.update(n_csat=0, n_nps=0, n_ces=0)
        self.assertEqual((got["nps"], got["n_nps"]), (None, 0))
        self.assertEqual(mod.satisfaction(self.answers("csat", [None])), nothing)
        self.assertEqual(mod.satisfaction([]), nothing)

    def test_todo1_rejects_out_of_scale(self):
        bad = {
            "csat": [0, 6, True, 4.0, "5", math.nan],
            "nps": [-1, 11, 9.5],
            "ces": [0, 8, math.inf],
        }
        for field, values in bad.items():
            for value in values:
                with self.assertRaises(ValueError, msg=f"{field}={value!r}") as caught:
                    mod.satisfaction(self.answers(field, [value]))
                self.assertIn(field, str(caught.exception))
                self.assertIn("r0", str(caught.exception))

    def test_todo1_versions(self):
        for version, expected in EXPECTED.items():
            got = mod.satisfaction(RUNS[version])
            for name in ("csat", "nps", "ces"):
                self.assertEqual(got[name], expected[name], f"{version} {name}")
                self.assertEqual(got[f"n_{name}"], 1000)


class TestTodo2Scorecard(unittest.TestCase):
    """TODO 2: scorecard."""

    def test_todo2_v1_all_pass(self):
        result = mod.scorecard(V1_M)
        self.assertEqual([row.metric for row in result.rows], list(BOUNDS))
        self.assertEqual(set(statuses_of(result).values()), {"PASS"})
        self.assertEqual(result.flags, [])
        self.assertEqual(result.rows[4], mod.Row("deflection", 88.0, 85, 95, "PASS"))

    def test_todo2_v2_guardrails(self):
        result = mod.scorecard(V2_M)
        self.assertEqual(
            statuses_of(result),
            {
                "completion": "PASS",
                "csat": "FAIL",
                "nps": "FAIL",
                "ces": "FAIL",
                "deflection": "FAIL",
            },
        )
        self.assertEqual(result.flags, ["premature_closure", "effort_shifted_to_user"])
        self.assertEqual(
            mod.verdict(result),
            "DO NOT SHIP (flags: premature_closure, effort_shifted_to_user)",
        )

    def test_todo2_bounds_inclusive(self):
        edge = {"completion": 90, "csat": 80, "nps": 30, "ces": 3.0, "deflection": 95}
        self.assertTrue(mod.scorecard(edge).passed)
        self.assertTrue(mod.scorecard({**edge, "deflection": 85}).passed)
        for name, value in (
            ("completion", 89.99),
            ("csat", 79.99),
            ("nps", 29.99),
            ("ces", 3.01),
            ("deflection", 95.01),
            ("deflection", 84.99),
        ):
            got = statuses_of(mod.scorecard({**edge, name: value}))
            self.assertEqual(got[name], "FAIL", f"{name}={value}")

    def test_todo2_chapter_agents_a_b(self):
        a = mod.scorecard({"deflection": 96, "csat": 88, "nps": 35})
        got = statuses_of(a)
        self.assertEqual(got["deflection"], "FAIL")
        self.assertEqual((got["completion"], got["ces"]), ("NO DATA", "NO DATA"))
        self.assertEqual(a.flags, [])
        b = mod.scorecard({"deflection": 96, "csat": 52, "nps": -10})
        self.assertEqual(b.flags, ["suppressed_escalation"])

    def test_todo2_missing_metric_no_flag(self):
        self.assertEqual(mod.scorecard({"completion": 99}).flags, [])
        self.assertEqual(mod.scorecard({"completion": 99, "csat": None}).flags, [])
        self.assertEqual(
            mod.scorecard({**V2_M, "csat": math.nan}).flags, ["effort_shifted_to_user"]
        )

    def test_todo2_unknown_operator_raises(self):
        pattern = [{"name": "odd", "when": [("csat", "==", 80)], "source": "test"}]
        with self.assertRaises(ValueError):
            mod.scorecard(V1_M, patterns=pattern)
        with self.assertRaises(ValueError):
            mod.scorecard({}, patterns=pattern)

    def test_todo2_unusable_values_never_pass(self):
        bad = {
            "completion": [math.nan, math.inf, 150, -1, True, "99"],
            "csat": [math.inf, 100.5, None],
            "nps": [math.inf, 101, -101],
            "ces": [-math.inf, 0, 0.5, 7.5],
            "deflection": [math.nan, 100.01],
        }
        for name, values in bad.items():
            for value in values:
                result = mod.scorecard({**V1_M, name: value})
                self.assertEqual(
                    statuses_of(result)[name], "NO DATA", f"{name}={value!r}"
                )
                self.assertEqual(mod.verdict(result), "HOLD", f"{name}={value!r}")

    def test_todo2_good_axes_never_buy_back_a_failed_limit(self):
        stellar = {
            "completion": 100,
            "csat": 100,
            "nps": 100,
            "ces": 1.0,
            "deflection": 90,
            "tokens": 5000,
        }
        self.assertEqual(mod.verdict(mod.scorecard(stellar), READOUT_V3), "SHIP")
        for name, value in (
            ("csat", 79.99),
            ("nps", 29),
            ("ces", 3.1),
            ("deflection", 99),
        ):
            got = mod.verdict(mod.scorecard({**stellar, name: value}), READOUT_V3)
            self.assertNotEqual(got.split(" (")[0], "SHIP", f"{name}={value}")
        silent = {**stellar, "csat": None, "nps": None, "ces": None}
        self.assertEqual(
            mod.verdict(mod.scorecard(silent), READOUT_V3), "DO NOT SHIP (flags: none)"
        )
        self.assertEqual(
            mod.verdict(mod.scorecard({}), READOUT_V3), "DO NOT SHIP (flags: none)"
        )


class TestTodo3SegmentReadout(unittest.TestCase):
    """TODO 3: segment_readout."""

    def test_todo3_v1_v3_reversal(self):
        got = mod.segment_readout(RUNS["v1"], RUNS["v3"])
        self.assertEqual([s["delta"] for s in got["segments"]], [1.0, 2.0, 6.0])
        self.assertEqual(got, READOUT_V3)

    def test_todo3_v1_v2_no_reversal(self):
        got = mod.segment_readout(RUNS["v1"], RUNS["v2"])
        self.assertEqual([s["delta"] for s in got["segments"]], [2.0, 7.2, 56.0])
        self.assertEqual(got, READOUT_V2)

    def test_todo3_identical_inputs(self):
        got = mod.segment_readout(RUNS["v1"], RUNS["v1"])
        self.assertEqual([s["delta"] for s in got["segments"]], [0.0, 0.0, 0.0])
        self.assertEqual((got["delta"], got["adjusted_delta"]), (0.0, 0.0))
        self.assertFalse(got["reversal"])

    def test_todo3_missing_segment_raises(self):
        easy_only = [r for r in RUNS["v3"] if r["segment"] != "multistep"]
        for base, cand in ((RUNS["v1"], easy_only), (easy_only, RUNS["v1"])):
            with self.assertRaises(ValueError) as caught:
                mod.segment_readout(base, cand)
            self.assertIn("multistep", str(caught.exception))

    def test_todo3_empty_raises(self):
        for base, cand in (([], RUNS["v1"]), (RUNS["v1"], []), ([], [])):
            with self.assertRaises(ValueError):
                mod.segment_readout(base, cand)

    def test_todo3_unknown_segment_raises(self):
        extra = [{**RUNS["v1"][0], "segment": "appeals"}]
        with self.assertRaises(ValueError) as caught:
            mod.segment_readout(RUNS["v1"] + extra, RUNS["v1"] + extra)
        self.assertIn("appeals", str(caught.exception))

    def test_todo3_one_worse_segment_removes_the_mix_excuse(self):
        # Fail 20 v3 lookups: lookup is now 93% against v1's 97%.
        spoiled = [dict(r) for r in RUNS["v3"]]
        lookups = [
            r for r in spoiled if r["segment"] == "lookup" and r["status"] == "success"
        ]
        for record in lookups[:20]:
            record["status"] = "failed"
        got = mod.segment_readout(RUNS["v1"], spoiled)
        self.assertEqual(got["segments"][0]["delta"], -4.0)
        self.assertFalse(got["reversal"])
        self.assertGreaterEqual(got["adjusted_cand_rate"], 90)  # still over the floor
        v3 = card({**V3_M, "completion": got["cand_rate"]}, completion="FAIL")
        self.assertEqual(mod.verdict(v3, got), "HOLD")

    def test_todo3_report_prints_expected_verdicts(self):
        self.assertEqual(mod.release_facts(), expected_facts())
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            mod.report()
        printed = buffer.getvalue()
        self.assertNotIn("TODO", printed)
        for line in (
            "VERDICT v1: SHIP (baseline)",
            "VERDICT v2: DO NOT SHIP (flags: premature_closure, "
            "effort_shifted_to_user)",
            "VERDICT v3: SHIP (completion miss explained by traffic mix: "
            "adjusted 93.5 >= 90)",
        ):
            self.assertIn(line, printed.splitlines())


class TestLiveSummary(unittest.TestCase):
    """Layer 2 (optional): a real model, at most 3 calls, no cache."""

    def test_live_summary_is_faithful(self):
        llm = live_llm(needs={"text"}, call_budget=6)
        if llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")
        try:
            facts = mod.release_facts()
        except NotImplementedError as exc:
            self.skipTest(f"finish {exc} first")
        passes, runs, details = live_trials(llm, facts)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
