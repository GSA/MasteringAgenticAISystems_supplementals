"""
Chapter 7.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 26 tests. The five TestGuided* tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit; test_todo_scorecard_rows needs all four. Layer 2 adds
two TestLive tests that call a real model (at most 12 calls). They are not part
of success: without --live, or without a model backend, they are skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.errors import BackendUnavailable  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import voice_checks as checks  # noqa: E402
import voice_data as data  # noqa: E402

mod = load_impl()
U = data.UTTERANCES

REF_WORDS = {"U1": 11, "U2": 8, "U3": 7, "U4": 9, "U5": 10, "U6": 9}
RANK1_SDI = {
    "U1": (1, 0, 1),
    "U2": (2, 0, 1),
    "U3": (1, 0, 1),
    "U4": (0, 0, 0),
    "U5": (1, 0, 0),
    "U6": (0, 0, 0),
}
# policy -> (latency per call U1..U6, p50, max, natural/acceptable/sluggish, wasted)
LATENCY = {
    ("final", 0.9): ((700, 680, 660, 660, 680, 640), 660, 700, (0, 6, 0), 0),
    ("early", 0.9): ((400, 680, 360, 360, 680, 340), 360, 680, (4, 2, 0), 1),
    ("early", 0.6): ((700, 680, 360, 660, 680, 340), 660, 700, (2, 4, 0), 4),
    ("offline", 0.9): ((1200,) * 6, 1200, 1200, (0, 0, 6), 0),
}
# name, errors, term misses, false terms, p50, max, bands, wasted
SCORECARD = [
    ("streaming, no boost, wait for final", 8, 3, 0, 660, 700, (0, 6, 0), 0),
    ("streaming, boost 20, wait for final", 3, 1, 0, 660, 700, (0, 6, 0), 0),
    ("streaming, boost 20, early commit >= 0.90", 3, 1, 0, 360, 680, (4, 2, 0), 1),
    ("streaming, boost 20, early commit >= 0.60", 3, 1, 0, 660, 700, (2, 4, 0), 4),
    ("offline batch, no boost", 7, 3, 0, 1200, 1200, (0, 0, 6), 0),
]


def rank1(uid):
    """The recognizer's first guess for one call."""
    return U[uid]["nbest"][0]["text"]


def timing(uid, *args, **kwargs):
    """turn_latency for one recorded call."""
    return mod.turn_latency(U[uid]["events"], U[uid]["speech_end_ms"], *args, **kwargs)


def quietly(function, *args, **kwargs):
    """Call a printing function and return (result, printed text)."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = function(*args, **kwargs)
    return result, buffer.getvalue()


# One live trial each. A failed call or unreadable reply is a failed trial.
def trial_distance(llm):
    """The model reports the distance the transcript says, even a wrong one."""
    got, reason = mod.read_slots(llm, rank1("U5"))
    return got is not None and got["distance_ft"] == 15, got or reason


def trial_item(llm):
    """With the boosted transcript, the model names the right part."""
    text = mod.rescore_nbest(U["U2"]["nbest"], data.BOOSTED_TERMS, 20)["text"]
    got, reason = mod.read_slots(llm, text)
    named = got is not None and "backflow preventer" in (got["item"] or "").lower()
    return named, got or reason


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_dataset_shape(self):
        self.assertEqual(list(U), ["U1", "U2", "U3", "U4", "U5", "U6"])
        self.assertEqual(len(data.BOOSTED_TERMS), 5)
        self.assertIn("synthetic", data.PRODUCER)
        for uid, utt in U.items():
            self.assertGreaterEqual(len(utt["nbest"]), 2, uid)
            times = [event["t_ms"] for event in utt["events"]]
            self.assertEqual(times, sorted(times), uid)
            finals = [e for e in utt["events"] if e["is_final"]]
            self.assertEqual(len(finals), 1, uid)
            self.assertEqual(finals[0]["transcript"], rank1(uid), uid)
        checks.check_utterances(U)

    def test_naive_wer_counts(self):
        report, printed = quietly(mod.naive_wer_report)
        self.assertEqual(
            report["per_utterance"],
            {"U1": 2, "U2": 3, "U3": 2, "U4": 0, "U5": 1, "U6": 1},
        )
        self.assertEqual((report["errors"], report["n_ref"]), (9, 54))
        self.assertEqual(report["verbatim_u5"], 4)
        self.assertIn("9/54 = 16.7%", printed)

    def test_band_edges(self):
        self.assertEqual(mod.band(400), "natural")
        self.assertEqual(mod.band(401), "acceptable")
        self.assertEqual(mod.band(1000), "acceptable")
        self.assertEqual(mod.band(1001), "sluggish")
        offline, printed = quietly(mod.latency_budget)
        self.assertEqual(offline, 1200)
        self.assertIn("240-300 ms", printed)
        self.assertIn("SLUGGISH", printed)


class TestGuidedFailClosed(unittest.TestCase):
    """Provided checks: bad data or a bad model reply never counts as a pass."""

    def test_bad_inputs_are_refused(self):
        def broken(change):
            calls = copy.deepcopy(U)
            change(calls["U1"])
            return calls

        cases = {
            "no turns": {},
            "no timing": broken(lambda u: u.pop("speech_end_ms")),
            "negative time": broken(lambda u: u["events"][0].update(t_ms=-1)),
            "NaN time": broken(lambda u: u["events"][-1].update(t_ms=math.nan)),
            "missing time": broken(lambda u: u["events"][1].pop("t_ms")),
            "no final": broken(lambda u: u["events"].pop()),
            "infinite score": broken(lambda u: u["nbest"][0].update(lm=math.inf)),
        }
        for label, calls in cases.items():
            for function in (mod.scorecard, mod.boost_sweep):
                with self.subTest(case=label, function=function.__name__):
                    with self.assertRaises(ValueError):
                        quietly(function, utterances=calls)
        for bad in (-1, math.nan, math.inf, None):
            with self.subTest(latency=bad), self.assertRaises(ValueError):
                mod.band(bad)
        with self.assertRaises(ValueError):
            mod.p50([])

    def test_unreadable_model_reply_never_passes(self):
        # Worst case per live test: 3 trials of 2 calls, and only 1 trial passes.
        good = '{"item": "water main", "issue": "break", "distance_ft": 15}'
        llm = ScriptedLLM(["no", "no", "no", good, "no", "no"])
        passes, runs, _ = at_least(2, 3, lambda: trial_distance(llm))
        self.assertEqual((passes, runs, len(llm.calls)), (1, 3, 6))

        def unreachable(_prompt):
            raise BackendUnavailable("no server", "scripted")

        passes, _, _ = at_least(2, 3, lambda: trial_distance(ScriptedLLM(unreachable)))
        self.assertEqual(passes, 0)
        expected = U["U4"]["slots"]  # every field is null in the reference
        self.assertEqual(set(mod.compare_slots(expected, None).values()), {"DIFF"})
        self.assertEqual(set(mod.compare_slots(expected, {}).values()), {"DIFF"})
        rows, printed = quietly(mod.slot_demo, None)
        self.assertEqual(rows, [])
        self.assertIn("SKIP", printed)


class TestTodo1Normalize(unittest.TestCase):
    """TODO 1: normalize."""

    def test_todo1_u6_reference(self):
        self.assertEqual(
            mod.normalize(U["U6"]["reference"]),
            "mister okafor said to call if the meter spins".split(),
        )
        self.assertEqual(mod.normalize("Mister O'Kafor"), ["mister", "o'kafor"])

    def test_todo1_written_forms_share_one_word(self):
        self.assertEqual(mod.normalize("50 ft"), ["50", "feet"])
        # NFKC turns full-width letters into plain ones before anything else.
        self.assertEqual(mod.normalize("ＦＴ."), ["feet"])

    def test_todo1_never_converts_digits(self):
        self.assertEqual(mod.normalize("Fifty"), ["fifty"])
        self.assertEqual(mod.normalize("2019."), ["2019"])

    def test_todo1_punctuation_only_is_empty(self):
        self.assertEqual(mod.normalize("?!"), [])
        self.assertEqual(mod.normalize("  "), [])


class TestTodo2Align(unittest.TestCase):
    """TODO 2: align."""

    def test_todo2_identical_has_no_errors(self):
        result = mod.align(["a", "b"], ["a", "b"])
        self.assertEqual((result.errors, result.wer, result.n_ref), (0, 0.0, 2))
        self.assertEqual(result.ops, [("=", "a", "a"), ("=", "b", "b")])

    def test_todo2_counts_on_the_recorded_calls(self):
        for uid, utt in U.items():
            result = mod.align(
                mod.normalize(utt["reference"]), mod.normalize(rank1(uid))
            )
            self.assertEqual(result.n_ref, REF_WORDS[uid], uid)
            self.assertEqual(
                (result.subs, result.dels, result.ins), RANK1_SDI[uid], uid
            )
        u2 = mod.align(mod.normalize(U["U2"]["reference"]), mod.normalize(rank1("U2")))
        self.assertAlmostEqual(u2.wer, 0.375)
        self.assertEqual(
            u2.ops[3:7],
            [
                ("=", "a", "a"),
                ("I", None, "backlog"),
                ("S", "backflow", "prevent"),
                ("S", "preventer", "her"),
            ],
        )
        verbatim = mod.align(
            mod.normalize(U["U5"]["reference"]), mod.normalize(data.VERBATIM_U5)
        )
        self.assertEqual(verbatim.errors, 1)  # "fifty" is still not "50"

    def test_todo2_ties_prefer_substitution(self):
        # Both pairs also cost 2 as one deletion plus one insertion.
        for ref, hyp in ((["a", "b"], ["b", "c"]), (["b", "c"], ["a", "b"])):
            result = mod.align(ref, hyp)
            self.assertEqual((result.subs, result.dels, result.ins), (2, 0, 0))
        dropped = mod.align(["a", "a"], ["a"])
        self.assertEqual(dropped.ops, [("D", "a", None), ("=", "a", "a")])

    def test_todo2_wer_can_exceed_one(self):
        self.assertEqual(mod.align(["yes"], ["yes", "yes", "yes"]).wer, 2.0)

    def test_todo2_empty_reference_raises(self):
        with self.assertRaises(ValueError):
            mod.align([], ["anything"])


class TestTodo3Rescore(unittest.TestCase):
    """TODO 3: rescore_nbest, and the sweep built on it."""

    def rescore(self, uid, boost):
        return mod.rescore_nbest(U[uid]["nbest"], data.BOOSTED_TERMS, boost)

    def test_todo3_no_boost_keeps_rank_one(self):
        for uid in U:
            self.assertEqual(self.rescore(uid, 0)["text"], rank1(uid), uid)
        nbest = [{"text": "hydrant", "acoustic": -1.0, "lm": -2.0}]
        best = mod.rescore_nbest(nbest, ["hydrant"], 5)
        self.assertEqual((best["score"], best["boost_hits"]), (2.0, 1))
        self.assertEqual(
            nbest,
            [{"text": "hydrant", "acoustic": -1.0, "lm": -2.0}],
            "rescore_nbest must return a copy and leave the input alone",
        )
        with self.assertRaises(ValueError):
            mod.rescore_nbest([], data.BOOSTED_TERMS, 10)
        with self.assertRaises(ValueError):
            self.rescore("U1", math.nan)
        with self.assertRaises(ValueError):
            mod.rescore_nbest([{"text": "a", "acoustic": math.nan, "lm": -1}], [], 0)

    def test_todo3_boost_flips_u1(self):
        self.assertEqual(self.rescore("U1", 5)["text"], rank1("U1"))
        best = self.rescore("U1", 10)
        self.assertEqual(best["text"], U["U1"]["reference"])
        self.assertEqual((best["boost_hits"], best["score"]), (1, -28.5))

    def test_todo3_a_tie_keeps_the_earlier_rank(self):
        best = self.rescore("U2", 10)
        self.assertEqual(best["text"], rank1("U2"))
        self.assertEqual((best["boost_hits"], best["score"]), (0, -33.0))
        self.assertEqual(self.rescore("U2", 10.5)["text"], U["U2"]["reference"])
        pair = [
            {"text": "hydrant by the hydrant", "acoustic": -4.0, "lm": -4.0},
            {"text": "high rent by the gate", "acoustic": -5.0, "lm": -4.0},
        ]
        self.assertEqual(mod.rescore_nbest(pair, ["hydrant"], 1)["boost_hits"], 2)
        down = mod.rescore_nbest(pair, ["hydrant"], -5)
        self.assertEqual(down["text"], "high rent by the gate")

    def test_todo3_too_much_boost_flips_u4(self):
        self.assertEqual(self.rescore("U4", 25)["text"], rank1("U4"))  # exact tie
        self.assertIn("hydrant", self.rescore("U4", 40)["text"])

    def test_todo3_boost_sweep_numbers(self):
        rows = mod.sweep_rows()
        self.assertEqual([r["boost"] for r in rows], [0, 5, 10, 20, 40])
        self.assertEqual([r["errors"] for r in rows], [8, 8, 6, 3, 5])
        self.assertEqual([r["misses"] for r in rows], [3, 3, 2, 1, 1])
        self.assertEqual([r["false_alarms"] for r in rows], [0, 0, 0, 0, 1])
        self.assertEqual({(r["n_ref"], r["ref_terms"]) for r in rows}, {(54, 3)})
        self.assertEqual(
            [f"{r['errors'] / r['n_ref']:.1%}" for r in rows],
            ["14.8%", "14.8%", "11.1%", "5.6%", "9.3%"],
        )
        self.assertEqual(
            [r["change"] for r in rows],
            [
                "none",
                "none",
                "U1 fixed; U2 tie at -33.0, earlier rank kept",
                "U1 fixed; U2 fixed",
                "U1 fixed; U2 fixed; U4 broken (S1 D1 I0)",
            ],
        )
        offline = mod.corpus_score({uid: u["offline"] for uid, u in U.items()}, U)
        self.assertEqual((offline["errors"], offline["misses"]), (7, 3))
        self.assertEqual(f"{offline['errors'] / offline['n_ref']:.1%}", "13.0%")
        per_turn = [
            mod.align(mod.normalize(u["reference"]), mod.normalize(rank1(uid))).wer
            for uid, u in U.items()
        ]
        # Averaging per-call rates is a different (and unweighted) number.
        self.assertEqual(f"{sum(per_turn) / len(per_turn):.1%}", "15.7%")


class TestTodo4Latency(unittest.TestCase):
    """TODO 4: turn_latency."""

    def test_todo4_wait_for_final(self):
        turn = timing("U1")
        self.assertEqual((turn.agent_start_ms, turn.first_audio_ms), (2900, 3300))
        self.assertEqual((turn.latency_ms, turn.band), (700, "acceptable"))
        self.assertEqual((turn.restarted, turn.wasted_llm_calls), (False, 0))

    def test_todo4_early_commit_waits_for_the_final(self):
        turn = timing("U1", "early", 0.9)
        self.assertEqual((turn.agent_start_ms, turn.first_audio_ms), (2450, 3000))
        self.assertEqual((turn.latency_ms, turn.band), (400, "natural"))
        self.assertFalse(turn.restarted)
        slow_llm = timing("U1", "early", 0.9, llm_ms=600)
        self.assertEqual(slow_llm.latency_ms, 550)

    def test_todo4_changed_final_forces_a_restart(self):
        turn = timing("U5", "early", 0.9)
        self.assertEqual((turn.agent_start_ms, turn.latency_ms), (2780, 680))
        self.assertEqual((turn.restarted, turn.wasted_llm_calls), (True, 1))
        self.assertIn("15 feet", turn.committed_text)

    def test_todo4_no_stable_interim_behaves_like_final(self):
        turn = timing("U2", "early", 0.9)
        self.assertEqual((turn.latency_ms, turn.wasted_llm_calls), (680, 0))
        self.assertFalse(turn.restarted)

    def test_todo4_refuses_bad_input(self):
        events = U["U1"]["events"]
        no_final = events[:-1]
        backwards = [events[1], events[0], events[-1]]
        negative = [dict(events[0], t_ms=-5), events[-1]]
        untimed = [{k: v for k, v in events[-1].items() if k != "t_ms"}]
        for label, args, kwargs in (
            ("no events", ([], 2600), {}),
            ("no final", (no_final, 2600), {}),
            ("times go backwards", (backwards, 2600), {}),
            ("unknown policy", (events, 2600), {"policy": "sometimes"}),
            ("negative event time", (negative, 2600), {}),
            ("missing event time", (untimed, 2600), {}),
            ("missing speech end", (events, None), {}),
            ("NaN speech end", (events, math.nan), {}),
            ("speech end after the audio", (events, 9000), {}),
            ("missing LLM time", (events, 2600), {"llm_ms": None}),
            ("negative TTS time", (events, 2600), {"tts_first_ms": -100}),
            ("infinite LLM time", (events, 2600), {"llm_ms": math.inf}),
            ("zero stability bar", (events, 2600), {"min_stability": 0}),
        ):
            with self.assertRaises(ValueError, msg=label):
                mod.turn_latency(*args, **kwargs)

    def test_todo4_policy_summary(self):
        for (policy, threshold), expected in LATENCY.items():
            latencies, p50, worst, bands, wasted = expected
            summary = mod.latency_summary(policy, threshold)
            with self.subTest(policy=policy, threshold=threshold):
                self.assertEqual(tuple(summary["latencies"].values()), latencies)
                self.assertEqual((summary["p50"], summary["max"]), (p50, worst))
                self.assertEqual(tuple(summary[name] for name in mod.BANDS), bands)
                self.assertEqual(summary["wasted"], wasted)


class TestTodoScorecard(unittest.TestCase):
    """All four TODOs together."""

    def test_todo_scorecard_rows(self):
        rows = mod.scorecard_rows()
        found = [
            (
                r["name"],
                r["errors"],
                r["misses"],
                r["false_alarms"],
                r["p50"],
                r["max"],
                tuple(r[name] for name in mod.BANDS),
                r["wasted"],
            )
            for r in rows
        ]
        self.assertEqual(found, SCORECARD)
        self.assertEqual({(r["n_ref"], r["ref_terms"]) for r in rows}, {(54, 3)})
        self.assertEqual(
            mod.remaining_errors(20),
            [
                "U3: said 'hydrant', recognizer wrote 'high rant' "
                "(this turn's WER 29%)",
                "U5: said '50', recognizer wrote '15' (this turn's WER 10%)",
            ],
        )


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 12 calls, no cache. Optional."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=12)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_distance_follows_transcript(self):
        passes, runs, details = at_least(2, 3, lambda: trial_distance(self.llm))
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_boosted_item(self):
        passes, runs, details = at_least(2, 3, lambda: trial_item(self.llm))
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
