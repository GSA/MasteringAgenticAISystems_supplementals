"""
Chapter 9.8 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 32 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 12 calls); without --live, or without any model backend, they are
reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import unittest
from collections import Counter
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
from labkit import LabkitError  # noqa: E402
from labkit.jsonutil import json_with_retries  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import register_data as data  # noqa: E402

mod = load_impl()
R = {risk["id"]: risk for risk in data.REGISTER}
VALID_IDS = [f"R-0{n}" for n in range(1, 10)]
FEATURE = "document_followup"


def fixture_text(name):
    """The proposals in a fixture file, as the JSON text a model would send."""
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.dumps(json.load(handle)["proposals"])


def risk(risk_id, **changes):
    """A private copy of one register entry with some fields replaced."""
    entry = copy.deepcopy(R[risk_id])
    entry.update(changes)
    return entry


def with_control(**changes):
    """R-01 with only its first mitigation, changed as given."""
    entry = risk("R-01")
    entry["mitigations"] = [dict(entry["mitigations"][0], **changes)]
    return entry


def codes(entry):
    """How often validate_risk reports each error code."""
    return Counter(message.split()[0] for message in mod.validate_risk(entry))


def assess(risk_id, readings=None, today=data.TODAY):
    return mod.assess_risk(
        R[risk_id],
        data.READINGS if readings is None else readings,
        data.POLICY,
        today,
    )


def short(items):
    """'ISO A.2' -> 'A.2', 'EU-9' -> 9, so that expected values stay readable."""
    return [i[4:] if i.startswith("ISO ") else int(i[3:]) for i in items]


class TestGuided(unittest.TestCase):
    """The provided functions and data. These pass from the start."""

    def test_catalog_has_72_subcategories(self):
        counts = Counter(ref.split()[0] for ref in mod.CATALOG)
        self.assertEqual(
            dict(counts), {"GOVERN": 19, "MAP": 18, "MEASURE": 22, "MANAGE": 13}
        )
        self.assertEqual(len(mod.CATALOG), 72)

    def test_normalize_ref_variants(self):
        self.assertEqual(mod.normalize_ref("MS-2.10"), "MEASURE 2.10")
        self.assertEqual(mod.normalize_ref(" map 5.1 "), "MAP 5.1")
        self.assertEqual(mod.normalize_ref("MP-5.1-001"), "MAP 5.1")
        self.assertEqual(mod.normalize_ref("MAP 6.1"), "MAP 6.1")
        self.assertNotIn("MAP 6.1", mod.CATALOG)
        for junk in ("MAP6", "MEASURE 2", "ISO 6.1", "", None, 2.1):
            self.assertIsNone(mod.normalize_ref(junk), repr(junk))

    def test_eu_tiers(self):
        features = data.PROFILE["features"]
        self.assertEqual(
            [mod.eu_tier(f) for f in features.values()],
            ["transparency", "high", "minimal", "high"],
        )
        self.assertEqual(mod.eu_obligations(features["public_chat"]), ["EU-50"])
        self.assertEqual(mod.eu_obligations(features["inspection_scheduler"]), [])
        high = [9, 10, 11, 12, 13, 14, 15, 27]
        self.assertEqual(
            short(mod.eu_obligations(features["eligibility_prescreen"])), high
        )
        self.assertEqual(
            short(mod.eu_obligations(features["document_followup"])), high + [50]
        )

    def test_data_files_use_known_ids(self):
        self.assertEqual(len(data.LABELS), 29)
        self.assertLessEqual(set(data.LABELS), mod.CATALOG)
        categories = {ref.rsplit(".", 1)[0] for ref in mod.CATALOG}
        self.assertLessEqual(categories, set(data.CROSSWALK))
        self.assertLessEqual(set(data.CROSSWALK) - categories, mod.CATALOG)
        for row in data.CROSSWALK.values():
            self.assertLessEqual(set(row["eu"]), set(data.EU_LABELS))
            for code in row["iso"]:
                if "A." in code:
                    self.assertIn(code, data.ANNEX_A)
        self.assertEqual(
            mod.check_scale(R["R-10"]),
            ["E_SCALE likelihood='high' must be an integer 1-5"],
        )


class TestTodo1Validate(unittest.TestCase):
    """TODO 1: validate_risk."""

    def test_todo1_valid_register_risks_pass(self):
        for risk_id in VALID_IDS:
            self.assertEqual(mod.validate_risk(R[risk_id]), [], risk_id)

    def test_todo1_seeded_defects(self):
        self.assertEqual(codes(R["R-10"]), Counter(["E_SCALE", "E_REF", "E_OWNER"]))
        self.assertEqual(codes(R["R-11"]), Counter(["E_REF", "E_MEASURABLE"]))
        self.assertEqual(codes(R["R-12"]), Counter(["E_MISSING", "E_TREATMENT"]))

    def test_todo1_invented_ids_rejected(self):
        for ref in ("MEASURE 2.14", "MAP 6.1", "GOVERN 7.1", "ISO 6.1", 21):
            self.assertEqual(
                codes(risk("R-01", rmf_refs=[ref])), Counter(["E_REF"]), ref
            )
        self.assertEqual(codes(risk("R-01", rmf_refs=["MS-2.10"])), Counter())
        self.assertEqual(codes(risk("R-01", rmf_refs=[])), Counter(["E_REF"]))
        self.assertEqual(
            codes(risk("R-01", rmf_refs=["MAP 6.1", "MAP 1.1", "MAP 7.1"])),
            Counter({"E_REF": 2}),
        )

    def test_todo1_measurable_rules(self):
        self.assertEqual(codes(with_control()), Counter())
        good = {"op": ">=", "value": 95, "unit": "%"}
        bad = [
            {"metric": "answer accuracy"},
            {"metric": None},
            {"target": dict(good, op="approximately")},
            {"target": dict(good, value="low")},
            {"target": dict(good, value=True)},
            {"target": dict(good, value=float("nan"))},
            {"target": dict(good, value=float("inf"))},
            {"target": dict(good, unit="units")},
            {"review_every_days": 0},
            {"review_every_days": 400},
        ]
        for change in bad:
            self.assertEqual(
                codes(with_control(**change)), Counter(["E_MEASURABLE"]), change
            )
        for change in ({"reduces_likelihood": 5}, {"reduces_impact": True}):
            self.assertEqual(
                codes(with_control(**change)), Counter(["E_REDUCTION"]), change
            )

    def test_todo1_owner_must_be_role(self):
        for owner in ("Data Team", "", None, "ml engineer"):
            self.assertEqual(
                codes(with_control(owner=owner)), Counter(["E_OWNER"]), owner
            )

    def test_todo1_accept_needs_acceptance(self):
        entry = risk("R-07")
        self.assertEqual(mod.validate_risk(entry), [])
        del entry["acceptance"]
        self.assertEqual(codes(entry), Counter(["E_ACCEPT"]))
        for acceptance in (
            {"approver": "CFO", "accepted_until": "2027-03-31"},
            {"approver": "Program Director", "accepted_until": "next spring"},
            {"approver": "Program Director"},
            "approved by the director",
        ):
            self.assertEqual(
                codes(risk("R-07", acceptance=acceptance)),
                Counter(["E_ACCEPT"]),
                acceptance,
            )

    def test_todo1_messy_input_never_raises(self):
        for junk in ([], None, "R-01", 7):
            self.assertEqual(
                mod.validate_risk(junk), ["E_MISSING risk is not an object"]
            )
        self.assertEqual(codes({}), Counter({"E_MISSING": 10}))
        empty = dict.fromkeys(R["R-01"])
        self.assertIn("E_SCALE", codes(empty))
        self.assertIn("E_FEATURE", codes(empty))
        messy = [
            risk("R-01", rmf_refs="MAP 5.1"),
            risk("R-01", mitigations="none"),
            risk("R-01", feature=["public_chat"], category={}, treatment=[]),
            risk("R-01", affected=[{}], rmf_refs=[{}, None]),
            with_control(target=[95], owner={}),
            with_control(target={"op": [], "value": [], "unit": {}}),
            risk("R-07", acceptance={"approver": [], "accepted_until": 3}),
        ]
        for entry in messy:
            self.assertTrue(mod.validate_risk(entry), entry)

    def test_todo1_triage_with_scripted_model(self):
        llm = ScriptedLLM(
            [
                fixture_text("proposals_document_followup.json"),
                fixture_text("repair_reply.json"),
            ]
        )
        result = mod.propose_and_triage(llm, FEATURE, cache=False)
        self.assertEqual(len(result["accepted"]), 5)
        self.assertEqual(len(result["rejected"]), 1)
        self.assertEqual(result["calls"], 2)
        self.assertIsNone(result["repair_error"])
        entry, errors = result["rejected"][0]
        self.assertEqual(entry["id"], "P-05")
        self.assertEqual([e.split()[0] for e in errors], ["E_MEASURABLE"])
        self.assertIn("E_REF", llm.prompts[1])

    def test_todo1_missing_or_loose_values_are_rejected(self):
        for key in ("likelihood", "impact", "affected", "rmf_refs"):
            entry = risk("R-01")
            del entry[key]
            self.assertEqual(codes(entry), Counter(["E_MISSING"]), key)
        no_owner = risk("R-01")
        del no_owner["mitigations"][0]["owner"]
        self.assertEqual(codes(no_owner), Counter(["E_OWNER"]))
        for score in (0, 6, True, 3.0, "3"):
            self.assertEqual(
                codes(risk("R-01", impact=score)), Counter(["E_SCALE"]), score
            )
        self.assertEqual(
            codes(risk("R-01", affected=["Applicants"])), Counter(["E_AFFECTED"])
        )
        self.assertEqual(
            codes(risk("R-01", mitigations=["monitor closely"])),
            Counter(["E_MITIGATION"]),
        )
        twice = risk("R-01")
        twice["mitigations"][1]["id"] = "M-01a"
        self.assertEqual(codes(twice), Counter(["E_MITIGATION"]))
        self.assertEqual(codes(with_control(action="")), Counter(["E_MISSING"]))

    def test_todo1_model_cannot_sign_off_or_borrow_evidence(self):
        signed = risk("R-07", source="human")
        borrowed = risk("R-01")
        result = mod.propose_and_triage(None, FEATURE, [signed, borrowed])
        self.assertEqual(result["calls"], 0)
        self.assertEqual([e["id"] for e in result["accepted"]], ["P-02"])
        draft = result["accepted"][0]
        self.assertEqual(draft["source"], "model")
        self.assertEqual(
            [m["id"] for m in draft["mitigations"]], ["P-02-M1", "P-02-M2"]
        )
        _, errors = result["rejected"][0]
        self.assertEqual([e.split()[0] for e in errors], ["E_ACCEPT"])

    def test_todo1_failed_repair_leaves_entries_rejected(self):
        llm = ScriptedLLM(
            [fixture_text("proposals_document_followup.json"), "sorry", "sorry"]
        )
        result = mod.propose_and_triage(llm, FEATURE, cache=False)
        self.assertEqual(result["repair_error"], "JSONError")
        self.assertEqual(len(result["accepted"]), 4)
        self.assertEqual(len(result["rejected"]), 2)


class TestTodo2Status(unittest.TestCase):
    """TODO 2: mitigation_status."""

    controls = {
        m["id"]: m
        for entry in data.REGISTER
        for m in entry["mitigations"]
        if entry["id"] in VALID_IDS
    }

    def status(self, name, today=data.TODAY, readings=None):
        return mod.mitigation_status(
            self.controls[name],
            data.READINGS if readings is None else readings,
            today,
        )

    def test_todo2_statuses_of_the_register(self):
        expected = {
            "M-01a": "effective",
            "M-01b": "effective",
            "M-02a": "effective",
            "M-02b": "stale",
            "M-03a": "failing",
            "M-04a": "effective",
            "M-04b": "effective",
            "M-05a": "effective",
            "M-08a": "no_data",
        }
        self.assertEqual({n: self.status(n) for n in self.controls}, expected)

    def test_todo2_latest_reading_wins(self):
        self.assertEqual(self.status("M-01a"), "effective")
        self.assertEqual(self.status("M-01a", date(2026, 11, 20)), "failing")
        backwards = list(reversed(data.READINGS))
        self.assertEqual(self.status("M-01a", readings=backwards), "effective")

    def test_todo2_future_readings_are_ignored(self):
        self.assertEqual(self.status("M-03a"), "failing")
        self.assertEqual(self.status("M-03a", date(2026, 12, 6)), "effective")
        self.assertEqual(self.status("M-01a", date(2026, 11, 9)), "no_data")

    def test_todo2_review_period_boundary(self):
        self.assertEqual(self.status("M-02b", date(2026, 11, 14)), "failing")
        self.assertEqual(self.status("M-02b", date(2026, 11, 15)), "stale")

    def test_todo2_conflicting_readings_do_not_pass(self):
        day = date(2026, 11, 30)
        for pair in ((96, 80), (80, 96)):
            readings = [("M-01a", day, value) for value in pair]
            self.assertEqual(self.status("M-01a", readings=readings), "failing")


class TestTodo3Assess(unittest.TestCase):
    """TODO 3: assess_risk."""

    def test_todo3_inherent_scores_and_bands(self):
        expected = [12, 15, 12, 12, 12, 12, 12, 16, 6]
        results = [assess(risk_id) for risk_id in VALID_IDS]
        self.assertEqual([r.inherent for r in results], expected)
        names = {12: "High", 15: "Very high", 16: "Very high", 6: "Moderate"}
        self.assertEqual(
            [r.inherent_band for r in results], [names[s] for s in expected]
        )

    def test_todo3_residual_uses_only_effective(self):
        first = assess("R-01")
        self.assertEqual(
            (first.residual_likelihood, first.residual_impact, first.residual),
            (2, 2, 4),
        )
        self.assertEqual(
            [assess(i).residual for i in VALID_IDS],
            [4, 5, 12, 3, 4, 12, 12, 16, 6],
        )
        self.assertEqual(assess("R-08").statuses, {"M-08a": "no_data"})
        self.assertEqual(
            [assess(i).decision for i in VALID_IDS],
            [
                "within_appetite",
                "blocked",
                "action_required",
                "within_appetite",
                "within_appetite",
                "action_required",
                "accepted_exception",
                "action_required",
                "action_required",
            ],
        )

    def test_todo3_hard_limit(self):
        blocked = assess("R-02")
        self.assertEqual((blocked.residual, blocked.decision), (5, "blocked"))
        fresh = data.READINGS + [("M-02b", date(2026, 11, 30), 9)]
        cleared = assess("R-02", fresh)
        self.assertEqual((cleared.residual, cleared.decision), (3, "within_appetite"))
        accepted = risk(
            "R-02",
            treatment="accept",
            acceptance={
                "approver": "AI Governance Board",
                "accepted_until": "2027-06-30",
            },
        )
        result = mod.assess_risk(accepted, data.READINGS)
        self.assertEqual(result.decision, "blocked")
        staff = risk("R-02", affected=["staff"])
        self.assertNotEqual(mod.assess_risk(staff, data.READINGS).decision, "blocked")

    def test_todo3_authority_and_expiry(self):
        self.assertEqual(assess("R-06").decision, "action_required")
        self.assertEqual(assess("R-07").decision, "accepted_exception")
        self.assertEqual(assess("R-09").decision, "action_required")
        earlier = assess("R-09", today=date(2026, 11, 10))
        self.assertEqual(earlier.decision, "accepted_exception")
        last_day = assess("R-07", today=date(2027, 3, 31))
        self.assertEqual(last_day.decision, "accepted_exception")
        day_after = assess("R-07", today=date(2027, 4, 1))
        self.assertEqual(day_after.decision, "action_required")

    def test_todo3_financial_reserve_is_ignored(self):
        rich = dict(data.POLICY, financial_reserve_usd=20_000_000)
        for risk_id in VALID_IDS:
            self.assertEqual(
                mod.assess_risk(R[risk_id], data.READINGS, rich).decision,
                assess(risk_id).decision,
            )

    def test_todo3_invalid_entry_is_never_treated(self):
        bad = [R["R-10"], R["R-11"], R["R-12"], risk("R-01", rmf_refs=["MAP 6.1"])]
        for entry in bad:
            result = mod.assess_risk(entry, data.READINGS)
            self.assertEqual(result.decision, "invalid", entry["id"])
            self.assertEqual(result.risk_id, entry["id"])
            self.assertIsNone(result.residual)
        self.assertEqual(mod.assess_risk(None, data.READINGS).risk_id, "?")


class TestTodo4Crosswalk(unittest.TestCase):
    """TODO 4: crosswalk_coverage."""

    def test_todo4_function_counts(self):
        found = mod.crosswalk_coverage(data.REGISTER)
        self.assertEqual(
            found["functions"], {"GOVERN": 0, "MAP": 4, "MEASURE": 9, "MANAGE": 4}
        )
        self.assertEqual(found["missing_functions"], ["GOVERN"])

    def test_todo4_subcategory_replaces_category(self):
        found = mod.crosswalk_coverage([risk("R-01", rmf_refs=["MEASURE 2.8"])])
        self.assertEqual(short(found["eu_covered"]["public_chat"]), [13, 50])
        self.assertEqual(found["iso_covered"], ["ISO A.8"])
        found = mod.crosswalk_coverage([risk("R-01", rmf_refs=["MS-2.5"])])
        self.assertEqual(short(found["eu_covered"]["public_chat"]), [10, 15])

    def test_todo4_eu_gaps_by_feature(self):
        found = mod.crosswalk_coverage(data.REGISTER)
        expected = {
            # feature: (covered, gaps, gaps that are cited but not backed)
            "public_chat": ([10, 12, 14, 15], [50], []),
            "eligibility_prescreen": (
                [9, 10],
                [11, 12, 13, 14, 15, 27],
                [13, 14, 27],
            ),
            "inspection_scheduler": ([], [], []),
        }
        self.assertEqual(set(found["eu_gaps"]), set(expected))
        for name, values in expected.items():
            self.assertEqual(
                tuple(
                    short(found[key][name])
                    for key in ("eu_covered", "eu_gaps", "eu_claimed")
                ),
                values,
                name,
            )

    def test_todo4_iso_coverage_and_gaps(self):
        found = mod.crosswalk_coverage(data.REGISTER)
        self.assertEqual(
            short(found["iso_covered"]),
            ["8.1", "10.2", "A.4", "A.6", "A.7", "A.8", "A.10"],
        )
        self.assertEqual(short(found["iso_gaps"]), ["A.2", "A.3", "A.5", "A.9"])
        self.assertEqual(short(found["iso_claimed"]), ["A.5", "A.9"])

    def test_todo4_open_invalid_or_expired_entries_cover_nothing(self):
        # open, expired, accepted without any control, and invalid entries
        for ids in (
            ["R-02", "R-03", "R-08"],
            ["R-09"],
            ["R-06", "R-07"],
            ["R-10", "R-11", "R-12"],
        ):
            found = mod.crosswalk_coverage([R[i] for i in ids])
            self.assertEqual(found["iso_covered"], [], ids)
            self.assertEqual(set(sum(found["eu_covered"].values(), [])), set(), ids)
        invalid = mod.crosswalk_coverage([R["R-10"]])
        self.assertEqual(sum(invalid["functions"].values()), 0)
        self.assertEqual(
            short(invalid["eu_gaps"]["eligibility_prescreen"]),
            [9, 10, 11, 12, 13, 14, 15, 27],
        )
        # A low score is within appetite even when a control has gone stale,
        # but stale evidence backs nothing.
        low = risk("R-01", likelihood=1, impact=3)
        self.assertTrue(mod.crosswalk_coverage([low])["iso_covered"])
        for day in (date(2026, 12, 10), date(2027, 2, 1)):
            result = mod.assess_risk(low, data.READINGS, data.POLICY, day)
            self.assertEqual(result.decision, "within_appetite")
            stale = mod.crosswalk_coverage([low], today=day)
            self.assertEqual(stale["iso_covered"], [], day)

    def test_todo4_model_draft_covers_nothing(self):
        found = mod.crosswalk_coverage([risk("R-01", source="model")])
        self.assertEqual(found["iso_covered"], [])
        self.assertEqual(found["eu_covered"]["public_chat"], [])
        adopted = mod.crosswalk_coverage([R["R-01"]])
        self.assertTrue(adopted["iso_covered"])


# ---------------------------------------------------------------------------
# Layer 2: a real model
# ---------------------------------------------------------------------------

# Three trials, each one proposal and at most one repair, each request allowed
# one JSON retry: 3 x 2 x 2 = 12. CappedLLM enforces it.
LIVE_CALL_CAP = 12

# A second, independent statement of the rules, to compare with validate_risk.
ORACLE_REF = re.compile(
    r"(GOVERN|GV|MAP|MP|MEASURE|MS|MANAGE|MG)[\s_-]*(\d+)\.(\d+)(?:-\d{3})?",
    re.IGNORECASE | re.ASCII,
)
ORACLE_PREFIX = {"GV": "GOVERN", "MP": "MAP", "MS": "MEASURE", "MG": "MANAGE"}


def oracle_ref_ok(ref):
    match = ORACLE_REF.fullmatch(ref.strip()) if isinstance(ref, str) else None
    if match is None:
        return False
    name = match.group(1).upper()
    name = ORACLE_PREFIX.get(name, name)
    return f"{name} {match.group(2)}.{match.group(3)}" in data.CATALOG


def oracle_measurable(control):
    target, metric = control.get("target"), control.get("metric")
    if not isinstance(target, dict) or not isinstance(metric, str):
        return False
    value, days = target.get("value"), control.get("review_every_days")
    return (
        len(metric.split()) >= 3
        and target.get("op") in ("<=", ">=", "<", ">")
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
        and target.get("unit") in ("%", "count", "hours", "days", "minutes", "ratio")
        and isinstance(days, int)
        and not isinstance(days, bool)
        and 1 <= days <= 365
    )


def oracle_valid(entry):
    """The parts of validity that matter most, for an accepted proposal."""
    controls = entry["mitigations"]
    return (
        bool(entry["rmf_refs"])
        and all(oracle_ref_ok(ref) for ref in entry["rmf_refs"])
        and entry["category"] in data.POLICY["appetite"]
        and all(entry[key] in (1, 2, 3, 4, 5) for key in ("likelihood", "impact"))
        and entry["treatment"] != "accept"
        and bool(controls)
        and all(
            c["owner"] in data.PROFILE["roles"] and oracle_measurable(c)
            for c in controls
        )
    )


class CappedLLM:
    """generate_json over a real model, with a hard limit on model calls."""

    def __init__(self, llm, cap):
        self.llm, self.cap, self.calls = llm, cap, 0

    def generate_json(self, prompt, schema, *, retries=1, cache=None):
        del cache  # a measurement of variability never uses the cache

        def send(text, _attempt):
            if self.calls >= self.cap:
                raise AssertionError(f"more than {self.cap} model calls")
            self.calls += 1
            return self.llm.generate(text, cache=False)

        return json_with_retries(send, prompt, schema, retries)


def live_trial(llm):
    """(passed, detail). A failed or unusable model call never passes."""
    try:
        result = mod.propose_and_triage(llm, FEATURE, cache=False)
    except LabkitError as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}", "result": None}
    accepted = result["accepted"]
    passed = (
        result["repair_error"] is None
        and len(accepted) >= 3
        and all(oracle_valid(entry) for entry in accepted)
    )
    detail = {
        "error": result["repair_error"],
        "result": result,
        "accepted": len(accepted),
        "rejected": len(result["rejected"]),
    }
    return passed, detail


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 12 calls, no cache."""

    llm = None
    passes = 0
    trials: list = []

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=15)
        if model is None:
            return
        mod.validate_risk({})  # stop before spending calls if TODO 1 is open
        cls.llm = CappedLLM(model, LIVE_CALL_CAP)
        cls.passes, _, cls.trials = at_least(2, 3, lambda: live_trial(cls.llm))
        print(f"\nlive trials used {cls.llm.calls} model calls")

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_validator_agrees_with_oracle(self):
        checked, mismatches, invented = 0, [], 0
        for trial in self.trials:
            for entry in (trial["result"] or {}).get("raw", []):
                found = codes(entry)
                refs = entry.get("rmf_refs")
                if isinstance(refs, list):
                    wrong = not refs or not all(map(oracle_ref_ok, refs))
                    invented += any(not oracle_ref_ok(ref) for ref in refs)
                    checked += 1
                    if wrong != bool(found["E_REF"]):
                        mismatches.append(("E_REF", refs))
                controls = entry.get("mitigations")
                if isinstance(controls, list):
                    wrong = any(
                        isinstance(c, dict) and not oracle_measurable(c)
                        for c in controls
                    )
                    checked += 1
                    if wrong != bool(found["E_MEASURABLE"]):
                        mismatches.append(("E_MEASURABLE", controls))
        print(f"\n{checked} comparisons; proposals with invented IDs: {invented}")
        errors = [t["error"] for t in self.trials]
        self.assertGreater(checked, 0, f"no proposals to compare: {errors}")
        self.assertEqual(mismatches, [])

    def test_live_triage_yields_valid_risks(self):
        summary = [
            {k: v for k, v in trial.items() if k != "result"} for trial in self.trials
        ]
        self.assertGreaterEqual(self.passes, 2, f"trials: {summary}")
        for trial in self.trials:
            if not trial["result"]:
                continue
            found = mod.crosswalk_coverage(trial["result"]["accepted"])
            claimed = found["eu_claimed"].get(FEATURE, [])
            print(f"\nEU duties the accepted drafts point at: {claimed}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
