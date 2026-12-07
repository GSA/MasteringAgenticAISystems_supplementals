"""
Chapter 3.7 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 22 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that share one
documentation ablation on a real model: 16 calls, one per case and catalog, no
retries and no cache. Without --live, without a model backend, or before TODO 2
is done, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check, and "TODO n" names the learner's worklist.
# pylint: disable=missing-function-docstring,fixme

from __future__ import annotations

import contextlib
import copy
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

# pylint: disable=wrong-import-position
import claimline_data as data  # noqa: E402
from labkit.testing import ScriptedLLM, live_llm, load_impl  # noqa: E402

mod = load_impl()

MAX_LIVE_CALLS = 20
CID = "UC-48213"
PHONE = "555-0142"
PER_TOOL_LINT = {
    "find_claim": 0,
    "get_claim_status": 2,
    "get_payment_status": 4,
    "get_appeal_status": 3,
    "schedule_callback": 3,
    "reissue_payment": 2,
    "lookup_office": 0,
}
BACKLOG = [
    (
        "reissue_payment",
        None,
        7,
        ("DUPLICATE", "PRECONDITION"),
        "confirmed",
        ("DESC_SHORT", "NO_WHEN"),
    ),
    (
        "get_payment_status",
        "claim_id",
        6,
        ("UNGROUNDED",),
        "confirmed",
        ("PARAM_LOOSE", "PARAM_NO_DESC"),
    ),
    ("schedule_callback", "state", 5, ("SCHEMA",), "confirmed", ("PARAM_LOOSE",)),
    (
        "schedule_callback",
        "claimId",
        4,
        ("SCHEMA",),
        "confirmed",
        ("NAME_DRIFT", "PARAM_LOOSE"),
    ),
    ("schedule_callback", "claim_id", 4, ("SCHEMA",), "investigate", ()),
    ("cancel_callback", None, 3, ("PHANTOM",), "investigate", ()),
]


def keys(findings):
    """(code, tool, param) for each finding."""
    return [(f.code, f.tool, f.param) for f in findings]


def short(findings):
    """(code, param) for each finding."""
    return [(f.code, f.param) for f in findings]


def fixture(name):
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


def fixture_findings(name):
    return [mod.Finding(*row) for row in fixture(name)]


def user(text):
    return {"kind": "user", "text": text}


def done(tool, args, output, ok=True):
    return {"kind": "tool", "tool": tool, "args": args, "ok": ok, "output": output}


def check(tool, args, history):
    return mod.semantic_check({"tool": tool, "args": args}, history, data.CONTRACT)


def quietly(function, *args, **kwargs):
    """Call a function that prints a table, without the printout."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_guided_syntactic_check(self):
        phantom = mod.syntactic_check(
            {"tool": "cancel_callback", "args": {"claim_id": CID}}, data.CONTRACT
        )
        self.assertEqual(keys(phantom), [("PHANTOM", "cancel_callback", None)])
        for name in data.CONTRACT:
            self.assertIn(name, phantom[0].detail)
        self.assertEqual(len(data.CONTRACT), 7)
        args = {"claim_id": CID, "phone": PHONE, "state": "Washington"}
        call = {"tool": "schedule_callback", "args": args}
        self.assertEqual(
            short(mod.syntactic_check(call, data.CONTRACT)), [("SCHEMA", "state")]
        )
        drift = {"claimId": CID, "phone": PHONE, "state": "WA"}
        call = {"tool": "schedule_callback", "args": drift}
        self.assertEqual(
            short(mod.syntactic_check(call, data.CONTRACT)),
            [("SCHEMA", "claim_id"), ("SCHEMA", "claimId")],
        )

    def test_guided_find_overlaps(self):
        found = mod.find_overlaps(data.CATALOG_V1)
        self.assertEqual(
            keys(found),
            [
                ("OVERLAP", "get_claim_status|get_payment_status", None),
                ("OVERLAP", "get_claim_status|get_appeal_status", None),
                ("NAME_DRIFT", "schedule_callback", "claimId"),
            ],
        )
        self.assertEqual(
            [f.detail for f in found[:2]], ["similarity 0.75", "similarity 0.50"]
        )
        self.assertEqual(mod.find_overlaps(data.CATALOG_V2), [])

    def test_guided_syntactic_audit(self):
        report = mod.audit_log(data.LOG, data.CONTRACT, semantic=None)
        self.assertEqual(len(data.LOG), 48)
        self.assertEqual(
            (report.calls, report.flagged, len(report.findings)), (93, 12, 16)
        )
        self.assertEqual(
            (report.reviewed_bad, report.caught, report.false_alarms), (26, 12, 0)
        )
        self.assertEqual(report.unused_tools, ["get_appeal_status"])

    def test_guided_parse_proposal(self):
        fenced = (
            'Sure.\n```json\n{"tool": "lookup_office", "args": {"state": "ID"}}\n```'
        )
        self.assertEqual(
            mod.parse_proposal(fenced),
            {"tool": "lookup_office", "args": {"state": "ID"}},
        )
        self.assertIsNone(mod.parse_proposal('{"tool": null, "reply": "Call us."}'))
        for bad in (
            "I would look up the office.",
            '{"action": "lookup_office"}',
            '{"tool": "lookup_office", "args": "ID"}',
        ):
            with self.assertRaises(mod.ProposalError):
                mod.parse_proposal(bad)


class TestTodo1LintTool(unittest.TestCase):
    """TODO 1: lint_tool."""

    def lint(self, name, catalog=data.CATALOG_V1):
        return mod.lint_tool(name, catalog[name])

    def test_todo1_short_description_without_when(self):
        self.assertEqual(
            keys(self.lint("reissue_payment")),
            [
                ("DESC_SHORT", "reissue_payment", None),
                ("NO_WHEN", "reissue_payment", None),
            ],
        )

    def test_todo1_missing_returns(self):
        self.assertIn(("NO_RETURNS", None), short(self.lint("get_appeal_status")))
        empty = dict(data.CATALOG_V1["lookup_office"], returns={})
        self.assertEqual(
            short(mod.lint_tool("lookup_office", empty)), [("NO_RETURNS", None)]
        )

    def test_todo1_parameter_rules_in_order(self):
        self.assertEqual(
            short(self.lint("get_payment_status")),
            [
                ("DESC_SHORT", None),
                ("NO_WHEN", None),
                ("PARAM_NO_DESC", "claim_id"),
                ("PARAM_LOOSE", "claim_id"),
            ],
        )

    def test_todo1_what_makes_a_string_loose(self):
        def spec(**schema):
            entry = copy.deepcopy(data.CATALOG_V1["lookup_office"])
            entry["parameters"]["properties"] = {"state": schema}
            return short(mod.lint_tool("t", entry))

        for limit in (
            {"enum": ["ID"]},
            {"examples": ["ID"]},
            {"pattern": "^[A-Z]{2}$"},
            {"maxLength": 2},
        ):
            self.assertEqual(spec(type="string", description="State", **limit), [])
        self.assertEqual(
            spec(type=["string", "null"], description="State"),
            [("PARAM_LOOSE", "state")],
        )
        self.assertEqual(spec(type="integer", description="Count"), [])
        self.assertEqual(
            spec(type="integer", description="  "), [("PARAM_NO_DESC", "state")]
        )

    def test_todo1_fixed_catalog_is_clean(self):
        for name in data.CATALOG_V2:
            self.assertEqual(self.lint(name, data.CATALOG_V2), [], name)

    def test_todo1_whole_catalog_and_bad_input(self):
        found = mod.lint_catalog(data.CATALOG_V1)
        self.assertEqual(keys(found), keys(fixture_findings("lint_v1.json")))
        self.assertEqual(len(found), 17)
        counts = {
            name: len(mod.lint_tool(name, spec))
            for name, spec in data.CATALOG_V1.items()
        }
        self.assertEqual(counts, PER_TOOL_LINT)
        with self.assertRaises(TypeError):
            mod.lint_tool("lookup_office", "Look up the office.")


class TestTodo2SemanticCheck(unittest.TestCase):
    """TODO 2: semantic_check, and what it changes in the audit and ablation."""

    def test_todo2_grounded_in_the_users_words(self):
        history = [user("Where is my payment on claim uc-48213?")]
        self.assertEqual(check("get_payment_status", {"claim_id": CID}, history), [])
        self.assertEqual(
            short(check("get_payment_status", {"claim_id": "UC-10001"}, history)),
            [("UNGROUNDED", "claim_id")],
        )

    def test_todo2_failed_calls_are_not_evidence(self):
        args = {"claim_id": CID}
        found = done("find_claim", {"email": "a@example.org"}, {"claim_id": CID})
        failed = done("get_claim_status", args, {"error": f"{CID} locked"}, ok=False)
        history = [user("My email is a@example.org")]
        self.assertEqual(check("get_claim_status", args, history + [found]), [])
        self.assertEqual(
            short(check("get_claim_status", args, history + [failed])),
            [("UNGROUNDED", "claim_id")],
        )

    def test_todo2_precondition(self):
        args = {"claim_id": CID, "payment_id": "PM-731"}
        said = user(f"Reissue PM-731 on claim {CID}")
        status = done("get_payment_status", {"claim_id": CID}, {"payments": []})
        broken = done("get_payment_status", {"claim_id": CID}, {"error": "x"}, False)
        for history in ([said], [said, broken]):
            self.assertEqual(
                short(check("reissue_payment", args, history)),
                [("PRECONDITION", None)],
            )
        self.assertEqual(check("reissue_payment", args, [said, status]), [])

    def test_todo2_duplicate(self):
        args = {"claim_id": CID, "phone": PHONE, "state": "WA"}
        said = user(f"Call {PHONE} about {CID}")
        ok = done("schedule_callback", args, {"booked": True})
        failed = done("schedule_callback", args, {"error": "busy"}, ok=False)
        self.assertEqual(check("schedule_callback", args, [said, failed]), [])
        self.assertEqual(
            short(check("schedule_callback", args, [said, ok])), [("DUPLICATE", None)]
        )
        read = done("get_claim_status", {"claim_id": CID}, {"status": "active"})
        self.assertEqual(check("get_claim_status", {"claim_id": CID}, [said, read]), [])

    def test_todo2_blank_unknown_and_inputs_unchanged(self):
        history = [user("Where is my payment?")]
        call = {"tool": "get_payment_status", "args": {"claim_id": "  "}}
        before = copy.deepcopy((call, history, data.CONTRACT))
        self.assertEqual(
            short(mod.semantic_check(call, history, data.CONTRACT)),
            [("UNGROUNDED", "claim_id")],
        )
        self.assertEqual((call, history, data.CONTRACT), before)
        self.assertEqual(
            short(check("get_payment_status", {"claim_id": ""}, history)),
            [("UNGROUNDED", "claim_id")],
        )
        self.assertEqual(check("cancel_callback", {"claim_id": ""}, history), [])
        self.assertEqual(check("get_payment_status", {}, history), [])

    def test_todo2_log_catch_rate(self):
        report = mod.audit_log(data.LOG, data.CONTRACT, mod.semantic_check)
        self.assertEqual(
            (report.flagged, len(report.findings), report.caught), (25, 29, 25)
        )
        self.assertEqual((report.false_alarms, report.missed), (0, ["S026"]))
        self.assertEqual(
            keys(report.finding_list()), keys(fixture_findings("log_findings.json"))
        )

    def test_todo2_ablation_scripted(self):
        check("lookup_office", {"state": "ID"}, [])  # TODO 2 must exist first
        scripted = fixture("ablation_scripted.json")
        replies = [
            scripted[version][case["id"]]
            for version in ("v1", "v2")
            for case in data.ABLATION_CASES
        ]
        llm = ScriptedLLM(replies)
        v1, v2 = quietly(mod.ablate, llm)
        self.assertEqual(
            (v1.proposed, v1.parse_failures, v1.findings, v1.flagged), (8, 0, 7, 5)
        )
        self.assertEqual(
            (v2.proposed, v2.no_call, v2.parse_failures, v2.findings), (6, 2, 0, 0)
        )
        self.assertEqual(len(llm.prompts), 16)
        self.assertIn("claimId", llm.prompts[0])
        self.assertNotIn("Never invent one", llm.prompts[0])
        self.assertIn("Never invent one", llm.prompts[8])
        self.assertTrue(all(c["kwargs"]["cache"] for c in llm.calls))
        # A second trial asks afresh, and an unreadable reply counts as a finding.
        again = ScriptedLLM(["no idea"] * 2)
        rows = quietly(
            mod.ablate,
            again,
            cases=data.ABLATION_CASES[:1],
            versions=("v1",),
            trials=2,
        )
        self.assertEqual([c["kwargs"]["cache"] for c in again.calls], [True, False])
        self.assertEqual(
            [(r.trial, r.parse_failures, r.findings) for r in rows],
            [(1, 1, 1), (2, 1, 1)],
        )


class TestTodo3DocBacklog(unittest.TestCase):
    """TODO 3: doc_backlog, fed with recorded findings."""

    def backlog(self, lint=None, **kwargs):
        if lint is None:
            lint = fixture_findings("lint_v1.json")
        items = mod.doc_backlog(fixture_findings("log_findings.json"), lint, **kwargs)
        return [
            (i.tool, i.param, i.count, i.codes, i.status, i.lint_codes) for i in items
        ]

    def test_todo3_ranked_backlog(self):
        self.assertEqual(self.backlog(), BACKLOG)

    def test_todo3_min_count(self):
        self.assertEqual(self.backlog(min_count=5), BACKLOG[:3])

    def test_todo3_without_lint_everything_needs_investigating(self):
        rows = self.backlog(lint=[])
        self.assertEqual([r[:3] for r in rows], [r[:3] for r in BACKLOG])
        self.assertEqual({(r[4], r[5]) for r in rows}, {("investigate", ())})

    def test_todo3_lint_alone_makes_no_row(self):
        lint = fixture_findings("lint_v1.json")
        self.assertIn("get_appeal_status", [f.tool for f in lint])
        self.assertNotIn("get_appeal_status", [r[0] for r in self.backlog()])

    def test_todo3_min_count_must_be_positive(self):
        with self.assertRaises(ValueError):
            mod.doc_backlog([], [], min_count=0)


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
        if not reply.strip():
            raise AssertionError("the model returned an empty reply")
        return reply


class TestLive(unittest.TestCase):
    """Layer 2: one ablation on a real model (16 calls, no cache), two checks."""

    ran = False
    rows: dict = {}
    skip_reason = "Layer 2 needs --live and a model backend"

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=MAX_LIVE_CALLS)
        if llm is None:
            return
        try:
            check("lookup_office", {"state": "ID"}, [])
        except NotImplementedError:
            cls.skip_reason = "finish TODO 2 first"
            return
        # A model error raises here, so both live tests report an error.
        rows = mod.ablate(CappedLLM(llm, MAX_LIVE_CALLS), cache=False)
        cls.rows = {row.version: row for row in rows}
        cls.ran = True

    def setUp(self):
        if not self.ran:
            self.skipTest(self.skip_reason)

    def test_live_replies_parse(self):
        for version in ("v1", "v2"):
            self.assertLessEqual(self.rows[version].parse_failures, 1, version)

    def test_live_docs_fix_reduces_findings(self):
        v1, v2 = self.rows["v1"], self.rows["v2"]
        # Unreadable v1 replies must not create the gap, so they are left out.
        self.assertGreaterEqual(v1.findings - v1.parse_failures, v2.findings + 2)
        self.assertLessEqual(v2.findings, 2)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
