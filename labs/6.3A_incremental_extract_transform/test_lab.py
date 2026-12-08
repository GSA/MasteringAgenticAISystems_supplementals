"""
Chapter 6.3A Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (optional, ungraded):  python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 24 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks. Do the TODOs in order: the
TODO 3 and TODO 4 tests run your earlier functions too, so an error message
names the first TODO that is still missing.

Layer 2 is one test that asks a real model for a memo's metadata (at most 6
calls). Without --live, or without a model backend, it is reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# The imports follow the sys.path setup, and the test names describe the tests.
# pylint: disable=wrong-import-position,missing-function-docstring

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

import etl_env as env  # noqa: E402
from labkit.errors import LabkitError  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()

BANNER = "Official website of the Fairhaven State Workforce Commission"
DISCLAIMER = "This page gives general information only. It is not legal advice."
OFFICE = "Office of Claimant Services"
PDF_SHA256 = "1fb144ef6f3fa6fa35ea5d2a358bc8f04ea1c144590f5824c3e0a10d409a9b60"

EXACT_F02 = {
    "doc_key": "faq:F-02",
    "duplicate_of": "api:A-101",
    "kind": "exact",
    "similarity": 1.0,
}
NEAR_PDF = {
    "doc_key": "pdf:work-search-memo",
    "duplicate_of": "memo:work-search",
    "kind": "near",
    "similarity": 0.859,
}
RUN2_PLAN = {
    "added": ["api:A-104"],
    "changed": ["faq:F-03", "web:weekly-certification"],
    "deleted": ["faq:F-01"],
    "unchanged": [
        "api:A-101",
        "api:A-102",
        "memo:benefit-year",
        "memo:overpayment",
        "memo:work-search",
        "web:appeals",
        "web:direct-deposit",
        "web:identity-check",
    ],
}
LIVE_CAP = 6  # 3 trials x (1 call + 1 JSON repair)


def quietly(function: Any, *args: Any) -> Any:
    """Call a function that prints, and keep the test output clean."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def valid_records() -> list:
    """Snapshot 1 records that passed the checks, before deduplication."""
    return mod.transform(env.SNAPSHOT_1)["valid"]


def restamped(records: list, key: str, updated_at: str) -> list:
    return [
        dict(r, updated_at=updated_at) if r["doc_key"] == key else r for r in records
    ]


def counts(changes: dict) -> dict:
    return {name: len(keys) for name, keys in changes.items()}


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_extract_counts(self):
        docs, errors = env.extract_all(env.SNAPSHOT_1)
        by_source = {}
        for d in docs:
            by_source[d["source"]] = by_source.get(d["source"], 0) + 1
        self.assertEqual(by_source, {"web": 5, "memo": 3, "faq": 4, "api": 3, "pdf": 1})
        self.assertEqual([e["path"] for e in errors], ["web/legacy-notice.html"])
        self.assertTrue(errors[0]["error"].startswith("UnicodeDecodeError"))
        raw = env.doc("pdf:work-search-memo")["raw"]
        self.assertIn("\f", raw)  # the page break survived checkout
        self.assertIn("\N{LATIN SMALL LIGATURE FI}", raw)  # so did the ligature
        with self.assertRaises(FileNotFoundError):
            env.extract_all("data/no_such_snapshot")

    def test_html_to_text_skips_chrome(self):
        page = env.html_to_text(env.doc("web:appeals")["raw"])
        for chrome in ("var tracker", "font-family", "Home", "\N{COPYRIGHT SIGN}"):
            self.assertNotIn(chrome, page)
        self.assertIn(BANNER, page)  # boilerplate is TODO 2's job
        self.assertIn("payment.\n", env.prepare(env.doc("api:A-102")))
        memo = env.prepare(env.doc("pdf:work-search-memo"))
        self.assertNotIn("Page 1 of 2", memo)
        self.assertNotIn("FSWC Policy Memo", memo)

    def test_metadata_iso(self):
        cases = {
            "Tue, 10 Feb 2026 16:00:00 GMT": "2026-02-10T16:00:00Z",
            "2026-02-10T15:30:00-05:00": "2026-02-10T20:30:00Z",
            "01/12/2026": "2026-01-12T00:00:00Z",
            "pending": None,
            "": None,
        }
        for written, expected in cases.items():
            self.assertEqual(env.parse_date(written), expected, written)
        pdf = env.doc("pdf:work-search-memo")
        meta = env.normalize_metadata(pdf, env.prepare(pdf))
        self.assertEqual(meta["updated_at"], "2026-01-05T00:00:00Z")
        self.assertEqual(meta["title"], "Work Search Requirements")
        memo = env.doc("memo:work-search")
        tags = env.normalize_metadata(memo, env.prepare(memo))["tags"]
        self.assertEqual(tags, ["work search", "eligibility"])
        # A model's answer passes the same kind of check as the rules do.
        good = {
            "title": "T",
            "effective_date": "2026-01-05",
            "issuing_office": None,
        }
        llm = ScriptedLLM([json.dumps(good)])
        self.assertEqual(mod.llm_metadata(llm, "a memo"), good)
        for bad_date in ("January 5, 2026", "2026-02-30"):
            llm = ScriptedLLM([json.dumps(dict(good, effective_date=bad_date))])
            with self.assertRaises(ValueError):
                mod.llm_metadata(llm, "a memo")

    def test_baseline_numbers(self):
        result = quietly(env.baseline_report, env.SNAPSHOT_1)
        self.assertEqual(len(result["records"]), 15)
        self.assertEqual(result["rejected"], ["faq:F-04"])
        self.assertEqual(result["duplicates"], [])
        self.assertEqual(result["chrome"], 5)
        self.assertEqual(result["glued"], ["payment.Report", "week.Tell"])
        self.assertEqual(result["work_search"], 2)


class TestTodo1CleanText(unittest.TestCase):
    """TODO 1: clean_text."""

    def test_todo1_nfkc(self):
        ligature = "Of\N{LATIN SMALL LIGATURE FI}ce hours"
        self.assertEqual(mod.clean_text(ligature), "Office hours")
        self.assertEqual(mod.clean_text("taxes\N{NO-BREAK SPACE}and"), "taxes and")

    def test_todo1_control_chars_and_tabs(self):
        invisible = "A\x00B\N{ZERO WIDTH SPACE}C\x07\N{ZERO WIDTH NO-BREAK SPACE}"
        self.assertEqual(mod.clean_text(invisible), "ABC")
        self.assertEqual(mod.clean_text("a\t\tb   c"), "a b c")
        self.assertEqual(mod.clean_text("one\rtwo\r\nthree"), "one\ntwo\nthree")

    def test_todo1_dehyphenate(self):
        self.assertEqual(
            mod.clean_text("To stay eligi-\nble, return-to-work"),
            "To stay eligible, return-to-work",
        )
        self.assertEqual(mod.clean_text("eligi-\r\nble"), "eligible")
        self.assertEqual(mod.clean_text("x -\ny"), "x -\ny")

    def test_todo1_keeps_paragraphs(self):
        self.assertEqual(mod.clean_text("  p1 line  \n\n\n\n p2 \r\n"), "p1 line\n\np2")
        self.assertEqual(mod.clean_text("one\ntwo"), "one\ntwo")
        self.assertEqual(mod.clean_text(""), "")

    def test_todo1_pdf_corpus(self):
        text = mod.clean_text(env.prepare(env.doc("pdf:work-search-memo")))
        self.assertEqual(len(text.split()), 129)
        self.assertEqual(hashlib.sha256(text.encode("utf-8")).hexdigest(), PDF_SHA256)


class TestTodo2Boilerplate(unittest.TestCase):
    """TODO 2: strip_boilerplate."""

    def test_todo2_web_snapshot1(self):
        pages = {
            d["doc_key"]: env.prepare(d)
            for d in env.extract_all(env.SNAPSHOT_1)[0]
            if d["source"] == "web"
        }
        stripped, lines = mod.strip_boilerplate(pages)
        self.assertEqual(lines, [BANNER, DISCLAIMER])
        self.assertEqual(sorted(stripped), sorted(pages))
        for text in stripped.values():
            self.assertNotIn(BANNER, text)
            self.assertNotIn(DISCLAIMER, text)
        self.assertIn("file an appeal", stripped["web:appeals"])

    def test_todo2_share_and_min_docs(self):
        group = {
            "d1": "Top\nalpha\nFooter",
            "d2": "Top\nbeta\nFooter",
            "d3": "Top\ngamma",
            "d4": "delta\nFooter",
            "d5": "eps",
            "d6": "zeta",
            "d7": "eta\nFooter",
        }
        stripped, lines = mod.strip_boilerplate(group)
        self.assertEqual(lines, ["Footer"])  # 4 of 7; "Top" is only 3 of 7
        self.assertEqual(stripped["d1"], "Top\nalpha")
        self.assertEqual(
            mod.strip_boilerplate(group, min_share=3 / 7)[1], ["Footer", "Top"]
        )
        self.assertEqual(mod.strip_boilerplate(group, min_docs=5)[1], [])
        pair = {"a": "same\none", "b": "same\ntwo"}
        self.assertEqual(mod.strip_boilerplate(pair), (pair, []))

    def test_todo2_counts_once_per_doc(self):
        group = {"a": "x\nx\nx\nkeep a", "b": "keep b", "c": "keep c"}
        self.assertEqual(mod.strip_boilerplate(group), (group, []))

    def test_todo2_no_mutation_and_collapse(self):
        group = {
            "a": "B\n\nbody a\n\nB",
            "b": "B\nbody b",
            "c": "B\n\n\nbody c",
        }
        before = dict(group)
        stripped, lines = mod.strip_boilerplate(group)
        self.assertEqual(stripped, {"a": "body a", "b": "body b", "c": "body c"})
        self.assertEqual(lines, ["B"])
        self.assertEqual(group, before)
        pair = {"a": "one"}
        self.assertIsNot(mod.strip_boilerplate(pair)[0], pair)


class TestTodo3Dedupe(unittest.TestCase):
    """TODO 3: minhash_signature and dedupe."""

    def test_todo3_signature_spec(self):
        self.assertEqual(
            mod.minhash_signature({"a b c d e"}, 4)[0], 16355790327937422228
        )
        self.assertEqual(mod.minhash_signature(set(), 3), [2**64 - 1] * 3)
        self.assertEqual(len(mod.minhash_signature({"a", "b"})), 64)
        self.assertEqual(len(mod.minhash_signature({"a", "b"}, 7)), 7)

    def test_todo3_estimates(self):
        texts = {r["doc_key"]: r["text"] for r in valid_records()}

        def estimate(a, b):
            return env.estimate_similarity(
                mod.minhash_signature(env.shingles(texts[a])),
                mod.minhash_signature(env.shingles(texts[b])),
            )

        self.assertEqual(estimate("memo:work-search", "pdf:work-search-memo"), 55 / 64)
        self.assertEqual(estimate("faq:F-01", "faq:F-03"), 17 / 64)

    def test_todo3_snapshot1_dropped(self):
        records = valid_records()
        before = copy.deepcopy(records)
        kept, dropped = mod.dedupe(records)
        self.assertEqual(dropped, [EXACT_F02, NEAR_PDF])
        self.assertEqual(len(kept), 11)
        keys = [r["doc_key"] for r in kept]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(mod.dedupe(records[::-1]), (kept, dropped))
        self.assertEqual(records, before)
        rows = quietly(mod.compare_pipelines)
        self.assertEqual([r["your stage"] for r in rows], [16, 1, 3, 1, 1, 11, 0, 0, 1])

    def test_todo3_newest_wins(self):
        records = restamped(
            valid_records(), "pdf:work-search-memo", "2026-04-01T00:00:00Z"
        )
        dropped = mod.dedupe(records)[1]
        self.assertIn(
            {
                "doc_key": "memo:work-search",
                "duplicate_of": "pdf:work-search-memo",
                "kind": "near",
                "similarity": 0.859,
            },
            dropped,
        )

    def test_todo3_tie_break(self):
        records = restamped(valid_records(), "faq:F-02", "2026-02-10T20:30:00Z")
        self.assertIn(EXACT_F02, mod.dedupe(records)[1])  # api outranks faq

        def twin(key):
            return {
                "doc_key": key,
                "source": key.split(":")[0],
                "updated_at": "2026-01-01T00:00:00Z",
                "text": "one two three four five six seven",
            }

        # "faq" sorts before "web" as a string, but web has the higher priority.
        dropped = mod.dedupe([twin("faq:a"), twin("web:z")])[1]
        self.assertEqual(
            [(d["doc_key"], d["duplicate_of"]) for d in dropped],
            [("faq:a", "web:z")],
        )
        dropped = mod.dedupe([twin("faq:b"), twin("faq:a")])[1]
        self.assertEqual([d["doc_key"] for d in dropped], ["faq:b"])

    def test_todo3_threshold(self):
        records = valid_records()
        kept, dropped = mod.dedupe(records, threshold=0.9)
        self.assertEqual((len(kept), dropped), (12, [EXACT_F02]))
        kept, dropped = mod.dedupe(records, threshold=0.25)
        self.assertEqual(len(kept), 10)
        self.assertIn(
            {
                "doc_key": "faq:F-03",
                "duplicate_of": "faq:F-01",
                "kind": "near",
                "similarity": 0.266,
            },
            dropped,
        )
        # "at least the threshold": equality counts as a near duplicate.
        self.assertIn(NEAR_PDF, mod.dedupe(records, threshold=55 / 64)[1])
        self.assertNotIn(NEAR_PDF, mod.dedupe(records, threshold=56 / 64)[1])


class TestTodo4PlanChanges(unittest.TestCase):
    """TODO 4: plan_changes, inside the provided run_pipeline."""

    def setUp(self):
        self.work = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.work)

    def run_night(self, night, **kwargs):
        root, now = env.RUNS[night - 1]
        return mod.run_pipeline(
            root, self.work / "state.json", self.work / "out", now, **kwargs
        )

    def output(self, name):
        return (self.work / "out" / name).read_bytes()

    def first_state(self):
        kept = mod.transform(env.SNAPSHOT_1)["kept"]
        return mod.plan_changes(kept, {"version": 1, "docs": {}})

    def test_todo4_first_run(self):
        changes, state = self.first_state()
        self.assertEqual(
            counts(changes),
            {"added": 11, "changed": 0, "deleted": 0, "unchanged": 0},
        )
        self.assertEqual(changes["added"], sorted(changes["added"]))
        self.assertEqual(state["version"], 1)
        self.assertIsNone(state["committed_at"])
        self.assertEqual(sorted(state["docs"]), changes["added"])

    def test_todo4_run2_plan(self):
        state = self.first_state()[1]
        kept = mod.transform("data/snapshot_2")["kept"]
        self.assertEqual(mod.plan_changes(kept, state)[0], RUN2_PLAN)
        runs, detection = quietly(mod.demo_runs)
        self.assertEqual(
            [[r[k] for k in RUN2_PLAN] for r in runs],
            [[11, 0, 0, 0], [1, 2, 1, 8], [0, 0, 0, 11]],
        )
        self.assertEqual(
            env.detection_totals(detection),
            {
                "timestamp": {
                    "flagged": 5,
                    "right": 2,
                    "false_alarms": 3,
                    "missed": 2,
                },
                "hash": {"flagged": 4, "right": 4, "false_alarms": 0, "missed": 0},
            },
        )

    def test_todo4_idempotent(self):
        kept = mod.transform(env.SNAPSHOT_1)["kept"]
        state = mod.plan_changes(kept, {"version": 1, "docs": {}})[1]
        changes, again = mod.plan_changes(kept[::-1], state)
        self.assertEqual(
            counts(changes),
            {"added": 0, "changed": 0, "deleted": 0, "unchanged": 11},
        )
        self.assertEqual(again["docs"], state["docs"])
        # New file times, same content: still nothing to do.
        source = self.work / "snapshot"
        shutil.copytree(os.path.join(HERE, "data", "snapshot_2"), source)
        night = (self.work / "state.json", self.work / "out")
        mod.run_pipeline(source, *night, "2026-04-02T06:00:00Z")
        first = self.output("records.jsonl")
        for item in source.rglob("*"):
            os.utime(item, (4_000_000_000, 4_000_000_000))
        changes = mod.run_pipeline(source, *night, "2026-04-02T07:00:00Z")["changes"]
        self.assertEqual(counts(changes)["unchanged"], 11)
        self.assertEqual(sum(counts(changes).values()), 11)
        self.assertEqual(self.output("records.jsonl"), first)

    def test_todo4_no_mutation_and_dup_keys(self):
        state = {"version": 1, "committed_at": "x", "docs": {"gone": "h0"}}
        before = copy.deepcopy(state)
        changes = mod.plan_changes([{"doc_key": "a", "content_hash": "h"}], state)[0]
        self.assertEqual((changes["added"], changes["deleted"]), (["a"], ["gone"]))
        self.assertEqual(state, before)
        twice = [
            {"doc_key": "a", "content_hash": "h1"},
            {"doc_key": "a", "content_hash": "h2"},
        ]
        with self.assertRaises(ValueError):
            mod.plan_changes(twice, state)

    def test_todo4_crash_then_rerun(self):
        self.run_night(1)
        state_file = self.work / "state.json"
        committed = state_file.read_bytes()
        with self.assertRaises(env.PipelineCrash):
            self.run_night(2, fail_at="before_commit")
        self.assertEqual(state_file.read_bytes(), committed)
        self.assertEqual(self.run_night(2)["changes"], RUN2_PLAN)
        self.assertNotEqual(state_file.read_bytes(), committed)
        second = self.output("records.jsonl")
        changes = self.run_night(3)["changes"]
        self.assertEqual(
            counts(changes),
            {"added": 0, "changed": 0, "deleted": 0, "unchanged": 11},
        )
        self.assertEqual(self.output("records.jsonl"), second)


class CappedLLM:
    """Books the worst case before each request, so Layer 2 cannot overspend."""

    def __init__(self, llm: Any, cap: int):
        self.llm, self.cap, self.booked = llm, cap, 0

    def generate_json(self, prompt: str, schema: dict, retries: int = 2) -> Any:
        self.booked += retries + 1
        if self.booked > self.cap:
            raise AssertionError(f"Layer 2 would exceed {self.cap} model calls")
        return self.llm.generate_json(prompt, schema, retries=retries, cache=False)


class TestLive(unittest.TestCase):
    """Layer 2 (optional, ungraded): a real model, at most 6 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=LIVE_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_llm_metadata_pdf(self):
        text = mod.clean_text(env.prepare(env.doc("pdf:work-search-memo")))
        llm = CappedLLM(self.llm, LIVE_CAP)

        def trial():
            try:
                found = mod.llm_metadata(llm, text, retries=1)
            except (LabkitError, ValueError) as exc:  # counts as a failed trial
                return False, f"{type(exc).__name__}: {exc}"
            right = (
                found["effective_date"] == "2026-01-05"
                and found["issuing_office"] == OFFICE
            )
            return right, found

        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
