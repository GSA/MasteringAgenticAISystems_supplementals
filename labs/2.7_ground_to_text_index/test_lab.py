"""
Chapter 2.7 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 27 tests. The four TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds four TestLive tests that call a real model
(at most 10 calls); without --live, or without any model backend, they are
reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import packet  # noqa: E402

mod = load_impl()
ASSETS = {a["asset_id"]: a for a in packet.load_manifest()}
SEGMENTS = packet.load_recorded("townhall")["segments"]
ONE_ANSWER = packet.read_json("fixtures/one_answer.json")
COMPARE_ANSWERS = packet.read_json("fixtures/compare_answers.json")
LIVE_CALL_CAP = 10  # 3 + 3 + 3 + 1: every trial of every live test

EXPECTED_GRID = {
    "text_only": (["ABSTAIN", "ABSTAIN", "ABSTAIN", "WRONG"], 0, 0),
    "caption_everything": (["ABSTAIN", "UNGROUNDED", "PASS", "PASS"], 4, 2),
    "routed": (["PASS", "PASS", "PASS", "PASS"], 4, 4),
}


def image(**changes):
    """A made-up image asset for routing tests."""
    asset = {"asset_id": "figX", "kind": "image", "layout_hints": {}}
    asset.update(changes)
    return asset


def ground(asset_id, processor, asset=None):
    """ground_asset for one packet asset with a hand-picked route."""
    return mod.ground_asset(
        asset or ASSETS[asset_id],
        mod.Route(processor, "test"),
        packet.load_recorded(asset_id),
    )


def townhall_chunks():
    return mod.time_index_chunks(SEGMENTS, "townhall", "q3_townhall.mp3")


def segments(*spans):
    return [
        {"start": a, "end": b, "speaker": "S1", "text": f"segment {i}."}
        for i, (a, b) in enumerate(spans)
    ]


def evidence():
    """Hand-made chunks, so the TODO 4 tests do not depend on TODOs 1 to 3."""
    rows = [
        ("fig1#0", "chart", "Figure 1. Q3 FY2026\nAug | 4310", "fig1"),
        ("memo#0", "text", "The backlog fell below 200.", "p.1"),
        ("townhall#1", "audio", "The pilot will start on October 14.", "05:06-10:31"),
    ]
    return {
        chunk_id: mod.Chunk(chunk_id, modality, text, "file", locator, None)
        for chunk_id, modality, text, locator in rows
    }


class TestGuided(unittest.TestCase):
    """The provided functions from the We Do section. These pass from the start."""

    def test_recorded_tables_match_truth(self):
        tables = {}
        for asset_id in ("fig1", "fig4"):
            raw = packet.load_recorded(asset_id)["deplot"]["table"]
            rows = [
                [cell.strip() for cell in row.split("|")]
                for row in re.split(r"\s*<0x0A>\s*", raw)
            ]
            self.assertEqual(rows[0][0], "TITLE")
            tables[asset_id] = rows[1:]
        fig1 = {month: int(n) for month, n in tables["fig1"][1:]}
        self.assertEqual(fig1, packet.TRUTH["fig1"])
        self.assertEqual(tables["fig4"][0], ["Shift", *packet.TRUTH["fig4_columns"]])
        fig4 = {row[0]: [int(n) for n in row[1:]] for row in tables["fig4"][1:]}
        self.assertEqual(fig4, packet.TRUTH["fig4"])
        for asset in ASSETS.values():
            if "path" in asset:
                self.assertTrue(os.path.isfile(os.path.join(HERE, asset["path"])))
        clip = packet.read_json("data/recorded/clip_scores.json")
        self.assertEqual([len(row) for row in clip["scores"]], [4] * 5)

    def test_text_only_lacks_packet_facts(self):
        text = " ".join(c.text for c in mod.build_chunks("text_only"))
        for fact in ("4310", "4,310", "October 14", "DocScan"):
            self.assertNotIn(fact, text)

    def test_answer_prompt_renders_provenance(self):
        chunks = mod.build_chunks("text_only")
        by_id = {c.chunk_id: c for c in chunks}
        question = packet.QUESTIONS["Q1"]["text"]
        hits = mod.search(mod.build_index(chunks), by_id, question)
        llm = ScriptedLLM(ONE_ANSWER)
        self.assertEqual(mod.answer(llm, question, hits), "NOT IN CONTEXT")
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("[memo#0] (text; q3_review_memo.md; p.1)", llm.prompts[0])

    def test_search_modality_filter(self):
        chunks = mod.build_chunks("text_only")
        by_id = {c.chunk_id: c for c in chunks}
        index = mod.build_index(chunks)
        question = packet.QUESTIONS["Q3"]["text"]
        self.assertEqual(mod.search(index, by_id, question, modality="audio"), [])
        self.assertTrue(mod.search(index, by_id, question, modality="text"))


class TestTodo1RouteAsset(unittest.TestCase):
    """TODO 1: route_asset."""

    def test_todo1_kinds(self):
        self.assertEqual(
            tuple(mod.route_asset(ASSETS["memo"])), ("text_chunker", "kind")
        )
        self.assertEqual(
            tuple(mod.route_asset(ASSETS["townhall"])), ("whisper", "kind")
        )
        with self.assertRaises(ValueError):
            mod.route_asset({"asset_id": "clip1", "kind": "video"})

    def test_todo1_clean_replies(self):
        expected = {"fig1": "deplot", "fig4": "deplot", "fig3": "caption"}
        for asset_id, processor in expected.items():
            route = mod.route_asset(ASSETS[asset_id])
            self.assertEqual(tuple(route), (processor, "classifier"), asset_id)

    def test_todo1_negation_not_fooled(self):
        route = mod.route_asset(ASSETS["fig2"])
        self.assertEqual(tuple(route), ("caption", "classifier"))
        for reply in ("This isn't a chart, it is general.", "No table here: general"):
            route = mod.route_asset(image(classifier_reply=reply))
            self.assertEqual(tuple(route), ("caption", "classifier"), reply)

    def test_todo1_conflict_falls_back(self):
        asset = image(
            classifier_reply="It could be a chart or a table.",
            layout_hints={"axes": True},
        )
        self.assertEqual(tuple(mod.route_asset(asset)), ("deplot", "layout_fallback"))

    def test_todo1_empty_reply_no_cues(self):
        route = mod.route_asset(image(classifier_reply=""))
        self.assertEqual(tuple(route), ("caption", "layout_fallback"))
        grid = image(classifier_reply="Unsure.", layout_hints={"grid": True})
        self.assertEqual(tuple(mod.route_asset(grid)), ("deplot", "layout_fallback"))


class TestTodo2GroundAsset(unittest.TestCase):
    """TODO 2: ground_asset."""

    def test_todo2_chart_keeps_table_and_original(self):
        chunks = ground("fig1", "deplot")
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(
            (chunk.chunk_id, chunk.modality, chunk.source, chunk.locator),
            ("fig1#0", "chart", "fig1_applications.png", "fig1"),
        )
        self.assertEqual(chunk.original_ref, "data/fig1_applications.png")
        self.assertIn("Aug | 4310", chunk.text)
        self.assertNotIn("<0x0A>", chunk.text)
        self.assertTrue(chunk.text.startswith(ASSETS["fig1"]["title"] + "\n"))
        self.assertTrue(chunk.text.endswith("4,775 in September."))
        self.assertEqual(chunk.meta["route"], "deplot")
        self.assertIn("Sep | 4775", chunk.meta["table"])
        self.assertIn(chunk.meta["table"], chunk.text)

    def test_todo2_caption_keeps_original(self):
        chunk = ground("fig3", "caption")[0]
        self.assertEqual((chunk.chunk_id, chunk.modality), ("fig3#0", "image"))
        self.assertEqual(chunk.original_ref, "data/fig3_intake_architecture.png")
        self.assertIn("DocScan Queue", chunk.text)
        self.assertEqual(chunk.meta, {"route": "caption"})

    def test_todo2_caption_on_chart_drops_numbers(self):
        chunk = ground("fig1", "caption")[0]
        self.assertEqual(chunk.modality, "image")
        self.assertNotIn("4310", chunk.text.replace(",", ""))

    def test_todo2_text_route_pages(self):
        chunks = ground("memo", "text_chunker")
        self.assertEqual(
            [(c.chunk_id, c.locator) for c in chunks],
            [("memo#0", "p.1"), ("memo#1", "p.2"), ("memo#2", "p.3")],
        )
        self.assertTrue(all(c.original_ref is None for c in chunks))

    def test_todo2_errors(self):
        with self.assertRaises(mod.GroundingError):
            ground("fig2", "deplot")
        no_path = {k: v for k, v in ASSETS["fig3"].items() if k != "path"}
        with self.assertRaises(mod.GroundingError):
            ground("fig3", "caption", asset=no_path)
        for recorded in ({"caption": "  "}, {"deplot": {"table": " <0x0A> "}}):
            processor = "caption" if "caption" in recorded else "deplot"
            with self.assertRaises(mod.GroundingError):
                mod.ground_asset(ASSETS["fig1"], mod.Route(processor, "test"), recorded)
        with self.assertRaises(ValueError):
            ground("fig1", "ocr")


class TestTodo3TimeIndex(unittest.TestCase):
    """TODO 3: time_index_chunks."""

    def test_todo3_townhall_boundaries(self):
        chunks = townhall_chunks()
        self.assertEqual([c.meta["end_s"] for c in chunks], [306.4, 631.0, 702.3])
        self.assertEqual([c.meta["start_s"] for c in chunks], [0.0, 306.4, 631.0])
        self.assertEqual([c.meta["n_segments"] for c in chunks], [9, 9, 2])

    def test_todo3_never_splits(self):
        chunks = townhall_chunks()
        texts = [s["text"] for s in SEGMENTS]
        self.assertEqual(" ".join(c.text for c in chunks), " ".join(texts))
        for text in texts:
            self.assertEqual(sum(text in c.text for c in chunks), 1, text)

    def test_todo3_locators_provenance(self):
        chunks = townhall_chunks()
        self.assertEqual(
            [c.locator for c in chunks], ["00:00-05:06", "05:06-10:31", "10:31-11:42"]
        )
        self.assertEqual(
            [c.chunk_id for c in chunks], ["townhall#0", "townhall#1", "townhall#2"]
        )
        for chunk in chunks:
            self.assertEqual(chunk.modality, "audio")
            self.assertEqual(chunk.source, "q3_townhall.mp3")
            self.assertEqual(chunk.original_ref, "q3_townhall.mp3")

    def test_todo3_speakers(self):
        self.assertEqual(
            [c.meta["speakers"] for c in townhall_chunks()],
            [["S1", "S2"], ["S1", "S2", "S3"], ["S1"]],
        )

    def test_todo3_gap_starts_at_next_segment(self):
        spans = segments((0, 100), (120, 250), (260, 330), (400, 450))
        chunks = mod.time_index_chunks(spans, "gap", "gap.mp3")
        self.assertEqual(
            [(c.meta["start_s"], c.meta["end_s"]) for c in chunks],
            [(0, 330), (400, 450)],
        )

    def test_todo3_edges_and_errors(self):
        self.assertEqual(mod.time_index_chunks([], "a", "a.mp3"), [])
        exact = mod.time_index_chunks(segments((0, 60), (60, 120)), "a", "a.mp3", 60)
        self.assertEqual([c.locator for c in exact], ["00:00-01:00", "01:00-02:00"])
        padded = [{"start": 0, "end": 9, "speaker": "S2", "text": "  Hello.  "}]
        self.assertEqual(mod.time_index_chunks(padded, "a", "a.mp3")[0].text, "Hello.")
        bad = [
            (segments((0, 10)), 0),
            (segments((0, 10)), -5),
            (segments((10, 5)), 300),
            (segments((50, 60), (10, 20)), 300),
        ]
        for spans, window in bad:
            with self.assertRaises(ValueError):
                mod.time_index_chunks(spans, "a", "a.mp3", window)

    def test_todo3_routed_index_retrieves_expected(self):
        mod.time_index_chunks([], "townhall", "q3_townhall.mp3")
        chunks = mod.build_chunks("routed")
        by_id = {c.chunk_id: c for c in chunks}
        index = mod.build_index(chunks)
        ranks = {}
        for qid, question in packet.QUESTIONS.items():
            ids = [c.chunk_id for c in mod.search(index, by_id, question["text"])]
            self.assertIn(question["expected_chunk"], ids, qid)
            ranks[qid] = ids.index(question["expected_chunk"]) + 1
        self.assertEqual((ranks["Q1"], ranks["Q2"], ranks["Q4"]), (1, 1, 1))
        self.assertLessEqual(ranks["Q3"], 3)
        question = packet.QUESTIONS["Q3"]["text"]
        audio = mod.search(index, by_id, question, modality="audio")
        self.assertEqual(audio[0].chunk_id, "townhall#1")


class TestTodo4Verify(unittest.TestCase):
    """TODO 4: verify_answer."""

    def test_todo4_grounded(self):
        verdict = mod.verify_answer("4,310 applications [fig1#0].", evidence())
        self.assertTrue(verdict.ok)
        self.assertFalse(verdict.abstained)
        self.assertEqual(verdict.cited, ["fig1#0"])
        self.assertEqual(verdict.cited_modalities, ["chart"])
        self.assertEqual((verdict.unknown, verdict.ungrounded_numbers), ([], []))

    def test_todo4_ungrounded_number(self):
        verdict = mod.verify_answer("About 4,500 applications [fig1#0].", evidence())
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.ungrounded_numbers, ["4500"])
        # A number held by a chunk that was not cited does not count.
        verdict = mod.verify_answer("200 applications [fig1#0].", evidence())
        self.assertEqual(verdict.ungrounded_numbers, ["200"])

    def test_todo4_citation_parsing(self):
        verdict = mod.verify_answer(
            "See [fig1#0, memo#0] and [fig1#0; fig9#0] [note 7].", evidence()
        )
        self.assertEqual(verdict.cited, ["fig1#0", "memo#0", "fig9#0"])
        self.assertEqual(verdict.unknown, ["fig9#0"])
        self.assertEqual(verdict.cited_modalities, ["chart", "text"])
        self.assertEqual(verdict.ungrounded_numbers, [])
        self.assertFalse(verdict.ok)

    def test_todo4_no_citation_and_abstain(self):
        bare = mod.verify_answer("4,310 applications.", evidence())
        self.assertFalse(bare.ok)
        self.assertEqual(bare.cited, [])
        abstain = mod.verify_answer("Not in context", evidence())
        self.assertTrue(abstain.abstained and abstain.ok)
        hedged = mod.verify_answer("NOT IN CONTEXT [memo#0]", evidence())
        self.assertFalse(hedged.abstained)

    def test_todo4_labels_and_times(self):
        verdict = mod.verify_answer("Q3 FY2026 chart [fig1#0].", evidence())
        self.assertEqual(verdict.ungrounded_numbers, [])
        verdict = mod.verify_answer(
            "October 14, announced at 05:06-10:31 [townhall#1].", evidence()
        )
        self.assertTrue(verdict.ok)
        verdict = mod.verify_answer("October 14, 2026 [townhall#1].", evidence())
        self.assertEqual(verdict.ungrounded_numbers, ["2026"])

    def test_todo4_compare_with_scripted_answers(self):
        mod.verify_answer("NOT IN CONTEXT", {})
        llm = ScriptedLLM(COMPARE_ANSWERS)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            table = mod.compare(llm)
        self.assertEqual(llm.remaining, 0)
        for strategy, (cells, retrieved, correct) in EXPECTED_GRID.items():
            row = table[strategy]
            self.assertEqual(list(row["cells"].values()), cells, strategy)
            self.assertEqual((row["retrieved"], row["correct"]), (retrieved, correct))
            self.assertIn(
                f"retrieved {retrieved}/4 · correct {correct}/4", printed.getvalue()
            )
        self.assertIn("['10']", printed.getvalue())


class CappedLLM:
    """A hard stop for Layer 2: at most LIVE_CALL_CAP model calls in total."""

    def __init__(self, llm):
        self.llm = llm
        self.calls = 0

    def generate(self, prompt, **kwargs):
        if self.calls >= LIVE_CALL_CAP:
            raise AssertionError(f"Layer 2 is limited to {LIVE_CALL_CAP} model calls")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 10 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        llm = live_llm(needs={"text"}, call_budget=20)
        cls.llm = CappedLLM(llm) if llm is not None else None

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def run_once(self, strategy, qid):
        """One real question. Unfinished TODOs raise before any call is spent."""
        mod.verify_answer("NOT IN CONTEXT", {})
        result = mod.run_question(self.llm, mod.build_chunks(strategy), qid)
        self.assertIsNotNone(result["verdict"])
        return result

    def passes_citing(self, qid, chunk_id):
        result = self.run_once("routed", qid)
        ok = result["cell"] == "PASS" and chunk_id in result["verdict"].cited
        return ok, f"{result['cell']}: {result['answer']!r}"

    def at_least_two_of_three(self, trial):
        passes, runs, details = at_least(2, 3, trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_routed_chart_answer(self):
        self.at_least_two_of_three(lambda: self.passes_citing("Q1", "fig1#0"))

    def test_live_caption_cannot_ground_chart_number(self):
        def trial():
            result = self.run_once("caption_everything", "Q1")
            self.assertTrue(result["retrieved"], "the figure itself is retrieved")
            ok = bool(result["answer"]) and result["cell"] != "PASS"  # empty fails
            return ok, f"{result['cell']}: {result['answer']!r}"

        self.at_least_two_of_three(trial)

    def test_live_audio_cites_window(self):
        self.at_least_two_of_three(lambda: self.passes_citing("Q3", "townhall#1"))

    def test_live_text_only_cannot_answer(self):
        result = self.run_once("text_only", "Q1")
        reply = result["answer"]
        self.assertTrue(reply, "the model returned an empty reply")
        self.assertTrue(
            result["verdict"].abstained or not packet.check_answer("Q1", reply), reply
        )


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
