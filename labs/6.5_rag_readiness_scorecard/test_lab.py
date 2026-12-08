"""
Chapter 6.5 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 23 tests. The six TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model:
at most 17 calls, JSON repair calls included, with saved replies off. Without
--live, or without any model backend, they are reported as skipped. A failed or
unreadable model reply never counts as a pass.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import unittest
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,missing-function-docstring
import rag_env as env  # noqa: E402
from labkit.errors import BackendUnavailable  # noqa: E402
from labkit.jsonutil import json_with_retries  # noqa: E402
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

mod = load_impl()
GOLDS = env.golds()
WEEK1 = env.load_traces("week1")
WEEK5 = env.load_traces("week5")
RECORD = {t["qid"]: t for t in WEEK1 + WEEK5}
with open(
    os.path.join(HERE, "fixtures", "live_q03_reply.json"), encoding="utf-8"
) as handle:
    Q03_REPLY = json.load(handle)["reply"]

RECORD_KEYS = {
    "qid",
    "question_id",
    "query",
    "status",
    "cache_hit",
    "abstained",
    "retrieved",
    "answer",
    "stages_ms",
    "tokens_in",
    "tokens_out",
}

ERROR_TRACE = {
    "qid": "W1-21",
    "question_id": "Q03",
    "query": env.QUESTIONS["Q03"]["text"],
    "status": "error",
    "cache_hit": False,
    "abstained": False,
    "retrieved": [],
    "answer": "",
    "stages_ms": {"cache": 2, "retrieve": 5000},
    "tokens_in": 0,
    "tokens_out": 0,
}

EXPECTED_WEEK1 = {
    "p50_ms": 912,
    "p95_ms": 1692,
    "p99_ms": 1892,
    "context_recall": 1.0,
    "context_precision": 18 / 19,
    "citation_accuracy": 18 / 19,
    "answer_accuracy": 19 / 20,
    "cost_per_query": 0.03476 / 20,
    "error_rate": 0.0,
    "cache_hit_rate": 0.25,
}

EXPECTED_WEEK5 = {
    "p50_ms": 902,
    "p95_ms": 1732,
    "p99_ms": 1812,
    "context_recall": 14 / 18,
    "context_precision": 14 / 18,
    "citation_accuracy": 16 / 17,
    "answer_accuracy": 14 / 20,
    "cost_per_query": 0.03182 / 20,
    "error_rate": 0.0,
    "cache_hit_rate": 0.30,
}

# Layer 2: these questions, one model call each, then the judge set.
LIVE_QIDS = ("Q01", "Q02", "Q03", "Q07", "Q08")
LIVE_CALL_CAP = len(LIVE_QIDS) + 2 * len(env.JUDGE_SET)  # 17


def quiet(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Call `function` and hide what it prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def ticking(*readings: float) -> Any:
    """A clock that returns these readings, in order."""
    values = iter(readings)
    return lambda: next(values)


def offline(_prompt: str) -> str:
    """A model that cannot be reached."""
    raise BackendUnavailable("no network", "scripted")


def log_line(qid: str, sections: str, answer: str, **changes: Any) -> dict:
    """A served log record for question `qid` with these retrieved sections."""
    record = dict(ERROR_TRACE, status="ok", question_id=qid, answer=answer)
    record["retrieved"] = [[doc, 0.5] for doc in sections.split()]
    record["abstained"] = env.is_abstain(answer)
    record["stages_ms"] = {"cache": 2, "retrieve": 150, "generate": 900}
    record.update(changes)
    return record


def label_of(trace: dict) -> str:
    return mod.attribute_failure(trace, GOLDS[trace["question_id"]], env.KB_ALL)


def card_of(traces: list, **kwargs: Any) -> Any:
    return mod.readiness_scorecard(traces, GOLDS, env.KB_ALL, **kwargs)


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_fact_tokens_rules(self):
        self.assertEqual(
            mod.fact_tokens("Awards range from $5,000 to $25,000 [GH-04]."),
            ["5000", "25000"],
        )
        self.assertEqual(mod.fact_tokens("Form GR-14"), ["GR-14"])
        self.assertEqual(mod.fact_tokens("a 10% match"), ["10%"])

    def test_retrieve_gate(self):
        index = mod.build_index(env.KB)
        found = {
            qid: [doc for doc, _ in mod.retrieve(index, env.QUESTIONS[qid]["text"])]
            for qid in ("Q03", "Q04", "Q12")
        }
        self.assertEqual(found["Q03"], ["GH-03"])
        self.assertEqual(found["Q04"][0], "GH-04")
        self.assertEqual(found["Q12"], [])
        for trace in WEEK1 + WEEK5:  # the logs match what the retriever does
            self.assertEqual(
                mod.retrieve(index, trace["query"]), trace["retrieved"], trace["qid"]
            )

    def test_query_cost_rule(self):
        expected = {
            "W1-01": 0.00234,  # one section
            "W1-04": 0.00294,  # two sections
            "W1-12": 0.0002,  # abstained: no model call
            "W1-14": 0.0,  # cache hit
        }
        for line, cost in expected.items():
            self.assertAlmostEqual(mod.query_cost(RECORD[line]), cost, 9, line)

    def test_cache_key_hit_rates(self):
        self.assertEqual(len(env.QUERY_LOG), 40)
        expected = (
            (env.request_id_key, 0.0, 40, 0.00234),
            (env.exact_key, 0.10, 36, 0.002106),
            (env.normalized_key, 0.35, 26, 0.001521),
        )
        for key_fn, hit_rate, entries, cost in expected:
            result = env.replay_cache(env.QUERY_LOG, key_fn)
            self.assertAlmostEqual(result["hit_rate"], hit_rate, 9)
            self.assertEqual(result["entries"], entries)
            self.assertAlmostEqual(result["mean_cost"], cost, 9)
        cache = env.replay_cache(env.QUERY_LOG, env.normalized_key)["cache"]
        self.assertEqual(cache.invalidate_doc("GH-03"), 5)
        self.assertEqual(len(cache), 21)

    def test_run_query_trace_schema(self):
        llm, cache = ScriptedLLM([Q03_REPLY]), mod.ResponseCache()
        first = mod.run_query(
            llm, "Q03", cache=cache, clock=ticking(0.0, 0.002, 0.152, 1.052)
        )
        self.assertEqual(set(first), RECORD_KEYS)
        self.assertEqual(
            first["stages_ms"], {"cache": 2, "retrieve": 150, "generate": 900}
        )
        self.assertEqual([doc for doc, _ in first["retrieved"]], ["GH-03"])
        self.assertEqual((first["status"], first["answer"]), ("ok", Q03_REPLY))
        self.assertGreater(first["tokens_in"], 0)
        self.assertEqual(len(llm.calls), 1)

        again = mod.run_query(llm, "Q03", cache=cache, clock=ticking(0.0, 0.009))
        self.assertTrue(again["cache_hit"])
        self.assertEqual(again["stages_ms"], {"cache": 9})
        self.assertEqual((again["answer"], again["tokens_in"]), (Q03_REPLY, 0))
        none = mod.run_query(llm, "Q12", cache=cache)
        self.assertTrue(none["abstained"])
        self.assertEqual(none["answer"], env.ABSTAIN)
        self.assertEqual(len(llm.calls), 1)  # neither made a call

        for broken in (ScriptedLLM(offline), ScriptedLLM(["   "])):
            empty = mod.ResponseCache()
            failed = quiet(mod.run_query, broken, "Q03", cache=empty)
            self.assertEqual((failed["status"], failed["answer"]), ("error", ""))
            self.assertEqual(len(empty), 0)  # failures are never cached

    def test_judge_claim_parses_verdict(self):
        chunk = env.KB["GH-05"]
        said_no = ScriptedLLM(['{"supported": false, "reason": "x"}'])
        self.assertIs(mod.judge_claim(said_no, "claim", chunk), False)
        said_yes = ScriptedLLM(['{"supported": true}'])
        self.assertIs(mod.judge_claim(said_yes, "claim", chunk), True)
        for unreadable in (["yes", "yes"], ['{"supported": "true"}'] * 2):
            llm = ScriptedLLM(unreadable)
            self.assertIsNone(quiet(mod.judge_verdict, llm, "claim", chunk))
            self.assertEqual(len(llm.calls), 2)  # one call and one repair
            llm = ScriptedLLM(unreadable)
            self.assertIs(quiet(mod.judge_claim, llm, "claim", chunk), False)
        down = ScriptedLLM(offline)
        self.assertIsNone(quiet(mod.judge_verdict, down, "claim", chunk))


class TestTodo1CheckCitations(unittest.TestCase):
    """TODO 1: check_citations."""

    def test_todo1_supported_two_claims(self):
        checks = mod.check_citations(env.ANSWERS["Q10"], ["GH-03", "GH-02"], env.KB)
        self.assertEqual([c.status for c in checks], ["supported", "supported"])
        self.assertEqual([c.facts for c in checks], [["GR-14"], ["21"]])
        self.assertEqual([c.cited for c in checks], [["GH-02"], ["GH-03"]])
        self.assertTrue(checks[1].sentence.startswith("The review takes"))

    def test_todo1_altered_number_unsupported(self):
        checks = mod.check_citations(RECORD["W1-08"]["answer"], ["GH-08"], env.KB)
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0].facts, ["GR-31", "60"])
        self.assertEqual(checks[0].status, "unsupported")
        # Only the CITED section counts, even if another retrieved one has it.
        wrong = mod.check_citations(
            "The review takes up to 21 business days [GH-02].",
            ["GH-02", "GH-03"],
            env.KB,
        )
        self.assertEqual([c.status for c in wrong], ["unsupported"])

    def test_todo1_uncited_claim(self):
        checks = mod.check_citations(
            "The review takes up to 21 business days.", ["GH-03"], env.KB
        )
        self.assertEqual([(c.cited, c.status) for c in checks], [([], "uncited")])

    def test_todo1_citation_outside_context(self):
        for cited in ("GH-05", "GH-99"):
            checks = mod.check_citations(
                f"File Form GR-14 online [{cited}].", ["GH-02"], env.KB
            )
            self.assertEqual([c.status for c in checks], ["invalid_citation"], cited)
        mixed = mod.check_citations(
            "File Form GR-14 online [GH-02] [GH-99] [GH-02].", ["GH-02"], env.KB
        )
        self.assertEqual(mixed[0].cited, ["GH-02", "GH-99"])
        self.assertEqual(mixed[0].status, "invalid_citation")

    def test_todo1_no_fact_claims_not_graded(self):
        for answer in (env.JUDGE_SET[2]["claim"], env.ABSTAIN, env.ANSWERS["Q05"]):
            self.assertEqual(mod.check_citations(answer, ["GH-05"], env.KB), [])


class TestTodo2AttributeFailure(unittest.TestCase):
    """TODO 2: attribute_failure."""

    def test_todo2_error_first(self):
        self.assertEqual(label_of(ERROR_TRACE), "error")
        self.assertEqual(label_of(dict(ERROR_TRACE, question_id="Q12")), "error")

    def test_todo2_out_of_scope(self):
        self.assertEqual(label_of(RECORD["W1-12"]), "ok")
        self.assertEqual(label_of(RECORD["W5-05"]), "ungrounded_answer")

    def test_todo2_faithful_to_stale_context_is_retrieval_miss(self):
        stale = RECORD["W5-01"]
        checks = mod.check_citations(stale["answer"], ["GH-04"], env.KB_ALL)
        self.assertEqual([c.status for c in checks], ["supported"])
        self.assertEqual(label_of(stale), "retrieval_miss")
        # Retrieval is asked about first, even when generation also went wrong.
        both = dict(stale, answer="The maximum award is $99,000 [GH-04].")
        self.assertEqual(label_of(both), "retrieval_miss")

    def test_todo2_unfaithful(self):
        self.assertEqual(label_of(RECORD["W1-08"]), "unfaithful")

    def test_todo2_incomplete(self):
        first_only = env.split_sentences(env.ANSWERS["Q10"])[0]
        self.assertEqual(
            label_of(log_line("Q10", "GH-03 GH-02", first_only)), "incomplete"
        )
        # Q05 needs no figures, but a blank answer is still not an answer.
        self.assertEqual(label_of(log_line("Q05", "GH-05", "")), "incomplete")
        self.assertEqual(label_of(log_line("Q05", "GH-05", env.ANSWERS["Q05"])), "ok")

    def test_todo2_abstain_cases(self):
        found = log_line("Q03", "GH-03", env.ABSTAIN)
        self.assertEqual(label_of(found), "false_abstain")
        missed = log_line("Q03", "", env.ABSTAIN)
        self.assertEqual(label_of(missed), "retrieval_miss")


class TestTodo3Scorecard(unittest.TestCase):
    """TODO 3: readiness_scorecard."""

    def check_metrics(self, card, expected):
        self.assertEqual(set(card.metrics), set(expected))
        for name, value in expected.items():
            places = 9 if name == "cost_per_query" else 6
            self.assertAlmostEqual(card.metrics[name], value, places, name)

    def test_todo3_week1_ready(self):
        card = card_of(WEEK1)
        self.check_metrics(card, EXPECTED_WEEK1)
        self.assertEqual(card.dims, dict.fromkeys(env.DIMENSIONS, True))
        self.assertIs(card.ready, True)
        self.assertEqual(card.failing, [])

    def test_todo3_week5_quality_fails(self):
        card = card_of(WEEK5)
        self.check_metrics(card, EXPECTED_WEEK5)
        self.assertEqual(
            card.dims,
            {
                "performance": True,
                "quality": False,
                "cost": True,
                "reliability": True,
            },
        )
        self.assertIs(card.ready, False)
        self.assertEqual(
            card.failing,
            ["context_recall", "context_precision", "answer_accuracy"],
        )

    def test_todo3_attribution_counts(self):
        self.assertEqual(card_of(WEEK1).attribution, {"ok": 19, "unfaithful": 1})
        self.assertEqual(
            card_of(WEEK5).attribution,
            {
                "ok": 14,
                "retrieval_miss": 4,
                "ungrounded_answer": 1,
                "unfaithful": 1,
            },
        )
        missed = [t["qid"] for t in WEEK5 if label_of(t) == "retrieval_miss"]
        self.assertEqual(missed, ["W5-01", "W5-02", "W5-03", "W5-04"])
        self.assertEqual(label_of(RECORD["W5-11"]), "unfaithful")

    def test_todo3_error_trace_counts_against_reliability(self):
        card = card_of(WEEK1 + [ERROR_TRACE])
        self.check_metrics(
            card,
            dict(
                EXPECTED_WEEK1,
                error_rate=1 / 21,
                cost_per_query=0.03496 / 21,
                cache_hit_rate=5 / 21,
            ),
        )
        self.assertIs(card.dims["reliability"], False)
        self.assertIs(card.ready, False)
        self.assertEqual(card.failing, ["error_rate"])
        self.assertEqual(card.attribution["error"], 1)

    def test_todo3_thresholds_inclusive_and_empty(self):
        cost = card_of(WEEK1).metrics["cost_per_query"]
        at_limit = dict(env.SLO, p95_ms_max=1692, cost_per_query_max=cost)
        self.assertIs(card_of(WEEK1, slo=at_limit).ready, True)
        too_tight = dict(env.SLO, p95_ms_max=1691, context_recall_min=1.0)
        self.assertEqual(card_of(WEEK1, slo=too_tight).failing, ["p95_ms"])
        with self.assertRaises(ValueError):
            card_of([])
        with self.assertRaises(ValueError):
            card_of([dict(ERROR_TRACE, question_id=None)])

    def test_todo3_unmeasured_metrics_fail_closed(self):
        # Only an out-of-scope question: there is nothing to grade quality on.
        card = card_of([RECORD["W1-12"]])
        for name in ("context_recall", "context_precision", "citation_accuracy"):
            self.assertFalse(math.isfinite(card.metrics[name]), name)
            self.assertIn(name, card.failing)
        self.assertEqual((card.dims["quality"], card.ready), (False, False))
        # Every query failed: nothing was served at all.
        card = card_of([ERROR_TRACE])
        self.assertEqual(
            card.dims,
            {
                "performance": False,
                "quality": False,
                "cost": True,
                "reliability": False,
            },
        )
        # A record without timings is not a fast record, even with no real limit.
        untimed = WEEK1[:-1] + [dict(WEEK1[-1], stages_ms={})]
        card = card_of(untimed, slo=dict(env.SLO, p99_ms_max=math.inf))
        self.assertEqual((card.failing, card.ready), (["p99_ms"], False))
        # A dimension nobody set a limit for has not passed.
        partial = {k: v for k, v in env.SLO.items() if k != "error_rate_max"}
        card = card_of(WEEK1, slo=partial)
        self.assertEqual((card.dims["reliability"], card.ready), (False, False))


class CappedLLM:
    """The live model with a hard call limit that counts JSON repair calls too."""

    def __init__(self, llm: Any, cap: int):
        self.llm, self.cap, self.calls = llm, cap, 0

    @property
    def last_usage(self) -> dict:
        return self.llm.last_usage

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self.calls >= self.cap:
            raise AssertionError(f"the live call limit of {self.cap} was reached")
        self.calls += 1
        return self.llm.generate(prompt, **kwargs)

    def generate_json(
        self, prompt: str, schema: dict, *, retries: int = 2, **_kwargs: Any
    ) -> Any:
        return json_with_retries(
            lambda text, _attempt: self.generate(text, cache=False),
            prompt,
            schema,
            retries,
        )


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 17 calls, no saved replies."""

    llm = None

    @classmethod
    def setUpClass(cls):
        model = live_llm(needs={"text"}, call_budget=20)
        cls.llm = None if model is None else CappedLLM(model, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def test_live_grounded_answers(self):
        label_of(WEEK1[0])  # an unfinished TODO stops here, before any model call
        cache, index = mod.ResponseCache(), mod.build_index(env.KB)
        questions, generated = iter(LIVE_QIDS), []

        def trial():
            qid = next(questions)
            trace = mod.run_query(
                self.llm, qid, index=index, cache=cache, llm_cache=False
            )
            label = mod.attribute_failure(trace, GOLDS[qid], env.KB)
            called = "generate" in trace["stages_ms"] and trace["status"] == "ok"
            if called:
                generated.append(trace)
            return called and label == "ok", (qid, label, trace["answer"])

        passes, runs, details = at_least(4, len(LIVE_QIDS), trial)
        self.assertGreaterEqual(passes, 4, f"{passes} of {runs} ok: {details}")
        for trace in generated:
            stages = dict(trace["stages_ms"])
            generate = stages.pop("generate")
            self.assertGreater(generate, max(stages.values()), trace["question_id"])

    def test_live_judge_agrees_with_labels(self):
        items = iter(env.JUDGE_SET)

        def trial():
            item = next(items)
            verdict = mod.judge_verdict(
                self.llm, item["claim"], env.KB[item["chunk_id"]], llm_cache=False
            )
            # None (no readable verdict) matches neither label.
            return verdict is item["label"], (item["id"], verdict)

        passes, runs, details = at_least(5, len(env.JUDGE_SET), trial)
        self.assertGreaterEqual(passes, 5, f"{passes} of {runs} agree: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
