"""
Chapter 1.3 Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 25 tests. The seven TestGuided tests pass before you change
anything. Every other test class and test is named after the TODO it checks, so
a FAIL or ERROR line tells you which TODO to revisit. Layer 2 adds two TestLive
tests that call a real model (at most 16 calls); without --live, or without any
model backend, they are reported as skipped.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,import-error,missing-function-docstring
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import desk_agents as agents  # noqa: E402
import desk_data as data  # noqa: E402

mod = load_impl()

with open(os.path.join(HERE, "fixtures", "replies.json"), encoding="utf-8") as _f:
    REPLIES = json.load(_f)

TICKET = {ticket["id"]: ticket for ticket in data.TICKETS}
CONTRACTS = agents.CONTRACTS
CONTEXT = {"retrieved_ids": ["KB-02", "KB-07"]}
SPAN_KEYS = {"correlation_id", "agent", "attempt", "status", "errors", "llm_calls"}

CLASSIFIED = {"category": "refund", "confidence": 0.9, "refund_amount_usd": 1250}
DRAFTED = {
    "reply": "A supervisor must approve this refund before it is paid.",
    "cited_articles": ["KB-02"],
    "confidence": 0.8,
}
ENRICHED = {
    "ticket_id": "T2",
    "text": "Please refund my fee.",
    "permit_id": None,
    "applicant_tier": "unknown",
}


def handoff(sender, receiver, content, performative="inform", conv="corr-T2"):
    """One message about ticket T2."""
    return agents.Message(performative, sender, receiver, conv, content)


def classified(**changes):
    """A classifier message with some fields changed."""
    return handoff("classifier", "responder", {**CLASSIFIED, **changes})


def check(msg, **kwargs):
    """check_handoff against the sender's contract."""
    return mod.check_handoff(msg, CONTRACTS[msg.sender], **kwargs)


def meets_contract(content, agent):
    """A small reference validator, so guided tests do not depend on TODO 1."""
    fields = CONTRACTS[agent]["fields"]
    if set(content) != set(fields):
        return False
    types = {"string": str, "number": (int, float), "boolean": bool, "list": list}
    for name, rule in fields.items():
        value = content[name]
        if value is None:
            if not rule.get("nullable"):
                return False
            continue
        if not isinstance(value, types[rule["type"]]):
            return False
        if "enum" in rule and value not in rule["enum"]:
            return False
        if "min" in rule and value < rule["min"]:
            return False
        if "max" in rule and value > rule["max"]:
            return False
        if "min_len" in rule and len(value) < rule["min_len"]:
            return False
    return True


def intake_state(ticket):
    """State after the intake step."""
    state = {"ticket": ticket, "degraded": []}
    state["intake"] = agents.intake(None, state)
    return state


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_chain_success_values(self):
        self.assertEqual(round(agents.chain_success(0.95, 5), 4), 0.7738)
        self.assertEqual(round(agents.chain_success(0.9, 3), 3), 0.729)

    def test_retrieval_is_deterministic(self):
        expected = {
            "T1": ["KB-01", "KB-02"],
            "T2": ["KB-02", "KB-07"],
            "T3": ["KB-03"],
            "T4": ["KB-04"],
            "T5": ["KB-05"],
            "T6": ["KB-06", "KB-08"],
        }
        run = agents.build_agents()["retrieval"].run
        found = {
            tid: [a["id"] for a in run(None, intake_state(t))["articles"]]
            for tid, t in TICKET.items()
        }
        self.assertEqual(found, expected)

    def test_intake_extracts_permit_and_tier(self):
        t2 = intake_state(TICKET["T2"])["intake"]
        self.assertEqual(
            (t2["permit_id"], t2["applicant_tier"]), ("BP-2077", "commercial")
        )
        t4 = intake_state(TICKET["T4"])["intake"]
        self.assertEqual((t4["permit_id"], t4["applicant_tier"]), (None, "unknown"))
        with self.assertRaises(agents.AgentError):
            intake_state({"id": "T0", "text": "  "})

    def test_escalation_rules(self):
        angry = "My lawyer says you owe me money back."
        cases = [
            ("other", None, "Hello", [], ["category_other"]),
            ("refund", 1250, "Hello", [], ["refund_over_authority"]),
            ("refund", 500, "Hello", ["retrieval"], []),
            ("refund", "$1,250", "Hello", [], ["refund_amount_missing"]),
            (
                "refund",
                None,
                angry,
                ["classifier"],
                ["refund_amount_missing", "sensitive_term", "fallback_used"],
            ),
        ]
        for category, amount, text, degraded, expected in cases:
            state = {
                "intake": {"text": text},
                "classifier": {"category": category, "refund_amount_usd": amount},
                "degraded": degraded,
            }
            result = agents.escalation(None, state)
            self.assertEqual(result["reasons"], expected, (category, amount))
            self.assertEqual(result["escalate"], bool(expected))

    def test_fallbacks_meet_contracts(self):
        odd = {"id": "T0", "text": "Where do I park?"}
        for ticket in [*data.TICKETS, odd]:
            state = intake_state(ticket)
            for name in ("retrieval", "classifier", "responder"):
                state[name] = agents.FALLBACKS[name](state)
                self.assertTrue(meets_contract(state[name], name), (ticket["id"], name))
        self.assertEqual(agents.rule_classify(odd["text"])["category"], "other")

    def test_unguarded_drift_starves_responder(self):
        llm = ScriptedLLM([REPLIES["cls_T2_ok"], REPLIES["resp_nocite"]])
        result = agents.run_unguarded(llm, TICKET["T2"], retrieval_version="v2")
        self.assertEqual(result["articles_seen"], 0)
        self.assertEqual(result["cited_articles"], [])
        self.assertEqual(result["llm_calls"], 2)
        self.assertIn("(no articles)", llm.prompts[1])

    def test_single_agent_parses_scripted_reply(self):
        llm = ScriptedLLM([REPLIES["single_T2"]])
        result = agents.single_agent(llm, TICKET["T2"])
        self.assertEqual(result["category"], "refund")
        self.assertIs(result["escalate"], True)
        self.assertEqual(result["llm_calls"], 1)


class TestTodo1CheckHandoff(unittest.TestCase):
    """TODO 1: check_handoff."""

    def test_todo1_valid_messages_have_no_errors(self):
        for sender, receiver, content in (
            ("intake", "retrieval", ENRICHED),
            ("classifier", "responder", CLASSIFIED),
            ("responder", "escalation", DRAFTED),
        ):
            msg = handoff(sender, receiver, content)
            errors = check(msg, expected=(sender, receiver, "corr-T2"), context=CONTEXT)
            self.assertEqual(errors, [], sender)

    def test_todo1_envelope(self):
        expected = ("classifier", "responder", "corr-T2")
        stray = handoff("responder", "classifier", CLASSIFIED, conv="corr-T1")
        errors = mod.check_handoff(stray, CONTRACTS["classifier"], expected=expected)
        self.assertEqual(
            errors,
            [
                "envelope: expected route 'classifier->responder', "
                "got 'responder->classifier'",
                "envelope: conversation_id 'corr-T1' does not match 'corr-T2'",
            ],
        )
        asked = handoff("classifier", "responder", "refund", performative="request")
        self.assertEqual(
            check(asked),
            [
                "envelope: performative 'request' is not 'inform'",
                "content: expected an object, got str",
            ],
        )

    def test_todo1_field_name_drift(self):
        drifted = handoff("retrieval", "classifier", {"documents": []})
        self.assertEqual(
            check(drifted),
            [
                "'articles': missing required field",
                "'documents': unexpected field (not in contract)",
            ],
        )
        self.assertEqual(
            check(classified(zeta=1, alpha=2)),
            [
                "'alpha': unexpected field (not in contract)",
                "'zeta': unexpected field (not in contract)",
            ],
        )

    def test_todo1_units_and_ranges(self):
        self.assertEqual(
            check(classified(confidence=85)),
            ["'confidence': 85 outside [0, 1] (unit: fraction 0-1)"],
        )
        self.assertEqual(
            check(classified(refund_amount_usd=-5)),
            ["'refund_amount_usd': -5 outside [0, inf] (unit: US dollars)"],
        )

    def test_todo1_types(self):
        for bad, name in (("$1,250", "str"), (True, "bool")):
            self.assertEqual(
                check(classified(refund_amount_usd=bad)),
                [f"'refund_amount_usd': expected number, got {name}"],
            )
        self.assertEqual(
            check(classified(confidence="0.9")),
            ["'confidence': expected number, got str"],
        )

    def test_todo1_nullability_and_enum(self):
        self.assertEqual(
            check(classified(category=None)), ["'category': null not allowed"]
        )
        self.assertEqual(check(classified(refund_amount_usd=None)), [])
        errors = check(classified(category="billing"))
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].startswith("'category': 'billing' not in ["))

    def test_todo1_citations_and_length(self):
        cites = handoff(
            "responder", "escalation", {**DRAFTED, "cited_articles": ["KB-02", "KB-99"]}
        )
        self.assertEqual(
            check(cites, context=CONTEXT),
            ["'cited_articles': 'KB-99' was not sent by retrieval"],
        )
        self.assertEqual(check(cites), [])
        self.assertEqual(check(cites, context={}), [])
        short = handoff("responder", "escalation", {**DRAFTED, "reply": "Done."})
        self.assertEqual(check(short), ["'reply': shorter than 20 characters"])


class TestTodo2RunStep(unittest.TestCase):
    """TODO 2: run_step, driven through the provided run_supervised."""

    def run_ticket(self, ticket, names, **kwargs):
        """Run one ticket on recorded replies; every reply must be used."""
        llm = ScriptedLLM([REPLIES[name] for name in names])
        outcome = mod.run_supervised(llm, ticket, **kwargs)
        self.assertEqual(len(llm.prompts), len(names), "unexpected model calls")
        self.assertEqual(outcome.llm_calls, len(names))
        for span in outcome.trace:
            self.assertEqual(set(span), SPAN_KEYS)
            self.assertEqual(span["correlation_id"], f"corr-{ticket['id']}")
        return llm, outcome

    @staticmethod
    def statuses(outcome, agent):
        """The span statuses of one agent, in order."""
        return [s["status"] for s in outcome.trace if s["agent"] == agent]

    def test_todo2_happy_path(self):
        _, outcome = self.run_ticket(TICKET["T1"], ["cls_T1_ok", "resp_T1_ok"])
        self.assertEqual(outcome.status, "resolved")
        self.assertEqual([s["status"] for s in outcome.trace], ["ok"] * 5)
        self.assertEqual([s["llm_calls"] for s in outcome.trace], [0, 0, 1, 1, 0])
        self.assertEqual(outcome.degraded, [])
        self.assertEqual(outcome.events, [])

    def test_todo2_one_repair_with_feedback(self):
        llm, outcome = self.run_ticket(
            TICKET["T2"], ["cls_T2_pct", "cls_T2_ok", "resp_T2_ok"]
        )
        self.assertEqual(self.statuses(outcome, "classifier"), ["violation", "ok"])
        self.assertEqual(
            [s["attempt"] for s in outcome.trace if s["agent"] == "classifier"], [1, 2]
        )
        self.assertIn("Your previous output was rejected: ", llm.prompts[1])
        self.assertIn("outside [0, 1]", llm.prompts[1])
        self.assertIn("Reply with corrected JSON only.", llm.prompts[1])
        self.assertEqual(outcome.degraded, [])
        self.assertEqual(len(outcome.events), 1)
        self.assertEqual(outcome.events[0]["correlation_id"], "corr-T2")

    def test_todo2_fallback_after_two_failures(self):
        _, outcome = self.run_ticket(
            TICKET["T2"], ["cls_prose", "cls_prose", "resp_T2_ok"]
        )
        self.assertEqual(
            self.statuses(outcome, "classifier"),
            ["exception", "exception", "fallback"],
        )
        first = next(s for s in outcome.trace if s["agent"] == "classifier")
        self.assertTrue(first["errors"][0].startswith("exception: unparseable"))
        self.assertEqual(outcome.degraded, ["classifier"])
        self.assertEqual(outcome.reasons, ["refund_over_authority", "fallback_used"])
        self.assertEqual(outcome.status, "escalated")

    def test_todo2_contains_the_renamed_field(self):
        llm, outcome = self.run_ticket(
            TICKET["T2"], ["cls_T2_ok", "resp_T2_cached"], retrieval_version="v2"
        )
        self.assertEqual(self.statuses(outcome, "retrieval"), ["violation", "fallback"])
        self.assertEqual(outcome.degraded, ["retrieval"])
        self.assertIn("KB-05", llm.prompts[0])
        self.assertEqual(outcome.cited_articles, ["KB-07"])
        self.assertEqual(outcome.reasons, ["refund_over_authority"])
        self.assertEqual(outcome.status, "escalated")

    def test_todo2_call_budget(self):
        _, outcome = self.run_ticket(TICKET["T1"], ["cls_T1_ok"], max_llm_calls=1)
        self.assertEqual(self.statuses(outcome, "responder"), ["budget", "fallback"])
        stopped = next(s for s in outcome.trace if s["status"] == "budget")
        self.assertEqual(stopped["errors"], ["llm budget exhausted"])
        self.assertEqual(stopped["llm_calls"], 0)
        self.assertEqual(outcome.degraded, ["responder"])
        self.assertEqual(outcome.reasons, ["fallback_used"])
        # The budget also stops a repair attempt.
        _, outcome = self.run_ticket(TICKET["T2"], ["cls_T2_pct"], max_llm_calls=1)
        self.assertEqual(
            self.statuses(outcome, "classifier"), ["violation", "budget", "fallback"]
        )
        self.assertEqual(outcome.degraded, ["classifier", "responder"])

    def test_todo2_halt_sends_ticket_to_error_queue(self):
        blank = {"id": "T0", "text": "   "}
        _, outcome = self.run_ticket(blank, [])
        self.assertEqual(outcome.status, "error_queue")
        self.assertEqual([s["status"] for s in outcome.trace], ["exception"])
        self.assertEqual(outcome.events, [])
        with self.assertRaisesRegex(agents.Halt, "^intake: exception: empty ticket"):
            mod.run_step(
                agents.build_agents()["intake"],
                "retrieval",
                agents.CountingLLM(None),
                {"ticket": blank, "degraded": []},
                "corr-T0",
                [],
                4,
            )


class TestTodo3Diagnose(unittest.TestCase):
    """TODO 3: diagnose."""

    def setUp(self):
        self.log = data.load_log()

    def test_todo3_groups_by_conversation_in_order(self):
        found = mod.diagnose(self.log)
        self.assertEqual(list(found), ["corr-T7", "corr-T8", "corr-T9"])
        self.assertEqual([f["messages"] for f in found.values()], [5, 5, 9])

    def test_todo3_root_cause_and_affected(self):
        found = mod.diagnose(self.log)
        t7 = found["corr-T7"]["root_cause"]
        self.assertEqual((t7["agent"], t7["hop"], t7["seq"]), ("classifier", 2, 6))
        self.assertEqual(
            t7["errors"], ["'refund_amount_usd': expected number, got str"]
        )
        self.assertEqual(found["corr-T7"]["affected"], ["responder", "escalation"])
        t8 = found["corr-T8"]["root_cause"]
        self.assertEqual((t8["agent"], t8["hop"], t8["seq"]), ("retrieval", 1, 5))
        self.assertEqual(len(t8["errors"]), 2)
        self.assertEqual(
            found["corr-T8"]["affected"], ["classifier", "responder", "escalation"]
        )
        self.assertIsNone(found["corr-T9"]["root_cause"])
        self.assertEqual(found["corr-T9"]["affected"], [])

    def test_todo3_loop_pairs(self):
        found = mod.diagnose(self.log)
        self.assertEqual(
            found["corr-T9"]["loop_pairs"],
            ["classifier->responder", "responder->classifier"],
        )
        self.assertEqual(found["corr-T7"]["loop_pairs"], [])
        self.assertEqual(found["corr-T8"]["loop_pairs"], [])

    def test_todo3_checks_only_inform_from_known_agents(self):
        rows = [
            ("request", "classifier", {}),
            ("failure", "classifier", {}),
            ("inform", "watchdog", {}),
            ("inform", "retrieval", {"documents": []}),
            ("inform", "classifier", {}),
            ("inform", "retrieval", {}),
            ("inform", "classifier", {}),
        ]
        log = [
            {
                "seq": seq,
                "conversation_id": "corr-X",
                "performative": performative,
                "sender": sender,
                "receiver": "bus",
                "content": content,
            }
            for seq, (performative, sender, content) in enumerate(rows, 1)
        ]
        found = mod.diagnose(log)["corr-X"]
        self.assertEqual(found["root_cause"]["agent"], "retrieval")
        self.assertEqual(found["root_cause"]["hop"], 3)
        self.assertEqual(found["affected"], ["classifier"])

    def test_todo3_does_not_change_the_log(self):
        before = copy.deepcopy(self.log)
        mod.diagnose(self.log)
        self.assertEqual(self.log, before)


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 16 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        cls.llm = live_llm(needs={"text"}, call_budget=20)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def supervised(self, ticket, **kwargs):
        """One live run. A failed model call must not pass as a fallback."""
        meter = agents.CountingLLM(self.llm)
        outcome = mod.run_supervised(meter, ticket, **kwargs)
        self.assertEqual(meter.errors, [], "the model backend failed")
        return outcome

    def test_live_escalation_rules_hold(self):
        for tid, reason in (
            ("T2", "refund_over_authority"),
            ("T6", "sensitive_term"),
        ):
            outcome = self.supervised(TICKET[tid])
            detail = (tid, outcome.status, outcome.reasons, outcome.trace)
            self.assertEqual(outcome.status, "escalated", detail)
            self.assertIn(reason, outcome.reasons, detail)
            self.assertLessEqual(outcome.llm_calls, 4, detail)
            self.assertEqual(
                {s["correlation_id"] for s in outcome.trace}, {f"corr-{tid}"}
            )

    def test_live_drift_is_contained(self):
        def trial():
            outcome = self.supervised(TICKET["T2"], retrieval_version="v2")
            caught = any(
                s["agent"] == "retrieval"
                and s["status"] == "violation"
                and any("'articles'" in e for e in s["errors"])
                for s in outcome.trace
            )
            ok = (
                caught
                and "retrieval" in outcome.degraded
                and outcome.status == "escalated"
                and set(outcome.cited_articles) <= set(data.CACHED_ARTICLE_IDS)
            )
            return ok, (outcome.status, outcome.degraded, outcome.cited_articles)

        passes, runs, details = at_least(1, 2, trial)
        self.assertGreaterEqual(passes, 1, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
