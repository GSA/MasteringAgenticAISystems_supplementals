"""
Chapter 1.5B Lab: self-check.

Layer 1 (offline, always):     python3 test_lab.py
Layer 2 (real model, bounded): python3 test_lab.py --live
                               (in Colab: %run test_lab.py --live)

Layer 1 has 20 tests. The five TestGuided tests pass before you change anything.
Every other test is named after the TODO it checks, so a FAIL or ERROR line tells
you which TODO to revisit. Layer 2 adds two TestLive tests that call a real model
(at most 18 calls); without --live, or without any model backend, they are
reported as skipped.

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

# pylint: disable=wrong-import-position
from labkit.testing import ScriptedLLM, at_least, live_llm, load_impl  # noqa: E402

import travel_env as env  # noqa: E402

mod = load_impl()


def fixture(name):
    with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as handle:
        return json.load(handle)


LABEL_REPLIES = fixture("classify_replies.json")
ITINERARY_REPLY = fixture("itinerary_reply.json")["R1"]
R1, R4 = env.REQUESTS[0], env.REQUESTS[3]
BOOKING_NODES = [
    "classify",
    "extract_itinerary",
    "search_next_leg",
    "search_next_leg",
    "compare_fares",
    "recommend",
]
# Layer 2 worst case: routing 3 trials x 4 calls + booking 3 trials x 2 calls = 18.
LIVE_CALL_CAP = 20


def demo_state():
    return copy.deepcopy(mod.DEMO_STATE)


def with_one_result():
    """DEMO_STATE after leg 1 has been searched."""
    state = demo_state()
    options = copy.deepcopy(env.FARES[("sacramento", "denver")])
    state["flight_results"] = [{"leg": 1, **state["itinerary"][0], "options": options}]
    state["current_step"] = "leg_1_searched"
    return state


def booking_run(fail_plan=None, max_attempts=3):
    """R1 through your run_with_recovery with a scripted model."""
    llm = mod.CountingLLM(ScriptedLLM(["booking", ITINERARY_REPLY]))
    api = env.FareAPI(fail_plan)
    result = mod.run_with_recovery(
        mod.build_travel_graph(llm, api), mod.initial_state(R1), max_attempts
    )
    return result, llm, api


class TestGuided(unittest.TestCase):
    """The provided pieces from the We Do section. These pass from the start."""

    def test_fare_api_failure_plan_is_deterministic(self):
        api = env.FareAPI(env.FAIL_PLAN_DEMO)
        for _ in range(2):
            with self.assertRaises(env.TransientAPIError):
                api.search("Denver", "Chicago", "2027-03-10")
        self.assertEqual(len(api.search("DEN", "Chicago, IL", "2027-03-10")), 3)
        self.assertEqual(api.calls, 3)

    def test_reducer_comes_from_annotation(self):
        graph = mod.build_travel_graph(None, env.FareAPI())
        state = with_one_result()
        new = graph.apply_update(
            state, {"flight_results": [{"leg": 2}], "current_step": "next"}
        )
        self.assertEqual([r["leg"] for r in new["flight_results"]], [1, 2])
        self.assertEqual(new["current_step"], "next")
        self.assertEqual(len(state["flight_results"]), 1)
        with self.assertRaises(KeyError):
            graph.apply_update(state, {"flight_result": []})

    def test_describe_and_bad_route(self):
        text = mod.build_travel_graph(None, env.FareAPI()).describe()
        self.assertIn(
            "classify --route_request--> answer_policy | answer_reimbursement | "
            "extract_itinerary | human_review",
            text.split("\n"),
        )
        self.assertIn(
            "search_next_leg --more_legs--> compare_fares | search_next_leg", text
        )
        broken = mod.build_travel_graph(
            None, env.FareAPI(), router=lambda state: "nowhere"
        )
        with self.assertRaises(ValueError):
            broken.next_node("classify", mod.initial_state(R1))

    def test_stateless_restart_repeats_work(self):
        llm = mod.CountingLLM(ScriptedLLM(["booking", ITINERARY_REPLY] * 3))
        api = env.FareAPI(env.FAIL_PLAN_DEMO)
        result = mod.run_stateless(llm, R1, api)
        self.assertEqual((result.status, result.attempts), ("completed", 3))
        self.assertEqual((llm.calls, api.calls), (6, 6))
        self.assertEqual(mod.repeated_steps(result), 6)
        self.assertEqual(result.checkpoints, [])

    def test_shallow_node_duplicates_leg_one(self):
        api = env.FareAPI()
        graph = mod.build_travel_graph(
            None, api, search_node=mod.search_next_leg_shallow
        )
        final = graph.run_from("search_next_leg", demo_state(), [], [])
        self.assertEqual([r["leg"] for r in final["flight_results"]], [1, 1])
        self.assertEqual(api.calls, 1)
        self.assertIn("$578", final["response"])


class TestTodo1SearchNextLeg(unittest.TestCase):
    """TODO 1: search_next_leg."""

    def test_todo1_returns_a_one_leg_partial_update(self):
        update = mod.search_next_leg(demo_state(), env.FareAPI())
        self.assertEqual(set(update), {"flight_results", "current_step"})
        self.assertEqual(
            update["flight_results"],
            [
                {
                    "leg": 1,
                    **env.EXPECTED_ITINERARY_R1[0],
                    "options": env.FARES[("sacramento", "denver")],
                }
            ],
        )
        self.assertEqual(update["current_step"], "leg_1_searched")

    def test_todo1_leaves_the_input_unchanged(self):
        for state in (demo_state(), with_one_result()):
            before = copy.deepcopy(state)
            update = mod.search_next_leg(state, env.FareAPI())
            self.assertEqual(state, before)
            self.assertIsNot(update["flight_results"], state["flight_results"])

    def test_todo1_searches_the_next_unsearched_leg(self):
        api = env.FareAPI()
        update = mod.search_next_leg(with_one_result(), api)
        self.assertEqual(dict(api.calls_by_route), {("denver", "chicago"): 1})
        self.assertEqual(update["flight_results"][0]["leg"], 2)
        self.assertEqual(update["current_step"], "leg_2_searched")

    def test_todo1_errors_propagate(self):
        with self.assertRaises(env.TransientAPIError):
            mod.search_next_leg(with_one_result(), env.FareAPI(env.FAIL_PLAN_DEMO))
        unknown = demo_state()
        unknown["itinerary"][0]["destination"] = "Atlantis"
        with self.assertRaises(env.UnknownRouteError):
            mod.search_next_leg(unknown, env.FareAPI())
        done = with_one_result()
        done["flight_results"] = done["flight_results"] * 2
        with self.assertRaisesRegex(ValueError, "no leg left"):
            mod.search_next_leg(done, env.FareAPI())

    def test_todo1_graph_accumulates_each_leg_once(self):
        api = env.FareAPI()
        graph = mod.build_travel_graph(None, api)
        final = graph.run_from("search_next_leg", demo_state(), [], [])
        self.assertEqual([r["leg"] for r in final["flight_results"]], [1, 2])
        self.assertEqual(api.calls, 2)
        self.assertIn("$487", final["response"])


class TestTodo2RouteRequest(unittest.TestCase):
    """TODO 2: route_request."""

    def route(self, label):
        state = {"raw_label": label}
        node = mod.route_request(state)
        self.assertEqual(state, {"raw_label": label}, "the router changed state")
        return node

    def test_todo2_exact_labels(self):
        expected = {
            "booking": "extract_itinerary",
            "reimbursement": "answer_reimbursement",
            "policy": "answer_policy",
            "escalate": "human_review",
        }
        for label, node in expected.items():
            self.assertEqual(self.route(label), node, label)

    def test_todo2_tolerates_model_formatting(self):
        variants = dict(LABEL_REPLIES["variants"])
        variants["booking, booking"] = "extract_itinerary"
        for label, node in variants.items():
            if node != "human_review" or "escalation" in label:
                self.assertEqual(self.route(label), node, repr(label))

    def test_todo2_unclear_labels_go_to_a_person(self):
        for label in (
            "booking or policy",
            "",
            "I am not sure",
            "travel",
            "rebooking",
            "policy, or maybe escalation",
        ):
            self.assertEqual(self.route(label), "human_review", repr(label))

    def test_todo2_grievance_reaches_human_review(self):
        graph = mod.build_travel_graph(ScriptedLLM(["Escalate."]), env.FareAPI())
        trace = []
        final = graph.invoke(mod.initial_state(R4), [], trace)
        self.assertEqual(
            [entry["node"] for entry in trace], ["classify", "human_review"]
        )
        self.assertEqual(final["resolution_status"], "escalated")
        self.assertIn("HR-R4", final["response"])


class TestTodo3RunWithRecovery(unittest.TestCase):
    """TODO 3: run_with_recovery."""

    def test_todo3_happy_path(self):
        result, _, _ = booking_run()
        self.assertEqual((result.status, result.attempts), ("completed", 1))
        self.assertEqual((result.resumed_from, result.errors), ([], []))
        self.assertEqual(len(result.checkpoints), 7)
        self.assertEqual([e["node"] for e in result.trace], BOOKING_NODES)
        self.assertIn("$487", result.state["response"])

    def test_todo3_resumes_from_the_last_checkpoint(self):
        result, llm, api = booking_run(env.FAIL_PLAN_DEMO)
        self.assertEqual((result.status, result.attempts), ("completed", 3))
        self.assertEqual(result.resumed_from, [3, 3])
        self.assertEqual((llm.calls, api.calls), (2, 4))
        self.assertIn("$487", result.state["response"])

    def test_todo3_completed_steps_are_not_repeated(self):
        result, _, _ = booking_run(env.FAIL_PLAN_DEMO)
        self.assertEqual([e["node"] for e in result.trace], BOOKING_NODES)
        self.assertEqual(mod.repeated_steps(result), 0)

    def test_todo3_outage_hands_over_the_progress(self):
        result, _, _ = booking_run(env.FAIL_PLAN_OUTAGE)
        self.assertEqual((result.status, result.attempts), ("failed", 3))
        self.assertEqual(len(result.errors), 3)
        self.assertEqual(result.state["current_step"], "leg_1_searched")
        self.assertEqual(result.state["itinerary"], env.EXPECTED_ITINERARY_R1)
        self.assertEqual(result.state, result.checkpoints[-1]["state"])
        self.assertIsNot(result.state, result.checkpoints[-1]["state"])
        once, _, api = booking_run(env.FAIL_PLAN_OUTAGE, max_attempts=1)
        self.assertEqual((once.status, once.attempts, api.calls), ("failed", 1, 2))
        self.assertEqual(once.resumed_from, [])

    def test_todo3_permanent_errors_are_not_retried(self):
        reply = ITINERARY_REPLY.replace('"Denver", "date"', '"Atlantis", "date"', 1)
        llm = ScriptedLLM(["booking", reply])
        result = mod.run_with_recovery(
            mod.build_travel_graph(llm, env.FareAPI()), mod.initial_state(R1)
        )
        self.assertEqual((result.status, result.attempts), ("failed_permanent", 1))
        self.assertEqual(len(result.errors), 1)
        self.assertIn("UnknownRouteError", result.errors[0])
        self.assertEqual(result.state["current_step"], "itinerary_extracted")

    def test_todo3_stateful_cheaper_than_stateless(self):
        plain_llm = mod.CountingLLM(ScriptedLLM(["booking", ITINERARY_REPLY] * 3))
        plain_api = env.FareAPI(env.FAIL_PLAN_DEMO)
        plain = mod.run_stateless(plain_llm, R1, plain_api)
        result, llm, api = booking_run(env.FAIL_PLAN_DEMO)
        self.assertEqual(
            (plain_llm.calls, plain_api.calls, mod.repeated_steps(plain)), (6, 6, 6)
        )
        self.assertEqual((llm.calls, api.calls, mod.repeated_steps(result)), (2, 4, 0))


class CallCap:
    """A hard limit for Layer 2: refuses calls past it and never re-asks for JSON."""

    def __init__(self, llm, limit):
        self.llm, self.limit, self.calls = llm, limit, 0

    def _take(self):
        if self.calls >= self.limit:
            raise AssertionError(f"Layer 2 stops at {self.limit} model calls")
        self.calls += 1

    def generate(self, prompt, **kwargs):
        self._take()
        return self.llm.generate(prompt, **kwargs)

    def generate_json(self, prompt, schema, **kwargs):
        self._take()
        return self.llm.generate_json(prompt, schema, **{**kwargs, "retries": 0})


class TestLive(unittest.TestCase):
    """Layer 2: a real model, at most 18 calls, no cache."""

    llm = None

    @classmethod
    def setUpClass(cls):
        inner = live_llm(needs={"text"}, call_budget=20)
        cls.llm = None if inner is None else CallCap(inner, LIVE_CALL_CAP)

    def setUp(self):
        if self.llm is None:
            self.skipTest("Layer 2 needs --live and a model backend")

    def routing_trial(self):
        replies, routes = {}, {}
        for request in env.REQUESTS:
            state = mod.initial_state(request)
            state.update(mod.classify(state, self.llm))
            replies[request["id"]] = state["raw_label"]
            routes[request["id"]] = mod.route_request(state)
        correct = sum(routes[r["id"]] == r["expected_route"] for r in env.REQUESTS)
        passed = (
            all(replies.values())  # an empty reply is a failed call, not a label
            and correct >= 3
            and routes["R4"] == "human_review"
        )
        return passed, f"labels {replies} -> {routes}"

    def booking_trial(self):
        counter = mod.CountingLLM(self.llm, replay=False)
        api = env.FareAPI(env.FAIL_PLAN_DEMO)
        result = mod.run_with_recovery(
            mod.build_travel_graph(counter, api), mod.initial_state(R1)
        )
        state = result.state or {}
        checks = {
            "completed": result.status == "completed",
            "2 LLM calls": counter.calls == 2,
            "4 fare-API calls": api.calls == 4,
            "expected itinerary": state.get("itinerary") == env.EXPECTED_ITINERARY_R1,
            "$487 in response": "$487" in state.get("response", ""),
        }
        missed = [name for name, ok in checks.items() if not ok]
        return not missed, f"missed {missed}; errors {result.errors}"

    def test_live_routing(self):
        passes, runs, details = at_least(2, 3, self.routing_trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")

    def test_live_booking_recovers(self):
        passes, runs, details = at_least(2, 3, self.booking_trial)
        self.assertGreaterEqual(passes, 2, f"{passes} of {runs}: {details}")


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
