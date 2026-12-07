"""
Chapter 1.1B Lab: self-check.

    python3 test_lab.py

All tests run offline with no model. The six TestGuided tests pass before you
change anything. Every other test is named after the TODO it checks, so a FAIL or
ERROR line tells you which TODO to revisit. This lab has no live-model tests.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import unittest
from collections import Counter

# Test names say what each test checks.
# pylint: disable=missing-function-docstring


HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position,import-error
from labkit.testing import live_enabled, load_impl  # noqa: E402

import queue_data as data  # noqa: E402

mod = load_impl()

if live_enabled():
    print("This lab has no live-model tests: --live runs the same offline tests.")


def ids(first, last):
    """Action ids from A{first} to A{last}."""
    return [f"A{n:02d}" for n in range(first, last + 1)]


# (first, last, pattern, reasons, risk score, risk factors, auto threshold)
ROUTE_ROWS = [
    (1, 8, "notify", [], 0, [], 0.85),
    (9, 22, "approve", ["moderate_confidence"], 0, [], 0.85),
    (23, 25, "approve_detailed", ["low_confidence"], 0, [], 0.85),
    (26, 26, "approve", ["irreversible"], 0, [], 0.85),
    (
        27,
        27,
        "approve",
        ["risk_approval", "irreversible"],
        5,
        ["Irreversible data deletion"],
        0.95,
    ),
    (
        28,
        28,
        "approve",
        ["moderate_confidence", "risk_approval"],
        5,
        ["High financial impact: $12,500"],
        0.95,
    ),
    (
        29,
        29,
        "approve",
        ["risk_approval", "irreversible"],
        7,
        ["External API interaction", "Broad customer impact: 2400 recipients"],
        0.95,
    ),
    (
        30,
        30,
        "monitor",
        ["moderate_confidence", "risk_monitor"],
        12,
        [
            "High financial impact: $186,000",
            "External API interaction",
            "Broad customer impact: 3100 recipients",
        ],
        0.95,
    ),
]
EXPECTED_ROUTES = {
    action_id: mod.Route(
        action_id, pattern, list(reasons), score, list(factors), threshold
    )
    for first, last, pattern, reasons, score, factors, threshold in ROUTE_ROWS
    for action_id in ids(first, last)
}
ROUTES = list(EXPECTED_ROUTES.values())

DEFAULT = "proceed_after_2h"
EXPECTED_TASKS = (
    [mod.ReviewTask("single", "monitor", ["A30"], [], "hold")]
    + [
        mod.ReviewTask("single", "approve_detailed", [i], [], "hold")
        for i in ids(23, 25)
    ]
    + [mod.ReviewTask("single", "approve", [i], [], "hold") for i in ids(26, 29)]
    + [mod.ReviewTask("batch", "approve", ids(9, 18), ids(9, 11), DEFAULT)]
    + [mod.ReviewTask("single", "approve", [i], [], DEFAULT) for i in ids(19, 22)]
)


def made_up(confidence=0.9, **fields):
    """A hand-made action for boundary tests."""
    return data.Action("X01", "test", "test action", confidence, **fields)


def img(attributes):
    """The parsed elements of one img tag."""
    return mod.parse_html(f'<img src="x.png" {attributes}>')


def card_html(name):
    """The HTML of one v1 card in cards/."""
    with open(os.path.join(HERE, "cards", f"v1_{name}.html"), encoding="utf-8") as f:
        return f.read()


def card_findings(rules=None):
    """{card name: findings} for the three v1 cards."""
    return {
        name: mod.audit_html(card_html(name), rules)
        for name in ("A30_monitor", "batch_fee_waiver", "A28_credit")
    }


def printed(function):
    """What a function prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function()
    return out.getvalue()


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_queue_shape(self):
        self.assertEqual([a.action_id for a in data.QUEUE], ids(1, 30))
        kinds = Counter(a.kind for a in data.QUEUE)
        self.assertEqual(list(kinds.values()), [8, 13, 4, 1, 1, 1, 1, 1])
        self.assertEqual(sum(a.amount for a in data.QUEUE[8:18]), 475)

    def test_confidence_only_gate_counts(self):
        patterns = {a.action_id: mod.confidence_gate(a.confidence) for a in data.QUEUE}
        self.assertEqual(
            Counter(patterns.values()),
            {"notify": 13, "approve": 14, "approve_detailed": 3},
        )
        missed = [
            i
            for i, pattern in patterns.items()
            if pattern == "notify" and EXPECTED_ROUTES[i].pattern != "notify"
        ]
        self.assertEqual(missed, ids(26, 30))
        table = printed(mod.compare_gates)
        self.assertIn("under-escalated (5): A26-A30", table)
        self.assertIn("notify 26 · approve 3 · monitor 1", table)
        self.assertIn("under-escalated (18): A09-A26", table)

    def test_risk_gate_scores_and_factors(self):
        for action in data.QUEUE:
            expected = EXPECTED_ROUTES[action.action_id]
            self.assertEqual(
                mod.risk_gate(action),
                (expected.risk_score, expected.risk_factors),
                action.action_id,
            )
        scores = [mod.risk_gate(a)[0] for a in data.QUEUE]
        self.assertEqual(scores, [0] * 26 + [5, 5, 7, 12])

    def test_contrast_ratio_values(self):
        expected = [16.102, 5.127, 2.704, 3.455]
        for (fg, bg), ratio in zip(data.CHAPTER_COLORS, expected):
            self.assertAlmostEqual(mod.contrast_ratio(fg, bg), ratio, delta=0.005)
            self.assertEqual(mod.contrast_ratio(fg, bg), mod.contrast_ratio(bg, fg))
        table = printed(mod.check_chapter_colors)
        verdicts = [line.split()[-1] for line in table.strip().split("\n")[1:]]
        self.assertEqual(verdicts, ["PASS", "PASS", "FAIL", "FAIL"])

    def test_provided_rules_on_v1_cards(self):
        contrast = card_findings([mod.rule_contrast])
        self.assertEqual([len(f) for f in contrast.values()], [1, 0, 0])
        self.assertIn("2.70:1", contrast["A30_monitor"][0].message)
        timing = card_findings([mod.rule_timing_default])
        self.assertEqual([len(f) for f in timing.values()], [0, 1, 0])
        self.assertEqual(timing["batch_fee_waiver"][0].kind, "fail")

    def test_parse_html_text_and_attrs(self):
        els = mod.parse_html(
            '<div hidden>\n  <p>Hello <b>wide\n  world</b></p><br><i data-x="1">!</i>'
            "\n</div>"
        )
        by_tag = {el.tag: el for el in els}
        self.assertEqual(by_tag["div"].attrs, {"hidden": ""})
        self.assertEqual(by_tag["p"].text, "Hello wide world")
        self.assertEqual(by_tag["br"].text, "")
        self.assertEqual(by_tag["i"].attrs, {"data-x": "1"})
        self.assertTrue(all(el.line > 0 for el in els))


class TestTodo1Route(unittest.TestCase):
    """TODO 1: route."""

    def test_todo1_queue_pattern_counts(self):
        counts = Counter(mod.route(a).pattern for a in data.QUEUE)
        self.assertEqual(
            counts,
            {"notify": 8, "approve": 18, "approve_detailed": 3, "monitor": 1},
        )

    def test_todo1_matches_expected_routes(self):
        for action in data.QUEUE:
            self.assertEqual(mod.route(action), EXPECTED_ROUTES[action.action_id])

    def test_todo1_high_confidence_does_not_bypass_risk(self):
        by_id = {a.action_id: a for a in data.QUEUE}
        for action_id in ("A27", "A29"):
            decision = mod.route(by_id[action_id])
            self.assertGreaterEqual(by_id[action_id].confidence, 0.95)
            self.assertEqual(decision.pattern, "approve", action_id)
            self.assertIn("risk_approval", decision.reasons)
        unsure = mod.route(made_up(0.5, amount=20000, external_api=True))
        self.assertEqual(unsure.pattern, "monitor")
        self.assertEqual(unsure.reasons, ["low_confidence", "risk_monitor"])

    def test_todo1_irreversible_forces_approval(self):
        decision = mod.route({a.action_id: a for a in data.QUEUE}["A26"])
        self.assertEqual(
            (decision.pattern, decision.reasons), ("approve", ["irreversible"])
        )
        unsure = mod.route(made_up(0.5, reversible=False))
        self.assertEqual(unsure.pattern, "approve_detailed")
        self.assertEqual(unsure.reasons, ["low_confidence", "irreversible"])

    def test_todo1_threshold_boundaries(self):
        routine = {
            0.85: "notify",
            0.8499: "approve",
            0.65: "approve",
            0.6499: "approve_detailed",
        }
        for confidence, pattern in routine.items():
            self.assertEqual(mod.route(made_up(confidence)).pattern, pattern)
        for confidence, pattern in {0.95: "notify", 0.9499: "approve"}.items():
            decision = mod.route(made_up(confidence, external_api=True))
            self.assertEqual((decision.risk_score, decision.auto_threshold), (3, 0.95))
            self.assertEqual(decision.pattern, pattern)

    def test_todo1_rejects_bad_confidence(self):
        self.assertEqual(mod.route(made_up(1.0)).pattern, "notify")
        self.assertEqual(mod.route(made_up(0.0)).pattern, "approve_detailed")
        for confidence in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                mod.route(made_up(confidence))


class TestTodo2PlanReviews(unittest.TestCase):
    """TODO 2: plan_reviews."""

    def plan(self, **options):
        return mod.plan_reviews(data.QUEUE, ROUTES, **options)

    def test_todo2_task_order_and_count(self):
        tasks = self.plan()
        self.assertEqual(len(tasks), 13)
        self.assertEqual(
            [t.action_ids[0] for t in tasks],
            ["A30", *ids(23, 29), "A09", *ids(19, 22)],
        )
        self.assertEqual(tasks, EXPECTED_TASKS)

    def test_todo2_batch_contents(self):
        batches = [t for t in self.plan() if t.kind == "batch"]
        self.assertEqual(
            batches,
            [mod.ReviewTask("batch", "approve", ids(9, 18), ids(9, 11), DEFAULT)],
        )

    def test_todo2_small_group_stays_single_with_default(self):
        small = [t for t in self.plan() if t.action_ids[0] in ids(19, 22)]
        self.assertEqual(
            [(t.kind, t.action_ids, t.sample_ids, t.default) for t in small],
            [("single", [i], [], DEFAULT) for i in ids(19, 22)],
        )

    def test_todo2_risky_same_kind_not_batched(self):
        actions, routes = [], []
        for number in (6, 5, 4, 3, 2, 1):  # newest first: the plan must sort ids
            action_id, score = f"X0{number}", 5 if number == 6 else 0
            actions.append(data.Action(action_id, "fee_waiver", "waiver", 0.9))
            reason = "risk_approval" if score else "moderate_confidence"
            routes.append(mod.Route(action_id, "approve", [reason], score, [], 0.95))
        tasks = mod.plan_reviews(actions, routes)
        low = ["X01", "X02", "X03", "X04", "X05"]
        self.assertEqual(
            tasks,
            [
                mod.ReviewTask("single", "approve", ["X06"], [], "hold"),
                mod.ReviewTask("batch", "approve", low, low[:3], DEFAULT),
            ],
        )

    def test_todo2_review_load_numbers(self):
        self.assertEqual(
            mod.review_load(ROUTES, self.plan()),
            {"items_needing_review": 22, "decisions": 13, "auto_default": 5, "hold": 8},
        )

    def test_todo2_parameters_and_errors(self):
        smaller = self.plan(batch_min=4)
        self.assertEqual(len(smaller), 10)
        self.assertEqual(sum(t.kind == "batch" for t in smaller), 2)
        everything = [t for t in self.plan(sample_size=20) if t.kind == "batch"]
        self.assertEqual(everything[0].sample_ids, ids(9, 18))
        defaults = {t.default for t in self.plan(default_hours=4)}
        self.assertEqual(defaults, {"hold", "proceed_after_4h"})
        with self.assertRaises(ValueError):
            mod.plan_reviews(data.QUEUE, ROUTES[:-1])
        with self.assertRaises(ValueError):
            mod.plan_reviews(data.QUEUE, ROUTES[1:] + ROUTES[:1])


class TestTodo3ImgAlt(unittest.TestCase):
    """TODO 3: rule_img_alt."""

    def test_todo3_missing_alt_fails(self):
        (finding,) = mod.rule_img_alt(img(""))
        self.assertEqual(
            (finding.rule, finding.sc, finding.kind, finding.line),
            ("img-alt", "1.1.1", "fail", 1),
        )

    def test_todo3_chart_alt_without_figure_is_advisory(self):
        (finding,) = mod.rule_img_alt(img('data-kind="chart" alt="usage chart"'))
        self.assertEqual(
            (finding.rule, finding.sc, finding.kind), ("img-alt", "1.1.1", "advisory")
        )

    def test_todo3_good_alt_and_decorative_pass(self):
        chart = 'data-kind="chart" alt="March use was 3 times the usual level"'
        for attributes in (chart, 'alt=""', 'alt="Utility logo"'):
            self.assertEqual(mod.rule_img_alt(img(attributes)), [], attributes)
        self.assertEqual(mod.rule_img_alt(mod.parse_html("<p>no image</p>")), [])


class TestTodo4UseOfColor(unittest.TestCase):
    """TODO 4: rule_use_of_color."""

    def check(self, html):
        return mod.rule_use_of_color(mod.parse_html(html))

    def test_todo4_empty_badge_fails(self):
        (finding,) = self.check('<span data-status="approve"></span>')
        self.assertEqual(
            (finding.rule, finding.sc, finding.kind),
            ("use-of-color", "1.4.1", "fail"),
        )

    def test_todo4_emoji_only_badge_fails(self):
        red_circle = "\U0001f534"
        (finding,) = self.check(f'<span data-status="high">{red_circle}</span>')
        self.assertEqual(finding.kind, "fail")

    def test_todo4_status_in_words_passes(self):
        self.assertEqual(
            self.check('<span data-status="medium">Medium risk</span>'), []
        )
        self.assertEqual(
            self.check('<p data-status="HIGH"><b>!</b> <i>high</i> risk</p>'), []
        )
        self.assertEqual(self.check("<span>no status marker</span>"), [])


class TestTodo5StatusLive(unittest.TestCase):
    """TODO 5: rule_status_live."""

    def check(self, attributes):
        html = f"<div data-agent-stream {attributes}>Working...</div>"
        return mod.rule_status_live(mod.parse_html(html))

    def test_todo5_no_live_region_fails(self):
        (finding,) = self.check("")
        self.assertEqual(
            (finding.rule, finding.sc, finding.kind),
            ("status-live", "4.1.3", "fail"),
        )
        for attributes in ('aria-live="off"', 'role="status" aria-live="off"'):
            self.assertEqual([f.kind for f in self.check(attributes)], ["fail"])
        self.assertEqual(mod.rule_status_live(mod.parse_html("<div>x</div>")), [])

    def test_todo5_assertive_is_advisory(self):
        (finding,) = self.check('aria-live="assertive"')
        self.assertEqual(finding.kind, "advisory")
        self.assertIn("assertive", finding.message)

    def test_todo5_polite_status_and_log_pass(self):
        for attributes in ('aria-live="polite"', 'role="status"', 'role="log"'):
            self.assertEqual(self.check(attributes), [], attributes)


class TestTodo5AuditIntegration(unittest.TestCase):
    """All five rules together (needs TODOs 3, 4 and 5)."""

    def test_todo5_v1_card_totals(self):
        found = [f for card in card_findings().values() for f in card]
        self.assertEqual(
            Counter(f.rule for f in found),
            {
                "img-alt": 2,
                "use-of-color": 2,
                "contrast": 1,
                "timing-default": 1,
                "status-live": 2,
            },
        )
        self.assertEqual(Counter(f.kind for f in found), {"fail": 6, "advisory": 2})
        for card in card_findings().values():
            self.assertEqual(card, sorted(card, key=lambda f: (f.line, f.rule)))

    def test_todo5_rendered_cards_are_clean(self):
        self.assertEqual(len(EXPECTED_TASKS), 13)
        for task in EXPECTED_TASKS:
            card = mod.render_request(task, data.QUEUE, ROUTES)
            self.assertEqual(mod.audit_html(card), [], task.action_ids[0])
            self.assertIn("Why you are seeing this:", card)
            if task.default == "hold":
                self.assertIn("No time-based default", card)
                self.assertNotIn("Extend", card)
            else:
                self.assertIn("If no response in 2 hours", card)
                self.assertIn("<button>Extend 2 hours</button>", card)
            monitored = task.pattern == "monitor"
            self.assertEqual("<button>Stop</button>" in card, monitored)
            self.assertEqual('aria-live="polite"' in card, monitored)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
