"""Provided code for Lab 8.4. Read it; you do not need to edit it.

starter.py and solution.py both import from here, so the rules, the report, the
ship verdict and the summary checker are the same for everyone. The three
functions you write live in starter.py.

One principle runs through this file: when evidence is missing, unreadable or
out of range, the answer is never SHIP.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from helpline_logs import PERIODS, SEGMENTS, VERSIONS, by_version, generate_logs

# --- The rules: fixed before anyone looks at the data ------------------------

# metric -> (lowest acceptable, highest acceptable); None means no bound.
SCORECARD: dict[str, tuple[float | None, float | None]] = {
    "completion": (90, None),
    "csat": (80, None),
    "nps": (30, None),
    "ces": (None, 3.0),
    "deflection": (85, 95),
}
SCORECARD_SOURCE = "§Balanced Scorecard Approach"

# A pattern fires only when every one of its conditions holds.
PATTERNS: list[dict[str, Any]] = [
    {
        "name": "premature_closure",
        "when": [("completion", ">=", 90), ("csat", "<", 80)],
        "source": "§Identifying Pathological Optimization",
    },
    {
        "name": "suppressed_escalation",
        "when": [("deflection", ">", 95), ("csat", "<", 80)],
        "source": "§Healthy Deflection Rate Interpretation",
    },
    {
        "name": "effort_shifted_to_user",
        "when": [("tokens", "<", 1500), ("ces", ">", 3.0)],
        "source": "§Identifying Pathological Optimization (low cost + high effort)",
    },
]

SURVEY_SCALES = {"csat": (1, 5), "nps": (0, 10), "ces": (1, 7)}
STATUSES = ("success", "partial", "failed")

# Values a metric can take at all. Anything else is a broken pipeline, not a score.
VALID_RANGE: dict[str, tuple[float, float]] = {
    "completion": (0, 100),
    "partial": (0, 100),
    "failed": (0, 100),
    "deflection": (0, 100),
    "escalation": (0, 100),
    "escalated_after_success": (0, 100),
    "csat": (0, 100),
    "nps": (-100, 100),
    "ces": (1, 7),
    "tokens": (0, math.inf),
    "aht_s": (0, math.inf),
    "handle_s": (0, math.inf),
}


def usable(metric: str, value: object) -> bool:
    """True only for a real, finite number inside the metric's possible range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    low, high = VALID_RANGE.get(metric, (-math.inf, math.inf))
    return math.isfinite(value) and low <= value <= high


@dataclass(frozen=True)
class Row:
    """One scorecard line. status is "PASS", "FAIL" or "NO DATA"."""

    metric: str
    value: Any
    low: float | None
    high: float | None
    status: str

    @property
    def passes(self) -> bool:
        """PASS, and backed by a usable number."""
        return self.status == "PASS" and usable(self.metric, self.value)


@dataclass
class Card:
    """A release's scorecard rows and the divergence patterns that fired."""

    rows: list[Row]
    flags: list[str]

    @property
    def passed(self) -> bool:
        """True only if there is at least one row and every row passes."""
        return bool(self.rows) and all(row.passes for row in self.rows)


# --- Provided metrics and the ship verdict -----------------------------------


def operational(records: list[dict]) -> dict:
    """Completion, deflection, escalation, handle time and tokens for one release.

    No records gives None for every rate (never 0 or 100). A record with an
    unknown status, a missing escalation mark or a bad number raises ValueError,
    because guessing would flatter the release.
    """
    for record in records:
        if record.get("status") not in STATUSES:
            raise ValueError(f"unknown status in record {record.get('id')}")
        if not isinstance(record.get("escalated"), bool):
            raise ValueError(f"missing escalated mark in record {record.get('id')}")
        for name in ("handle_s", "tokens"):
            if not usable(name, record.get(name)):
                raise ValueError(f"bad {name} in record {record.get('id')}")

    total = len(records)
    successes = [r for r in records if r["status"] == "success"]
    escalated = sum(r["escalated"] for r in records)

    def pct(count: int, whole: int) -> float | None:
        return round(100 * count / whole, 2) if whole else None

    def mean(name: str) -> float | None:
        return round(math.fsum(r[name] for r in records) / total, 2) if total else None

    return {
        "n": total,
        "completion": pct(len(successes), total),
        "partial": pct(sum(r["status"] == "partial" for r in records), total),
        "failed": pct(sum(r["status"] == "failed" for r in records), total),
        "deflection": pct(total - escalated, total),
        "escalation": pct(escalated, total),
        "escalated_after_success": pct(
            sum(r["escalated"] for r in successes), len(successes)
        ),
        "aht_s": mean("handle_s"),
        "tokens": mean("tokens"),
    }


def mix_explains_miss(row: Row, readout: dict | None) -> bool:
    """True only if a completion shortfall is fully explained by the traffic mix.

    All of this must hold: the candidate did better in every segment, looks worse
    only in the total (a reversal), clears the completion floor at the baseline's
    mix, and the readout describes the same candidate as the scorecard row.
    """
    if readout is None or row.metric != "completion" or row.status != "FAIL":
        return False
    if row.low is None or not usable("completion", row.value) or row.value >= row.low:
        return False
    adjusted = _number("completion", readout.get("adjusted_cand_rate"))
    candidate = _number("completion", readout.get("cand_rate"))
    delta = _number("delta", readout.get("delta"))
    segments = readout.get("segments") or []
    gains = [_number("delta", s.get("delta")) for s in segments]
    # Every comparison with NaN is False, so an unusable number fails its test.
    return (
        readout.get("reversal") is True
        and delta < 0
        and bool(gains)
        and all(gain > 0 for gain in gains)
        and adjusted >= row.low
        and abs(candidate - row.value) <= 0.005
    )


def _number(metric: str, value: Any) -> float:
    """value if it is usable for this metric, else NaN."""
    return float(value) if usable(metric, value) else math.nan


def verdict(card: Card, readout: dict | None = None) -> str:
    """SHIP, HOLD or DO NOT SHIP. Rules apply in this order.

    1. Any flag, or two or more rows that do not pass: DO NOT SHIP.
    2. Every row passes: SHIP.
    3. Only completion fails and the traffic mix explains it: SHIP.
    4. Anything else: HOLD.

    A SCORECARD metric that has no row at all counts as a row that does not pass.
    """
    present = {row.metric for row in card.rows}
    missing = [name for name in SCORECARD if name not in present]
    failing = [row for row in card.rows if not row.passes]
    shortfalls = len(failing) + len(missing)
    if card.flags or shortfalls >= 2:
        return f"DO NOT SHIP (flags: {', '.join(card.flags) or 'none'})"
    if shortfalls == 0:
        return "SHIP"
    if failing and readout is not None and mix_explains_miss(failing[0], readout):
        return (
            "SHIP (completion miss explained by traffic mix: adjusted "
            f"{readout['adjusted_cand_rate']:g} >= {failing[0].low:g})"
        )
    return "HOLD"


# --- We Do: look before you judge --------------------------------------------


def _runs() -> dict[str, list[dict]]:
    logs = generate_logs()
    return {version: by_version(logs, version) for version in VERSIONS}


def _num(name: str, value: object) -> str:
    if not usable(name, value):
        return "n/a"
    return f"{value:+g}" if name == "nps" else f"{value:g}"


def _target(low: float | None, high: float | None, sign: str = "") -> str:
    if low is not None and high is not None:
        return f"{low:{sign}} to {high:{sign}}"
    if low is not None:
        return f">= {low:{sign}}"
    return f"<= {high:{sign}}" if high is not None else "none"


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in rows
    )


def show_dashboard() -> None:
    """We Do 1: the single number the vendor shows."""
    rows = [["version", "period", "conversations", "completion %"]]
    for version, records in _runs().items():
        ops = operational(records)
        rows.append(
            [
                version,
                PERIODS[version],
                str(ops["n"]),
                _num("completion", ops["completion"]),
            ]
        )
    print("DASHBOARD\n" + _table(rows))


def operational_table() -> None:
    """We Do 2: open the number up."""
    columns = [
        ("completion", "completion %"),
        ("partial", "partial %"),
        ("failed", "failed %"),
        ("deflection", "deflection %"),
        ("escalation", "escalation %"),
        ("escalated_after_success", "escalated after success %"),
        ("aht_s", "handle time s"),
        ("tokens", "tokens per conversation"),
    ]
    ops = {version: operational(records) for version, records in _runs().items()}
    rows = [["metric", *VERSIONS]]
    for name, label in columns:
        rows.append([label, *(_num(name, ops[v][name]) for v in VERSIONS)])
    print("\nOPERATIONS\n" + _table(rows))


def print_rules() -> None:
    """We Do 3: the ranges and patterns, with the chapter section behind each."""
    rows = [["metric", "acceptable", "chapter section"]]
    for name, (low, high) in SCORECARD.items():
        sign = "+" if name == "nps" else ""
        rows.append([name, _target(low, high, sign), SCORECARD_SOURCE])
    print("\nSCORECARD RULES\n" + _table(rows))
    rows = [["pattern", "fires when", "chapter section"]]
    for pattern in PATTERNS:
        when = " and ".join(f"{m} {op} {t}" for m, op, t in pattern["when"])
        rows.append([pattern["name"], when, pattern["source"]])
    print("\nDIVERGENCE PATTERNS\n" + _table(rows))


def segment_counts() -> None:
    """We Do 4: who asked for help."""
    rows = [["segment", *(f"{v} conversations (share)" for v in VERSIONS)]]
    runs = _runs()
    for segment in SEGMENTS:
        cells = [segment]
        for version in VERSIONS:
            count = sum(r["segment"] == segment for r in runs[version])
            cells.append(f"{count} ({100 * count / len(runs[version]):g}%)")
        rows.append(cells)
    print("\nTRAFFIC MIX\n" + _table(rows))


# --- The release report ------------------------------------------------------


def _attempt(step: Callable[[], Any]) -> Any:
    """Run one of your TODOs; if it is unfinished, say so and carry on."""
    try:
        return step()
    except NotImplementedError as exc:
        print(f"{exc} not implemented")
        return None


def _print_scorecard(cards: dict[str, Card]) -> None:
    rows = [["metric", "target", *VERSIONS]]
    for name, (low, high) in SCORECARD.items():
        sign = "+" if name == "nps" else ""
        cells = [name, _target(low, high, sign)]
        for version in VERSIONS:
            found = [row for row in cards[version].rows if row.metric == name]
            cells.append(
                f"{_num(name, found[0].value)} {found[0].status}"
                if found
                else "n/a NO DATA"
            )
        rows.append(cells)
    counts = [
        f"{sum(r.passes for r in cards[v].rows)} of {len(SCORECARD)}" for v in VERSIONS
    ]
    rows.append(["in range", "", *counts])
    print("\nSCORECARD\n" + _table(rows))


def _print_context(ops: dict[str, dict], answers: dict[str, dict] | None) -> None:
    columns = [
        ("partial", "partial %"),
        ("failed", "failed %"),
        ("escalated_after_success", "escalated after success %"),
        ("aht_s", "handle time s"),
        ("tokens", "tokens per conversation"),
    ]
    rows = [["metric", *VERSIONS]]
    for name, label in columns:
        rows.append([label, *(_num(name, ops[v][name]) for v in VERSIONS)])
    if answers is not None:
        for name in SURVEY_SCALES:
            rows.append(
                [
                    f"{name} survey answers",
                    *(str(answers[v][f"n_{name}"]) for v in VERSIONS),
                ]
            )
    print("\nCONTEXT (not scored)\n" + _table(rows))


def _print_segments(version: str, readout: dict) -> None:
    rows = [["segment", "v1 n", "v1 %", f"{version} n", f"{version} %", "delta"]]
    for item in readout["segments"]:
        rows.append(
            [
                item["segment"],
                str(item["base_n"]),
                f"{item['base_rate']:g}",
                str(item["cand_n"]),
                f"{item['cand_rate']:g}",
                f"{item['delta']:+g}",
            ]
        )
    rows.append(
        [
            "all traffic",
            str(sum(item["base_n"] for item in readout["segments"])),
            f"{readout['base_rate']:g}",
            str(sum(item["cand_n"] for item in readout["segments"])),
            f"{readout['cand_rate']:g}",
            f"{readout['delta']:+g}",
        ]
    )
    rows.append(
        [
            "at v1 mix",
            "",
            "",
            "",
            f"{readout['adjusted_cand_rate']:g}",
            f"{readout['adjusted_delta']:+g}",
        ]
    )
    print(f"\nSEGMENTS v1->{version} (completion)\n" + _table(rows))
    print(f"REVERSAL: {'yes' if readout['reversal'] else 'no'}")


def print_report(impl: Any) -> None:
    """The one-page release report, built from impl's three TODO functions."""
    runs = _runs()
    ops = {v: operational(runs[v]) for v in VERSIONS}
    answers = _attempt(lambda: {v: impl.satisfaction(runs[v]) for v in VERSIONS})
    cards = _attempt(
        lambda: {
            v: impl.scorecard({**ops[v], **(answers[v] if answers else {})})
            for v in VERSIONS
        }
    )
    readouts = _attempt(
        lambda: {v: impl.segment_readout(runs["v1"], runs[v]) for v in ("v2", "v3")}
    )
    scored = cards if answers else None
    if scored:
        _print_scorecard(scored)
    _print_context(ops, answers)
    if scored:
        print()
        for version in VERSIONS:
            print(f"FLAGS {version}: {', '.join(scored[version].flags) or 'none'}")
    if readouts:
        for version, readout in readouts.items():
            _print_segments(version, readout)
    if scored and readouts:
        print(f"\nVERDICT v1: {verdict(scored['v1'])} (baseline)")
        for version in ("v2", "v3"):
            print(f"VERDICT {version}: {verdict(scored[version], readouts[version])}")


def run_lab(impl: Any) -> None:
    """Everything `python3 starter.py` prints: We Do 1 to 4, then the report."""
    show_dashboard()
    operational_table()
    print_rules()
    segment_counts()
    print_report(impl)


# --- Optional: let a model draft the summary, then check its numbers ---------

MAX_SUMMARY_WORDS = 120
NUMBER = re.compile(r"(?<![A-Za-z0-9.])[-+]?\d+(?:\.\d+)?")
SUMMARY_PROMPT = (
    "Write for a program director. Use ONLY numbers that appear in FACTS, copied "
    "exactly (no new calculations, no rounding, no dates). At most "
    f"{MAX_SUMMARY_WORDS} words: one or two sentences per release, v2 and v3, each "
    "with a ship or do-not-ship recommendation and its reason, quoting at least one "
    "figure from FACTS.\nFACTS:\n"
)


def facts_from(
    cards: dict[str, Card], readouts: dict[str, dict], context: dict[str, dict]
) -> dict[str, float]:
    """Every number the report prints, as {label: value}.

    cards is {version: Card}, readouts is {candidate version: segment readout
    against v1}, and context is {version: operational(records)}.
    """
    facts: dict[str, float] = {}

    def add(label: str, value: Any) -> None:
        if isinstance(value, (int, float)) and math.isfinite(value):
            facts[label] = value

    for label, value in _rule_facts().items():
        add(label, value)
    for version, card in cards.items():
        for row in card.rows:
            add(f"{version} {row.metric}", row.value)
    for version, values in context.items():
        add(f"{version} conversations", values.get("n"))
        for name, value in values.items():
            if name not in ("n", "completion", "deflection"):
                add(f"{version} {name}", value)
    for version, readout in readouts.items():
        for label, value in _readout_facts(version, readout).items():
            add(label, value)
    return facts


def _rule_facts() -> dict[str, float | None]:
    """The targets and pattern thresholds."""
    facts: dict[str, float | None] = {}
    for name, (low, high) in SCORECARD.items():
        facts[f"target {name} minimum"] = low
        facts[f"target {name} maximum"] = high
    for pattern in PATTERNS:
        for metric, _, threshold in pattern["when"]:
            facts[f"{pattern['name']} {metric} threshold"] = threshold
    return facts


def _readout_facts(version: str, readout: dict) -> dict[str, float]:
    """The numbers in one "SEGMENTS v1->version" block, plus the traffic shares."""
    facts = {
        "v1 completion, all traffic": readout["base_rate"],
        f"{version} completion, all traffic": readout["cand_rate"],
        f"{version} minus v1 completion, all traffic": readout["delta"],
        f"{version} completion at v1 traffic mix": readout["adjusted_cand_rate"],
        f"{version} minus v1 at v1 traffic mix": readout["adjusted_delta"],
    }
    for prefix, release in (("base", "v1"), ("cand", version)):
        total = sum(item[f"{prefix}_n"] for item in readout["segments"])
        for item in readout["segments"]:
            name = f"{release} {item['segment']}"
            facts[f"{name} completion"] = item[f"{prefix}_rate"]
            facts[f"{name} conversations"] = item[f"{prefix}_n"]
            facts[f"{name} share of traffic"] = round(100 * item[f"{prefix}_n"] / total)
    for item in readout["segments"]:
        facts[f"{version} minus v1 {item['segment']} completion"] = item["delta"]
    return facts


def release_facts(impl: Any) -> dict[str, float]:
    """facts_from() for the lab's logs, using impl's three TODO functions."""
    runs = _runs()
    context = {v: operational(runs[v]) for v in VERSIONS}
    cards = {
        v: impl.scorecard({**context[v], **impl.satisfaction(runs[v])})
        for v in VERSIONS
    }
    readouts = {v: impl.segment_readout(runs["v1"], runs[v]) for v in ("v2", "v3")}
    return facts_from(cards, readouts, context)


def _without_thousands_commas(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def unsupported_numbers(text: str, facts: dict[str, float]) -> list[str]:
    """Numbers written in text that match no fact, as written.

    Signs are ignored. A decimal must be within 0.051 of a fact; a whole number
    within 0.5 of one, except that whole numbers 1 to 10 are always accepted.
    This finds invented figures, not true figures attached to the wrong release.
    """
    known = [abs(value) for value in facts.values()]
    unknown = []
    for written in NUMBER.findall(_without_thousands_commas(text)):
        number = abs(float(written))
        if "." in written:
            found = any(abs(number - value) <= 0.051 for value in known)
        else:
            found = 1 <= number <= 10 or any(
                abs(number - value) <= 0.5 for value in known
            )
        if not found:
            unknown.append(written)
    return unknown


def summary_problems(text: object, facts: dict[str, float]) -> list[str]:
    """Why a drafted summary cannot be trusted; [] means its numbers check out.

    An empty reply, a reply that skips v2 or v3, or one with fewer than two
    figures has nothing to check, so it does not count as faithful.
    """
    if not isinstance(text, str) or not text.strip():
        return ["empty reply"]
    problems = [
        f"does not mention {version}"
        for version in ("v2", "v3")
        if not re.search(rf"\b{version}\b", text, re.IGNORECASE)
    ]
    if len(NUMBER.findall(_without_thousands_commas(text))) < 2:
        problems.append("quotes fewer than two figures")
    problems += [f"unsupported number: {n}" for n in unsupported_numbers(text, facts)]
    return problems


def executive_summary(
    llm: Any, facts: dict[str, float], cache: bool | None = None
) -> str:
    """One model call: a short draft summary written from the facts."""
    lines = "\n".join(f"{label}: {value:g}" for label, value in facts.items())
    return llm.generate(SUMMARY_PROMPT + lines, cache=cache)
