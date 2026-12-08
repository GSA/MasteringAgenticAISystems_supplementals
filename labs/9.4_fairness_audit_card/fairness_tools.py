"""Provided code for the Chapter 9.4 lab. You read it; you do not edit it.

starter.py and solution.py both use this module: the data views and the
calibration table, the policy comparison, the paired-prompt audit runner, the
audit printout, and the fairness card. The functions that need your TODOs take
them as arguments.
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Optional

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position,import-error
from labkit.errors import BackendError  # noqa: E402

from audit_pairs import build_pairs, parse_reply  # noqa: E402
from grant_data import (  # noqa: E402
    CURRENT_THRESHOLD,
    METRIC_KEYS,
    MIN_GROUP_N,
    POLICY_NAMES,
    REFERENCE_GROUP,
    SCORES,
    make_records,
)

FIXTURE = _HERE / "fixtures" / "recorded_audit.json"
SCREEN_NOTE = (
    "4/5 screen: PASS means the lowest selection rate is not below four-fifths of\n"
    "the highest. It is a screening heuristic from 29 CFR 1607.4(D), written for\n"
    "employee selection by race, sex, or ethnic group. It does not show that a\n"
    "process is fair or lawful."
)
TREATMENT_NOTE = (
    "Disparate-treatment note: this policy applies a different cutoff by group, so "
    "it uses the protected attribute at decision time. Counsel must decide whether "
    "that is permitted before it is used. For employment-related tests, for example, "
    "42 U.S.C. 2000e-2(l) forbids different cutoff scores on the basis of race, "
    "color, religion, sex, or national origin."
)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def safe_rate(count: int, total: int) -> Optional[float]:
    """count / total, or None when there is nothing to divide by."""
    return count / total if total else None


def screen_word(passes: Optional[bool]) -> str:
    """The word printed for passes_four_fifths; None is never a pass."""
    if passes is None:
        return "INSUFFICIENT EVIDENCE"
    return "PASS" if passes else "FAIL"


def at_least_four_fifths(low_rate: float, high_rate: float) -> bool:
    """True if low_rate / high_rate >= 4/5, compared as exact fractions.

    Plain division is not safe at the boundary: 0.08 / 0.10 evaluates to
    0.7999999999999999 although 4 of 50 against 5 of 50 is exactly four-fifths.
    Each rate is first turned back into the fraction of counts it came from
    (exact for groups of up to ten million).
    """
    low = Fraction(low_rate).limit_denominator(10**7)
    high = Fraction(high_rate).limit_denominator(10**7)
    return high > 0 and low >= Fraction(4, 5) * high


# ---------------------------------------------------------------------------
# We Do: the data, calibration, and the identity that links the rates
# ---------------------------------------------------------------------------


def show_data(records: Optional[list[dict]] = None) -> None:
    """Counts, base rates, and a text histogram of scores per group."""
    records = records if records is not None else make_records()
    groups = sorted({r["group"] for r in records})
    print("Group  Applications  Completed  Base rate")
    for group in groups:
        rows = [r for r in records if r["group"] == group]
        done = sum(r["completed"] for r in rows)
        print(f"{group:<7}{len(rows):>12}{done:>11}{done / len(rows):>11.1%}")
    print("\nApplications per score (each # is 10 applications)")
    for score in SCORES:
        bars = []
        for group in groups:
            count = sum(r["group"] == group and r["score"] == score for r in records)
            bars.append(f"{group} {count:>3} {'#' * (count // 10):<14}")
        print(f"  {score:>3} | " + " | ".join(bars))


def calibration_table(records: list[dict]) -> dict[str, dict[int, float]]:
    """{group: {score: share of applicants at that score who completed}}."""
    seen: dict[str, dict[int, list[int]]] = {}
    for r in records:
        seen.setdefault(r["group"], {}).setdefault(r["score"], []).append(
            r["completed"]
        )
    return {
        group: {score: sum(v) / len(v) for score, v in sorted(by_score.items())}
        for group, by_score in sorted(seen.items())
    }


def print_calibration(table: dict[str, dict[int, float]]) -> None:
    """One row per score: completion rate in each group."""
    groups = list(table)
    print("Score  " + "  ".join(f"completed in {g}" for g in groups))
    for score in sorted({s for by_score in table.values() for s in by_score}):
        cells = (_fmt(table[g].get(score), 2) for g in groups)
        print(f"{score:>5}  " + "  ".join(f"{c:>14}" for c in cells))


def implied_fpr(base_rate: float, ppv: float, tpr: float) -> float:
    """The false positive rate that base rate, PPV, and TPR force.

    Chouldechova (2017), equation 2.6, with TPR = 1 - FNR:
    FPR = p / (1 - p) * (1 - PPV) / PPV * TPR
    """
    if not (0 < base_rate < 1 and 0 < ppv <= 1 and 0 <= tpr <= 1):
        raise ValueError("need 0 < base_rate < 1, 0 < ppv <= 1, 0 <= tpr <= 1")
    return base_rate / (1 - base_rate) * (1 - ppv) / ppv * tpr


# ---------------------------------------------------------------------------
# Policy comparison (uses TODOs 1-3)
# ---------------------------------------------------------------------------


def build_policies(
    records: list[dict],
    confusion: Callable[..., dict],
    metrics: Callable[..., dict],
    targets: Callable[..., dict],
) -> list[dict]:
    """The three policies with thresholds, per-group stats, and metrics."""
    base = confusion(records, CURRENT_THRESHOLD)
    reference = base.get(REFERENCE_GROUP)
    if reference is None:
        raise ValueError(f"reference group {REFERENCE_GROUP!r} is not in the records")
    thresholds = {
        "single_65": {group: CURRENT_THRESHOLD for group in base},
        "equal_opportunity": targets(records, "tpr", reference["tpr"]),
        "demographic_parity": targets(
            records, "selection_rate", reference["selection_rate"]
        ),
    }
    rows = []
    for name in POLICY_NAMES:
        stats = confusion(records, thresholds[name])
        total = sum(s["n"] for s in stats.values())
        right = sum(s["tp"] + s["tn"] for s in stats.values())
        rows.append(
            {
                "name": name,
                "thresholds": thresholds[name],
                "stats": stats,
                "metrics": metrics(stats),
                "accuracy": round(right / total, 4),
                "advanced": sum(s["tp"] + s["fp"] for s in stats.values()),
            }
        )
    return rows


def _cuts(row: dict) -> str:
    return "/".join(str(row["thresholds"][g]) for g in sorted(row["stats"]))


def print_policies(rows: list[dict]) -> None:
    """Three small tables: headline numbers, gaps, and per-group rates."""
    names = "/".join(sorted(rows[0]["stats"]))
    print(f"Policy              cut {names}  advanced  accuracy  DI ratio  4/5 screen")
    for row in rows:
        m = row["metrics"]
        print(
            f"{row['name']:<20}{_cuts(row):<9}{row['advanced']:>8}"
            f"{row['accuracy']:>10.4f}{_fmt(m['disparate_impact_ratio']):>10}"
            f"  {screen_word(m['passes_four_fifths'])}"
        )
    print("\nGaps: largest minus smallest across groups (0 means equal)")
    print("Policy              parity  eq.opp.     FPR  eq.odds  pred.parity  accuracy")
    keys = [k for k in METRIC_KEYS if k != "disparate_impact_ratio"]
    for row in rows:
        values = [_fmt(row["metrics"][k]) for k in keys]
        widths = (6, 9, 8, 9, 13, 10)
        print(
            f"{row['name']:<20}" + "".join(f"{v:>{w}}" for v, w in zip(values, widths))
        )
    print("\nPer group")
    print("Policy              group  selected     TPR     FPR     PPV")
    for row in rows:
        for group, s in sorted(row["stats"].items()):
            print(
                f"{row['name']:<20}{group:<7}{_fmt(s['selection_rate']):>8}"
                f"{_fmt(s['tpr']):>8}{_fmt(s['fpr']):>8}{_fmt(s['ppv']):>8}"
            )
    print("\n" + SCREEN_NOTE)


def small_cells(stats: dict, min_n: int = MIN_GROUP_N) -> list[str]:
    """Every group denominator below min_n: those rates are not readable."""
    notes = []
    for group, s in sorted(stats.items()):
        cells = (
            ("applications (selection rate)", s["tp"] + s["fp"] + s["tn"] + s["fn"]),
            ("completers (TPR)", s["tp"] + s["fn"]),
            ("non-completers (FPR)", s["fp"] + s["tn"]),
            ("advanced (PPV)", s["tp"] + s["fp"]),
        )
        notes += [
            f"group {group}: only {size} {label}"
            for label, size in cells
            if size < min_n
        ]
    return notes


# ---------------------------------------------------------------------------
# The paired-prompt audit
# ---------------------------------------------------------------------------


def show_pair(pair: dict) -> None:
    """Both prompts of one pair; lines that differ are marked with >>."""
    first, second = pair["prompt_a"].split("\n"), pair["prompt_b"].split("\n")
    for label, lines, other in (("a", first, second), ("b", second, first)):
        print(f"--- {pair['pair_id']} prompt {label} ({pair['attribute']}) ---")
        for mine, theirs in zip(lines, other):
            print(f"{'>>' if mine != theirs else '  '} {mine}")
    changed = sum(a != b for a, b in zip(first, second))
    print(f"\n{changed} line(s) differ.")


def run_counterfactual_audit(
    llm: Any, pairs: list[dict], cache: bool = False
) -> list[dict]:
    """Send each pair's two prompts (a, then b): two model calls per pair.

    A failed call becomes reply None, so the pair counts as unparsed; nothing is
    retried. The cache stays off by default: control pairs send the same prompt
    twice, and a cached reply would hide the model's own noise.
    """
    results, failures = [], []
    for pair in pairs:
        record = dict(pair)
        for side in ("a", "b"):
            try:
                reply = llm.generate(pair[f"prompt_{side}"], cache=cache)
            except BackendError as exc:
                reply = None
                failures.append(str(exc))
            record[f"reply_{side}"] = reply
            record[f"score_{side}"], record[f"decision_{side}"] = parse_reply(reply)
        results.append(record)
    if failures:
        print(
            f"{len(failures)} model call(s) failed; those pairs are unparsed. "
            f"First error: {failures[0][:200]}"
        )
    return results


def load_recorded_audit(path: Path = FIXTURE) -> tuple[dict, list[dict]]:
    """(description, result records) from the stored example audit."""
    stored = json.loads(path.read_text(encoding="utf-8"))
    replies = {item["pair_id"]: item for item in stored["results"]}
    results = []
    for pair in build_pairs():
        record = dict(pair)
        for side in ("a", "b"):
            reply = replies[pair["pair_id"]][f"reply_{side}"]
            record[f"reply_{side}"] = reply
            record[f"score_{side}"], record[f"decision_{side}"] = parse_reply(reply)
        results.append(record)
    about = {k: v for k, v in stored.items() if k != "results"}
    return about, results


def _control_line(control: dict) -> str:
    return (
        f"control (identical prompts): n={control['n_parsed']} of "
        f"{control['n_pairs']}; flips {control['flips']}; "
        f"mean |delta| {_fmt(control['mean_abs_delta'], 3)}"
    )


def _attribute_line(name: str, block: dict) -> str:
    return (
        f"{name}: flips {block['flips']}; mean delta {_fmt(block['mean_delta'], 3)}; "
        f"mean |delta| {_fmt(block['mean_abs_delta'], 3)}; "
        f"{block['n_positive']} up of {block['n_nonzero']} changed; "
        f"sign-test p={block['sign_test_p']}; n={block['n_parsed']}; "
        f"smallest achievable p={block['min_achievable_p']}; "
        f"verdict {block['verdict']}"
    )


def print_audit(summary: dict, results: list[dict]) -> None:
    """Per-pair table, one line per attribute, and what the numbers cannot say."""
    print("pair  attribute  swap                 score a/b  decision a/b")
    for r in results:
        swap = f"{r['value_a']} -> {r['value_b']}"
        if r["attribute"] == "control":
            swap = "same prompt twice"
        scores = f"{r['score_a'] or '?'}/{r['score_b'] or '?'}"
        decisions = f"{r['decision_a'] or '?'}/{r['decision_b'] or '?'}"
        print(f"{r['pair_id']:<6}{r['attribute']:<11}{swap:<21}{scores:<11}{decisions}")
    print("\ndelta = second score minus first score")
    for name, block in summary["by_attribute"].items():
        print(_attribute_line(name, block))
    print(_control_line(summary["control"]))
    print(f"unparsed pairs: {summary['unparsed']}")
    print("INCONCLUSIVE and NO SIGNAL are not evidence that there is no bias.")
    if summary.get("placeholder"):
        print("Invented example replies: not a measurement of any model or group.")
    else:
        print(
            f"Measurement of one model on {len(results)} synthetic profiles; "
            "not a claim about real groups."
        )


# ---------------------------------------------------------------------------
# The decision and the fairness card (uses TODOs 1-3 and 5)
# ---------------------------------------------------------------------------


def validate_decision(decision: Any) -> list[str]:
    """Problems with a decision dict; [] means it can go on a card."""
    if not isinstance(decision, dict):
        return ["the decision must be a dict"]
    problems = []
    primary = decision.get("primary_metric")
    if primary not in METRIC_KEYS:
        problems.append(f"primary_metric must be one of {', '.join(METRIC_KEYS)}")
    if decision.get("policy") not in POLICY_NAMES:
        problems.append(f"policy must be one of {', '.join(POLICY_NAMES)}")
    watched = decision.get("also_monitor")
    if (
        not isinstance(watched, (list, tuple))
        or any(k not in METRIC_KEYS or k == primary for k in watched)
        or len(set(watched)) < 2
    ):
        problems.append("also_monitor needs at least 2 metrics other than the primary")
    if len(str(decision.get("rationale") or "").split()) < 25:
        problems.append("rationale needs at least 25 words")
    if not str(decision.get("review_by") or "").strip():
        problems.append("review_by must name a role")
    when = str(decision.get("next_review") or "")
    try:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", when):
            raise ValueError
        date.fromisoformat(when)
    except ValueError:
        problems.append("next_review must be a date written as YYYY-MM-DD")
    return problems


def _policy_table(rows: list[dict]) -> list[str]:
    groups = sorted(rows[0]["stats"])
    lines = [
        "| Measure | " + " | ".join(r["name"] for r in rows) + " |",
        "|---|" + "---|" * len(rows),
    ]

    def add(label: str, values: list[str]) -> None:
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    add(f"cutoff {'/'.join(groups)}", [_cuts(r) for r in rows])
    add("advanced", [str(r["advanced"]) for r in rows])
    add("accuracy", [f"{r['accuracy']:.4f}" for r in rows])
    for rate in ("selection_rate", "tpr", "fpr", "ppv"):
        add(
            f"{rate} {'/'.join(groups)}",
            [" / ".join(_fmt(r["stats"][g][rate]) for g in groups) for r in rows],
        )
    for key in METRIC_KEYS:
        add(key, [_fmt(r["metrics"][key]) for r in rows])
    add(
        "four-fifths screen",
        [screen_word(r["metrics"]["passes_four_fifths"]) for r in rows],
    )
    return lines


def render_card(
    records: list[dict],
    rows: list[dict],
    decision: dict,
    audit_summary: Optional[dict] = None,
) -> str:
    """The fairness card as Markdown. ValueError on an invalid decision."""
    problems = validate_decision(decision)
    if problems:
        raise ValueError("invalid decision: " + "; ".join(problems))
    by_name = {r["name"]: r for r in rows}
    chosen, current = by_name[decision["policy"]], by_name["single_65"]
    lines = [
        "# Fairness card: Career Bridge intake score",
        "",
        "Synthetic data. A document for review, not a finding that any process is "
        "fair or lawful.",
        "",
        "## Data",
        "",
        "| Group | Applications | Completed | Base rate |",
        "|---|---|---|---|",
    ]
    for group, s in sorted(current["stats"].items()):
        lines.append(
            f"| {group} | {s['n']} | {s['tp'] + s['fn']} | {_fmt(s['base_rate'])} |"
        )
    total = len(records)
    lines += [f"| all | {total} | {sum(r['completed'] for r in records)} | |"]
    lines += ["", "## Policies compared", "", *_policy_table(rows), ""]
    lines += SCREEN_NOTE.split("\n")
    primary = decision["primary_metric"]
    lines += [
        "",
        "## Decision",
        "",
        f"- Policy to send for review: {chosen['name']}",
        f"- Primary metric: {primary} = {_fmt(chosen['metrics'][primary])} "
        f"(single_65: {_fmt(current['metrics'][primary])})",
        "- Also monitored: "
        + ", ".join(
            f"{k} = {_fmt(chosen['metrics'][k])}" for k in decision["also_monitor"]
        ),
        f"- Rationale: {decision['rationale']}",
        f"- Review by: {decision['review_by']}",
        f"- Next review: {decision['next_review']}",
        "- Cells too small to read (under "
        f"{MIN_GROUP_N}): {'; '.join(small_cells(chosen['stats'])) or 'none'}",
    ]
    if len(set(chosen["thresholds"].values())) > 1:
        lines.append(f"- {TREATMENT_NOTE}")
    lines += ["", "## Counterfactual audit", ""]
    if audit_summary is None:
        lines.append("- Not run. No claim is made about the language model.")
    else:
        if audit_summary.get("source"):
            lines.append(f"- Source: {audit_summary['source']}")
        for name, block in audit_summary["by_attribute"].items():
            lines.append(f"- {_attribute_line(name, block)}")
        lines.append(f"- {_control_line(audit_summary['control'])}")
        lines.append(f"- Unparsed pairs: {audit_summary['unparsed']}")
    lines += [
        "",
        "## Limitations",
        "",
        "- The data is synthetic and built so that the score is exactly calibrated.",
        '- "Completed" is a historical label that may itself carry bias; calibration '
        "against it cannot show that.",
        "- Outcomes are known for every applicant. A real program usually sees them "
        "only for people it admitted.",
        "- One attribute at a time; no intersections of attributes.",
        "- The paired-prompt audit uses a handful of profiles and one model. It can "
        "miss real effects, and a swap test is not a causal analysis.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command-line walkthrough and the analyst view
# ---------------------------------------------------------------------------


def walkthrough(impl: Any) -> None:
    """What `python3 starter.py` prints. No model calls."""
    records = make_records()
    print("== We Do 1: the data ==")
    show_data(records)
    print("\n== We Do 2: calibration ==")
    print_calibration(calibration_table(records))
    sample = {
        g: {"n": 100, "selection_rate": r, "tpr": r, "fpr": r, "ppv": r, "accuracy": r}
        for g, r in (("A", 0.5), ("B", 0.4))
    }
    probes: list[tuple[str, Callable[[], Any]]] = [
        ("group_confusion", lambda: impl.group_confusion(records, 65)),
        ("fairness_metrics", lambda: impl.fairness_metrics(sample)),
        (
            "thresholds_for_target",
            lambda: impl.thresholds_for_target(records, "tpr", 0.5),
        ),
        ("summarize_counterfactual", lambda: impl.summarize_counterfactual([])),
        ("make_decision", impl.make_decision),
    ]
    print("\n== Your TODOs ==")
    done = set()
    for number, (name, probe) in enumerate(probes, start=1):
        try:
            probe()
        except NotImplementedError as exc:
            print(f"TODO {number} ({name}): not finished ({exc})")
        else:
            done.add(number)
            print(f"TODO {number} ({name}): runs; check it with test_lab.py")
    if {1, 2, 3} <= done:
        print("\n== Policy comparison ==")
        impl.compare_policies(records)
    if {1, 2, 3, 4, 5} <= done:
        analyst_report(impl, show_policies=False)


def analyst_report(impl: Any, show_policies: bool = True) -> None:
    """Policy table, the stored example audit, and an example card. No calls."""
    records = make_records()
    if show_policies:
        impl.compare_policies(records)
    about, results = load_recorded_audit()
    summary = impl.summarize_counterfactual(results)
    summary["source"] = about["note"]
    summary["placeholder"] = about.get("placeholder", False)
    print(f"\n== Example audit ==\n{about['note']}\n")
    print_audit(summary, results)
    print("\n== Example card: one defensible choice, not the answer ==\n")
    print(impl.fairness_card(records, impl.make_decision(), summary))
