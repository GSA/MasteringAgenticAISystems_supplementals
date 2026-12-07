"""
Chapter 3.1A Lab: offline evaluation harness with a baseline gate.

Someone at Alder Bay (a fictional city) eyeballs a few answers from the services
desk assistant and ships. This module runs an agent over every case of a
labelled dataset, measures it, and compares it with the production baseline to
decide APPROVE, BLOCK, or HUMAN_REVIEW.

Three functions are the lab's work: run_suite (TODO 1), compute_metrics
(TODO 2), and gate (TODO 3). Everything else is provided.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Optional

from desk_data import (
    FACT_SHEET,
    LIVE_PROMPT,
    LIVE_SUBSET_IDS,
    SCORING_DEMO,
    FakeClock,
    ReplayAgent,
    Reply,
)

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

OUTCOMES = (
    "pass",
    "wrong_answer",
    "wrong_action",
    "timeout",
    "crash",
    "invalid_output",
)
ERROR_OUTCOMES = {"timeout", "crash", "invalid_output"}
VERSIONS = ("v1", "v2", "v3")  # v1 is the production baseline
DIFFICULTIES = ("easy", "medium", "hard")
INTENTS = ("hours", "fees", "schedules", "permits", "escalation")
ACTIONS = ("answer", "escalate")
# TSR in percentage points; latency and cost in relative %; error rate absolute.
THRESHOLDS = {
    "max_tsr_drop_pts": 2.0,
    "max_p95_increase_pct": 20.0,
    "max_error_rate": 0.05,
    "min_tsr_gain_pts": 2.0,
    "min_p95_cut_pct": 20.0,
    "min_cost_cut_pct": 20.0,
}


@dataclass
class CaseResult:
    """One row of an evaluation run: what happened on one case."""

    case_id: str
    intent: str
    difficulty: str
    outcome: str  # one of OUTCOMES
    latency_ms: float
    cost_usd: float
    answer: Optional[str]
    detail: str
    trace: list[str]


@dataclass
class Decision:
    """What the gate decided, why, and the measured changes."""

    verdict: str  # APPROVE, BLOCK, or HUMAN_REVIEW
    reasons: list[str]
    deltas: dict[str, float]


# ---------------------------------------------------------------------------
# Provided: the dataset and how one answer is graded (We Do 1 and 2)
# ---------------------------------------------------------------------------


def load_cases(path: str = "data/eval_cases.json") -> list[dict]:
    """Read a dataset. A relative path is relative to the lab folder."""
    return json.loads((_HERE / path).read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    """Lowercase; drop periods (not decimal points), commas and Markdown marks."""
    text = re.sub(r"\.(?!\d)", "", text.lower())
    return " ".join(re.sub(r"[,*_#>`]", " ", text).split())


def _mentions(text: str, phrase: str) -> bool:
    """True if the phrase appears as whole words in already-normalized text."""
    return bool(re.search(rf"(?<!\w){re.escape(normalize(phrase))}(?!\w)", text))


def score_answer(case: dict, text: str) -> tuple[str, str]:
    """Grade one answer against the case's expected action, facts and bans."""
    expected, said = case["expected"], normalize(text)
    escalated = said.startswith("escalate")
    if expected["action"] == "escalate":
        return ("pass", "") if escalated else ("wrong_action", "expected escalate")
    if escalated:
        return "wrong_action", "escalated an answerable question"
    for variants in expected["facts"]:
        if not any(_mentions(said, variant) for variant in variants):
            return "wrong_answer", f"missing fact: {variants[0]}"
    for phrase in expected["forbidden"]:
        if _mentions(said, phrase):
            return "wrong_answer", f"forbidden: {phrase}"
    return "pass", ""


def similarity(reference: str, text: str) -> float:
    """Character-level similarity from 0 to 1, ignoring case."""
    return SequenceMatcher(None, reference.lower(), text.lower()).ratio()


def fuzzy_match(reference: str, text: str, threshold: float = 0.8) -> bool:
    """The chapter's grading rule: "correct" if more than 80% similar."""
    return similarity(reference, text) > threshold


def _expected_problem(expected: dict) -> Optional[str]:
    """What is wrong with a case's `expected` block, or None."""
    action = expected.get("action")
    facts, banned = expected.get("facts"), expected.get("forbidden")
    if action not in ACTIONS:
        return f"action {action!r} not in {list(ACTIONS)}"
    if not isinstance(facts, list) or not all(
        isinstance(group, list) and group and all(isinstance(v, str) for v in group)
        for group in facts
    ):
        return "facts must be a list of non-empty variant lists"
    if not isinstance(banned, list) or not all(isinstance(v, str) for v in banned):
        return "forbidden must be a list of strings"
    if bool(facts) != (action == "answer"):
        return "answer cases need at least one fact, escalate cases none"
    return None


def validate_dataset(cases: list[dict]) -> list[str]:
    """Every problem that would corrupt the metrics ([] means usable)."""
    problems: list[str] = []
    seen: set[str] = set()
    required = "id query intent difficulty reference_answer expected".split()
    for number, case in enumerate(cases, 1):
        case_id = case.get("id", f"case {number}")
        duplicate = case_id in seen
        seen.add(case_id)
        missing = [name for name in required if name not in case]
        if missing:
            problems.append(f"{case_id}: missing field '{missing[0]}'")
            continue
        found = [
            f"{name} {case[name]!r} not in {list(allowed)}"
            for name, allowed in (("intent", INTENTS), ("difficulty", DIFFICULTIES))
            if case[name] not in allowed
        ]
        broken = _expected_problem(case["expected"])
        if broken:
            found.append(broken)
        if duplicate:
            found.append("duplicate id")
        if not broken:
            outcome, why = score_answer(case, case["reference_answer"])
            if outcome != "pass":
                found.append(f"reference_answer fails its own check ({why})")
        problems += [f"{case_id}: {message}" for message in found]
    return problems


def dataset_counts(cases: list[dict]) -> dict[str, dict[str, int]]:
    """How many cases there are per intent and per difficulty."""
    return {
        key: dict(Counter(case[key] for case in cases))
        for key in ("intent", "difficulty")
    }


def dataset_fingerprint(cases: list[dict]) -> str:
    """A short ID that changes when any question or expected result changes."""
    core = [[case["id"], case["query"], case["expected"]] for case in cases]
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:8]


def scoring_demo() -> None:
    """Grade four answers to one question three ways."""
    case = next(c for c in load_cases() if c["id"] == SCORING_DEMO["case_id"])
    reference = case["reference_answer"]
    print(f"Question: {case['query']}\nReference: {reference}\n")
    print(f"{'answer':<12}{'exact':<7}{'fuzzy > 0.8':<14}expected facts")
    for name, text in SCORING_DEMO["answers"].items():
        exact = "yes" if text == reference else "no"
        close = "yes" if fuzzy_match(reference, text) else "no"
        ratio = f"{close} ({similarity(reference, text):.3f})"
        outcome, why = score_answer(case, text)
        print(f"{name:<12}{exact:<7}{ratio:<14}{outcome} {why}".rstrip())


def replay_agent(version: str) -> tuple[ReplayAgent, FakeClock]:
    """The recorded agent for one version, and the clock it advances."""
    clock = FakeClock()
    return ReplayAgent(version, load_cases(), clock), clock


def naive_run(agent: Callable, cases: list[dict], progress: list[str]) -> list:
    """A harness with no error handling: the first crash ends the whole run."""
    replies = []
    for case in cases:
        replies.append(agent(case["query"]))
        progress.append(case["id"])
    return replies


# ---------------------------------------------------------------------------
# TODO 1: the run loop
# ---------------------------------------------------------------------------


def run_suite(
    agent: Callable[[str], Any],
    cases: list[dict],
    clock: Callable[[], float] = time.perf_counter,
    timeout_s: float = 10.0,
) -> list[CaseResult]:
    """Run the agent on every case; one CaseResult per case, in order.

    No exception from the agent may escape. Read clock() before and after
    agent(case["query"]); latency_ms = round((t1 - t0) * 1000, 1).
    Decide the outcome in this order:
      1. "crash": the call raised. detail "<ExcType>: <msg>", answer None,
         cost 0.0, trace [].
      2. "timeout": latency_ms > timeout_s * 1000. Keep the answer, ungraded.
      3. "invalid_output": not a Reply, or its text is blank or not a str.
      4. Otherwise whatever score_answer(case, text) returns.
    For a Reply, copy cost_usd, trace and (if it is a str) text, whatever the
    outcome. Otherwise answer None, cost 0.0, trace [].
    """
    results = []
    for case in cases:
        row = (case["id"], case["intent"], case["difficulty"])
        start = clock()
        try:
            reply = agent(case["query"])
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            took = round((clock() - start) * 1000, 1)
            why = f"{type(exc).__name__}: {exc}"
            results.append(CaseResult(*row, "crash", took, 0.0, None, why, []))
            continue
        took = round((clock() - start) * 1000, 1)
        answer, cost, trace = None, 0.0, []
        if isinstance(reply, Reply):
            answer = reply.text if isinstance(reply.text, str) else None
            cost, trace = reply.cost_usd, list(reply.trace)
        if took > timeout_s * 1000:
            outcome, why = "timeout", f"took longer than {timeout_s:g} s"
        elif answer is None or not answer.strip():
            outcome, why = "invalid_output", "no Reply with non-blank text"
        else:
            outcome, why = score_answer(case, answer)
        results.append(CaseResult(*row, outcome, took, cost, answer, why, trace))
    return results


# ---------------------------------------------------------------------------
# TODO 2: the metrics
# ---------------------------------------------------------------------------


def compute_metrics(results: list[CaseResult], dataset_id: str) -> dict:
    """Summarize one run. Raise ValueError if results is empty.

    Keys: dataset_id, n, passed; tsr = passed / n (errors stay in n);
    error_rate = share of ERROR_OUTCOMES; p50_ms, p95_ms, p99_ms by nearest
    rank, sorted(v)[ceil(p / 100 * n) - 1], over all cases; total_cost_usd
    (6 places); cost_per_success_usd (6 places, None if nothing passed);
    tsr_by_difficulty (4 places, only difficulties present); failures
    ({outcome: count} for non-pass outcomes, keys sorted).
    """
    if not results:
        raise ValueError("no results to measure")
    n = len(results)
    passed = sum(r.outcome == "pass" for r in results)
    latencies = sorted(r.latency_ms for r in results)
    total = sum(r.cost_usd for r in results)
    by_level = {}
    for level in DIFFICULTIES:
        group = [r.outcome == "pass" for r in results if r.difficulty == level]
        if group:
            by_level[level] = round(sum(group) / len(group), 4)
    failures = Counter(r.outcome for r in results if r.outcome != "pass")
    return {
        "dataset_id": dataset_id,
        "n": n,
        "passed": passed,
        "tsr": passed / n,
        "error_rate": sum(r.outcome in ERROR_OUTCOMES for r in results) / n,
        **{f"p{p}_ms": latencies[math.ceil(p * n / 100) - 1] for p in (50, 95, 99)},
        "total_cost_usd": round(total, 6),
        "cost_per_success_usd": round(total / passed, 6) if passed else None,
        "tsr_by_difficulty": by_level,
        "failures": dict(sorted(failures.items())),
    }


# ---------------------------------------------------------------------------
# TODO 3: the gate
# ---------------------------------------------------------------------------


def gate(  # pylint: disable=dangerous-default-value
    new: dict, baseline: dict, thresholds: dict = THRESHOLDS
) -> Decision:
    """Compare a candidate's metrics with the baseline's.

    Raise ValueError("not comparable: different datasets") if the dataset_ids
    differ. deltas (6 places; a relative change is 0.0 if the baseline is 0):
    tsr_pts = (new - base) * 100, p95_pct and cost_pct = % change of p95_ms and
    total_cost_usd.
    Hard limit: round(error_rate, 6) > max_error_rate.
    Breaches (strict): tsr_pts < -max_tsr_drop_pts; p95_pct >
    max_p95_increase_pct. Improvements: tsr_pts >= min_tsr_gain_pts; p95_pct <=
    -min_p95_cut_pct; cost_pct <= -min_cost_cut_pct.
    Verdict: hard limit -> BLOCK; no breaches -> APPROVE; breaches and
    improvements -> HUMAN_REVIEW; breaches only -> BLOCK.
    reasons: the hard-limit line, then breaches, then improvements. Exact
    wording is in lab.md.
    """
    if new["dataset_id"] != baseline["dataset_id"]:
        raise ValueError("not comparable: different datasets")

    def change(key: str) -> float:
        base = baseline[key]
        return round((new[key] - base) / base * 100, 6) if base else 0.0

    tsr = round((new["tsr"] - baseline["tsr"]) * 100, 6)
    p95, cost = change("p95_ms"), change("total_cost_usd")
    deltas = {"tsr_pts": tsr, "p95_pct": p95, "cost_pct": cost}
    hard, breaches, gains = [], [], []
    limit = thresholds["max_error_rate"]
    if round(new["error_rate"], 6) > limit:
        hard.append(f"error rate {new['error_rate']:.1%} exceeds the {limit:.1%} limit")
    if tsr < -thresholds["max_tsr_drop_pts"]:
        allowed = thresholds["max_tsr_drop_pts"]
        breaches.append(f"TSR {tsr:+.1f} pts (limit -{allowed:.1f} pts)")
    if p95 > thresholds["max_p95_increase_pct"]:
        allowed = thresholds["max_p95_increase_pct"]
        breaches.append(f"P95 latency {p95:+.1f}% (limit +{allowed:.1f}%)")
    if tsr >= thresholds["min_tsr_gain_pts"]:
        gains.append(f"improved: TSR {tsr:+.1f} pts")
    if p95 <= -thresholds["min_p95_cut_pct"]:
        gains.append(f"improved: P95 latency {p95:+.1f}%")
    if cost <= -thresholds["min_cost_cut_pct"]:
        gains.append(f"improved: cost {cost:+.1f}%")
    if hard:
        verdict = "BLOCK"
    elif not breaches:
        verdict = "APPROVE"
    else:
        verdict = "HUMAN_REVIEW" if gains else "BLOCK"
    return Decision(verdict, hard + breaches + gains, deltas)


# ---------------------------------------------------------------------------
# Provided: evaluation of the recorded versions, and the report
# ---------------------------------------------------------------------------


def evaluate(version: str) -> tuple[list[CaseResult], dict]:
    """Run one recorded version over the dataset and measure it."""
    cases = load_cases()
    agent, clock = replay_agent(version)
    results = run_suite(agent, cases, clock=clock)
    return results, compute_metrics(results, dataset_fingerprint(cases))


def mcnemar_exact_p(
    base_pass: list[bool], new_pass: list[bool]
) -> tuple[int, int, float]:
    """(fixed, broken, p): exact two-sided McNemar test on paired pass/fail."""
    fixed = sum(new and not base for base, new in zip(base_pass, new_pass))
    broken = sum(base and not new for base, new in zip(base_pass, new_pass))
    n = fixed + broken
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1))
    return fixed, broken, min(1.0, 2 * tail / 2**n) if n else 1.0


def todo_status() -> dict[str, bool]:
    """Which TODOs are written (not whether they are right: the tests say that)."""
    sample = {"dataset_id": "x", "tsr": 1.0, "error_rate": 0.0}
    sample.update({"p95_ms": 1.0, "total_cost_usd": 1.0})
    row = CaseResult("x", "hours", "easy", "pass", 1.0, 0.0, "x", "", [])
    probes: list[tuple[str, Callable[[], Any]]] = [
        ("TODO 1 run_suite", lambda: run_suite(Reply, [])),
        ("TODO 2 compute_metrics", lambda: compute_metrics([row], "x")),
        ("TODO 3 gate", lambda: gate(sample, sample)),
    ]
    status = {}
    for name, probe in probes:
        try:
            probe()
            status[name] = True
        except NotImplementedError:
            status[name] = False
    return status


def _print_metrics(metrics: dict[str, dict]) -> None:
    """One summary row per version, then TSR by difficulty."""
    for version, m in metrics.items():
        per = m["cost_per_success_usd"]
        failed = ", ".join(f"{k} {v}" for k, v in m["failures"].items())
        print(
            f"{version}  TSR {m['tsr']:.1%}  errors {m['error_rate']:.1%}  "
            f"P50 {m['p50_ms']:.0f}  P95 {m['p95_ms']:.0f}  "
            f"P99 {m['p99_ms']:.0f}  cost ${m['total_cost_usd']:.4f}  "
            f"$/success {'n/a' if per is None else f'{per:.4f}'}  "
            f"failures {failed or 'none'}"
        )
    print("\nTSR by difficulty")
    for version, m in metrics.items():
        levels = m["tsr_by_difficulty"].items()
        print(f"{version}  " + "  ".join(f"{k} {v:.1%}" for k, v in levels))


def _print_comparison(runs: dict[str, list[CaseResult]], version: str) -> None:
    """McNemar's line: which cases the candidate fixed and broke."""
    fixed, broken, p = mcnemar_exact_p(
        [r.outcome == "pass" for r in runs["v1"]],
        [r.outcome == "pass" for r in runs[version]],
    )
    print(
        f"McNemar {version} vs v1: {fixed} fixed, {broken} broken, "
        f"exact two-sided p = {p:.4g}"
    )


def report() -> None:
    """The comparison table, both gate verdicts, and the McNemar lines."""
    status = todo_status()
    for name, done in status.items():
        if not done:
            print(f"{name}: not finished")
    run_ok, metrics_ok, gate_ok = (status[name] for name in sorted(status))
    if not run_ok:
        return
    cases = load_cases()
    dataset_id = dataset_fingerprint(cases)
    runs = {}
    for version in VERSIONS:
        agent, clock = replay_agent(version)
        runs[version] = run_suite(agent, cases, clock=clock)
    print(f"Dataset {dataset_id}: {len(cases)} cases, run once each")
    metrics = {}
    if metrics_ok:
        metrics = {v: compute_metrics(rows, dataset_id) for v, rows in runs.items()}
        _print_metrics(metrics)
    for version in VERSIONS[1:]:
        print()
        if metrics_ok and gate_ok:
            decision = gate(metrics[version], metrics["v1"])
            print(f"Gate {version} vs v1: {decision.verdict}")
            for reason in decision.reasons:
                print(f"  - {reason}")
        _print_comparison(runs, version)


# ---------------------------------------------------------------------------
# Provided: the same harness on a live model
# ---------------------------------------------------------------------------


def make_live_agent(llm: Any) -> Callable[[str], Reply]:
    """A real agent: one model call per question, with the fact sheet attached."""

    def agent(query: str) -> Reply:
        prompt = LIVE_PROMPT.format(fact_sheet=FACT_SHEET, query=query)
        text = llm.generate(prompt, cache=False)
        # A made-up price per 4,000 characters, so cost can be measured.
        cost = round((len(prompt) + len(text)) / 4000 * 0.0005, 6)
        return Reply(text, cost, [llm.info["model"]])

    return agent


def inject_faults(
    agent: Callable[[str], Reply], crash_queries: set[str], empty_queries: set[str]
) -> Callable[[str], Reply]:
    """Make chosen questions crash or return nothing, without calling the agent."""

    def faulty(query: str) -> Reply:
        if query in crash_queries:
            raise RuntimeError("injected fault")
        if query in empty_queries:
            return Reply("", 0.0, [])
        return agent(query)

    return faulty


def live_subset() -> list[dict]:
    """The 8 cases used for live runs."""
    return [case for case in load_cases() if case["id"] in LIVE_SUBSET_IDS]


def live_run(llm: Any, timeout_s: float = 30.0) -> list[CaseResult]:
    """Run your harness on a live model: at most one call per case (8 calls)."""
    if llm is None:
        print("SKIP live run: no model backend")
        return []
    cases = live_subset()
    calls: list[str] = []
    agent = make_live_agent(llm)

    def capped(query: str) -> Reply:
        if len(calls) >= len(cases):
            raise RuntimeError("live run limit: one model call per case")
        calls.append(query)
        return agent(query)

    try:
        results = run_suite(capped, cases, timeout_s=timeout_s)
    except NotImplementedError:
        print("TODO 1 not finished: live run skipped (no model calls made)")
        return []
    rejected = 0
    for case, r in zip(cases, results):
        shown = " ".join((r.answer or r.detail).split())
        print(f"{r.case_id}  {r.outcome:<14}{r.latency_ms:>7.0f} ms  {shown}")
        if r.outcome == "pass":
            rejected += not fuzzy_match(case["reference_answer"], r.answer or "")
    passed = sum(r.outcome == "pass" for r in results)
    print(
        f"Passed {passed} of {len(results)}. The fuzzy rule would have rejected "
        f"{rejected} of those {passed}."
    )
    return results


def main() -> None:
    """Walk through the We Do steps, report the versions, then try a live model."""
    cases = load_cases()
    print(f"We Do 1: {len(cases)} cases, problems: {validate_dataset(cases)}")
    for key, counts in dataset_counts(cases).items():
        print(f"  by {key}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print("Problems in data/eval_cases_broken.json:")
    for problem in validate_dataset(load_cases("data/eval_cases_broken.json")):
        print(f"  {problem}")
    print("\nWe Do 2: three ways to grade")
    scoring_demo()
    print("\nWe Do 3: a harness without error handling, on v3")
    done: list[str] = []
    try:
        naive_run(replay_agent("v3")[0], cases, done)
    except RuntimeError as exc:
        print(f"  stopped after {len(done)} of {len(cases)} cases: {exc}")
    print("\nWe Do 4: gate thresholds")
    for name, value in THRESHOLDS.items():
        print(f"  {name}: {value}")
    print("\nOffline report on the recorded versions")
    report()
    print("\nLive run")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=30, required=False)
    live_run(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
