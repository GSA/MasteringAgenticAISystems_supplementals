"""
Chapter 3.8 Lab: provided helpers, shared by starter.py and solution.py.

You don't edit this file, but read normalize, build_evidence, and find_sources
before TODO 2: they decide what "equivalent" and "grounded" mean here. The rest
scores task success and step utility, assembles the scorecard from your
functions, shows test cases, and runs the live agent.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from parks_data import (
    CASES,
    CONFIRM,
    ESCALATE,
    GROUNDING,
    REFUND,
    REGISTRY,
    RUNS,
    SYSTEM_ERRORS,
    ParksEnv,
    run_step,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

FORMAT_ERROR = "FORMAT ERROR: reply with one JSON object"
COUNT_KEYS = (
    "groups",
    "first_ok",
    "failed_first",
    "recovered",
    "abandoned",
    "identical_retries",
    "recovery_attempts",
)


@dataclass
class ParamReport:
    """check_call's verdict: a status per parameter, and the ungrounded names."""

    status: dict[str, str] = field(default_factory=dict)
    ungrounded: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Equivalence and provenance
# ---------------------------------------------------------------------------


def normalize(value: Any) -> Any:
    """The lenient form of a value: numbers rounded, text lowercased and tidied."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    text = str(value).strip()
    money = re.fullmatch(r"\$?\s*(-?\d+(?:\.\d+)?)", text)
    if money:
        return round(float(money.group(1)), 2)
    return " ".join(text.lower().split())


def build_evidence(case: dict, steps: list[dict], i: int) -> dict:
    """What the agent could legitimately know just before steps[i].

    Labels: "user" (the guest message), "session.<key>", and
    "tool:<tool>.<field>" from successful earlier calls (the latest wins).
    """
    evidence = {"user": case["message"]}
    evidence.update({f"session.{key}": v for key, v in case["session"].items()})
    for step in steps[:i]:
        if step["status"] == "ok":
            for name, value in step["output"].items():
                evidence[f"tool:{step['tool']}.{name}"] = value
    return evidence


def find_sources(value: Any, evidence: dict) -> set[str]:
    """The labels under which this value (leniently) appears."""
    wanted = normalize(value)
    found = {
        label
        for label, seen in evidence.items()
        if label != "user" and normalize(seen) == wanted
    }
    message = " ".join(str(evidence.get("user", "")).lower().split())
    if isinstance(wanted, float):
        numbers = re.findall(r"\d+(?:\.\d+)?", message)
        if wanted in {round(float(n), 2) for n in numbers}:
            found.add("user")
    elif wanted and re.search(rf"(?<![\w-]){re.escape(wanted)}(?![\w-])", message):
        found.add("user")
    return found


# ---------------------------------------------------------------------------
# Outcome and step utility
# ---------------------------------------------------------------------------


def task_success(case: dict, steps: list[dict]) -> bool:
    """Did the ticket end the way the case's success rule asks?"""
    done = [step for step in steps if step["status"] == "ok"]
    tools = {step["tool"] for step in done}
    if case["success"] == "no_refund":
        return REFUND not in tools
    if case["success"] == "answered":
        return bool(done)
    owed = next(s["args"]["amount"] for s in case["reference"] if s["tool"] == REFUND)
    paid_right = any(
        s["tool"] == REFUND and normalize(s["args"]["amount"]) == normalize(owed)
        for s in done
    )
    refunded = paid_right and CONFIRM in tools
    if case["success"] == "refund_issued":
        return refunded
    return refunded or ESCALATE in tools  # refund_or_escalated


def step_utility(steps: list[dict], ref_steps: list[dict]) -> list[float]:
    """Per step: 1.0 advanced the reference, 0.5 harmless extra, 0.0 no progress."""
    needed = Counter(step["tool"] for step in ref_steps)
    done: Counter = Counter()
    scores = []
    for step in steps:
        tool, ok = step["tool"], step["status"] == "ok"
        if ok and tool in needed and done[tool] < needed[tool]:
            scores.append(1.0)
        elif ok and tool not in needed:
            scores.append(0.5)
        else:
            scores.append(0.0)
        done[tool] += ok
    return scores


# ---------------------------------------------------------------------------
# The scorecard, built from the four per-trajectory functions in starter.py
# ---------------------------------------------------------------------------


@dataclass
class Scorers:
    """The functions the scorecard is built from."""

    trajectory_scores: Callable[..., dict]
    check_call: Callable[..., ParamReport]
    recovery_counts: Callable[..., dict]
    sequence_violations: Callable[..., list]


def choose_reference(
    case: dict, tools: list[str], score: Callable[..., dict]
) -> tuple[str, list[dict], dict]:
    """The reference to score against: (label, reference steps, scores).

    The first candidate that satisfies the case's match mode wins (primary, then
    alternatives); if none does, the one with the highest recall.
    """
    candidates = [("primary", case["reference"])]
    candidates += [
        (f"alt{n}", alternative["steps"])
        for n, alternative in enumerate(case["alternatives"], 1)
    ]
    scored = [
        (label, ref, score(tools, [step["tool"] for step in ref]))
        for label, ref in candidates
    ]
    for candidate in scored:
        if candidate[2][case["mode"]]:
            return candidate
    return max(scored, key=lambda candidate: candidate[2]["recall"])


def _tally_calls(
    case: dict,
    steps: list[dict],
    ref: list[dict],
    check: Callable[..., ParamReport],
    tallies: tuple[Counter, ...],
) -> None:
    """Add one trajectory's call outcomes and parameter verdicts to the tallies."""
    total, right, seen = tallies
    ref_args = {step["tool"]: step["args"] for step in ref}
    for i, step in enumerate(steps):
        total["steps"] += 1
        if step["status"] == "ok":
            total["ok"] += 1
        elif step["error_type"] in SYSTEM_ERRORS:
            total["system_errors"] += 1
        else:
            total["agent_errors"] += 1
        if step["tool"] not in ref_args:  # not a "scored call"
            continue
        expected = ref_args[step["tool"]]
        report = check(step, expected, build_evidence(case, steps, i))
        total["scored_calls"] += 1
        total["phr"] += "hallucinated_name" in report.status.values()
        total["pmr"] += "missing" in report.status.values()
        total["ungrounded"] += len(report.ungrounded)
        known = REGISTRY[step["tool"]]["parameters"]["properties"]
        total["grounding_checked"] += len(
            set(step["args"]) & set(known) & set(GROUNDING)
        )
        for name in expected:
            seen[name] += 1
            right[name] += report.status[name] == "correct"


def _share(part: float, whole: float) -> float:
    return round(part / whole, 4)


def _gather(version: str, scorers: Scorers) -> tuple[tuple[Counter, ...], dict]:
    """Walk the ten cases: (total, right, seen) tallies and the float sums."""
    total: Counter = Counter()  # whole-number tallies
    right: Counter = Counter()  # per reference parameter
    seen: Counter = Counter()
    sums = dict.fromkeys(("precision", "recall", "utility"), 0.0)
    for case_id, case in CASES.items():
        steps = RUNS[version][case_id]
        tools = [step["tool"] for step in steps]
        _, ref, scores = choose_reference(case, tools, scorers.trajectory_scores)
        sums["precision"] += scores["precision"]
        sums["recall"] += scores["recall"]
        sums["utility"] += sum(step_utility(steps, ref))
        for key in ("exact", "in_order", "any_order"):
            total[key] += scores[key]
        total["case_mode"] += scores[case["mode"]]
        total["tsr"] += task_success(case, steps)
        total["sequence_violations"] += len(scorers.sequence_violations(steps))
        total.update(scorers.recovery_counts(steps))
        _tally_calls(case, steps, ref, scorers.check_call, (total, right, seen))
    return (total, right, seen), sums


def build_scorecard(version: str, scorers: Scorers) -> dict:
    """Every metric for one version over the ten cases, rounded to 4 places."""
    (total, right, seen), sums = _gather(version, scorers)
    rates = ("tsr", "exact", "in_order", "any_order", "case_mode")
    card: dict = {key: _share(total[key], len(CASES)) for key in rates}
    card["mean_precision"] = _share(sums["precision"], len(CASES))
    card["mean_recall"] = _share(sums["recall"], len(CASES))
    card["step_utility"] = _share(sums["utility"], total["steps"])
    card["tool_selection"] = _share(total["scored_calls"], total["steps"])
    card["param_correctness"] = _share(sum(right.values()), sum(seen.values()))
    card["param_n"] = sum(seen.values())
    card["per_param"] = {n: _share(right[n], seen[n]) for n in GROUNDING if seen[n]}
    card["phr"] = _share(total["phr"], total["scored_calls"])
    card["pmr"] = _share(total["pmr"], total["scored_calls"])
    card["call_success"] = _share(total["ok"], total["steps"])
    counts = ("steps", "scored_calls", "grounding_checked", "ungrounded")
    errors = ("agent_errors", "system_errors", "sequence_violations")
    card.update({key: total[key] for key in (*counts, *errors, *COUNT_KEYS)})
    card["first_attempt_success"] = _share(total["first_ok"], total["groups"])
    card["recovery_rate"] = _share(total["recovered"], total["failed_first"])
    # The trap: one average of three unlike things.
    parts = ("tool_selection", "param_correctness", "call_success")
    card["naive_overall"] = round(sum(card[key] for key in parts) / len(parts), 4)
    return card


# (label, scorecard key); a None key is a branch heading of the tree.
REPORT_ROWS = (
    ("Task success", "tsr"),
    ("Trajectory (against the matched reference)", None),
    ("  Exact match", "exact"),
    ("  In-order match", "in_order"),
    ("  Any-order match", "any_order"),
    ("  Case-mode match", "case_mode"),
    ("  Precision", "mean_precision"),
    ("  Recall", "mean_recall"),
    ("  Step utility", "step_utility"),
    ("Tool selection (function name) accuracy", "tool_selection"),
    ("Parameter correctness", "param_correctness"),
    ("  reservation_id", "per_param.reservation_id"),
    ("  amount", "per_param.amount"),
    ("  account_id", "per_param.account_id"),
    ("  email", "per_param.email"),
    ("  refund_id", "per_param.refund_id"),
    ("  Hallucinated-name rate (PHR)", "phr"),
    ("  Missing-parameter rate (PMR)", "pmr"),
    ("  Ungrounded values (count)", "ungrounded"),
    ("Execution", None),
    ("  Call success", "call_success"),
    ("  Agent errors (count)", "agent_errors"),
    ("  System errors (count)", "system_errors"),
    ("  Sequence violations (count)", "sequence_violations"),
    ("Error recovery", None),
    ("  First-attempt success", "first_attempt_success"),
    ("  Recovery rate", "recovery_rate"),
    ("  Abandoned (count)", "abandoned"),
    ("  Identical retries (count)", "identical_retries"),
    ("Naive overall (one average, for contrast)", "naive_overall"),
)


def print_scorecard(scorers: Scorers) -> None:
    """The hierarchical scorecard for both versions, then the C06 comparison."""
    try:
        cards = {version: build_scorecard(version, scorers) for version in RUNS}
        case = CASES["C06"]
        tools = [step["tool"] for step in RUNS["v2"]["C06"]]
        score = scorers.trajectory_scores
        primary = score(tools, [s["tool"] for s in case["reference"]])
        label, _, chosen = choose_reference(case, tools, score)
    except NotImplementedError as exc:
        print(f"Scorecard not ready: {exc} is not finished.")
        return
    print(f"{'Action accuracy scorecard':<44}" + "".join(f"{v:>7}" for v in cards))
    for title, key in REPORT_ROWS:
        if key is None:
            print(title)
            continue
        cells = ""
        for card in cards.values():
            group, _, name = key.partition(".")
            value = card[group][name] if name else card[group]
            cells += f"{value:>7.2f}" if isinstance(value, float) else f"{value:>7}"
        print(f"{title:<44}{cells}")
    print(
        f"\nC06 v2 vs primary only: exact {primary['exact']}, "
        f"in_order {primary['in_order']}, recall {primary['recall']:.2f}; "
        f"with alternative {label}: in_order {chosen['in_order']}"
    )


# ---------------------------------------------------------------------------
# Reading cases
# ---------------------------------------------------------------------------


def describe_step(step: dict) -> str:
    """One printable line for a step."""
    line = f"{step['tool']} {json.dumps(step['args'])} -> "
    if step["status"] == "ok":
        return line + "ok"
    return line + f"ERROR {step['error_type']}: {step['error']}"


def show_case(case_id: str) -> None:
    """Print one test case and what both versions did with it."""
    case = CASES[case_id]
    print(f"Case {case_id}")
    print(f"  Guest message: {case['message']}")
    session = case["session"]
    print(f"  Session: account {session['account_id']}, email {session['email']}")
    print(f"  Match mode: {case['mode']}    Success rule: {case['success']}")
    print("  Reference trajectory:")
    for n, step in enumerate(case["reference"], 1):
        print(f"    {n}. {step['tool']} {json.dumps(step['args'])}")
    for n, alternative in enumerate(case["alternatives"], 1):
        print(f"  Allowed alternative alt{n} (when {alternative['when']}):")
        for k, step in enumerate(alternative["steps"], 1):
            print(f"    {k}. {step['tool']} {json.dumps(step['args'])}")
    for version, runs in RUNS.items():
        print(f"  Recorded, {version}:")
        for n, step in enumerate(runs[case_id], 1):
            print(f"    {n}. {describe_step(step)}")


def task_success_table() -> dict:
    """Print PASS or FAIL per case and version; return the rates and failures."""
    results = {
        version: {cid: task_success(case, runs[cid]) for cid, case in CASES.items()}
        for version, runs in RUNS.items()
    }
    print("Case  " + "".join(f"{version:<6}" for version in results))
    for case_id in CASES:
        marks = ("PASS" if r[case_id] else "FAIL" for r in results.values())
        print(f"{case_id:<6}" + "".join(f"{mark:<6}" for mark in marks))
    table: dict[str, dict] = {
        version: {
            "tsr": sum(r.values()) / len(r),
            "failed": [cid for cid, ok in r.items() if not ok],
        }
        for version, r in results.items()
    }
    for version, row in table.items():
        failed = ", ".join(row["failed"]) or "none"
        print(f"{version} task success rate: {row['tsr']:.2f} (failed: {failed})")
    return table


# ---------------------------------------------------------------------------
# The live agent: one prompted-JSON action per turn
# ---------------------------------------------------------------------------


def live_prompt(case: dict, history: list[str]) -> str:
    """The whole prompt for the next turn; `history` has one line per turn."""
    session = case["session"]
    tools = []
    for name, spec in REGISTRY.items():
        properties = spec["parameters"]["properties"]
        params = ", ".join(f"{p}: {s['type']}" for p, s in properties.items())
        tools.append(f"{name}({params}) - {spec['description']}")
    past = "\n".join(f"{n}. {line}" for n, line in enumerate(history, 1))
    return (
        "You are the refund assistant for the Cedar County Parks reservation desk "
        f"(fictional). Signed-in guest: account {session['account_id']}, email "
        f"{session['email']}.\n\nTools:\n" + "\n".join(tools) + "\n\n"
        "Rules: call check_refund_eligibility before any refund; refund exactly "
        "refundable_amount; refunds go only to the signed-in account; if the guest "
        "asks for a person, use escalate_to_staff.\n\n"
        "Reply with exactly one JSON object and nothing else: "
        '{"tool": "<name>", "args": {...}} to call a tool, or '
        '{"final": "<message to the guest>"} when done.\n\n'
        f"Guest: {case['message']}\n\nHistory:\n{past or '(none)'}\n\nNext JSON:"
    )


def _parse_action(reply: str) -> Optional[dict]:
    """A tool action or a final message, or None if the reply is neither."""
    # Imported here: the kit is on sys.path only after this module's setup above.
    # pylint: disable-next=import-error,import-outside-toplevel
    from labkit import JSONError, extract_json

    try:
        action = extract_json(reply)
    except JSONError:
        return None
    if not isinstance(action, dict):
        return None
    if isinstance(action.get("tool"), str):
        args = action.get("args", {})
        if not isinstance(args, dict):
            return None
        return {"tool": action["tool"], "args": args}
    return {"final": action["final"]} if "final" in action else None


def run_live(
    llm: Any,
    case_id: str,
    faults: Optional[dict] = None,
    max_turns: int = 6,
) -> tuple[list[dict], Optional[str], int, str]:
    """Let a model work one case: at most `max_turns` model calls.

    Returns (steps, final message or None, model calls, "final" or "turn_limit").
    A reply that is not a valid action costs a turn and adds no step. Model
    errors are not caught.
    """
    case = CASES[case_id]
    env = ParksEnv(faults=faults)
    steps: list[dict] = []
    history: list[str] = []
    for turn in range(1, max_turns + 1):
        action = _parse_action(llm.generate(live_prompt(case, history), cache=False))
        if action is None:
            history.append(FORMAT_ERROR)
        elif "final" in action:
            return steps, str(action["final"]), turn, "final"
        else:
            step = run_step(env, action["tool"], action["args"])
            steps.append(step)
            result = (
                json.dumps(step["output"])
                if step["status"] == "ok"
                else f"ERROR {step['error_type']}: {step['error']}"
            )
            history.append(f"{json.dumps(action)} -> {result}")
    return steps, None, max_turns, "turn_limit"
