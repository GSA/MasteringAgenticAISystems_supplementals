"""
Chapter 3.10 Lab: cost-per-success scorecard (reference solution).

Four configurations of the fictional Riverbend County Benefits Help Desk agent
ran the same 36 tasks. This module prices each run, finds the wasted steps,
scores cost per successful task by category, and judges each candidate against
the baseline. All prices are fictional.

    python3 solution.py          # offline: the We Do steps and the report
    python3 solution.py --live   # also 8 real model calls (needs a backend)
"""

from __future__ import annotations

# Some imports are there for your TODOs, and PRICES is a read-only default.
# pylint: disable=unused-import,dangerous-default-value
import json  # noqa: F401
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple  # noqa: F401

import runlog_helpers as helpers
from runlog_data import CATEGORIES, PRICES  # noqa: F401
from runlog_helpers import (  # noqa: F401
    Row,
    Run,
    compose_router,
    live_agent,
    load_runs,
    naive_table,
    pareto_front,
    show_prices,
    show_run,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


# ---- You Do -------------------------------------------------------------------
def run_cost(run: Run, prices: Mapping[str, Any] = PRICES) -> Row:
    """TODO 1: price one run. Every step is one model call.

    Return in_tokens, out_tokens, total_tokens, llm_calls, tool_calls,
    token_usd (each step at its own model's rates), fee_usd (per tool call;
    unlisted tools are free), usd (both), and token_source (default
    "reported"). ValueError: unknown model (name it) or negative tokens.
    """
    tokens_in = tokens_out = tool_calls = 0
    token_usd = fee_usd = 0.0
    for step in run["steps"]:
        rate = prices["models"].get(step["model"])
        if rate is None:
            raise ValueError(f"unknown model: {step['model']!r}")
        if step["in_tokens"] < 0 or step["out_tokens"] < 0:
            raise ValueError(f"negative token count in step {step['i']}")
        tokens_in += step["in_tokens"]
        tokens_out += step["out_tokens"]
        token_usd += step["in_tokens"] * rate["in_per_m"] / 1e6
        token_usd += step["out_tokens"] * rate["out_per_m"] / 1e6
        if step["tool"]:
            tool_calls += 1
            fee_usd += prices["tool_fees"].get(step["tool"], 0.0)
    return {
        "in_tokens": tokens_in,
        "out_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
        "llm_calls": len(run["steps"]),
        "tool_calls": tool_calls,
        "token_usd": token_usd,
        "fee_usd": fee_usd,
        "usd": token_usd + fee_usd,
        "token_source": run.get("token_source", "reported"),
    }


def waste_profile(run: Run) -> Row:
    """TODO 2: which steps bought the answer? "route" steps are not counted.

    Useful = the last "answer" step plus all it reaches through "uses". Another
    tool step is "redundant" if an earlier step made the same call (same tool
    and args, in any key order); every other unused step is "dead_end". Return
    total_steps, useful, redundant, dead_end, exec_eff (useful / total) and
    wasted_tokens (in + out of unused steps). ValueError: no "answer" step.
    """
    steps = [s for s in run["steps"] if s["kind"] != "route"]
    answers = [s for s in steps if s["kind"] == "answer"]
    if not answers:
        raise ValueError(f"run {run.get('run_id')!r} has no answer step")
    by_i = {s["i"]: s for s in steps}
    useful: set = set()
    todo = [answers[-1]["i"]]
    while todo:
        i = todo.pop()
        if i not in useful:
            useful.add(i)
            todo += by_i[i]["uses"]
    seen: set = set()
    redundant = wasted = 0
    for step in steps:
        key = (step["tool"], json.dumps(step["args"], sort_keys=True))
        if step["i"] not in useful:
            wasted += step["in_tokens"] + step["out_tokens"]
            redundant += key in seen
        if step["tool"]:
            seen.add(key)
    return {
        "total_steps": len(steps),
        "useful": len(useful),
        "redundant": redundant,
        "dead_end": len(steps) - len(useful) - redundant,
        "exec_eff": len(useful) / len(steps),
        "wasted_tokens": wasted,
    }


def scorecard(runs: Sequence[Run], prices: Mapping[str, Any] = PRICES) -> List[Row]:
    """TODO 3: one row per (config, category) that has runs.

    Configs in first-appearance order, then CATEGORIES order. Keys: config,
    category, n, successes, success_rate, tokens_per_task, out_share (output /
    all tokens), llm_calls_per_task, tool_calls_per_task, steps_per_task,
    exec_eff (pooled: all useful / all steps), cost_per_task, fee_share (fees /
    usd), cost_per_success, tokens_per_success (both None with 0 successes) and
    estimated (any run estimated). ValueError: unknown category. Don't mutate.
    """
    groups: Dict[Tuple[str, str], List[Run]] = {}
    for run in runs:
        if run["category"] not in CATEGORIES:
            raise ValueError(f"unknown category: {run['category']!r}")
        groups.setdefault((run["config"], run["category"]), []).append(run)
    rows = []
    for config in dict.fromkeys(config for config, _ in groups):
        for category in CATEGORIES:
            group = groups.get((config, category))
            if not group:
                continue
            costs = [run_cost(r, prices) for r in group]
            waste = [waste_profile(r) for r in group]
            total = {
                key: sum(c[key] for c in costs)
                for key in costs[0]
                if key != "token_source"
            }
            n, wins = len(group), sum(1 for r in group if r["success"])
            steps = sum(w["total_steps"] for w in waste)
            tokens, usd = total["total_tokens"], total["usd"]
            rows.append(
                {
                    "config": config,
                    "category": category,
                    "n": n,
                    "successes": wins,
                    "success_rate": wins / n,
                    "tokens_per_task": tokens / n,
                    "out_share": total["out_tokens"] / tokens if tokens else 0.0,
                    "llm_calls_per_task": total["llm_calls"] / n,
                    "tool_calls_per_task": total["tool_calls"] / n,
                    "steps_per_task": steps / n,
                    "exec_eff": sum(w["useful"] for w in waste) / steps,
                    "cost_per_task": usd / n,
                    "fee_share": total["fee_usd"] / usd if usd else 0.0,
                    "cost_per_success": usd / wins if wins else None,
                    "tokens_per_success": tokens / wins if wins else None,
                    "estimated": any(c["token_source"] == "estimated" for c in costs),
                }
            )
    return rows


def judge(
    card: Sequence[Row],
    baseline: str,
    candidate: str,
    mix: Mapping[str, float],
    max_drop: float = 0.10,
) -> Row:
    """TODO 4: judge candidate against baseline, per category and at a task mix.

    Return {"rows": [one per category, then "MIX"], "decision": str}. Row keys:
    category, step_reduction and token_reduction (1 - candidate / baseline),
    success_delta (candidate - baseline), baseline_cps, candidate_cps,
    cps_change (candidate / baseline - 1; None if either is None) and verdict:
    "HARMFUL" if success_delta < -max_drop, else "GAIN" if cps_change < 0, else
    "NO_GAIN". MIX uses mix-weighted per-task values; its cost per success is
    weighted cost / weighted success. Decision: "REJECT" if any category is
    HARMFUL, else "ADOPT" if MIX is a GAIN, else "HOLD". ValueError: mix keys
    are not CATEGORIES, weights don't sum to 1, or a config lacks a category.
    """
    if set(mix) != set(CATEGORIES) or abs(sum(mix.values()) - 1) > 1e-9:
        raise ValueError(f"mix must weight {CATEGORIES} and sum to 1: {dict(mix)}")
    table = {(r["config"], r["category"]): r for r in card}
    for config in (baseline, candidate):
        if any((config, category) not in table for category in CATEGORIES):
            raise ValueError(f"config {config!r} lacks a category")
    keys = ("steps_per_task", "tokens_per_task", "success_rate", "cost_per_task")

    def weighted(config: str, weights: Mapping[str, float]) -> Row:
        pooled: Row = {
            key: sum(w * table[config, c][key] for c, w in weights.items())
            for key in keys
        }
        success = pooled["success_rate"]  # cost per success is a ratio of sums
        pooled["cps"] = pooled["cost_per_task"] / success if success else None
        return pooled

    def compare(name: str, weights: Mapping[str, float]) -> Row:
        base, cand = weighted(baseline, weights), weighted(candidate, weights)
        delta = cand["success_rate"] - base["success_rate"]
        change = None
        if base["cps"] is not None and cand["cps"] is not None:
            change = cand["cps"] / base["cps"] - 1
        if delta < -max_drop:
            verdict = "HARMFUL"
        else:
            verdict = "GAIN" if change is not None and change < 0 else "NO_GAIN"
        return {
            "category": name,
            "step_reduction": 1 - cand["steps_per_task"] / base["steps_per_task"],
            "token_reduction": 1 - cand["tokens_per_task"] / base["tokens_per_task"],
            "success_delta": delta,
            "baseline_cps": base["cps"],
            "candidate_cps": cand["cps"],
            "cps_change": change,
            "verdict": verdict,
        }

    rows = [compare(category, {category: 1.0}) for category in CATEGORIES]
    rows.append(compare("MIX", mix))
    if any(row["verdict"] == "HARMFUL" for row in rows[:-1]):
        decision = "REJECT"
    else:
        decision = "ADOPT" if rows[-1]["verdict"] == "GAIN" else "HOLD"
    return {"rows": rows, "decision": decision}


# ---- Provided: these hand your four functions to runlog_helpers -------------
def live_compare(llm: Any) -> List[Run]:
    """4 questions x 2 answer styles = 8 real model calls."""
    return helpers.live_compare(llm, scorecard)


def report(runs: Sequence[Run]) -> None:
    """Scorecard, waste shares, decisions against the baseline, and picks."""
    helpers.report(runs, run_cost, waste_profile, scorecard, judge)


def main(argv: Sequence[str]) -> int:
    """The We Do steps, then the report; --live adds the 8-call comparison."""
    runs = load_runs()
    print("We Do 1: one trajectory")
    show_run(runs, "baseline-E01")
    print("\nWe Do 2: the naive table")
    naive_table(runs)
    print("\nWe Do 3: the rate card")
    show_prices()
    print("\nWe Do 4: the router, and its one misroute")
    show_run(compose_router(runs), "router-E11")
    print("\nReport")
    report(runs)
    print()
    if "--live" not in argv:
        print("SKIP live comparison: add --live to make 8 real model calls.")
        return 0
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    live_compare(labkit.connect(needs={"text"}, call_budget=20, required=False))
    labkit.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
