"""
Provided code for Lab 3.10 (read it, don't edit it): trajectory display, the
router composer, the Pareto helper, the live comparison, and the report.

starter.py and solution.py import these names. live_compare() and report() take
your TODO functions as arguments, so they always run your latest code.
All data is synthetic and all prices are fictional (see runlog_data.py).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import runlog_data as data

Run = Dict[str, Any]
Row = Dict[str, Any]


def load_runs() -> List[Run]:
    """The 144 recorded runs (a fresh copy on every call)."""
    return data.generate()


def show_run(runs: Sequence[Run], run_id: str) -> None:
    """Print one trajectory, step by step. 'uses' = the steps it relied on."""
    run = next((r for r in runs if r["run_id"] == run_id), None)
    if run is None:
        raise ValueError(f"no run called {run_id!r}")
    result = "success" if run["success"] else "FAILED"
    print(f"{run_id}: {run['category']} task, {result}")
    print("step  kind    model        in   out  uses          tool call")
    for s in run["steps"]:
        args = ", ".join(str(v) for v in s["args"].values())
        call = f"{s['tool']}({args})" if s["tool"] else "-"
        print(
            f"{s['i']:>4}  {s['kind']:<7} {s['model']:<9}{s['in_tokens']:>6,}"
            f"{s['out_tokens']:>6}  {str(s['uses']):<13} {call}"
        )


def naive_table(runs: Sequence[Run], print_: bool = True) -> Dict[str, float]:
    """Mean tokens per task by config: no prices, success, or categories."""
    totals: Dict[str, List[int]] = {}
    for run in runs:
        tokens = sum(s["in_tokens"] + s["out_tokens"] for s in run["steps"])
        totals.setdefault(run["config"], []).append(tokens)
    table = {config: sum(v) / len(v) for config, v in totals.items()}
    if print_:
        print("config    tokens per task")
        for config, tokens in table.items():
            print(f"{config:<9} {tokens:>15,.1f}")
    return table


def show_prices() -> None:
    """Print the lab's rate card."""
    print("Rate card (FICTIONAL prices, made up for this lab)")
    for model, rate in data.PRICES["models"].items():
        print(
            f"  {model:<9} ${rate['in_per_m']:.2f} per million input tokens, "
            f"${rate['out_per_m']:.2f} per million output tokens"
        )
    fees = data.PRICES["tool_fees"].items()
    print("  per-call fees: " + ", ".join(f"{t} ${fee:.3f}" for t, fee in fees))
    print("  other tools are free; 'live' is a pretend price for your own calls")


def compose_router(  # pylint: disable=dangerous-default-value
    runs: Sequence[Run],
    router_log: Mapping[str, str] = data.ROUTER_LOG,
    route: Mapping[str, str] = data.ROUTE,
    name: str = "router",
) -> List[Run]:
    """Router runs built from recordings: a small routing call, then the run of
    whichever config the predicted category is sent to (its result included)."""
    recorded = {(r["config"], r["task_id"]): r for r in runs}
    routed = []
    for task_id, predicted in router_log.items():
        run = copy.deepcopy(recorded[(route[predicted], task_id)])
        step = {"i": 0, "kind": "route", "model": "small", "out_tokens": 4}
        step["in_tokens"] = 200 + data.task_tokens(int(task_id[1:]))
        step.update(tool=None, args={}, obs_tokens=0, uses=[])
        run.update(run_id=f"{name}-{task_id}", config=name)
        run["steps"].insert(0, step)
        routed.append(run)
    return routed


def pareto_front(points: Sequence[Tuple[str, float, Optional[float]]]) -> List[str]:
    """Non-dominated names among (name, success_rate, cost_per_success) points.

    More success and less cost are better; a None cost (no success at all) counts
    as infinitely dear. Lab 3.4 teaches Pareto fronts, so here it is provided.
    """
    vals = [(n, s, float("inf") if c is None else c) for n, s, c in points]
    return [
        name
        for name, s, c in vals
        if not any(s2 >= s and c2 <= c and (s2 > s or c2 < c) for _, s2, c2 in vals)
    ]


# ---- The live comparison ----------------------------------------------------
class UsageMeter:
    """Tokens of one call, read from labkit's llm.last_usage. estimated=True
    means the backend reported nothing and labkit counted characters / 4."""

    def __init__(self, llm: Any):
        self.llm = llm

    def start(self) -> None:
        """Forget the previous call."""
        self.llm.last_usage = {}

    def stop(self) -> Tuple[int, int, bool]:
        """(input tokens, output tokens, estimated?) of the call just made."""
        used = self.llm.last_usage
        tokens = used["prompt_tokens"], used["completion_tokens"]
        return (*tokens, bool(used["estimated"]))


def live_agent(
    llm: Any, task: Tuple[str, str, str], style: str, meter: Any = None
) -> Run:
    """One real model call, returned as a one-step run record.

    Success: the last line starting with ANSWER: contains the expected text
    (a simple, case-insensitive substring check).
    """
    task_id, question, expected = task
    prompt = f"{data.LIVE_FACTS}\n\nQuestion: {question}\n{data.LIVE_STYLES[style]}"
    meter = meter or UsageMeter(llm)
    meter.start()
    reply = llm.generate(prompt, cache=False)
    tokens_in, tokens_out, estimated = meter.stop()
    lines = [line.strip().lstrip("*#> ") for line in reply.splitlines()]
    answers = [line for line in lines if line.upper().startswith("ANSWER:")]
    step = {"i": 1, "kind": "answer", "model": "live", "tool": None, "args": {}}
    step.update(in_tokens=tokens_in, out_tokens=tokens_out, obs_tokens=0, uses=[])
    return {
        "run_id": f"live-{style}-{task_id}",
        "config": f"live-{style}",
        "task_id": task_id,
        "category": "lookup",
        "success": bool(answers) and expected.lower() in answers[-1].lower(),
        "token_source": "estimated" if estimated else "reported",
        "steps": [step],
    }


def live_compare(llm: Any, scorecard: Callable) -> List[Run]:
    """4 questions x 2 answer styles = 8 model calls, never cached, no retries."""
    if llm is None:
        print("SKIP live comparison: no model backend connected.")
        return []
    records: List[Run] = []
    for style in data.LIVE_STYLES:
        group = [live_agent(llm, task, style) for task in data.LIVE_TASKS]
        records += group
        n = len(group)
        tokens_in = sum(r["steps"][0]["in_tokens"] for r in group) / n
        tokens_out = sum(r["steps"][0]["out_tokens"] for r in group) / n
        estimated = any(r["token_source"] == "estimated" for r in group)
        line = (
            f"{'est.' if estimated else 'reported'} {group[0]['config']:<13} success "
            f"{sum(r['success'] for r in group)}/{n} | tokens per task: in "
            f"{tokens_in:,.0f}, out {tokens_out:,.0f}"
        )
        try:
            (row,) = scorecard(group)
            line += f" | cost per success {_usd(row['cost_per_success'])} (fictional)"
        except NotImplementedError as exc:
            line += f" | cost: {exc} not done"
        print(line)
    return records


# ---- The report -------------------------------------------------------------
def _money(value: float) -> str:
    # Small eligibility cost per task is exactly $0.0146895. The tiny nudge rounds
    # halves up, so every Python version prints the same last digit.
    return f"{value + 1e-12:.6f}"


def _usd(value: Optional[float]) -> str:
    return "n/a" if value is None else f"${_money(value)}"


def _print_card(card: Sequence[Row]) -> None:
    print("config   category     success  tokens/task  out%  steps   exec", end="")
    print("     $/task  $/success  fee%")
    for r in card:
        print(
            f"{r['config']:<8} {r['category']:<11} {r['successes']:>5}/{r['n']:<2}"
            f"{r['tokens_per_task']:>12,.1f}{100 * r['out_share']:>6.1f}"
            f"{r['steps_per_task']:>7.1f}{r['exec_eff']:>7.3f}"
            f"{_money(r['cost_per_task']):>11}{_usd(r['cost_per_success'])[1:]:>11}"
            f"{100 * r['fee_share']:>6.1f}{' est.' if r['estimated'] else ''}"
        )


def _decision_line(result: Row, config: str) -> str:
    mix = result["rows"][-1]
    harmful = [r["category"] for r in result["rows"][:-1] if r["verdict"] == "HARMFUL"]
    change = mix["cps_change"]
    shown = "n/a" if change is None else f"{100 * change:+.1f}%"
    return (
        f"DECISION {config}: {result['decision']} | harmful: "
        f"{', '.join(harmful) or 'none'} | mix cost/success {shown} | mix success "
        f"{round(100 * mix['success_delta'], 1) + 0.0:+.1f} pts"
    )


def _print_picks(card: Sequence[Row], configs: Sequence[str]) -> None:
    """Pareto front, picks and annual figures at the production mix."""
    points, annual = [], []
    for config in configs:
        rows = {r["category"]: r for r in card if r["config"] == config}
        cost, success = (
            sum(w * rows[c][key] for c, w in data.PRODUCTION_MIX.items())
            for key in ("cost_per_task", "success_rate")
        )
        points.append((config, success, cost / success if success else None))
        annual.append(
            f"ANNUAL {config}: spend ${cost * data.ANNUAL_VOLUME:,.0f} | successful "
            f"tasks {success * data.ANNUAL_VOLUME:,.0f} of {data.ANNUAL_VOLUME:,}"
        )
    print(f"PARETO (production mix): {', '.join(pareto_front(points))}")
    for floor in (0.95, 0.97):
        good = [(c, name) for name, s, c in points if s >= floor and c is not None]
        pick = "none"
        if good:
            cps, name = min(good)
            pick = f"{name} at {_usd(cps)} per success"
        print(f"PICK (success >= {floor:.2f}): {pick}")
    print("\n".join(annual))


def report(
    runs: Sequence[Run],
    run_cost: Callable,
    waste_profile: Callable,
    scorecard: Callable,
    judge: Callable,
) -> None:
    """Scorecard, waste shares, decisions against the baseline, and picks."""
    recorded = [r for r in runs if r["config"] != "router"]
    every = recorded + compose_router(recorded)
    try:
        run_cost(every[0])  # called first so the first unfinished TODO is named
        waste_profile(every[0])
        card = scorecard(every)
    except NotImplementedError as exc:
        print(f"{exc} not done: finish TODOs 1 to 3 to see the scorecard.")
        return
    _print_card(card)
    configs = list(dict.fromkeys(r["config"] for r in every))
    for config in configs:
        group = [r for r in every if r["config"] == config]
        wasted = sum(waste_profile(r)["wasted_tokens"] for r in group)
        total = sum(run_cost(r)["total_tokens"] for r in group)
        print(f"WASTE {config} {100 * wasted / total:.1f}%")
    try:
        for config in configs:
            if config != "baseline":
                result = judge(card, "baseline", config, data.PRODUCTION_MIX)
                print(_decision_line(result, config))
    except NotImplementedError as exc:
        print(f"{exc} not done: no DECISION lines yet.")
    _print_picks(card, configs)
