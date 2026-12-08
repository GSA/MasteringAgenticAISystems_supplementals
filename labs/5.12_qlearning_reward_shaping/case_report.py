"""
Chapter 5.12 lab: reports built on your four functions (provided, read-only).

Most functions take `lab`, the module that holds the TODOs (starter or
solution). Both modules wrap them, so you call starter.compare_rewards() and so
on rather than anything here.
"""

# Q is the textbook name for the table.
# pylint: disable=invalid-name

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

from case_env import (
    GAMMA,
    OPTIMAL_ROUTE,
    PHI_SCHEMA,
    POTENTIAL_PROMPT,
    PROGRESS,
    START,
    STATES,
    TINY,
    WORKFLOW,
    RewardFn,
    TrainResult,
    greedy_policy,
    greedy_rollout,
    naive_bonus_from_phi,
    naive_progress_bonus,
    outcome_str,
    random_baseline,
    route_str,
    settled_episode,
    show_workflow,
    solve_with_dp,
    value_iteration,
)

STAGE_PHI = {state: 5.0 * PROGRESS[state] for state in STATES}


def reward_designs(lab: Any) -> Dict[str, Optional[RewardFn]]:
    """The three rewards the team is choosing between."""
    return {
        "true reward": None,
        "naive bonus +5/stage": naive_progress_bonus(5),
        "potential phi=5*progress": lab.potential_shaping(STAGE_PHI, GAMMA),
    }


def value_propagation(
    lab: Any, result: Optional[TrainResult] = None
) -> Dict[str, Dict[str, float]]:
    """Print V(s) = max_a Q(s, a) at each snapshot, next to the exact optimum."""
    if result is None:
        result = lab.train_q(snapshot_at=(19, 50, 100, 1000))
    table = {
        f"episode {episode}": {s: round(max(Q[s]), 2) for s in STATES}
        for episode, Q in sorted(result.snapshots.items())
    }
    exact = value_iteration(WORKFLOW, GAMMA).V
    table["optimum V*"] = {s: round(exact[s], 2) for s in STATES}
    print("\nLearned V(s) = max_a Q(s, a), next to the exact optimum")
    print(f"{'':<13}" + "".join(f"{s:>11}" for s in STATES))
    for label, values in table.items():
        print(f"{label:<13}" + "".join(f"{values[s]:>11.2f}" for s in STATES))
    return table


def compare_rewards(lab: Any, seed: int = 7) -> List[Dict[str, Any]]:
    """Train once per reward design and judge each on TRUE rewards."""
    rows = []
    for name, reward_fn in reward_designs(lab).items():
        run = lab.train_q(seed=seed, reward_fn=reward_fn, snapshot_at=range(1, 1001))
        route = greedy_rollout(WORKFLOW, greedy_policy(run.Q))
        counts = Counter(run.outcomes)
        rows.append(
            {
                "design": name,
                "route": route_str(route),
                "outcome": outcome_str(route),
                "counts": tuple(
                    counts[k] for k in ("DECIDED", "AUDIT_FAIL", "max_steps")
                ),
                "last100": round(math.fsum(run.returns[-100:]) / 100, 2),
                "settled": settled_episode(run.snapshots, WORKFLOW, OPTIMAL_ROUTE),
                "v_start": round(max(run.Q[START]), 2),
            }
        )
    print(f"\nReward designs after 1,000 training cases (seed {seed})")
    print(
        "design | final greedy route | outcome | DECIDED / AUDIT_FAIL / capped | "
        "last-100 mean true return | settled on best route at episode"
    )
    for row in rows:
        cells = [row["design"], row["route"], row["outcome"]]
        cells.append(" / ".join(str(n) for n in row["counts"]))
        cells.append(f"{row['last100']:.2f}")
        cells.append(str(row["settled"] or "never"))
        print(" | ".join(cells))
    print(
        "Learned V(INTAKE), in each design's own points: "
        + "; ".join(f"{row['design']} {row['v_start']:.2f}" for row in rows)
    )
    return rows


def seed_sweep(lab: Any, seeds: Iterable[int] = range(20)) -> Dict[str, Dict[str, int]]:
    """Repeat the training with other seeds and count where each design ends."""
    seeds = list(seeds)
    table = {}
    for name, reward_fn in reward_designs(lab).items():
        kinds: Counter = Counter()
        for seed in seeds:
            Q = lab.train_q(seed=seed, reward_fn=reward_fn).Q
            route = greedy_rollout(WORKFLOW, greedy_policy(Q))
            if route.actions == OPTIMAL_ROUTE:
                kinds["fast track"] += 1
            elif route.outcome == "DECIDED":
                kinds["longer route"] += 1
            else:
                kinds[route.outcome] += 1
        table[name] = dict(kinds)
    print(f"\nFinal greedy route over {len(seeds)} seeds")
    for name, found in table.items():
        counts = ", ".join(f"{kind}: {n}" for kind, n in found.items())
        print(f"{name} | {counts}")
    return table


def propose_potential(llm: Any, cache: bool = True) -> Dict[str, float]:
    """Ask a model, as domain expert, to rate each stage's progress from 0 to 10.

    At most 3 model calls: the request plus 2 JSON repair retries.
    """
    reply = llm.generate_json(POTENTIAL_PROMPT, PHI_SCHEMA, retries=2, cache=cache)
    phi = {state: float(reply[state]) for state in STATES}
    if not all(0.0 <= value <= 10.0 for value in phi.values()):  # catches NaN
        raise ValueError(f"stage ratings must be numbers from 0 to 10: {phi}")
    return phi


def live_potential_demo(lab: Any, llm: Any) -> Optional[Dict[str, float]]:
    """Optional: use a model's stage ratings as a hint, two different ways."""
    # Run your TODOs once first, so an unfinished one costs no model call.
    zero = dict.fromkeys(STATES, 0.0)
    lab.train_q(episodes=1, reward_fn=lab.potential_shaping(zero, GAMMA))
    # pylint: disable-next=import-outside-toplevel
    from labkit.errors import LabkitError  # only this optional cell needs the kit

    try:
        phi = propose_potential(llm)
    except (LabkitError, ValueError) as exc:
        print(f"SKIP: no usable ratings from the model. {type(exc).__name__}: {exc}")
        return None
    print("\nModel's stage ratings (phi), 0 to 10:")
    print(", ".join(f"{state} {phi[state]:g}" for state in STATES))
    solve_with_dp(lab.potential_shaping(phi, GAMMA), "model hint, potential-based")
    solve_with_dp(naive_bonus_from_phi(phi), "model hint, raw bonus")
    run = lab.train_q(
        reward_fn=lab.potential_shaping(phi, GAMMA), snapshot_at=range(1, 1001)
    )
    route = greedy_rollout(WORKFLOW, greedy_policy(run.Q))
    settled = settled_episode(run.snapshots, WORKFLOW, OPTIMAL_ROUTE)
    print("\nQ-learning (seed 7) with the hint as potential-based shaping:")
    print(
        f"  {route_str(route)} | {outcome_str(route)} | settled on best route "
        f"at episode: {settled or 'never'}"
    )
    return phi


def report(lab: Any, sweep: bool = False) -> None:
    """The whole decision in printed tables (the Analyst path)."""
    solve_with_dp()
    for bonus in (2, 5):
        solve_with_dp(naive_progress_bonus(bonus), f"naive bonus +{bonus}/stage")
    solve_with_dp(lab.potential_shaping(STAGE_PHI, GAMMA), "potential phi=5*progress")
    random_baseline()
    compare_rewards(lab)
    if sweep:
        seed_sweep(lab)


def unfinished_todos(lab: Any) -> List[str]:
    """Names of the TODOs that still raise NotImplementedError."""
    probes = (
        lambda: lab.epsilon_greedy([0.0], 0.0, random.Random(0)),  # nosec B311
        lambda: lab.td_update({"A": [0.0]}, "A", 0, 0.0, "A", True, 0.5, GAMMA),
        lambda: lab.train_q(TINY, 1),
        lambda: lab.potential_shaping({}, GAMMA),
    )
    missing = set()
    for probe in probes:
        try:
            probe()
        except NotImplementedError as exc:
            missing.add(str(exc))
    return sorted(missing)


def main(lab: Any) -> None:
    """The We Do steps, then your comparison. Never needs a model."""
    show_workflow()
    solve_with_dp()
    random_baseline()
    for bonus in (2, 5):
        solve_with_dp(naive_progress_bonus(bonus), f"naive bonus +{bonus}/stage")
    todo = unfinished_todos(lab)
    if todo:
        print(f"\nStill to implement: {', '.join(todo)} (see lab.md, You Do).")
        return
    value_propagation(lab)
    compare_rewards(lab)
