"""The fictional maintenance window that Lab 5.5 plans in (provided, read-only).

PermitHub is a made-up county permit portal. Tonight's window has three slots.
Each slot runs one of four actions, and no action repeats, so there are exactly
24 finished plans. Each plan succeeds with a fixed probability, which means you
can list every plan and know the right answer before any search starts.

Everything here uses the Python standard library. Every random draw comes from a
``random.Random`` instance that the caller owns, never from the global state.
"""

from __future__ import annotations

import itertools
import math
import random

ACTIONS = ("SNAPSHOT", "PATCH", "RESTART", "VERIFY")
SLOTS = 3
BEST_FIRST_ACTION = "SNAPSHOT"
SQRT2 = math.sqrt(2)
C_GRID = (0.0, 0.5, 0.7, 1.0, SQRT2, 2.0, 3.0)

ACTION_TEXT = {
    "SNAPSHOT": "take a restorable snapshot of the portal.",
    "PATCH": (
        "apply the security patch. A failed patch can be rolled back only if a "
        "SNAPSHOT was taken earlier."
    ),
    "RESTART": "restart the background job workers (helps a little).",
    "VERIFY": "run smoke tests. They catch a bad patch only if they run after PATCH.",
}

SUCCESS_RULE = (
    "5 points to start",
    "+40 if PATCH is in the plan",
    "+25 if SNAPSHOT comes before PATCH",
    "+20 if VERIFY comes after PATCH",
    "+5 if RESTART is in the plan",
)

PLANS = tuple(itertools.permutations(ACTIONS, SLOTS))
NONTERMINAL_STATES = tuple((a,) for a in ACTIONS) + tuple(
    itertools.permutations(ACTIONS, 2)
)


def legal_actions(state: tuple) -> list:
    """Unused actions, in ACTIONS order; none once every slot is filled."""
    if len(state) >= SLOTS:
        return []
    return [action for action in ACTIONS if action not in state]


def is_terminal(state: tuple) -> bool:
    """True when every slot has an action."""
    return len(state) >= SLOTS


def success_points(plan: tuple) -> int:
    """Past successes per 100 windows for one finished plan."""
    if len(plan) != SLOTS or len(set(plan)) != SLOTS or not set(plan) <= set(ACTIONS):
        raise ValueError(f"not a finished plan: {plan!r}")
    points = 5
    if "PATCH" in plan:
        patched = plan.index("PATCH")
        points += 40
        if "SNAPSHOT" in plan[:patched]:
            points += 25
        if "VERIFY" in plan[patched + 1 :]:
            points += 20
    if "RESTART" in plan:
        points += 5
    return points


def success_prob(plan: tuple) -> float:
    """Probability that one finished plan succeeds."""
    return success_points(plan) / 100


def sample_reward(plan: tuple, rng: random.Random) -> int:
    """Run one finished plan once: 1 if the window succeeds, else 0."""
    return 1 if rng.random() < success_prob(plan) else 0


def rollout(state: tuple, rng: random.Random) -> int:
    """Fill the empty slots at random, then run the finished plan once."""
    plan = tuple(state)
    while not is_terminal(plan):
        plan += (rng.choice(legal_actions(plan)),)
    return sample_reward(plan, rng)


def exact_value(state: tuple) -> float:
    """V*: the success probability of the best way to finish this plan."""
    if is_terminal(state):
        return success_prob(state)
    return max(exact_value(tuple(state) + (a,)) for a in legal_actions(state))


def flat_monte_carlo(n_per_action: int, seed: int) -> dict:
    """Average n random rollouts after each first action; no tree is kept."""
    if n_per_action < 1:
        raise ValueError("n_per_action must be at least 1")
    rng = random.Random(seed)  # nosec B311
    means = {}
    for action in ACTIONS:
        wins = sum(rollout((action,), rng) for _ in range(n_per_action))
        means[action] = wins / n_per_action
    return means


def rollout_values(state: tuple, n: int, seed: int, reseed: bool = False) -> list:
    """n rollout results from one state.

    reseed=True builds a new generator with the same seed for every rollout (the
    bug). reseed=False builds one generator and lets it advance (correct).
    """
    # B311 below: these generators drive a seeded simulation, not security.
    if reseed:
        return [rollout(state, random.Random(seed)) for _ in range(n)]  # nosec B311
    rng = random.Random(seed)  # nosec B311
    return [rollout(state, rng) for _ in range(n)]


def show_window() -> None:
    """Print the actions, the success rule, the best plans, and each first move."""
    print("Tonight's window: 3 slots, one action per slot, no repeats.")
    for action in ACTIONS:
        print(f"  {action:<9}{ACTION_TEXT[action]}")
    print("\nSuccess rate of a finished plan, out of 100 past windows:")
    for line in SUCCESS_RULE:
        print(f"  {line}")
    ranked = sorted(PLANS, key=success_points, reverse=True)
    print(f"\nTop 6 of {len(PLANS)} plans:")
    for plan in ranked[:6]:
        print(f"  {success_prob(plan):.2f}  {' -> '.join(plan)}")
    cut = success_points(ranked[5])
    tied = sum(success_points(plan) == cut for plan in ranked[6:])
    if tied:
        print(f"  ({tied} more plans also score {cut / 100:.2f})")
    print(f"\n{'First action':<14}{'Average':>8}{'Best':>7}  Best plan")
    for action in ACTIONS:
        family = [plan for plan in PLANS if plan[0] == action]
        average = math.fsum(success_prob(plan) for plan in family) / len(family)
        best = max(family, key=success_points)
        print(
            f"{action:<14}{average:>8.3f}{success_prob(best):>7.2f}  "
            f"{' -> '.join(best)}"
        )
