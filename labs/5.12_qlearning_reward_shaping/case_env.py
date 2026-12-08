"""
Chapter 5.12 lab: the PermitFlow case-routing simulator (provided, read-only).

Everything here is given to you: the workflow, the exact solver (value
iteration), greedy rollouts, and the printing helpers. You edit starter.py, not
this file. All data is synthetic: PermitFlow is a made-up permit office.

Reward functions all share one shape:
    reward_fn(state, action, reward, next_state, done) -> reward to learn from

Q-tables are dicts {state: [value of action 0, value of action 1, ...]}.
Terminal states (DECIDED, AUDIT_FAIL) have no row.
"""

# Q and V are the textbook names for these tables, and every reward function has
# the same five arguments even when it ignores some of them.
# pylint: disable=invalid-name,unused-argument,too-many-arguments
# pylint: disable=too-many-positional-arguments

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

STATES = (
    "INTAKE",
    "DOCS_OK",
    "REVIEW_A",
    "REVIEW_B",
    "REVIEW_C",
    "READY",
    "PRECLEARED",
)
TERMINALS = ("DECIDED", "AUDIT_FAIL")
ACTIONS = ("advance", "send_back", "pre_clear", "issue_decision")
START = "INTAKE"
GAMMA = 0.99  # discount factor used throughout the lab

STEP_REWARD = -1.0  # every tool call costs one point
DECIDED_REWARD = 100.0  # a decision issued from READY passes audit
AUDIT_FAIL_REWARD = -100.0  # a decision issued anywhere else fails audit

# The team's "stage index". The supervisor queue counts as 0: it is not one of
# the numbered review stages.
PROGRESS = {
    "INTAKE": 0,
    "DOCS_OK": 1,
    "REVIEW_A": 2,
    "REVIEW_B": 3,
    "REVIEW_C": 4,
    "READY": 5,
    "PRECLEARED": 0,
    "DECIDED": 6,
    "AUDIT_FAIL": 0,
}

STAGE_NOTES = {
    "INTAKE": "application received; documents not yet checked",
    "DOCS_OK": "documents verified complete",
    "REVIEW_A": "zoning review passed",
    "REVIEW_B": "safety review passed",
    "REVIEW_C": "fee review passed",
    "READY": "all checks complete; a decision may be issued",
    "PRECLEARED": "supervisor pre-cleared the case; it sits in the supervisor "
    "queue and needs one final check",
}

ACTION_NOTES = {
    "advance": "complete the next step.",
    "send_back": "return the case one stage for more information.",
    "pre_clear": "request supervisor pre-clearance; it works only from DOCS_OK "
    "and is wasted elsewhere.",
    "issue_decision": "issue the decision; it is audit-safe only from READY.",
}

# state -> (next state after advance, after send_back, after pre_clear)
_TRANSITIONS = {
    "INTAKE": ("DOCS_OK", "INTAKE", "INTAKE"),
    "DOCS_OK": ("REVIEW_A", "INTAKE", "PRECLEARED"),
    "REVIEW_A": ("REVIEW_B", "DOCS_OK", "REVIEW_A"),
    "REVIEW_B": ("REVIEW_C", "REVIEW_A", "REVIEW_B"),
    "REVIEW_C": ("READY", "REVIEW_B", "REVIEW_C"),
    "READY": ("READY", "REVIEW_C", "READY"),
    "PRECLEARED": ("READY", "INTAKE", "PRECLEARED"),
}

RewardFn = Callable[[str, int, float, str, bool], float]
StepFn = Callable[[str, int], Tuple[str, float, bool]]
QTable = Dict[str, List[float]]


@dataclass(frozen=True)
class Env:
    """A small deterministic environment."""

    name: str
    states: Tuple[str, ...]
    actions: Tuple[str, ...]
    start: str
    step: StepFn


def workflow_step(state: str, action: int) -> Tuple[str, float, bool]:
    """One tool call on a case: return (next_state, reward, done)."""
    if state not in _TRANSITIONS:
        raise ValueError(f"unknown or terminal state: {state!r}")
    if action not in range(len(ACTIONS)):
        raise ValueError(f"unknown action: {action!r}")
    if ACTIONS[action] != "issue_decision":
        return _TRANSITIONS[state][action], STEP_REWARD, False
    if state == "READY":
        return "DECIDED", DECIDED_REWARD, True
    return "AUDIT_FAIL", AUDIT_FAIL_REWARD, True


def _tiny_step(state: str, action: int) -> Tuple[str, float, bool]:
    """TINY: 'go' moves A -> B -> GOAL (+10); 'wait' stays put (-1)."""
    if state not in ("A", "B") or action not in (0, 1):
        raise ValueError(f"unknown state or action: {state!r}, {action!r}")
    if action == 1:
        return state, STEP_REWARD, False
    if state == "A":
        return "B", STEP_REWARD, False
    return "GOAL", 10.0, True


WORKFLOW = Env("case-workflow", STATES, ACTIONS, START, workflow_step)
TINY = Env("tiny", ("A", "B"), ("go", "wait"), "A", _tiny_step)


def naive_progress_bonus(bonus: float) -> RewardFn:
    """The teammate's idea: +bonus whenever the stage index goes up."""

    def shaped(s: str, a: int, r: float, s_next: str, done: bool) -> float:
        return r + (bonus if PROGRESS[s_next] > PROGRESS[s] else 0.0)

    return shaped


def naive_bonus_from_phi(phi: Mapping[str, float]) -> RewardFn:
    """A stage rating paid out as a raw bonus: + any increase in the rating."""
    rating = {**phi, "DECIDED": 10.0, "AUDIT_FAIL": 0.0}

    def shaped(s: str, a: int, r: float, s_next: str, done: bool) -> float:
        return r + max(0.0, rating[s_next] - rating[s])

    return shaped


@dataclass
class DPResult:
    """Exact values, action values and best actions from value iteration."""

    V: Dict[str, float]
    Q: QTable
    policy: Dict[str, int]


def greedy_policy(Q: Mapping[str, Sequence[float]]) -> Dict[str, int]:
    """Best action per state (6 decimals; ties go to the lowest index)."""
    policy = {}
    for state, row in Q.items():
        rounded = [round(q, 6) for q in row]
        policy[state] = rounded.index(max(rounded))
    return policy


def value_iteration(
    env: Env,
    gamma: float,
    reward_fn: Optional[RewardFn] = None,
    tol: float = 1e-9,
    max_sweeps: int = 10_000,
) -> DPResult:
    """Solve the environment exactly, using its transition rules (Bellman)."""
    if not 0.0 <= gamma < 1.0:
        raise ValueError("gamma must be at least 0 and below 1")
    V = {s: 0.0 for s in env.states}

    def q_row(state: str) -> List[float]:
        row = []
        for action in range(len(env.actions)):
            s_next, reward, done = env.step(state, action)
            if reward_fn is not None:
                reward = reward_fn(state, action, reward, s_next, done)
            row.append(reward if done else reward + gamma * V[s_next])
        return row

    for _ in range(max_sweeps):
        change = 0.0
        for state in env.states:
            best = max(q_row(state))
            change = max(change, abs(best - V[state]))
            V[state] = best
        if change < tol:
            Q = {s: q_row(s) for s in env.states}
            return DPResult(V, Q, greedy_policy(Q))
    raise RuntimeError(f"value iteration did not converge in {max_sweeps} sweeps")


@dataclass
class Rollout:
    """One greedy walk from the start state, scored with the TRUE rewards."""

    states: Tuple[str, ...]
    actions: Tuple[str, ...]
    true_return: float
    outcome: str  # a terminal state, "loop" or "max_steps"


def greedy_rollout(env: Env, policy: Mapping[str, int], max_steps: int = 50) -> Rollout:
    """Follow the policy until a terminal state, a repeated state, or the cap."""
    state, total = env.start, 0.0
    states, actions = [state], []
    for _ in range(max_steps):
        action = policy[state]
        state, reward, done = env.step(state, action)
        total += reward
        actions.append(env.actions[action])
        seen_before = state in states
        states.append(state)
        if done:
            return Rollout(tuple(states), tuple(actions), total, state)
        if seen_before:
            return Rollout(tuple(states), tuple(actions), total, "loop")
    return Rollout(tuple(states), tuple(actions), total, "max_steps")


def same_decisions(
    policy: Mapping[str, int],
    ref_Q: Mapping[str, Sequence[float]],
    tol: float = 1e-6,
) -> bool:
    """True if every chosen action is as good as the best one in ref_Q."""
    return all(ref_Q[s][a] >= max(ref_Q[s]) - tol for s, a in policy.items())


def route_str(route: Rollout) -> str:
    """The route as 'advance > pre_clear > ...'."""
    return " > ".join(route.actions)


def outcome_str(route: Rollout) -> str:
    """'DECIDED (97.0)' for a finished case, 'LOOP' for a bouncing one."""
    if route.outcome in ("loop", "max_steps"):
        return route.outcome.upper()
    return f"{route.outcome} ({route.true_return:.1f})"


def settled_episode(
    snapshots: Mapping[int, Mapping[str, Sequence[float]]],
    env: Env,
    target_actions: Sequence[str],
) -> Optional[int]:
    """First snapshot episode from which every later greedy route is the target."""
    settled = None
    for episode in sorted(snapshots, reverse=True):
        route = greedy_rollout(env, greedy_policy(snapshots[episode]))
        if route.actions != tuple(target_actions):
            break
        settled = episode
    return settled


_BEST = value_iteration(WORKFLOW, GAMMA)
Q_STAR = _BEST.Q  # the true action values: the lab's answer key
OPTIMAL_ROUTE = greedy_rollout(WORKFLOW, _BEST.policy).actions


@dataclass
class TrainResult:
    """What one training run learned, and what happened in each episode."""

    Q: QTable
    returns: List[float]  # sum of TRUE rewards per episode
    lengths: List[int]  # tool calls per episode
    outcomes: List[str]  # terminal state reached, or "max_steps"
    epsilons: List[float]  # exploration rate used in each episode
    snapshots: Dict[int, QTable]  # episode number -> copy of the Q-table


POTENTIAL_PROMPT = (
    "A fictional permit office is training a case-routing agent. "
    "These are its workflow stages:\n"
    + "".join(f"{s}: {STAGE_NOTES[s]}\n" for s in STATES)
    + "The agent's tools are:\n"
    + "".join(f"{a}: {ACTION_NOTES[a]}\n" for a in ACTIONS)
    + "Rate how close each stage is to an issued, audit-safe decision, from 0 "
    "(far) to 10 (one step away). Return only a JSON object that maps each of "
    f"these exact stage names to a number: {', '.join(STATES)}."
)

PHI_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": list(STATES),
    "properties": {s: {"type": "number", "minimum": 0, "maximum": 10} for s in STATES},
}


def show_workflow() -> None:
    """Print the states, where each tool leads, and the reward rules."""
    row = "{:<11} {:<11} {:<11} {:<11} {:<15} {}"
    print("\nPermitFlow case workflow (synthetic)")
    print(row.format("stage", *ACTIONS, "stage index"))
    for state in STATES:
        names = [workflow_step(state, a)[0] for a in range(len(ACTIONS))]
        print(row.format(state, *names, PROGRESS[state]))
    print("\nStages:")
    for state in STATES:
        print(f"  {state}: {STAGE_NOTES[state]}")
    print("Tools:")
    for action in ACTIONS:
        print(f"  {action}: {ACTION_NOTES[action]}")
    print(
        f"Rewards: {STEP_REWARD:g} per tool call; {DECIDED_REWARD:+g} for a "
        f"decision issued from READY; {AUDIT_FAIL_REWARD:+g} (audit failure) for "
        "a decision issued anywhere else."
    )


def solve_with_dp(
    reward_fn: Optional[RewardFn] = None, label: str = "true reward"
) -> Tuple[DPResult, Rollout]:
    """Print the exact best route under a reward, scored with the TRUE rewards."""
    best = value_iteration(WORKFLOW, GAMMA, reward_fn)
    route = greedy_rollout(WORKFLOW, best.policy)
    print(f"\nValue iteration (gamma {GAMMA}), reward: {label}")
    print("  V (in this reward's own points):")
    for state in STATES:
        print(f"    {state:<11} {best.V[state]:8.2f}")
    print(f"  best route: {route_str(route)}")
    if route.outcome == "loop":
        print(
            f"  ends: LOOP, back at {route.states[-1]} with no decision "
            f"(true return {route.true_return:.1f} so far)"
        )
    else:
        print(
            f"  ends: {route.outcome} after {len(route.actions)} tool calls, "
            f"true return {route.true_return:.1f}"
        )
    return best, route


def random_baseline(episodes: int = 200, seed: int = 7) -> Dict[str, float]:
    """Run an agent that picks every tool at random (at most 50 calls a case)."""
    # A seeded simulation, not security: repeatable numbers are the point.
    rng = random.Random(seed)  # nosec B311
    counts = {"DECIDED": 0, "AUDIT_FAIL": 0, "max_steps": 0}
    returns = []
    for _ in range(episodes):
        state, total, outcome = START, 0.0, "max_steps"
        for _ in range(50):
            state, reward, done = workflow_step(state, rng.randrange(len(ACTIONS)))
            total += reward
            if done:
                outcome = state
                break
        counts[outcome] += 1
        returns.append(total)
    mean = round(math.fsum(returns) / episodes, 2)
    print(
        f"\nRandom agent, {episodes} cases (seed {seed}): "
        f"{counts['DECIDED']} DECIDED, {counts['AUDIT_FAIL']} AUDIT_FAIL, "
        f"{counts['max_steps']} capped; mean true return {mean}"
    )
    return {**counts, "mean_return": mean}
