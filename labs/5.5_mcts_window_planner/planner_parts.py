"""Provided planner code for Lab 5.5 (read it; you do not need to edit it).

starter.py and solution.py both import from here, so the provided code is the
same in both. It holds the tree node, one-child expansion, tree printing, the
model-backed value estimator, and the reports. The reports take your
``run_mcts`` and ``recommend`` as arguments, so they always run your code.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import window_env as env

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

NEUTRAL_VALUE = 0.5


class Node:
    """One partial plan in the search tree, with its two statistics.

    N counts the simulations that passed through the node. W is their total
    reward (the chapter calls it Q).
    """

    def __init__(
        self,
        state: tuple,
        parent: Optional["Node"] = None,
        action: Optional[str] = None,
    ):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: dict = {}
        self.untried = env.legal_actions(state)
        self.N = 0  # pylint: disable=invalid-name  # the chapter's N
        self.W = 0.0  # pylint: disable=invalid-name  # the chapter's Q

    @property
    def mean(self) -> float:
        """Average reward, or 0.0 before the first visit."""
        return self.W / self.N if self.N else 0.0


def expand(node: Node) -> Node:
    """Add one child: the first untried action in ACTIONS order."""
    if not node.untried:
        raise ValueError("nothing left to expand at this node")
    action = node.untried.pop(0)
    child = Node(node.state + (action,), node, action)
    node.children[action] = child
    return child


def principal_variation(root: Node) -> tuple:
    """The plan you get by following the most-visited child all the way down."""
    node = root
    while node.children:
        node = max(node.children.values(), key=lambda child: (child.N, child.mean))
    return node.state


def tree_stats(root: Node) -> dict:
    """Node count (root included) and the depth of the deepest node."""
    nodes, deepest = 0, 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        deepest = max(deepest, depth)
        stack.extend((child, depth + 1) for child in node.children.values())
    return {"nodes": nodes, "max_depth": deepest}


def _plan_text(state: tuple) -> str:
    return " -> ".join(state) if state else "(empty)"


def print_root(root: Node) -> None:
    """Show what the search learned about each first action."""
    for child in root.children.values():
        share = child.N / root.N if root.N else 0.0
        print(
            f"{child.action:<9} N={child.N:<6}W={child.W:<9.2f}"
            f"mean={child.mean:.3f}  share={share:.0%}"
        )
    stats = tree_stats(root)
    print(
        f"root N={root.N} | tree nodes {stats['nodes']} | "
        f"max depth {stats['max_depth']}"
    )
    print(f"most-visited plan: {_plan_text(principal_variation(root))}")


# --- The model as a value estimator ---------------------------------------


def build_value_prompt(state: tuple) -> str:
    """The one-line-reply prompt that asks a model to value a partial plan."""
    left = env.SLOTS - len(state)
    actions = "\n".join(f"- {a}: {env.ACTION_TEXT[a]}" for a in env.ACTIONS)
    return (
        "You are estimating how promising a partial maintenance plan is.\n"
        "Scenario: tonight's 3-slot maintenance window for a fictional county "
        "permit portal must apply a security patch. Each slot runs one action; "
        "no action repeats.\n"
        "Actions:\n"
        f"{actions}\n"
        "The window succeeds if the portal reopens patched and healthy.\n"
        f"Plan so far: {_plan_text(state)} "
        f"({left} slot{'' if left == 1 else 's'} left).\n"
        "If the remaining slots are filled as well as possible, what is the "
        "probability the window succeeds?\n"
        "Reply with exactly one line: VALUE: <number between 0 and 1>"
    )


_VALUE = re.compile(
    r"\bvalue\b[\s*]*:[\s*]*"
    r"(-?(?:\d+(?:\.\d+)?|\.\d+))"  # the number
    r"([ \t]*%)?"  # an optional percent sign
    r"([ \t]*/|,\d)?",  # "8/10" or "0,8": refuse rather than misread
    re.IGNORECASE,
)


def parse_value(text: str) -> Optional[float]:
    """The last 'VALUE: x' in a reply as a number from 0 to 1, else None."""
    matches = list(_VALUE.finditer(text))
    if not matches:
        return None
    number, percent, unreadable = matches[-1].groups()
    if unreadable:
        return None
    value = float(number)
    if percent or 1 < value <= 100:
        value /= 100
    return value if 0 <= value <= 1 else None


class LLMEvaluator:
    """Value a partial plan with a model, asking about each plan only once.

    It stands where AlphaGo-style systems put a value network. An unreadable
    reply scores 0.5 and is counted in ``failures``. A failed call raises.

    It accepts only the 16 unfinished plans of one or two actions, so one
    evaluator can never make more than 16 model calls, however long the search.
    """

    def __init__(self, llm: Any):
        self.llm = llm
        self.values: dict = {}
        self.unread: set = set()
        self.calls = 0
        self.failures = 0

    def __call__(self, state: tuple) -> float:
        state = tuple(state)
        if state not in env.NONTERMINAL_STATES:
            raise ValueError(
                f"only unfinished plans of 1 or 2 actions need an estimate: {state!r}"
            )
        if state not in self.values:
            self.calls += 1
            value = parse_value(self.llm.generate(build_value_prompt(state)))
            if value is None:
                self.failures += 1
                self.unread.add(state)
                value = NEUTRAL_VALUE
            self.values[state] = value
        return self.values[state]


def print_value_table(evaluator: LLMEvaluator) -> None:
    """The model's value for each partial plan beside the exact best value."""
    print(f"{'Partial plan':<22}{'Model':>7}{'Exact V*':>10}{'Gap':>7}")
    for state in env.NONTERMINAL_STATES:
        if state not in evaluator.values:
            continue
        value, truth = evaluator.values[state], env.exact_value(state)
        note = "  unreadable reply, scored 0.5" if state in evaluator.unread else ""
        print(
            f"{_plan_text(state):<22}{value:>7.2f}{truth:>10.2f}"
            f"{value - truth:>+7.2f}{note}"
        )


# --- Reports that run your search -----------------------------------------


def sweep_table(
    run_mcts: Callable,
    recommend: Callable,
    iterations: int,
    seeds: Iterable[int],
    cs: Iterable[float],
) -> list:
    """For each C: how often the pick is right and how concentrated visits are.

    The verdict is this lab's rule of thumb for a four-action problem, where an
    even split would give each action 25% of the visits.
    """
    seeds = list(seeds)
    rows = []
    for c in cs:
        correct, shares = 0, []
        for seed in seeds:
            root = run_mcts(iterations, c=c, seed=seed)
            correct += recommend(root) == env.BEST_FIRST_ACTION
            shares.append(max(ch.N for ch in root.children.values()) / root.N)
        mean = math.fsum(shares) / len(shares)
        if mean >= 0.80:
            verdict = "LOCK-IN RISK"
        elif mean < 0.40:
            verdict = "OVER-EXPLORING"
        else:
            verdict = "BALANCED"
        rows.append(
            {
                "c": c,
                "correct": correct,
                "runs": len(seeds),
                "mean_share": mean,
                "min_share": min(shares),
                "max_share": max(shares),
                "verdict": verdict,
            }
        )
    print(f"{iterations} iterations per run, {len(seeds)} seeds per row")
    print("Top share = visits to the most-visited first action / all visits")
    print(f"{'C':>6}{'Correct':>9}{'Mean':>7}{'Min':>7}{'Max':>7}  Verdict")
    for row in rows:
        print(
            f"{row['c']:>6.3f}{row['correct']:>6}/{row['runs']:<2}"
            f"{row['mean_share']:>7.1%}{row['min_share']:>7.1%}"
            f"{row['max_share']:>7.1%}  {row['verdict']}"
        )
    return rows


def _summary(root: Node, pick: str) -> dict:
    plan = principal_variation(root)
    return {
        "pick": pick,
        "plan": plan,
        "value": env.exact_value((pick,)),
        "plan_success": env.success_prob(plan) if env.is_terminal(plan) else None,
    }


def guided_comparison(
    run_mcts: Callable,
    recommend: Callable,
    llm: Any,
    iterations: int,
    seed: int,
) -> Optional[dict]:
    """Random rollouts against a model value estimator (at most 16 model calls)."""
    if llm is None:
        print("SKIP: no model backend, so there is no guided comparison.")
        return None
    try:  # the free run goes first, so unfinished code spends no model calls
        plain = run_mcts(iterations, seed=seed)
        rows = {"random rollouts": _summary(plain, recommend(plain))}
    except NotImplementedError as exc:
        print(f"{exc} not finished: guided comparison skipped (no model calls made)")
        return None
    rows["random rollouts"]["calls"] = 0
    evaluator = LLMEvaluator(llm)
    guided = run_mcts(iterations, seed=seed, evaluator=evaluator)
    rows["model values"] = _summary(guided, recommend(guided))
    rows["model values"]["calls"] = evaluator.calls  # calls made by the search
    for state in env.NONTERMINAL_STATES:  # fill the table; each plan once
        evaluator(state)

    print(f"{iterations} iterations, seed {seed}")
    _print_picks(rows)
    print(
        f"Model requests in total: {evaluator.calls} (one per partial plan); "
        f"unreadable replies: {evaluator.failures}.\n"
    )
    print_value_table(evaluator)
    return {"rows": rows, "calls": evaluator.calls, "failures": evaluator.failures}


def _print_picks(rows: dict) -> None:
    print(
        f"{'Leaf values':<17}{'Pick':<10}{'V*':>5}{'Plan':>6}{'Calls':>7}"
        "  Most-visited plan"
    )
    for name, row in rows.items():
        success = row["plan_success"]
        shown = "-" if success is None else f"{success:.2f}"
        print(
            f"{name:<17}{row['pick']:<10}{row['value']:>5.2f}{shown:>6}"
            f"{row['calls']:>7}  {_plan_text(row['plan'])}"
        )
    print(
        "\nV* is the best success rate still reachable after the pick; Plan is the "
        "success rate of the most-visited plan."
    )


def analyst_report(
    run_mcts: Callable,
    recommend: Callable,
    sweep: Callable,
    llm: Any = None,
) -> None:
    """Everything the analyst path needs, in one printout."""
    env.show_window()
    means = env.flat_monte_carlo(400, seed=7)
    print("\nFlat Monte Carlo (400 random rollouts per first action, no tree)")
    print("  " + "  ".join(f"{a} {m:.4f}" for a, m in means.items()))
    print(f"  pick: {max(means, key=means.__getitem__)}")
    try:
        print("\nTree search with random rollouts, C = 1.414, seed 7")
        print(f"{'Iterations':>10}  {'Pick':<10}{'Top share':>10}  Most-visited plan")
        for iterations in (40, 400, 2000):
            root = run_mcts(iterations, seed=7)
            share = max(ch.N for ch in root.children.values()) / root.N
            print(
                f"{iterations:>10}  {recommend(root):<10}{share:>10.1%}  "
                f"{_plan_text(principal_variation(root))}"
            )
        print("\nExploration constant sweep")
        sweep()
    except NotImplementedError as exc:
        print(f"{exc} not finished: the tree-search tables need all five TODOs")
        return
    print("\nModel as value estimator")
    guided_comparison(run_mcts, recommend, llm, 48, 7)


def _status(name: str, probe: Callable[[], Any]) -> None:
    try:
        probe()
    except NotImplementedError as exc:
        waiting = "" if str(exc) == name else f" (needs {exc} first)"
        print(f"  {name}: not finished{waiting}")
    else:
        print(f"  {name}: implemented (python3 test_lab.py checks it)")


def walkthrough(lab: Any) -> None:
    """What `python3 starter.py` prints: We Do 1 to 3, then your progress."""
    print("We Do 1: meet the window\n")
    env.show_window()
    print("\nWe Do 2: flat Monte Carlo, 400 rollouts per first action, seed 7\n")
    means = env.flat_monte_carlo(400, seed=7)
    for action, mean in means.items():
        print(f"  {action:<9}{mean:.4f}")
    print(f"  flat pick: {max(means, key=means.__getitem__)}")
    print("\nWe Do 3: twenty rollouts after SNAPSHOT, seed 7\n")
    for label, reseed in (("re-seeded each time", True), ("one generator", False)):
        values = env.rollout_values(("SNAPSHOT",), 20, seed=7, reseed=reseed)
        print(f"  {label:<21}{values} -> {sum(values)} of 20")

    print("\nYour TODOs")

    def one_child() -> Node:
        root = Node(())
        expand(root)
        root.N = root.children["SNAPSHOT"].N = 1
        return root

    _status("TODO 1", lambda: lab.uct_score(1.0, 2, 4, 1.0))
    _status("TODO 2", lambda: lab.select_child(one_child(), 1.0))
    _status("TODO 3", lambda: lab.backpropagate([Node(())], 1.0))
    _status("TODO 4", lambda: lab.run_mcts(1))
    _status("TODO 5", lambda: lab.recommend(one_child()))

    print("\nModel as value estimator")
    import labkit  # pylint: disable=import-outside-toplevel,import-error

    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    lab.compare_guided(llm)
    if llm is not None:
        labkit.report()
