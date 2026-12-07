"""
Chapter 5.6 Lab: A* routing and replanning (starter).

The Riverbend dispatch copilot must find the fastest route for a field
technician, decide whether a model's travel-time guesses can be trusted, and
decide which radio news is worth replanning for. Read lab.md first.

Your job: implement the five functions marked TODO below. Keep their names and
signatures, because test_lab.py calls them directly. lab.md ("You Do") gives
the exact rules; the docstrings here are the short form.

Run `python3 starter.py` at any point. It shows the town and the baseline, then
lists which TODOs are written. The map is in town.py; types, parser and
printing are in dispatch_tools.py. You do not edit those two files.
"""

from __future__ import annotations

# pylint: disable=unused-import  # some are for your TODOs or the notebook
import copy  # noqa: F401  (for TODO 4)
import heapq
import itertools
import math
import sys
from dataclasses import replace  # noqa: F401  (handy in TODO 4)
from functools import partial
from typing import Dict, List, Optional, Sequence, Set, Tuple  # noqa: F401

import dispatch_tools as tools
from dispatch_tools import (  # noqa: F401  (some are for your TODOs)
    HeuristicAudit,
    Replan,
    SearchResult,
    TripLog,
    build_heuristic_prompt,
    heuristic_preview,
    parse_heuristic_reply,
    path_to,
    request_llm_heuristic,
    table_heuristic,
)
from town import (  # noqa: F401  (some are for your TODOs)
    Edge,
    Event,
    Graph,
    Heuristic,
    apply_event,
    dijkstra,
    manhattan_minutes,
    show_events,
    show_town,
)

POLICIES = ("never", "triggered", "every_step")
STRATEGIES = ("full", "repair")
REPAIRABLE = ("plan_blocked", "cost_change", "action_failed")


# --- Provided: the uninformed baseline (We Do 2) ---------------------------


def uniform_cost_search(graph: Graph, start: str, goal: str) -> SearchResult:
    """Dijkstra: always expand the cheapest node reached so far (A*, h = 0)."""
    seq = itertools.count()  # insertion order breaks ties
    best: Dict[str, float] = {start: 0}  # cheapest known cost g to each node
    parent: Dict[str, Optional[str]] = {start: None}
    heap = [(0.0, next(seq), start)]  # the open list
    order: List[str] = []  # nodes expanded (the closed list, in order)
    while heap:
        g, _, node = heapq.heappop(heap)
        if g > best[node]:
            continue  # stale: a cheaper way here was found after this push
        if node == goal:  # goal test on selection, not on generation
            return SearchResult(path_to(parent, node), g, len(order), 0, order)
        order.append(node)
        for neighbor, minutes in graph[node].items():
            new_g = g + minutes
            if new_g < best.get(neighbor, math.inf):
                best[neighbor] = new_g
                parent[neighbor] = node
                heapq.heappush(heap, (new_g, next(seq), neighbor))
    return SearchResult(None, math.inf, len(order), 0, order)


# --- TODO 1: A* -------------------------------------------------------------


def astar(
    graph: Graph, start: str, goal: str, h: Heuristic, w: float = 1.0
) -> SearchResult:
    """A* with f = g + w * h, reopening a closed node when a cheaper way appears.

    - Heap entry: (g + w*h(n), h(n), insertion number, g, n). Visit neighbors in
      dict order.
    - Skip a stale pop (its g is greater than the best g now known).
    - Popping the goal returns at once and is not counted as an expansion. Every
      other pop is appended to `order`; popping a node that was expanded before
      also counts in `reopened`.
    - Relax a neighbor whenever the new g is strictly lower, even if that
      neighbor was already expanded.
    - start == goal: [start], cost 0, 0 expansions. Unreachable goal: path None,
      cost math.inf.
    - Raise ValueError if w < 1 or start or goal is not in the graph.
    """
    raise NotImplementedError("TODO 1")


# --- TODO 2: audit a heuristic, then decide whether to use it --------------


def audit_heuristic(
    h: Heuristic, graph: Graph, goal: str, sample: Optional[Sequence[str]] = None
) -> HeuristicAudit:
    """Compare h with the exact cost to `goal`, and check every edge.

    h* comes from dijkstra(graph, goal). sample=None means every node; skip
    nodes that cannot reach the goal.
    - overestimates: sorted (node, h, h*) with h > h* + 1e-9.
    - inconsistent_edges: sorted directed (u, v), over all edges of the graph,
      with h(u) > cost(u, v) + h(v) + 1e-9.
    - admissible_on_sample / consistent: True when the matching list is empty.
    - max_ratio: the largest h / h* over sampled nodes with h* > 0, else 0.0.
    """
    raise NotImplementedError("TODO 2a")


def choose_heuristic(
    candidate: Heuristic, fallback: Heuristic, audit: HeuristicAudit
) -> Heuristic:
    """Trust the candidate only if its audit found no overestimate.

    Return `candidate` or `fallback` itself, not a wrapper around it.
    """
    raise NotImplementedError("TODO 2b")


# --- TODO 3: is this news worth replanning for? ----------------------------


def check_trigger(
    event: Event,
    remaining: Sequence[str],
    belief: Graph,
    goal: str,
    tolerance: float = 0.25,
) -> Optional[str]:
    """The reason to replan, or None. Call before the event is applied.

    "On the plan" means the block is two consecutive nodes of `remaining`, in
    either direction. Never change the inputs.
    - "goal" event: "goal_changed" if the new goal differs.
    - "close" on the plan: "plan_blocked".
    - "cost" on the plan with abs(new - old) > tolerance * old (old is the time
      in `belief`): "cost_change". A block `belief` already shows as closed
      gives None.
    - Anything else: None. An unknown kind raises ValueError.
    """
    raise NotImplementedError("TODO 3")


# --- Provided: plan repair -------------------------------------------------


def repair_plan(
    belief: Graph,
    pos: str,
    remaining: List[str],
    goal: str,
    bad_edge: Optional[Edge],
    per_block: float = 1,
) -> Tuple[Optional[List[str]], int]:
    """Detour around one bad block and keep the rest of the old plan.

    Returns (path from pos, nodes expanded). Falls back to a full search when
    the block is not on the plan, no detour exists, or the goal has moved.
    """
    spent = 0
    if bad_edge is not None and remaining[-1] == goal:
        for index, (u, v) in enumerate(zip(remaining, remaining[1:])):
            if {u, v} == set(bad_edge):
                detour = astar(belief, pos, v, manhattan_minutes(v, per_block))
                spent += detour.expanded
                if detour.path is not None:
                    rest = index + 2
                    return detour.path + remaining[rest:], spent
                break
    full = astar(belief, pos, goal, manhattan_minutes(goal, per_block))
    return full.path, spent + full.expanded


# --- TODO 4: plan, execute, monitor, replan ---------------------------------


def drive(
    world: Graph,
    belief: Graph,
    start: str,
    goal: str,
    events: Sequence[Event],
    policy: str = "triggered",
    strategy: str = "full",
    tolerance: float = 0.25,
    per_block: float = 1,
    max_steps: int = 50,
) -> TripLog:
    """Drive from start to goal while the radio changes the town.

    Raise ValueError for a policy not in POLICIES or a strategy not in
    STRATEGIES. Deep-copy both maps. Plan with astar on `belief` and
    manhattan_minutes(goal, per_block). While not at the current goal:
      1. limit: if steps == max_steps, status "max_steps".
      2. news: each not-yet-heard event with at_step <= steps, in list order:
         check_trigger, then apply_event to both maps (a goal event changes the
         goal and h), and log (steps, note, reason or "ignored"). Under
         "triggered", the first reason and its edge start a replan.
      3. policy: "every_step" replans when steps > 0 (reason "every_step").
      4. replan: strategy "repair" uses repair_plan for the reasons in
         REPAIRABLE; everything else is a full astar. Add the expansions, record
         Replan(step, at, reason, expanded), status "no_route" if no path.
      5. move: if the next block is not in `world`, count a failure and delete
         it from `belief`; "never" ends "stuck", otherwise go back to 4 with
         reason "action_failed" and that block. Else drive it, add its minutes
         and a step. A plan that ends short of the goal gives "wrong_goal".
    Success is status "arrived". expansions includes the first plan.
    """
    raise NotImplementedError("TODO 4")


# --- Provided: reports that run your functions (see dispatch_tools.py) ------

compare_heuristics = partial(tools.compare_heuristics, astar)
audit_report = partial(tools.audit_report, audit_heuristic)  # (table=None)
compare_policies = partial(tools.compare_policies, drive)
tolerance_sweep = partial(tools.tolerance_sweep, drive)
report = partial(tools.full_report, astar, audit_heuristic, drive)  # no model


def main() -> None:
    """The command-line walkthrough."""
    tools.walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
