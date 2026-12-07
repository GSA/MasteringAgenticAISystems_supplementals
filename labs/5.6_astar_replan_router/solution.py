"""
Chapter 5.6 Lab: A* routing and replanning (reference solution).

The Riverbend dispatch copilot must find the fastest route for a field
technician, decide whether a model's travel-time guesses can be trusted, and
decide which radio news is worth replanning for.

Run `python3 solution.py` for the walkthrough, or call `report()` for the
analyst tables. The map is in town.py; types, parser and printing are in
dispatch_tools.py.
"""

from __future__ import annotations

# pylint: disable=unused-import  # some names are re-exported to the notebook
import copy
import heapq
import itertools
import math
import sys
from dataclasses import replace
from functools import partial
from typing import Dict, List, Optional, Sequence, Set, Tuple

import dispatch_tools as tools
from dispatch_tools import (  # noqa: F401  (also re-exported to the notebook)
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
from town import (  # noqa: F401  (also re-exported to the notebook)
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
    """A* with f = g + w * h, reopening a closed node when a cheaper way appears."""
    if w < 1:
        raise ValueError("w must be at least 1")
    if start not in graph or goal not in graph:
        raise ValueError(f"unknown node: {start!r} or {goal!r}")
    seq = itertools.count()
    best: Dict[str, float] = {start: 0}
    parent: Dict[str, Optional[str]] = {start: None}
    heap = [(w * h(start), h(start), next(seq), 0.0, start)]
    done: Set[str] = set()
    order: List[str] = []
    reopened = 0
    while heap:
        *_, g, node = heapq.heappop(heap)
        if g > best[node]:
            continue
        if node == goal:
            path = path_to(parent, node)
            return SearchResult(path, g, len(order), reopened, order)
        reopened += node in done
        done.add(node)
        order.append(node)
        for neighbor, minutes in graph[node].items():
            new_g = g + minutes
            if new_g < best.get(neighbor, math.inf):
                best[neighbor] = new_g
                parent[neighbor] = node
                estimate = h(neighbor)
                entry = (new_g + w * estimate, estimate, next(seq), new_g, neighbor)
                heapq.heappush(heap, entry)
    return SearchResult(None, math.inf, len(order), reopened, order)


# --- TODO 2: audit a heuristic, then decide whether to use it --------------


def audit_heuristic(
    h: Heuristic, graph: Graph, goal: str, sample: Optional[Sequence[str]] = None
) -> HeuristicAudit:
    """Compare h with the exact cost to `goal`, and check every edge."""
    exact = dijkstra(graph, goal)
    nodes = [n for n in (graph if sample is None else sample) if n in exact]
    over = sorted((n, h(n), exact[n]) for n in nodes if h(n) > exact[n] + 1e-9)
    bad = sorted(
        (u, v)
        for u in graph
        for v, minutes in graph[u].items()
        if h(u) > minutes + h(v) + 1e-9
    )
    ratio = max((h(n) / exact[n] for n in nodes if exact[n] > 0), default=0.0)
    return HeuristicAudit(over, bad, not over, not bad, ratio)


def choose_heuristic(
    candidate: Heuristic, fallback: Heuristic, audit: HeuristicAudit
) -> Heuristic:
    """Trust the candidate only if its audit found no overestimate."""
    return candidate if audit.admissible_on_sample else fallback


# --- TODO 3: is this news worth replanning for? ----------------------------


def check_trigger(
    event: Event,
    remaining: Sequence[str],
    belief: Graph,
    goal: str,
    tolerance: float = 0.25,
) -> Optional[str]:
    """The reason to replan, or None. Call before the event is applied."""
    if event.kind == "goal":
        return "goal_changed" if event.new_goal != goal else None
    if event.kind not in ("close", "cost") or event.edge is None:
        raise ValueError(f"unknown or incomplete event: {event}")
    a, b = event.edge
    planned = set(zip(remaining, remaining[1:]))
    if (a, b) not in planned and (b, a) not in planned:
        return None
    if event.kind == "close":
        return "plan_blocked"
    if event.new_cost is None:
        raise ValueError(f"cost event without new_cost: {event}")
    old = belief[a].get(b)
    if old is None:  # the map already shows this block closed
        return None
    return "cost_change" if abs(event.new_cost - old) > tolerance * old else None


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
    """Drive from start to goal while the radio changes the town."""
    if policy not in POLICIES or strategy not in STRATEGIES:
        raise ValueError(f"unknown policy or strategy: {policy!r}, {strategy!r}")
    world, belief = copy.deepcopy(world), copy.deepcopy(belief)
    h = manhattan_minutes(goal, per_block)
    first = astar(belief, start, goal, h)
    log = TripLog("", [start], 0.0, 0, first.expanded, [], 0, [])
    if first.path is None:
        return replace(log, status="no_route")
    remaining = first.path  # always starts at the current intersection
    heard: Set[int] = set()
    while log.route[-1] != goal:
        # 1. limit
        if log.steps == max_steps:
            return replace(log, status="max_steps")
        # 2. news
        reason: Optional[str] = None
        bad_edge: Optional[Edge] = None
        for number, event in enumerate(events):
            if number in heard or event.at_step > log.steps:
                continue
            heard.add(number)
            why = check_trigger(event, remaining, belief, goal, tolerance)
            apply_event(belief, event)
            apply_event(world, event)
            if event.kind == "goal" and event.new_goal is not None:
                goal = event.new_goal
                h = manhattan_minutes(goal, per_block)
            log.news.append((log.steps, event.note, why or "ignored"))
            if policy == "triggered" and why and reason is None:
                reason, bad_edge = why, event.edge
        # 3. policy
        if policy == "every_step" and log.steps > 0:
            reason = "every_step"
        while True:  # each failed move removes a road, so this ends
            pos = log.route[-1]
            # 4. replan
            if reason:
                if strategy == "repair" and reason in REPAIRABLE:
                    path, expanded = repair_plan(
                        belief, pos, remaining, goal, bad_edge, per_block
                    )
                else:
                    found = astar(belief, pos, goal, h)
                    path, expanded = found.path, found.expanded
                log.expansions += expanded
                log.replans.append(Replan(log.steps, pos, reason, expanded))
                if path is None:
                    return replace(log, status="no_route")
                remaining = path
            # 5. move
            if len(remaining) < 2:
                if pos != goal:
                    return replace(log, status="wrong_goal")
                break
            ahead = remaining[1]
            if ahead in world[pos]:
                log.minutes += world[pos][ahead]
                log.route.append(ahead)
                log.steps += 1
                remaining = remaining[1:]
                break
            log.failures += 1
            belief[pos].pop(ahead, None)
            belief[ahead].pop(pos, None)
            if policy == "never":
                return replace(log, status="stuck")
            reason, bad_edge = "action_failed", (pos, ahead)
    return replace(log, status="arrived")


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
