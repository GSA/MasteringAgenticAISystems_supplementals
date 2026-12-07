"""
Chapter 5.6 Lab: the synthetic town of Riverbend (provided; you do not edit it).

A graph is dict[node, dict[neighbor, minutes]]. Roads are two-way, and both
directions are stored. Everything here is made up and deterministic: the same
map, the same radio news and the same dict order on every run.

The dispatcher plans on a *belief* map (TOWN). The *world* (WORLD) is what the
technician actually drives on, and it differs by one locked service gate.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Graph = Dict[str, Dict[str, float]]
Heuristic = Callable[[str], float]
Edge = Tuple[str, str]

COLUMNS = "ABCDEFGH"  # west to east
ROW_COUNT = 6  # row 1 is the south edge, row 6 the north edge
HARBOR_ROW = 3  # Harbor Ave: 1 minute per block
MILL_COLUMN = "F"  # Mill Rd: 1 minute per block
BRIDGE_ROWS = (1, 3)  # the river between C and D can be crossed only here
LOCKED_GATE: Edge = ("E4", "F4")  # Kiln St service gate: locked, nobody knows
START = "A1"  # the depot
GOAL = "H6"  # the pump station


def coords(node: str) -> Tuple[int, int]:
    """(x, y) of an intersection name such as 'C4'."""
    return COLUMNS.index(node[0]), int(node[1:]) - 1


def _name(x: int, y: int) -> str:
    return f"{COLUMNS[x]}{y + 1}"


def _add_road(graph: Graph, a: str, b: str, minutes: float) -> None:
    graph[a][b] = minutes
    graph[b][a] = minutes


def build_town() -> Graph:
    """The dispatcher's map: 48 intersections and 78 two-way blocks."""
    graph: Graph = {
        _name(x, y): {} for y in range(ROW_COUNT) for x in range(len(COLUMNS))
    }
    for y in range(ROW_COUNT):
        for x, column in enumerate(COLUMNS):
            river = column == "C" and (y + 1) not in BRIDGE_ROWS
            if x + 1 < len(COLUMNS) and not river:
                minutes = 1 if y + 1 == HARBOR_ROW else 2
                _add_road(graph, _name(x, y), _name(x + 1, y), minutes)
            if y + 1 < ROW_COUNT:
                minutes = 1 if column == MILL_COLUMN else 2
                _add_road(graph, _name(x, y), _name(x, y + 1), minutes)
    return graph


def build_world() -> Graph:
    """What is really drivable: the town minus the locked gate."""
    graph = build_town()
    a, b = LOCKED_GATE
    del graph[a][b]
    del graph[b][a]
    return graph


TOWN: Graph = build_town()
WORLD: Graph = build_world()


def _grid_from_ascii(rows: Sequence[str]) -> Graph:
    """A unit-cost 4-connected grid; '#' marks a wall."""
    graph: Graph = {
        f"r{r}c{c}": {}
        for r, row in enumerate(rows)
        for c, cell in enumerate(row)
        if cell != "#"
    }
    for node in graph:
        r, c = int(node[1]), int(node[3])
        for other in (f"r{r}c{c + 1}", f"r{r + 1}c{c}"):
            if other in graph:
                _add_road(graph, node, other, 1)
    return graph


# The chapter's 4x4 worked example: start r0c0, goal r3c3.
CHAPTER_GRID: Graph = _grid_from_ascii(("S...", "#.#.", "....", ".#.G"))

# A tiny map whose heuristic is admissible but not consistent, so A* must
# reopen a node it has already expanded to stay optimal.
REOPEN_GRAPH: Graph = {
    "S": {"A": 1, "B": 1},
    "A": {"S": 1, "C": 1},
    "B": {"S": 1, "C": 3},
    "C": {"A": 1, "B": 3, "G": 3},
    "G": {"C": 3},
}
REOPEN_H: Dict[str, float] = {"S": 0, "A": 4, "B": 0, "C": 0, "G": 0}


@dataclass(frozen=True)
class Event:
    """One radio report. `at_step` is the number of moves completed so far."""

    at_step: int
    kind: str  # "close", "cost" or "goal"
    edge: Optional[Edge] = None
    new_cost: Optional[float] = None
    new_goal: Optional[str] = None
    note: str = ""


EVENTS: Tuple[Event, ...] = (
    Event(1, "close", ("A5", "A6"), note="Tree down on Elm Ln"),
    Event(3, "close", ("D3", "E3"), note="Water-main break, Harbor Ave closed"),
    Event(4, "cost", ("D3", "D4"), new_cost=2.4, note="Slow school bus (+20%)"),
    Event(9, "cost", ("G6", "H6"), new_cost=6, note="Road crew flagging near station"),
)


def apply_event(graph: Graph, event: Event) -> None:
    """Update one map in place with a radio report.

    A closure removes both directions (a block that is already gone is fine). A
    cost report changes a block only if it is still there. A goal change does
    not touch the map.
    """
    if event.kind == "goal" and event.new_goal is not None:
        return
    if event.kind not in ("close", "cost") or event.edge is None:
        raise ValueError(f"bad event: {event}")
    a, b = event.edge
    if event.kind == "close":
        graph[a].pop(b, None)
        graph[b].pop(a, None)
    elif b in graph[a]:
        if event.new_cost is None:
            raise ValueError(f"cost event without new_cost: {event}")
        graph[a][b] = event.new_cost
        graph[b][a] = event.new_cost


def manhattan_minutes(goal: str, per_block: float = 1) -> Heuristic:
    """h(node) = per_block x (blocks east-west plus blocks north-south to goal).

    per_block=1 is the "fast lane" bound; per_block=2 is the "rule of thumb".
    """
    goal_x, goal_y = coords(goal)

    def h(node: str) -> float:
        x, y = coords(node)
        return per_block * (abs(x - goal_x) + abs(y - goal_y))

    return h


def chapter_manhattan(goal: str) -> Heuristic:
    """Manhattan distance on CHAPTER_GRID names ('r{row}c{col}')."""
    goal_row, goal_col = int(goal[1]), int(goal[3])

    def h(node: str) -> float:
        return abs(int(node[1]) - goal_row) + abs(int(node[3]) - goal_col)

    return h


def dijkstra(graph: Graph, source: str) -> Dict[str, float]:
    """Exact cost from `source` to every node it can reach.

    Roads are two-way, so dijkstra(graph, goal)[n] is h*(n): the true cost from
    n to the goal. Unreachable nodes are absent.
    """
    best: Dict[str, float] = {source: 0}
    heap: List[Tuple[float, str]] = [(0, source)]
    while heap:
        cost, node = heapq.heappop(heap)
        if cost > best[node]:
            continue
        for neighbor, minutes in graph[node].items():
            if cost + minutes < best.get(neighbor, math.inf):
                best[neighbor] = cost + minutes
                heapq.heappush(heap, (cost + minutes, neighbor))
    return best


def _across(graph: Graph, a: str, b: str) -> str:
    """The two-character map symbol for an east-west block."""
    if b not in graph[a]:
        river = a[0] == "C" and int(a[1:]) not in BRIDGE_ROWS
        return "~~" if river else "XX"
    minutes = graph[a][b]
    if minutes in (1, 2):
        return "==" if minutes == 1 else "--"
    return f"{minutes:g}".ljust(2)[:2]


def _down(graph: Graph, upper: str, lower: str) -> str:
    """The one-character map symbol for a north-south block."""
    if lower not in graph[upper]:
        return "x"
    minutes = graph[upper][lower]
    if minutes in (1, 2):
        return "!" if minutes == 1 else "|"
    return "*"


def show_town(graph: Optional[Graph] = None) -> None:
    """Print a map (the dispatcher's, unless another graph is given)."""
    graph = TOWN if graph is None else graph
    print("Riverbend street map, north is up. Depot: A1. Pump station: H6.\n")
    for y in range(ROW_COUNT - 1, -1, -1):
        line = _name(0, y)
        for x in range(1, len(COLUMNS)):
            line += f" {_across(graph, _name(x - 1, y), _name(x, y))} {_name(x, y)}"
        print("  " + line)
        if y:
            marks = [
                _down(graph, _name(x, y), _name(x, y - 1)) for x in range(len(COLUMNS))
            ]
            print("  " + "".join(f"{mark:<6}" for mark in marks).rstrip())
    print(
        "\nLegend (minutes per block):\n"
        "  ==  Harbor Ave, row 3: 1     !  Mill Rd, column F: 1\n"
        "  --  or  |  local street: 2\n"
        "  ~~  river, no road (you can cross only on rows 1 and 3)\n"
        "  XX  or  x  closed block (a number or * marks a changed time)"
    )


def show_events(events: Sequence[Event] = EVENTS) -> None:
    """Print the radio news in the order it arrives."""
    print("\nRadio news (heard after the technician has made that many moves):")
    for event in events:
        if event.kind == "goal":
            what = f"new destination {event.new_goal}"
        else:
            a, b = event.edge or ("?", "?")
            what = f"{a}-{b} " + (
                "closed" if event.kind == "close" else f"takes {event.new_cost:g} min"
            )
        print(f"  after move {event.at_step}: {what}. {event.note}")
    a, b = LOCKED_GATE
    print(f"Nothing on the radio: the Kiln St service gate ({a}-{b}) is locked.")
    print("The dispatcher's map does not know that. The world does.")
