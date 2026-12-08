"""
Chapter 7.6 Lab: MIG Partition Planner (reference solution)

Plan MIG partitions for the fictional Commonwealth Agent Hub: validate a layout,
place profiles on one GPU, and pack a fleet onto A100 80GB GPUs with one spare.
Read lab.md first. Nothing here creates, changes or reads a real GPU.

The shared helpers are in mig_provided.py. Run `python3 solution.py` to walk
through the We Do steps, and see compare() for the decision report.
"""

# pylint: disable=dangerous-default-value,fixme,duplicate-code,too-many-locals
from __future__ import annotations

import sys
from collections import Counter
from itertools import combinations
from typing import Optional, Sequence

import mig_provided as mig
from fleet_data import Workload
from mig_provided import (
    MAX_COMPUTE,
    MEM_SLICES,
    PROFILES,
    FleetPlan,
    Layout,
    Profile,
    Table,
    advertise,
    ask_model_layout,
    capacity,
    load_profiles,
    naive_first_fit,
    pick_profile,
    show_gpu,
    show_isolation,
    show_profiles,
    weights_gib,
)

__all__ = [
    "MAX_COMPUTE",
    "MEM_SLICES",
    "PROFILES",
    "FleetPlan",
    "Profile",
    "advertise",
    "ask_model_layout",
    "capacity",
    "check_plan",
    "compare",
    "judge_proposal",
    "load_profiles",
    "main",
    "min_gpus",
    "naive_first_fit",
    "pick_profile",
    "place",
    "plan_fleet",
    "show_gpu",
    "show_isolation",
    "show_profiles",
    "validate_layout",
    "weights_gib",
]


# ---------------------------------------------------------------------------
# TODO 1
# ---------------------------------------------------------------------------
def validate_layout(layout: Layout, table: Table = PROFILES) -> list[str]:
    """Every rule the layout breaks, in lab.md's order and wording; [] if valid."""
    errors: list[str] = []
    placed: list[tuple[str, int, set[int]]] = []
    for name, start in layout:
        if name not in table:
            errors.append(f"unknown profile '{name}'")
            continue
        prof = table[name]
        if start not in prof.starts:
            errors.append(
                f"{name} cannot start at slice {start}; "
                f"allowed starts {list(prof.starts)}"
            )
            continue
        placed.append((name, start, set(range(start, start + prof.mem_slices))))
    for (name_a, start_a, a), (name_b, start_b, b) in combinations(placed, 2):
        shared = sorted(a & b)
        if shared:
            errors.append(
                f"{name_a}@{start_a} overlaps {name_b}@{start_b} "
                f"on memory slices {shared}"
            )
    known = [name for name, _ in layout if name in table]
    compute = sum(table[name].compute for name in known)
    if compute > MAX_COMPUTE:
        errors.append(f"compute slices {compute} > {MAX_COMPUTE}")
    for name, count in Counter(known).items():  # keeps first-appearance order
        if count > table[name].max_count:
            errors.append(f"{name} count {count} > max {table[name].max_count}")
    return errors


# ---------------------------------------------------------------------------
# TODO 2
# ---------------------------------------------------------------------------
def place(requests: Sequence[str], table: Table = PROFILES) -> Optional[Layout]:
    """A layout for these profiles on one empty GPU, or None if none exists."""
    for name in requests:
        if name not in table:
            raise ValueError(f"unknown profile '{name}'")
    order = sorted(requests, key=lambda p: (-table[p].mem_slices, -table[p].compute, p))
    # Impossible totals need no search, and this caps the search depth at 7.
    if (
        sum(table[p].compute for p in order) > MAX_COMPUTE
        or sum(table[p].mem_slices for p in order) > MEM_SLICES
        or any(n > table[p].max_count for p, n in Counter(order).items())
    ):
        return None
    layout: Layout = []

    def search(index: int, used: set[int]) -> bool:
        if index == len(order):
            return True
        name = order[index]
        prof = table[name]
        # Two copies of a profile are interchangeable: take increasing starts.
        floor = layout[-1][1] if index and order[index - 1] == name else -1
        for start in prof.starts:
            slices = set(range(start, start + prof.mem_slices))
            if start <= floor or slices & used:
                continue
            layout.append((name, start))
            if search(index + 1, used | slices):
                return True
            layout.pop()
        return False

    if not search(0, set()):
        return None
    return sorted(layout, key=lambda item: (item[1], item[0]))


# ---------------------------------------------------------------------------
# TODO 3
# ---------------------------------------------------------------------------
def plan_fleet(
    workloads: Sequence[Workload],
    n_gpus: int,
    table: Table = PROFILES,
    reserve: int = 1,
) -> FleetPlan:
    """Pack the isolated workloads first-fit decreasing, keeping `reserve` GPUs."""
    if n_gpus < 1 or reserve < 0:
        raise ValueError("need n_gpus >= 1 and reserve >= 0")
    timesliced = [w.id for w in workloads if w.isolation == "none"]
    unplaced: dict[str, str] = {}
    sized: list[tuple[str, str]] = []
    for w in workloads:
        if w.isolation == "none":
            continue
        name = pick_profile(w, table)
        if name is None:
            unplaced[w.id] = "no profile fits"
        else:
            sized.append((name, w.id))
    sized.sort(
        key=lambda item: (-table[item[0]].mem_slices, -table[item[0]].compute, item[1])
    )
    assigned: list[list[tuple[str, str]]] = [[] for _ in range(n_gpus)]
    for name, wid in sized:
        for gpu in range(n_gpus - reserve):
            if place([p for p, _ in assigned[gpu]] + [name], table) is not None:
                assigned[gpu].append((name, wid))
                break
        else:
            unplaced[wid] = "no capacity"
    gpus = []
    for members in assigned:
        waiting: dict[str, list[str]] = {}
        for name, wid in members:
            waiting.setdefault(name, []).append(wid)
        layout = place([name for name, _ in members], table) or []
        gpus.append([(name, start, waiting[name].pop(0)) for name, start in layout])
    used = sum(table[name].compute for rows in gpus for name, _, _ in rows)
    utilization = round(used / (MAX_COMPUTE * n_gpus), 3)
    return FleetPlan(gpus, unplaced, timesliced, utilization)


# ---------------------------------------------------------------------------
# Provided: the helpers that use your TODOs (do not edit)
# ---------------------------------------------------------------------------
def min_gpus(
    workloads: Sequence[Workload], reserve: int = 1, limit: int = 40
) -> Optional[int]:
    """Smallest GPU count that leaves nothing "no capacity", or None."""
    return mig.min_gpus(plan_fleet, workloads, reserve, limit)


def check_plan(
    plan: FleetPlan,
    workloads: Sequence[Workload],
    table: Table = PROFILES,
    reserve: int = 1,
) -> list[str]:
    """Every rule a finished plan breaks (geometry is judged by validate_layout)."""
    return mig.check_plan(validate_layout, plan, workloads, table, reserve)


def judge_proposal(
    requests: Sequence[str], layout: Layout, table: Table = PROFILES
) -> list[str]:
    """Judge a proposed layout: validate_layout, plus "are these what was asked?"."""
    return mig.judge_proposal(validate_layout, requests, layout, table)


def compare() -> None:
    """Print the decision report."""
    mig.compare(sys.modules[__name__])


def main() -> None:
    """Walk through We Do and list the TODOs. Never calls a model."""
    mig.main(sys.modules[__name__])


if __name__ == "__main__":
    main()
