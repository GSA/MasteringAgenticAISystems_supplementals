"""
Chapter 7.6 Lab: MIG Partition Planner (starter)

Plan MIG partitions for the fictional Commonwealth Agent Hub: validate a layout,
place profiles on one GPU, and pack a fleet onto A100 80GB GPUs with one spare.
Read lab.md first. Nothing here creates, changes or reads a real GPU.

Your job: implement the three functions marked TODO below. Do not change their
names or signatures, because test_lab.py calls them directly. The shared helpers
are in mig_provided.py.

Run `python3 starter.py` at any point. It walks through the We Do steps and then
lists which TODOs are finished.
"""

# pylint: disable=dangerous-default-value,fixme,duplicate-code,too-many-locals
from __future__ import annotations

import sys

# Counter and combinations are not used yet: both are useful in TODO 1.
from collections import Counter  # noqa: F401  # pylint: disable=unused-import
from itertools import combinations  # noqa: F401  # pylint: disable=unused-import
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
    """Every rule the layout breaks, in lab.md's order and wording; [] if valid.

    layout is a list of (profile name, start memory slice). See lab.md, You Do,
    TODO 1 for the four passes and the exact messages.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2
# ---------------------------------------------------------------------------
def place(requests: Sequence[str], table: Table = PROFILES) -> Optional[Layout]:
    """A layout for these profiles on one empty GPU, or None if none exists.

    Raise ValueError for an unknown name; return [] for no requests. See lab.md,
    You Do, TODO 2 for the search order.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3
# ---------------------------------------------------------------------------
def plan_fleet(
    workloads: Sequence[Workload],
    n_gpus: int,
    table: Table = PROFILES,
    reserve: int = 1,
) -> FleetPlan:
    """Pack the isolated workloads first-fit decreasing, keeping `reserve` GPUs.

    See lab.md, You Do, TODO 3. pick_profile(w, table) right-sizes one workload,
    and your place() tells you whether one more instance still fits on a GPU.
    """
    raise NotImplementedError("TODO 3")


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
