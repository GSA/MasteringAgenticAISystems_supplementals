"""
Chapter 7.6 Lab: provided code (read it, do not edit it).

Everything here is shared by starter.py and solution.py: the profile-table parser,
the helpers used in "We Do", the checkers, the optional model call, and the printed
reports. Nothing here runs nvidia-smi or touches a GPU; the two listings in data/
are illustrative text files.

Functions that need one of your TODOs take it as an argument, so the same code
checks your work and the reference solution.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from fleet_data import (
    BYTES,
    CHAPTER_TIER_CONFIG,
    FIFTY,
    FLEET,
    FULL_CLUSTER,
    TIERS,
    Workload,
)

MEM_SLICES = 8  # memory slices on an A100 or H100
MAX_COMPUTE = 7  # compute (SM) slices
HERE = Path(__file__).resolve().parent
LGIP = HERE / "data" / "a100_80gb_lgip.txt"
LGIPP = HERE / "data" / "a100_80gb_lgipp.txt"

_PROFILE_LINE = re.compile(
    r"^\|\s+(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)/(\d+)\s+([\d.]+)\s+(\w+)\s+(\d+)"
)
_PLACEMENT_LINE = re.compile(
    r"Profile ID\s+(\d+)\s+Placements?\s*:\s*\{([\d,]+)\}:(\d+)"
)


@dataclass(frozen=True)
class Profile:
    """One GPU-instance profile, as the GPU lists it."""

    name: str
    id: int
    mem_slices: int  # consecutive memory slices it occupies
    compute: int  # compute slices it uses
    max_count: int  # most instances of this profile on one GPU
    starts: tuple[int, ...]  # memory slices where it may begin
    mem_gib: float  # usable memory


@dataclass
class FleetPlan:
    """What plan_fleet returns."""

    gpus: list[list[tuple[str, int, str]]]  # per GPU: (profile, start, workload id)
    unplaced: dict[str, str]  # workload id -> reason
    timesliced: list[str]  # workload ids for the time-sliced pool
    utilization: float  # compute slices allocated / compute slices bought


Table = dict[str, Profile]
Layout = list[tuple[str, int]]


# ---------------------------------------------------------------------------
# We Do 1: the profile table comes from the GPU's own listing
# ---------------------------------------------------------------------------


def load_profiles(lgip: Any = LGIP, lgipp: Any = LGIPP) -> Table:
    """Parse the -lgip and -lgipp listings and join them on profile ID."""
    placements: dict[int, tuple[tuple[int, ...], int]] = {}
    for line in Path(lgipp).read_text(encoding="utf-8").splitlines():
        found = _PLACEMENT_LINE.search(line)
        if found:
            starts = tuple(sorted(int(x) for x in found[2].split(",")))
            placements[int(found[1])] = (starts, int(found[3]))
    table: Table = {}
    for line in Path(lgip).read_text(encoding="utf-8").splitlines():
        found = _PROFILE_LINE.match(line)
        if not found:
            continue
        name, profile_id = found[2], int(found[3])
        compute = re.match(r"(\d+)g\.", name)
        if compute is None:
            raise ValueError(f"cannot read the compute slices of profile {name}")
        if profile_id not in placements:
            raise ValueError(f"profile {name} (ID {profile_id}) has no placements")
        starts, size = placements[profile_id]
        if starts[-1] + size > MEM_SLICES:
            raise ValueError(f"profile {name} runs past memory slice {MEM_SLICES - 1}")
        table[name] = Profile(
            name=name,
            id=profile_id,
            mem_slices=size,
            compute=int(compute[1]),
            max_count=int(found[5]),
            starts=starts,
            mem_gib=float(found[6]),
        )
    if not table:
        raise ValueError("no GPU instance profiles found in the -lgip listing")
    return table


PROFILES = load_profiles()


def show_profiles(table: Optional[Table] = None) -> None:
    """Print the parsed profile table."""
    table = PROFILES if table is None else table
    print("A100 80GB GPU instance profiles (illustrative listing)")
    print(
        f"{'Profile':<12}{'ID':>3}{'Mem':>5}{'Compute':>9}{'Max':>5}"
        f"{'Usable GiB':>12}  Allowed starts"
    )
    for p in table.values():
        starts = ", ".join(str(s) for s in p.starts)
        print(
            f"{p.name:<12}{p.id:>3}{p.mem_slices:>5}{p.compute:>9}{p.max_count:>5}"
            f"{p.mem_gib:>12.2f}  {starts}"
        )


# ---------------------------------------------------------------------------
# We Do 2: right-sizing
# ---------------------------------------------------------------------------


def weights_gib(params_b: float, precision: str) -> float:
    """Memory for the model weights alone, in GiB."""
    if precision not in BYTES:
        raise ValueError(f"unknown precision '{precision}'")
    return round(params_b * BYTES[precision] * 1e9 / 2**30, 2)


def pick_profile(w: Workload, table: Optional[Table] = None) -> Optional[str]:
    """The smallest profile with enough memory and compute, or None."""
    table = PROFILES if table is None else table
    fits = [
        p
        for p in table.values()
        if p.name.endswith("+me") == w.needs_media
        and p.mem_gib >= w.need_gib
        and p.compute >= w.min_compute
    ]
    if not fits:
        return None
    return min(fits, key=lambda p: (p.mem_slices, p.compute, p.name)).name


# ---------------------------------------------------------------------------
# We Do 3: first-fit, and a picture of one GPU
# ---------------------------------------------------------------------------


def naive_first_fit(
    requests: Sequence[str], table: Optional[Table] = None
) -> tuple[Optional[Layout], Optional[str]]:
    """Place in request order at the lowest free start, never moving anything.

    Returns (layout, None), or (None, the profile that could not be placed).
    """
    table = PROFILES if table is None else table
    layout: Layout = []
    used: set[int] = set()
    compute = 0
    for name in requests:
        if name not in table:
            raise ValueError(f"unknown profile '{name}'")
        prof = table[name]
        free = [s for s in prof.starts if not used & set(range(s, s + prof.mem_slices))]
        count = sum(1 for placed, _ in layout if placed == name)
        if not free or count >= prof.max_count or compute + prof.compute > MAX_COMPUTE:
            return None, name
        layout.append((name, free[0]))
        used.update(range(free[0], free[0] + prof.mem_slices))
        compute += prof.compute
    return layout, None


def gpu_strip(layout: Sequence[tuple], table: Optional[Table] = None) -> str:
    """Eight characters for the memory slices: a letter per instance, . if free.

    A ! marks a slice that two instances claim. This is a picture, not a check.
    """
    table = PROFILES if table is None else table
    strip = ["."] * MEM_SLICES
    for index, item in enumerate(layout):
        name, start = item[0], item[1]
        if name not in table:
            continue
        for k in range(start, start + table[name].mem_slices):
            if 0 <= k < MEM_SLICES:
                letter = string.ascii_uppercase[index % 26]
                strip[k] = letter if strip[k] == "." else "!"
    return "".join(strip)


def show_gpu(layout: Sequence[tuple], table: Optional[Table] = None) -> None:
    """Print one line per instance, then the memory-slice strip."""
    table = PROFILES if table is None else table
    for index, item in enumerate(layout):
        name, start = item[0], item[1]
        letter = string.ascii_uppercase[index % 26]
        if name not in table:
            print(f"  {letter}  {name:<11} unknown profile, not drawn")
            continue
        prof = table[name]
        note = "" if start in prof.starts else "  <- start not allowed"
        print(
            f"  {letter}  {name:<11} memory slices {start}-"
            f"{start + prof.mem_slices - 1}, compute {prof.compute}{note}"
        )
    print(f"  slices 0-7: [{gpu_strip(layout, table)}]")


# ---------------------------------------------------------------------------
# We Do 4: isolation and Kubernetes
# ---------------------------------------------------------------------------

ISOLATION_ROWS = [
    ("Memory isolation", "dedicated slices", "shared pool"),
    ("Fault isolation", "per GPU instance", "none"),
    ("SMs, L2 cache, memory paths", "dedicated", "shared"),
    ("Borrow a neighbor's idle memory", "no", "yes"),
    (
        "Changing the split",
        "stop the tenants on the instances removed",
        "edit config, restart device plugin",
    ),
    (
        "Kubernetes resource",
        "nvidia.com/gpu (single) or nvidia.com/mig-<profile> (mixed)",
        "nvidia.com/gpu or nvidia.com/gpu.shared",
    ),
]


def show_isolation() -> None:
    """Print MIG against time-slicing."""
    for topic, mig, sliced in ISOLATION_ROWS:
        print(f"{topic}\n    MIG:          {mig}\n    Time-slicing: {sliced}")
    print("Source: chapter 7.6; NVIDIA MIG User Guide and GPU Operator docs.")


def advertise(node: Sequence[Optional[list]], strategy: str) -> dict[str, int]:
    """The resources one Kubernetes node advertises under a MIG strategy.

    node has one entry per GPU: None (MIG mode disabled) or the list of profile
    names created on that GPU. This does not check that a geometry is possible.
    """
    if strategy not in ("none", "single", "mixed"):
        raise ValueError(f"unknown MIG strategy '{strategy}'")
    devices = [name for gpu in node if gpu is not None for name in gpu]
    unknown = sorted(set(devices) - set(PROFILES))
    if unknown:
        raise ValueError(f"unknown profile '{unknown[0]}'")
    full_gpus = sum(1 for gpu in node if gpu is None)
    resources: Counter = Counter()
    if strategy == "none":
        if full_gpus != len(node):
            raise ValueError("in this lab, strategy none needs MIG disabled everywhere")
        resources["nvidia.com/gpu"] = len(node)
    elif strategy == "single":
        if full_gpus == len(node):
            resources["nvidia.com/gpu"] = len(node)
        elif full_gpus or not all(node) or len(set(devices)) != 1:
            raise ValueError(
                "single strategy needs every GPU MIG-enabled with one profile"
            )
        else:
            resources["nvidia.com/gpu"] = len(devices)
    else:
        for name in devices:
            resources["nvidia.com/mig-" + name.replace("+", ".")] += 1
        resources["nvidia.com/gpu"] += full_gpus
    return {key: count for key, count in resources.items() if count}


def capacity(config: Sequence[tuple[int, dict[str, int]]]) -> dict[str, int]:
    """Instances per profile for a list of (number of GPUs, instances per GPU)."""
    total: Counter = Counter()
    for gpus, geometry in config:
        for name, count in geometry.items():
            total[name] += gpus * count
    return dict(total)


# ---------------------------------------------------------------------------
# Checkers and sizing (these call your TODOs)
# ---------------------------------------------------------------------------


def min_gpus(
    plan_fleet: Callable[..., FleetPlan],
    workloads: Sequence[Workload],
    reserve: int = 1,
    limit: int = 40,
) -> Optional[int]:
    """Smallest GPU count (up to limit) that leaves nothing "no capacity"."""
    for n_gpus in range(1, limit + 1):
        plan = plan_fleet(workloads, n_gpus, reserve=reserve)
        if "no capacity" not in plan.unplaced.values():
            return n_gpus
    return None


def timeslice_gpus(
    workloads: Sequence[Workload], table: Optional[Table] = None
) -> tuple[int, list[str]]:
    """Whole GPUs for a time-sliced pool, packed by memory.

    Time-sliced jobs share one memory pool, so their needs must add up to no more
    than one GPU. Returns (number of GPUs, ids too big for any GPU).
    """
    table = PROFILES if table is None else table
    whole = max(p.mem_gib for p in table.values())
    free: list[float] = []
    too_big: list[str] = []
    for w in sorted(workloads, key=lambda w: (-w.need_gib, w.id)):
        if w.need_gib > whole:
            too_big.append(w.id)
            continue
        for index, room in enumerate(free):
            if w.need_gib <= room:
                free[index] = room - w.need_gib
                break
        else:
            free.append(whole - w.need_gib)
    return len(free), too_big


def _row_errors(gpu: int, name: str, w: Workload, table: Table) -> list[str]:
    """Why workload w must not sit on profile name."""
    prof = table.get(name)
    if prof is None:
        return []  # validate_layout reports unknown profiles
    where = f"GPU {gpu}: {w.id}"
    errors = []
    if w.isolation == "none":
        errors.append(f"{where} belongs in the time-sliced pool, not on MIG")
    if prof.mem_gib < w.need_gib:
        errors.append(
            f"{where} needs {w.need_gib:.2f} GiB; {name} has {prof.mem_gib:.2f}"
        )
    if prof.compute < w.min_compute:
        errors.append(f"{where} needs {w.min_compute} compute slices; {name} is short")
    if w.needs_media and not name.endswith("+me"):
        errors.append(f"{where} needs a media engine; {name} is not a +me profile")
    return errors


def check_plan(
    validate_layout: Callable[..., list[str]],
    plan: FleetPlan,
    workloads: Sequence[Workload],
    table: Optional[Table] = None,
    reserve: int = 1,
) -> list[str]:
    """Every rule a finished plan breaks; [] means no rule is broken.

    A plan can break no rule and still leave workloads unplaced.
    """
    table = PROFILES if table is None else table
    by_id = {w.id: w for w in workloads}
    errors = [] if len(by_id) == len(workloads) else ["duplicate workload ids"]
    seen = Counter(wid for rows in plan.gpus for _, _, wid in rows)
    seen.update(list(plan.unplaced) + plan.timesliced)
    errors += [
        f"{wid} appears {seen[wid]} times; expected once"
        for wid in by_id
        if seen[wid] != 1
    ]
    errors += [f"unknown workload {wid}" for wid in seen if wid not in by_id]
    for gpu, rows in enumerate(plan.gpus):
        layout = [(name, start) for name, start, _ in rows]
        errors += [f"GPU {gpu}: {msg}" for msg in validate_layout(layout, table)]
        for name, _, wid in rows:
            if wid in by_id:
                errors += _row_errors(gpu, name, by_id[wid], table)
    pool = [by_id[wid] for wid in plan.timesliced if wid in by_id]
    errors += [
        f"{w.id} needs hardware isolation but is time-sliced"
        for w in pool
        if w.isolation != "none"
    ]
    errors += [
        f"{wid} is too big for one time-sliced GPU"
        for wid in timeslice_gpus(pool, table)[1]
    ]
    empty = sum(1 for rows in plan.gpus if not rows)
    if empty < reserve:
        errors.append(f"{empty} empty GPUs; the reserve is {reserve}")
    return errors


# ---------------------------------------------------------------------------
# Optional: ask a model for a layout, then let your validator judge it
# ---------------------------------------------------------------------------

LAYOUT_SCHEMA = {
    "type": "object",
    "properties": {
        "layout": {
            "type": "array",
            "maxItems": 16,
            "items": {
                "type": "object",
                "properties": {
                    "profile": {"type": "string"},
                    "start": {"type": "integer"},
                },
                "required": ["profile", "start"],
            },
        }
    },
    "required": ["layout"],
}


def layout_prompt(
    requests: Sequence[str], with_table: bool = True, table: Optional[Table] = None
) -> str:
    """The prompt for the optional model cell."""
    table = PROFILES if table is None else table
    lines = [
        "You are planning NVIDIA MIG GPU instances on one A100 80GB GPU, which has",
        f"memory slices numbered 0 to {MEM_SLICES - 1}.",
        f"Create exactly these instances: {', '.join(requests)}.",
        "Give each instance the memory slice where it starts.",
    ]
    if with_table:
        lines.append("Rules from the GPU's own profile listing:")
        for p in table.values():
            starts = ", ".join(str(s) for s in p.starts)
            lines.append(
                f"- {p.name}: covers {p.mem_slices} consecutive memory slices, "
                f"{p.compute} compute slices, allowed starts {starts}, "
                f"at most {p.max_count}"
            )
        lines.append(
            "No two instances may share a memory slice, and compute slices must "
            f"total at most {MAX_COMPUTE}."
        )
    return "\n".join(lines)


def ask_model_layout(
    llm: Any, requests: Sequence[str], with_table: bool = True
) -> Layout:
    """One generate_json request (at most 3 model calls with JSON repairs).

    The result is a proposal. Nothing about it has been checked.
    """
    reply = llm.generate_json(
        layout_prompt(requests, with_table), LAYOUT_SCHEMA, retries=2
    )
    return [(str(i["profile"]), int(i["start"])) for i in reply["layout"]]


def judge_proposal(
    validate_layout: Callable[..., list[str]],
    requests: Sequence[str],
    layout: Layout,
    table: Optional[Table] = None,
) -> list[str]:
    """validate_layout's errors, plus one if the instances are not those asked for."""
    table = PROFILES if table is None else table
    errors = list(validate_layout(layout, table))
    proposed = sorted(name for name, _ in layout)
    if proposed != sorted(requests):
        errors.append(f"proposed {proposed}, but the request was {sorted(requests)}")
    return errors


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _section(title: str, body: Callable[[], None]) -> None:
    print(f"\n== {title} ==")
    try:
        body()
    except NotImplementedError as exc:
        print(f"  {exc}: not finished yet, so there is no result to show.")


def _verdict(impl: Any, plan: FleetPlan, workloads: Sequence[Workload]) -> str:
    problems = impl.check_plan(plan, workloads)
    problems += [f"{wid} unplaced: {why}" for wid, why in plan.unplaced.items()]
    return "PASS" if not problems else "FAIL: " + "; ".join(problems)


def _fleet(impl: Any) -> None:
    n_gpus = impl.min_gpus(FLEET)
    if n_gpus is None:
        print("  FAIL: no GPU count up to 40 holds the fleet")
        return
    plan = impl.plan_fleet(FLEET, n_gpus)
    for gpu, rows in enumerate(plan.gpus):
        text = ", ".join(f"{name}@{start} {wid}" for name, start, wid in rows)
        print(f"  GPU {gpu} [{gpu_strip(rows)}] {text or 'spare, kept empty'}")
    used = sum(PROFILES[name].compute for rows in plan.gpus for name, _, _ in rows)
    print(f"  Time-sliced pool: {', '.join(plan.timesliced)}")
    print(f"  Not placed: {', '.join(plan.unplaced) or 'none'}")
    print(
        f"  Compute slices allocated: {used} of {MAX_COMPUTE * n_gpus} = "
        f"{plan.utilization:.2f} (the spare counts; this is not measured load)"
    )
    print(f"  Plan check: {_verdict(impl, plan, FLEET)}")
    pool = [w for w in FLEET if w.id in plan.timesliced]
    shared, _ = timeslice_gpus(pool)
    isolated = sum(1 for w in FLEET if w.isolation == "hardware")
    print(
        f"  With MIG: {n_gpus} GPUs (1 spare) + {shared} time-sliced = "
        f"{n_gpus + shared}"
    )
    print(
        f"  Dedicated: {isolated} (one GPU per isolated workload, no spare) + "
        f"{shared} time-sliced = {isolated + shared}"
    )
    node = [[name for name, _, _ in rows] for rows in plan.gpus]
    print("  Kubernetes resources under strategy mixed, if these were one node:")
    for key, count in sorted(advertise(node, "mixed").items()):
        print(f"    {key}: {count}")


def _tiers(impl: Any) -> None:
    have = capacity(CHAPTER_TIER_CONFIG)
    want = Counter(str(pick_profile(w)) for w in TIERS)
    gpus = sum(count for count, _ in CHAPTER_TIER_CONFIG)
    for name, needed in want.items():
        print(
            f"  {name}: {gpus} GPUs give {have.get(name, 0)}, demand {needed}, "
            f"short {max(0, needed - have.get(name, 0))}"
        )
    bare = impl.min_gpus(TIERS, reserve=0)
    spare = impl.min_gpus(TIERS)
    asked = sum(PROFILES[str(pick_profile(w))].compute for w in TIERS)
    print(f"  Packer needs {bare} GPUs ({spare} with a spare), not {gpus}.")
    print(
        f"  Lower bound: {asked} compute slices / {MAX_COMPUTE} = "
        f"{ceil(asked / MAX_COMPUTE)} GPUs."
    )


def _full_cluster(impl: Any) -> None:
    plan = impl.plan_fleet(FULL_CLUSTER, 3, reserve=0)
    needed = impl.min_gpus(FULL_CLUSTER, reserve=0)
    asked = sum(PROFILES[str(pick_profile(w))].compute for w in FULL_CLUSTER)
    have = 3 * MAX_COMPUTE
    if asked > have:
        print(
            f"  NO LAYOUT on 3 GPUs; {needed} needed ({asked} compute slices "
            f"asked, 3 GPUs have {have})."
        )
    else:
        print(f"  Unplaced on 3 GPUs: {plan.unplaced}; the packer needs {needed}.")


def _fifty(impl: Any) -> None:
    print(
        f"  50 starter tenants: {impl.min_gpus(FIFTY, reserve=0)} GPUs, no spare "
        f"(the chapter's opening says 7, but 7 x 7 = 49 slots)."
    )


def compare(impl: Any) -> None:
    """The decision report: the fleet plan and the chapter's own numbers."""
    print("All figures use an illustrative GPU listing and fictional workloads.")
    _section("1. The 16-workload fleet", lambda: _fleet(impl))
    _section("2. The chapter's three tiers on 10 GPUs", lambda: _tiers(impl))
    _section("3. A 95%-full cluster asks for one 2g.20gb", lambda: _full_cluster(impl))
    _section("4. The 50-tenant platform", lambda: _fifty(impl))


def main(impl: Any) -> None:
    """Walk through the We Do steps and say which TODOs are finished."""
    print("== We Do 1: the GPU's own rules ==")
    show_profiles()
    print("\n== We Do 2: right-sizing ==")
    print(f"7B weights at int8: {weights_gib(7, 'int8')} GiB")
    for w in FLEET[2:4]:
        print(
            f"{w.id} {w.name}: {w.need_gib} GiB, {w.min_compute} compute "
            f"-> {pick_profile(w)}"
        )
    print("\n== We Do 3: first-fit can strand a GPU ==")
    print(f"first-fit 1g.10gb then 4g.40gb: {naive_first_fit(['1g.10gb', '4g.40gb'])}")
    print("The layout that does fit:")
    show_gpu([("4g.40gb", 0), ("1g.10gb", 4)])
    print("\n== We Do 4: isolation and Kubernetes ==")
    show_isolation()
    node = [["1g.10gb"] * 7] * 8
    print(f"single: {advertise(node, 'single')}")
    print(f"mixed:  {advertise(node, 'mixed')}")
    try:
        advertise([["1g.10gb"] * 7, ["2g.20gb", "2g.20gb", "3g.40gb"]], "single")
    except ValueError as exc:
        print(f"single on two geometries: ValueError: {exc}")
    print("\n== Your TODOs ==")
    probes = (
        ("TODO 1", "validate_layout", lambda: impl.validate_layout([])),
        ("TODO 2", "place", lambda: impl.place([])),
        ("TODO 3", "plan_fleet", lambda: impl.plan_fleet(FLEET, 6)),
    )
    for label, name, probe in probes:
        try:
            probe()
            print(f"{label} {name}: written (python3 test_lab.py checks it)")
        except NotImplementedError:
            print(f"{label} {name}: not finished")
