---
title: "Plan MIG Partitions for an Agent Fleet: Validate Geometries, Place Profiles, Pack A100s"
chapter: "7.6"
knowledge_items:
  - "7.6: MIG GPU Instances combine memory slices (8) and compute slices (7) on A100/H100; profiles such as 1g.10gb, 1g.20gb, 2g.20gb, 3g.40gb, 4g.40gb, 7g.80gb have fixed sizes and allowed placements"
  - "7.6: right-sizing a partition from model memory (weights plus KV-cache headroom) and compute need"
  - "7.6: fragmentation from static partitioning; mixed profiles, headroom, and N+1 spare capacity because changing a GPU's instances means stopping the tenants on them first"
  - "7.6: Kubernetes MIG strategies (none, single, mixed) and the resources each advertises"
  - "7.6: MIG hardware isolation versus time-slicing (no memory or fault isolation), and which workloads may share by time-slicing"
prerequisites:
  - "Chapter 7.6 read first; 4.3 (Kubernetes resource requests) helpful, not required"
  - "Comfortable reading Python functions, lists, dicts, and a small table"
  - "A Google account for Colab, or Python 3.10+ locally; no GPU, API key, or NVIDIA software is needed for any graded part"
learning_objectives:
  - "Validate a proposed MIG layout against the GPU's profile table: unknown profile names, illegal start slices, memory-slice overlaps, and compute and instance-count limits"
  - "Place a set of MIG profiles on one GPU with an exact search that does not depend on request order, and show when no layout exists"
  - "Right-size and pack an agent fleet onto the fewest A100-80GB GPUs while keeping one spare GPU for drains, and report utilization and every workload that does not fit"
  - "Route workloads to MIG or a time-sliced pool by isolation need, and state which Kubernetes resources the none, single, and mixed strategies advertise"
estimated_lab_time: "35-45 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 7.6: MIG Partition Planner

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.6_mig_partition_planner/lab.ipynb)

> **Synthetic data only.** Every office, workload, and tenant in this lab is made
> up. Do not paste agency data into the lab, a prompt, or the notebook.

> **Illustrative listings.** The two `nvidia-smi` listings in `data/` are
> illustrative, in the format NVIDIA documents for `nvidia-smi mig` (its printed
> example is an A100 40GB). Profile names, placements, and counts follow NVIDIA's
> MIG User Guide; the memory column is approximate. All workloads are fictional.

## Objectives

By the end of this lab you will be able to:

1. Check a proposed MIG layout against the GPU's profile table: unknown names,
   illegal start slices, overlapping memory slices, and compute and instance
   limits.
2. Place a set of MIG profiles on one GPU with an exact search that does not
   depend on the order of the requests, and show when no layout exists.
3. Right-size and pack an agent fleet onto the fewest A100 80GB GPUs while
   keeping one spare, and report utilization and every workload that does not
   fit.
4. Decide which workloads go on MIG and which may time-slice, and say which
   Kubernetes resources the `none`, `single`, and `mixed` strategies advertise.

## Scenario

You run the shared GPU platform for *Commonwealth Agent Hub*, a fictional state
shared-services office that hosts 16 agent workloads for different program
offices on NVIDIA A100 80GB servers. Procurement needs a GPU count by Friday,
and offices with public-facing SLAs were promised that a neighbor's traffic
spike can never slow them down. A spreadsheet that adds up "sevenths of a GPU"
says five GPUs are plenty. The last time someone trusted that math, a 2g.20gb
request sat pending for a week because no GPU had a legal slot for it.

## Setup

**In Colab:** click the badge above and run the first cell. It copies this lab
and the course's `labkit` helper. The graded parts need no model and no GPU. The
Colab machine is temporary, so download your `starter.py` when you finish.

**Locally:** Python 3.10+ and nothing to install.

```bash
cd labs/7.6_mig_partition_planner
python3 starter.py     # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Only the optional model cell needs a backend. Locally, that also needs
`pip install -r ../_kit/requirements.txt` (see `labs/_kit/README.md`).

MIG runs on data-center GPUs from the Ampere generation on (A100, A30, H100,
H200, Blackwell, and some RTX PRO Blackwell cards). It does not run on Ada GPUs
such as the L40S, or on Colab's free GPUs, so this lab plans partitions instead
of creating them. Nothing in this lab runs `nvidia-smi` or changes any GPU.

**Files.** You edit `starter.py`. The helpers are in `mig_provided.py`, the
fictional fleet is in `fleet_data.py`, and the listings are in `data/`.

**What this lab simplifies:**

- The GPU is an A100 80GB on driver R525 or later. Older drivers lack the
  `1g.20gb` profile, and before R510 a `4g` and a `3g` instance could not share
  a GPU.
- `pick_profile` takes each workload's compute need as given, and meets a media
  need only with the `+me` profile.
- First-fit decreasing is not optimal in general. On this lab's data it reaches
  the lower bound.
- Node boundaries are ignored. The GPU Operator's MIG Manager stops all GPU pods
  on the node it reconfigures, so a real spare belongs on another node.
- "Utilization" here means compute slices allocated, not measured load.
- In `advertise`, strategy `none` is accepted only for GPUs with MIG disabled.
- Compute Instances, the second MIG level, are left out. The limits of 8 memory
  and 7 compute slices are the A100's and H100's; some GPUs allow fewer.

## We Do: read the rules before planning

Open `mig_provided.py` beside you. Run each step in the notebook, or in a Python
shell started in the lab folder (`from starter import *`,
`from fleet_data import *`).

**Step 1: read the GPU's own rules.** Run `show_profiles(load_profiles())`. It
prints each profile's ID, memory slices, compute slices, maximum count, usable
GiB, and allowed starts, all parsed from the two listings. *Why this matters:*
placements come from the hardware's listing, not from arithmetic. Notice that
`1g.20gb` exists (the chapter does not mention it), that only one `+me` instance
is allowed, and that `3g.39gb` and `7g.79gb` are not profile names (they look
like the GiB column).

**Step 2: right-size two workloads.** Run `weights_gib(7, "int8")`: the answer
is 6.52 GiB (the chapter's 3.5 GB is a 4-bit figure). Then run
`pick_profile(FLEET[2])` and `pick_profile(FLEET[3])`: `1g.20gb` for W03 and
`2g.20gb` for W04. *Why this matters:* both need 12.45 GiB, but W04 needs two
compute slices to meet its throughput target. Right-sizing checks both.

**Step 3: watch first-fit strand a GPU.** Run
`naive_first_fit(["1g.10gb", "4g.40gb"])`. It fails on `4g.40gb`, whose only
start (slice 0) is already taken. Then run
`show_gpu([("4g.40gb", 0), ("1g.10gb", 4)])` to see the layout that fits. *Why
this matters:* order and position matter. NVIDIA's guide shows a related case:
in its A100 40GB example, a `3g` profile must be listed first when creating
instances. (`naive_first_fit` is this lab's strawman, not the driver's rule.)

**Step 4: isolation and Kubernetes.** Run `show_isolation()`. Then try an
8-GPU node with seven `1g.10gb` instances on each GPU:

```python
node = [["1g.10gb"] * 7] * 8
advertise(node, "single")   # {'nvidia.com/gpu': 56}
advertise(node, "mixed")    # {'nvidia.com/mig-1g.10gb': 56}
```

Now call `advertise` with strategy `single` on
`[["1g.10gb"] * 7, ["2g.20gb", "2g.20gb", "3g.40gb"]]`: it raises `ValueError`.
*Why this matters:* under `single`, pods request `nvidia.com/gpu`, so every
MIG device on the node must be the same profile. (`single` also accepts a node
with MIG disabled everywhere.)

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
22 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The errors are your worklist.

## You Do: three TODOs

### Task

Implement the functions marked TODO in `starter.py`. Keep their names and
signatures. Below, `table` is the profile table and a profile's *size* is its
`mem_slices`. A *layout* is a list of `(profile, start)` pairs.

- **TODO 1, `validate_layout(layout, table=PROFILES)`.** Return every error, in
  this order and wording; `[]` means valid.
  1. For each instance in layout order: an unknown name gives
     `unknown profile '<p>'` (ignore that instance from here on). A start that
     is not allowed gives
     `<p> cannot start at slice <s>; allowed starts [<starts>]` (leave it out of
     the overlap check).
  2. For each pair (earlier, later) of the remaining instances that share memory
     slices: `<p>@<s> overlaps <q>@<t> on memory slices [<shared, sorted>]`.
  3. Over all known profiles, if compute slices exceed 7:
     `compute slices <n> > 7`.
  4. For each known profile, in order of first appearance, if its count exceeds
     `max_count`: `<p> count <n> > max <m>`.

  Lists print as Python lists, for example `[0, 2, 4]`.
- **TODO 2, `place(requests, table=PROFILES)`.** Return a layout for the
  requested profile names on one empty GPU, or `None` if none exists. Return
  `[]` for no requests, and raise `ValueError` for an unknown name. The result
  is fixed by this search order: sort the requests by
  `(-size, -compute, name)`; search depth first, giving each request the first
  allowed start (ascending) whose slices are all free; never exceed a profile's
  `max_count` or 7 compute slices; return the first complete assignment, sorted
  by `(start, name)`.
- **TODO 3, `plan_fleet(workloads, n_gpus, table=PROFILES, reserve=1)`.** Return
  a `FleetPlan`:
  - raise `ValueError` if `n_gpus < 1` or `reserve < 0`;
  - `timesliced`: ids with `isolation == "none"`, in input order (never packed);
  - for the others, if `pick_profile` returns `None`, set
    `unplaced[id] = "no profile fits"`;
  - sort the rest by `(-size, -compute, id)` of their profile; give each one to
    the first GPU among `0 … n_gpus - reserve - 1` where `place` still succeeds
    with it added; if none does, `unplaced[id] = "no capacity"`;
  - `gpus`: one list per GPU (`n_gpus` of them) of `(profile, start, id)` in
    start order, using `place`. Workloads with the same profile take its
    instances by ascending start, in the order they were assigned;
  - `utilization`: `round(compute slices in all rows / (7 * n_gpus), 3)`, so
    spare GPUs count in the total.

Then run `compare()` (provided). It prints the fleet plan GPU by GPU with a plan
check, MIG against dedicated GPU counts, the chapter's three-tier example, a
95%-full cluster, and the 50-tenant platform.

**Optional: let a model propose, and let your code decide.** The notebook asks a
model for a one-GPU layout, once with the profile table in the prompt and once
without (`ask_model_layout`, at most 3 calls each). `judge_proposal` runs your
`validate_layout` on the reply and also checks that the instances are the ones
requested: an empty layout breaks no placement rule, but it is not an answer.

### Hint Ladder

**Hint 1 (Gentle):** A GPU instance is a contiguous run of memory slices that
must start where the hardware allows. What can go wrong with one instance, and
what can go wrong between two?

**Hint 2 (Moderate):**
- TODO 1: each instance owns `range(start, start + size)`; compare pairs.
- TODO 2: depth-first search, largest profiles first, starts ascending, and undo
  on failure.
- TODO 3: sort by profile size, then try GPU 0, 1, … and ask `place` whether
  that GPU's profiles plus the new one still fit.

**Hint 3 (Strong):**
- TODO 1: keep `(name, start, set_of_slices)` for each instance that passes pass
  1, and loop over `itertools.combinations(kept, 2)`. `collections.Counter`
  keeps names in first-appearance order for pass 4.
- TODO 2: `order = sorted(requests, key=lambda p: (-table[p].mem_slices,
  -table[p].compute, p))`; then `search(i, used)` loops
  `for s in table[order[i]].starts`, skips used slices, appends, recurses, and
  pops. If the totals already exceed 8 memory slices, 7 compute slices, or a
  `max_count`, return `None` before searching: it keeps the search small.
- TODO 3: `for g in range(n_gpus - reserve): if place([*profiles[g], prof],
  table) is not None: ...; break`, with
  `else: unplaced[w.id] = "no capacity"`. Check: the 6-GPU fleet uses 29 of 42
  compute slices (0.69).

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py          # Layer 1: offline, the graded part
python3 test_lab.py --live   # optional: real model (in Colab: %run test_lab.py --live)
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 27 tests` and `OK (skipped=1)`: all
      26 Layer 1 tests print `ok` (4 guided, 7 for TODO 1, 6 for TODO 2, 9 for
      TODO 3), with no edits to `test_lab.py`.
- [ ] `compare()` prints no `TODO` message, and it shows `Plan check: PASS`,
      `With MIG: 6 GPUs (1 spare) + 1 time-sliced = 7` against 15 dedicated,
      `Packer needs 13 GPUs (14 with a spare), not 10.`,
      `NO LAYOUT on 3 GPUs; 4 needed`, and `50 starter tenants: 8 GPUs`.

Optional, and not needed to succeed: with `--live`, the `TestLive` test passes
when at least one of three model proposals is a valid layout of the requested
instances (at most 9 calls). Without a backend it skips and says why.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The analyst cell runs the
reference solution's `compare()`. Read its report and answer:

1. How many GPUs does the hub need with MIG, and how many with a dedicated GPU
   for each isolated workload?
2. The chapter gives 10 GPUs to 5 enterprise, 15 professional, and 40 starter
   tenants. Does that work?
3. A 3-GPU cluster has 21 `1g.10gb` slots and 20 tenants. An enterprise tenant
   asks for `2g.20gb`. Would you approve it on these GPUs?
4. Which workloads went to the time-sliced pool, and why is that acceptable?

<details>
<summary>Answers</summary>

1. 7 with MIG (6 MIG GPUs, one of them a spare, plus 1 time-sliced GPU) against
   15 (14 dedicated with no spare at all, plus the same time-sliced GPU).
   Compute allocation on the MIG GPUs is 0.69, held down partly by the spare.
2. No. Those 10 GPUs give 4, 9, and 35 instances, short by 1, 6, and 5. The
   packer needs 13 GPUs, 14 with a spare.
3. No. No layout exists even after a full repack, because 22 compute slices
   would be asked of 21. Add a fourth GPU and configure it before anyone is
   moved.
4. W15 (nightly summarizer) and W16 (dev sandbox): internal, trusted, no latency
   SLA, and together small enough for one GPU's memory. Public-facing agents
   need MIG's memory and fault isolation.

</details>

**Chat companion (optional):** paste the first section of the printed report
into your own ChatGPT, Claude, or Gemini, with this question: "Here is a GPU
partition plan for 14 isolated agent workloads and 2 internal jobs, all
fictional. As my advisor, what would you monitor in the first month, and what
demand change should trigger buying another GPU?"

## Independent challenge (optional, no solution provided)

1. **Real listings (optional, real hardware, not tested by the lab authors).**
   On an A100 or H100 that you are authorized to use, or in an NVIDIA training
   environment, save the output of `nvidia-smi mig -i 0 -lgip` and
   `nvidia-smi mig -i 0 -lgipp` to two new files, load them with
   `load_profiles("my_lgip.txt", "my_lgipp.txt")`, and pass that table to
   `plan_fleet`. Keep `data/` unchanged: the tests rely on it. These two commands
   only list. They may report nothing unless MIG mode is already enabled; do not
   enable it just for this challenge.

   > **Warning.** Do not turn MIG mode on or off (`nvidia-smi -mig 1` or
   > `-mig 0`), and do not create or destroy instances (`-cgi`, `-cci`, `-dci`,
   > `-dgi`), on a GPU anyone else depends on. On an A100, changing MIG mode
   > resets the GPU and every client must stop first; destroying instances takes
   > their tenants offline. Nothing in this lab runs any of these commands.
2. **Compute Instances.** Let workloads that could safely share memory run as
   Compute Instances inside one GPU instance, and count the GPUs saved.
3. **Another GPU.** Write listings for the H100 94GB from NVIDIA's "Supported
   MIG Profiles", labeled illustrative, and rerun `plan_fleet`.
4. **Re-planning.** Add one new request while changing as few GPUs as possible,
   and count the tenants you have to stop.

## Key Points

- A MIG profile is a fixed block of memory and compute slices that may start
  only at listed slices. A valid layout has no overlaps and stays within the
  count limits.
- Fitting is placement, not a sum: adding up compute slices can overstate what
  one GPU holds.
- Right-size on memory and compute, pack the largest first, and keep a spare:
  changing a GPU's instances later means stopping the tenants on them, and only
  turning MIG mode itself on or off needs a GPU reset (on A100 and A30).
- MIG gives each tenant dedicated memory, cache, and SMs. Time-slicing shares
  them all, so keep it for trusted internal batch and development work.
- Under `single`, every MIG device is `nvidia.com/gpu`. Under `mixed`, pods
  request `nvidia.com/mig-<profile>`.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Validate a MIG layout | 7.6: GPU Instances, slices, profiles, placements | We Do, Step 1; TODO 1 | `test_lab.py::TestTodo1Validate` (all 7) |
| Place profiles on one GPU | 7.6: GPU Instances and placements; 7.6: fragmentation | We Do, Step 3; TODO 2 | `test_lab.py::TestTodo2Place` (all 6); `TestGuided.test_naive_first_fit_fragments` |
| Right-size and pack with a spare | 7.6: right-sizing; 7.6: fragmentation and N+1 spare capacity | We Do, Step 2; TODO 3; `compare()` | `test_lab.py::TestTodo3PlanFleet` (all but `test_todo3_timeslice_never_on_mig`) |
| Route by isolation; state Kubernetes resources | 7.6: MIG versus time-slicing; 7.6: Kubernetes MIG strategies | We Do, Step 4; TODO 3 routing | `TestGuided.test_advertise_strategies`; `TestTodo3PlanFleet.test_todo3_timeslice_never_on_mig` |

## Further reading

- NVIDIA, Multi-Instance GPU User Guide,
  [Supported MIG Profiles](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-mig-profiles.html).
- NVIDIA, Multi-Instance GPU User Guide,
  [Getting Started with MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html).
  The `-lgip` and `-lgipp` listings, and creating and destroying instances.
- NVIDIA, Multi-Instance GPU User Guide,
  [Deployment Considerations](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/deployment-considerations.html).
  MIG mode needs a GPU reset on A100 and A30; instance management is dynamic.
- NVIDIA GPU Operator,
  [GPU Operator with MIG](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html).
- NVIDIA GPU Operator,
  [Time-Slicing GPUs in Kubernetes](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).
- NVIDIA, [Kubernetes device plugin](https://github.com/NVIDIA/k8s-device-plugin).
  The `MIG_STRATEGY` option and the resource names.
