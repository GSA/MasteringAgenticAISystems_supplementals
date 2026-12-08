**Illustrative data.** The two listings here were not captured from a GPU. They
follow the layout NVIDIA prints for `nvidia-smi mig -lgip` and `-lgipp` in the
MIG User Guide, "Getting Started with MIG", whose example is an A100 40GB.

- Profile names are the A100 80GB names from "Supported MIG Profiles".
- IDs, instance counts and placements are those of the guide's A100 example.
- The memory column (GiB) is approximate; real values vary a little with the
  driver version.
- The columns after Memory are copied from the 40GB example. The lab does not
  read them, and a real 80GB card may report different engine counts.

All workloads in `fleet_data.py` are fictional.
