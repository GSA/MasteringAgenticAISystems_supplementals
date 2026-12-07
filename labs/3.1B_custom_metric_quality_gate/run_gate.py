"""
Command line for the gate (provided). This is what a CI step runs:

    python3 run_gate.py --agent pr_18_discount_push \\
        --baseline baselines/v1_baseline.json \\
        --thresholds config/thresholds.json --out eval_out/pr_18

It runs run_gate() from starter.py (or the module named by LAB_MODULE) and exits
with its code: 0 pass, 1 quality regression, 2 pipeline error.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Optional

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


def main(argv: Optional[list[str]] = None) -> int:
    """Parse the flags, gate the agent, and return the exit code."""
    parser = argparse.ArgumentParser(description="Gate one agent version.")
    for flag in ("--agent", "--baseline", "--thresholds", "--out"):
        parser.add_argument(flag, required=True)
    args = parser.parse_args(argv)
    try:
        from labkit.testing import load_impl  # pylint: disable=C0415

        return load_impl().run_gate(
            args.agent, args.baseline, args.thresholds, args.out
        )
    except Exception:  # noqa: BLE001  # pylint: disable=broad-except
        # Left uncaught, Python would exit 1, which reads as "quality regression".
        traceback.print_exc()
        print("GATE ERROR exit=2")
        return 2


if __name__ == "__main__":
    sys.exit(main())
