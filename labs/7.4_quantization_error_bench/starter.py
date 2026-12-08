"""
Chapter 7.4 Lab: a quantization bench (STARTER: complete the four TODOs).

This file runs as it is: `python3 starter.py` prints the guided reports and marks
what is unfinished. The data, model and FP8 simulation are in router_data.py; the
bench and printed reports are in bench_report.py. Standard library only.
"""

# W is the usual name for a weight matrix.
# pylint: disable=invalid-name

from __future__ import annotations

# You will need math for TODOs 1, 3 and 4.
import math  # noqa: F401  # pylint: disable=unused-import
import sys
from typing import Any, Dict, List, Optional, Tuple

import bench_report
import router_data as rd
from bench_report import SCHEMES, fp8_row_report, row_sqnr, show_formats

Matrix = List[List[float]]
GRANULARITIES = ("per_tensor", "per_channel")
METHODS = ("minmax", "percentile")


# --- Provided helpers ----------------------------------------------------------


def dequantize(q: List[int], scale: float) -> List[float]:
    """Integer codes back to floats."""
    return [code * scale for code in q]


def fake_quant(values: List[float], amax: float, bits: int = 8) -> List[float]:
    """Quantize, then dequantize: the values an integer kernel would 'see'."""
    codes, scale = quantize_symmetric(values, amax, bits)
    return dequantize(codes, scale)


# --- Your four functions -------------------------------------------------------


def quantize_symmetric(
    values: List[float], amax: float, bits: int = 8
) -> Tuple[List[int], float]:
    """TODO 1: values -> (integer codes, scale), symmetric around zero.

    qmax = 2**(bits-1) - 1; scale = amax / qmax; code = round(value / scale),
    clamped to -qmax..qmax. amax == 0 gives zero codes and scale 1.0.
    ValueError: bits not 2..8; amax negative or not finite; non-finite value.
    """
    raise NotImplementedError("TODO 1")


def quantize_matrix(
    W: Matrix, granularity: str, bits: int = 8
) -> Tuple[Matrix, List[float]]:
    """TODO 2: fake-quantize a weight matrix -> (dequantized matrix, scales).

    "per_tensor": one amax and one scale. "per_channel": one per row.
    ValueError: unknown granularity, empty matrix, or ragged rows.
    """
    raise NotImplementedError("TODO 2")


def calibrate_amax(samples: List[float], method: str, pct: float = 99.9) -> float:
    """TODO 3: choose the clipping range amax from calibration samples.

    "minmax": largest |sample|. "percentile": nearest rank over |samples|.
    ValueError: unknown method, empty or non-finite samples, pct not in (0, 100].
    """
    raise NotImplementedError("TODO 3")


def compare_predictions(
    baseline: List[int],
    quantized: List[int],
    labels: List[int],
    max_drop_points: float = 1.0,
) -> Dict[str, Any]:
    """TODO 4: accuracy of both runs, their agreement, and a PASS/FAIL gate.

    Keys: baseline_acc, quant_acc, drop_points, agreement (all 1 decimal) and
    verdict ("PASS" when drop_points <= max_drop_points, else "FAIL").
    ValueError: empty or unequal lists, or a non-finite max_drop_points.
    """
    raise NotImplementedError("TODO 4")


# --- Provided: the bench and reports (the code is in bench_report.py) ----------


def run_scheme(
    model: rd.Model, data: Dict[str, Any], scheme: Dict[str, Any]
) -> Dict[str, Any]:
    """Apply one scheme -> {"preds", "correct", "ax", "ah"}."""
    return bench_report.run_scheme(sys.modules[__name__], model, data, scheme)


def bench(
    model: Optional[rd.Model] = None,
    data: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run and print all seven schemes against the baseline."""
    return bench_report.bench(sys.modules[__name__], model, data, verbose)


def show_model() -> None:
    """We Do 2: the outlier rows and the calibration glitches."""
    bench_report.show_model(sys.modules[__name__])


def row_report() -> None:
    """Per-row SQNR, per-tensor versus per-channel (needs TODOs 1 and 2)."""
    bench_report.row_report(sys.modules[__name__])


def activation_report() -> None:
    """Which activation range costs accuracy (needs TODOs 1 to 3)."""
    bench_report.activation_report(sys.modules[__name__])


def main() -> None:
    """Every report, then the TODO list."""
    bench_report.main(sys.modules[__name__])


__all__ = [
    "SCHEMES",
    "activation_report",
    "bench",
    "calibrate_amax",
    "compare_predictions",
    "dequantize",
    "fake_quant",
    "fp8_row_report",
    "main",
    "quantize_matrix",
    "quantize_symmetric",
    "row_report",
    "row_sqnr",
    "run_scheme",
    "show_formats",
    "show_model",
]


if __name__ == "__main__":
    main()
