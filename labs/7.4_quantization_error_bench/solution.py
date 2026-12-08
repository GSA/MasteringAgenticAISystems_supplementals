"""
Chapter 7.4 Lab: a quantization bench (REFERENCE SOLUTION).

starter.py is the same file with four TODO bodies left for you. The data, model
and FP8 simulation are in router_data.py; the bench and printed reports are in
bench_report.py. Standard library only.
"""

# W is the usual name for a weight matrix.
# pylint: disable=invalid-name

from __future__ import annotations

import math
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
    if bits not in range(2, 9):
        raise ValueError("bits must be an integer from 2 to 8")
    if not (math.isfinite(amax) and amax >= 0):
        raise ValueError("amax must be a finite number >= 0")
    rd.require_finite(values)
    qmax = 2 ** (bits - 1) - 1
    scale = amax / qmax
    if scale == 0.0:
        return [0] * len(values), 1.0
    # round() sends an exact tie to the even code: 0.5 -> 0, 1.5 -> 2.
    return [max(-qmax, min(qmax, round(v / scale))) for v in values], scale


def quantize_matrix(
    W: Matrix, granularity: str, bits: int = 8
) -> Tuple[Matrix, List[float]]:
    """TODO 2: fake-quantize a weight matrix -> (dequantized matrix, scales).

    "per_tensor": one amax and one scale. "per_channel": one per row.
    ValueError: unknown granularity, empty matrix, or ragged rows.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"granularity must be one of {GRANULARITIES}")
    if not W or not W[0] or any(len(row) != len(W[0]) for row in W):
        raise ValueError("W must be a non-empty matrix with rows of equal length")
    if granularity == "per_tensor":
        amaxes = [rd.abs_max(rd.flatten(W))] * len(W)
        distinct = amaxes[:1]
    else:
        amaxes = [rd.abs_max(row) for row in W]
        distinct = amaxes
    w_hat = [fake_quant(row, amax, bits) for row, amax in zip(W, amaxes)]
    return w_hat, [quantize_symmetric([], amax, bits)[1] for amax in distinct]


def calibrate_amax(samples: List[float], method: str, pct: float = 99.9) -> float:
    """TODO 3: choose the clipping range amax from calibration samples.

    "minmax": largest |sample|. "percentile": nearest rank over |samples|.
    ValueError: unknown method, empty or non-finite samples, pct not in (0, 100].
    """
    if method not in METHODS:
        raise ValueError(f"method must be 'minmax' or 'percentile', not {method!r}")
    if not samples:
        raise ValueError("samples must not be empty")
    if not 0 < pct <= 100:
        raise ValueError("pct must be greater than 0 and at most 100")
    rd.require_finite(samples, "samples")
    ordered = sorted(abs(v) for v in samples)
    if method == "minmax":
        return float(ordered[-1])
    rank = max(1, math.ceil(pct * len(ordered) / 100 - 1e-9))  # nearest rank
    return float(ordered[rank - 1])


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
    total = len(labels)
    if not total or len(baseline) != total or len(quantized) != total:
        raise ValueError("the three lists must be non-empty and the same length")
    if not math.isfinite(max_drop_points):
        raise ValueError("max_drop_points must be a finite number")
    base = sum(p == y for p, y in zip(baseline, labels))
    quant = sum(p == y for p, y in zip(quantized, labels))
    same = sum(a == b for a, b in zip(baseline, quantized))
    drop = round(100.0 * (base - quant) / total, 1)
    return {
        "baseline_acc": round(100.0 * base / total, 1),
        "quant_acc": round(100.0 * quant / total, 1),
        "drop_points": drop,
        "agreement": round(100.0 * same / total, 1),
        "verdict": "PASS" if drop <= max_drop_points else "FAIL",
    }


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
