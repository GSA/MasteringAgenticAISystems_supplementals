"""
Chapter 7.4 Lab: synthetic data and a small fixed model (provided, do not edit).

Read it, but leave it alone: the expected numbers in test_lab.py depend on every
line. All packets are made up. The "router" is a two-layer classifier that stands
in for one layer of a language model: 32 input features, 16 hidden units, 4
queues.

Determinism: data comes from random.Random(seed).random(), basic arithmetic,
math.fsum, round() and math.frexp, so Python 3.10, 3.11 and 3.12 build
bit-identical data. Plain sum() is not used on floats, because Python 3.12
changed how sum() adds them.
"""

# W, W1 and W2 are the usual names for weight matrices.
# pylint: disable=invalid-name

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Matrix = List[List[float]]
VectorOp = Callable[[List[float]], List[float]]

D, H, C = 32, 16, 4  # input features, hidden units, queues
QUEUES = ["licensing", "renewals", "complaints", "records"]
PLANTED_ROWS = (3, 11)  # hidden units rescaled to create outlier channels
PLANT_FACTOR = 24.0
GLITCH = 40.0  # a corrupted page-count field
E4M3_MAX = 448.0  # largest finite FP8 E4M3 value


# --- Synthetic packets ---------------------------------------------------------


def gauss12(rng: random.Random) -> float:
    """Roughly normal(0, 1): the sum of 12 uniform draws, minus 6."""
    return math.fsum(rng.random() for _ in range(12)) - 6.0


def make_set(
    seed: int, n_per_class: int, scale: float = 1.0, glitches: bool = True
) -> Tuple[Matrix, List[int]]:
    """Packets and their true queues. Every 256th packet may carry one glitch."""
    # Seeded generators for synthetic data, not for security.
    means_rng = random.Random(7401)  # nosec B311
    means = [[0.6 * gauss12(means_rng) for _ in range(D)] for _ in range(C)]
    rng = random.Random(seed)  # nosec B311
    packets: Matrix = []
    labels: List[int] = []
    for i in range(C * n_per_class):
        queue = i % C
        x = [scale * (means[queue][j] + 0.35 * gauss12(rng)) for j in range(D)]
        if glitches and i % 256 == 100:
            x[(7 * i) % D] = GLITCH if (i // 256) % 2 == 0 else -GLITCH
        packets.append(x)
        labels.append(queue)
    return packets, labels


def datasets() -> Dict[str, Any]:
    """The evaluation set (with labels) and the two calibration sets."""
    return {
        "eval": make_set(7406, 250),  # 1000 packets, 250 per queue
        "calib_rep": make_set(7404, 128)[0],  # same channel as production
        "calib_mismatch": make_set(7405, 128, scale=0.35, glitches=False)[0],
    }


# --- The two-layer router ------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """h = relu(W1 x); logits = W2 h + b2."""

    W1: Matrix  # H rows of D weights
    W2: Matrix  # C rows of H weights
    b2: List[float]  # one bias per queue, never quantized


def matvec(W: Matrix, x: Sequence[float]) -> List[float]:
    """Matrix times vector."""
    return [math.fsum(w * v for w, v in zip(row, x)) for row in W]


def relu(values: Sequence[float]) -> List[float]:
    """Replace negative values with zero."""
    return [v if v > 0 else 0.0 for v in values]


def build_model(plant: bool = True) -> Model:
    """The fixed router. With plant=True, hidden units 3 and 11 become outliers.

    Planting multiplies a W1 row by 24 and divides the matching W2 column by 24.
    Because relu(24 * a) == 24 * relu(a), the predictions do not change, but the
    weight and activation ranges now have outliers, as LLM layers often do.
    """
    rng = random.Random(7402)  # nosec B311
    w1 = [[0.25 * gauss12(rng) for _ in range(D)] for _ in range(H)]
    packets, labels = make_set(7403, 200, glitches=False)
    sums = [[0.0] * H for _ in range(C)]
    counts = [0] * C
    for x, queue in zip(packets, labels):
        h = relu(matvec(w1, x))
        for k in range(H):
            sums[queue][k] += h[k]
        counts[queue] += 1
    # Nearest-class-mean classifier written as a linear layer.
    w2 = [[total / counts[c] for total in sums[c]] for c in range(C)]
    b2 = [-0.5 * math.fsum(v * v for v in w2[c]) for c in range(C)]
    if plant:
        for i in PLANTED_ROWS:
            w1[i] = [w * PLANT_FACTOR for w in w1[i]]
            for c in range(C):
                w2[c][i] = w2[c][i] / PLANT_FACTOR
    return Model(w1, w2, b2)


def forward(
    model: Model,
    x: List[float],
    x_q: Optional[VectorOp] = None,
    h_q: Optional[VectorOp] = None,
) -> int:
    """Predicted queue. x_q and h_q optionally fake-quantize the activations."""
    if x_q is not None:
        x = x_q(x)
    h = relu(matvec(model.W1, x))
    if h_q is not None:
        h = h_q(h)
    logits = [a + b for a, b in zip(matvec(model.W2, h), model.b2)]
    return max(range(C), key=logits.__getitem__)  # first maximum wins


def predict_all(
    model: Model,
    packets: Matrix,
    x_q: Optional[VectorOp] = None,
    h_q: Optional[VectorOp] = None,
) -> List[int]:
    """Predicted queue for every packet."""
    return [forward(model, x, x_q, h_q) for x in packets]


def flatten(rows: Matrix) -> List[float]:
    """All values of a matrix, row by row."""
    return [v for row in rows for v in row]


def hidden_values(model: Model, packets: Matrix) -> List[float]:
    """Every hidden activation relu(W1 x) over the packets, flattened."""
    return [v for x in packets for v in relu(matvec(model.W1, x))]


# --- Measurement helpers -------------------------------------------------------


def require_finite(values: Sequence[float], what: str = "values") -> None:
    """Raise ValueError if any value is NaN or infinite."""
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{what} must be finite numbers (found NaN or infinity)")


def abs_max(values: Sequence[float]) -> float:
    """Largest absolute value. Raises ValueError for empty or non-finite input."""
    require_finite(values)
    return max(abs(v) for v in values)


def sqnr_db(ref: Sequence[float], approx: Sequence[float]) -> float:
    """Signal-to-quantization-noise ratio in decibels; higher is better.

    10 * log10(sum(ref^2) / sum((ref - approx)^2)). Every extra 10 dB means ten
    times less noise power. Returns infinity when there is no error at all.
    """
    if not ref or len(ref) != len(approx):
        raise ValueError("ref and approx must be non-empty and the same length")
    signal = math.fsum(r * r for r in ref)
    noise = math.fsum((r - a) * (r - a) for r, a in zip(ref, approx))
    if noise == 0:
        return math.inf
    if signal == 0:
        return -math.inf
    return 10.0 * math.log10(signal / noise)


# --- FP8 E4M3 (provided: inspect it, you do not need to write it) --------------


def e4m3_round(x: float) -> float:
    """Round x to the nearest FP8 E4M3 value (ties go to the even mantissa).

    E4M3 has 1 sign bit, 4 exponent bits and 3 mantissa bits. The step between
    neighbors is 2^(exponent - 3), so it grows with the size of the number.
    Below 2^-6 the step stays at 2^-9. This simulation saturates at +/-448,
    including for infinity. NaN stays NaN: the format has a code for it.
    """
    if math.isnan(x):
        return math.nan
    if x == 0:
        return 0.0
    magnitude = abs(x)
    if magnitude >= E4M3_MAX:
        return math.copysign(E4M3_MAX, x)
    exponent = max(math.frexp(magnitude)[1] - 1, -6)  # 2^e <= magnitude
    step = 2.0 ** (exponent - 3)
    # round() sends an exact tie to the even multiple of the step.
    return math.copysign(min(round(magnitude / step) * step, E4M3_MAX), x)


def fp8_fake_quant(values: Sequence[float], amax: float) -> List[float]:
    """Scale so amax lands on 448, round to E4M3, and scale back."""
    if not (math.isfinite(amax) and amax >= 0):
        raise ValueError("amax must be a finite number >= 0")
    require_finite(values)
    scale = amax / E4M3_MAX
    if scale == 0.0:
        return [0.0] * len(values)
    return [e4m3_round(v / scale) * scale for v in values]
