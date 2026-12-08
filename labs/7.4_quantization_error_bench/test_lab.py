"""
Chapter 7.4 Lab: self-check.

    python3 test_lab.py        (in Colab: !python3 test_lab.py)

There are 22 offline tests and no live-model checks: this lab never calls a
model. The four TestGuided tests pass before you change anything. Every other
test is named after the TODO it checks, so a FAIL or ERROR line tells you which
TODO to revisit.

(To check the reference solution instead of your own work, maintainers run
`LAB_MODULE=solution python3 test_lab.py`. You don't need this as a learner.)
"""

# Test names say what they check.
# pylint: disable=missing-function-docstring

from __future__ import annotations

import math
import os
import random
import sys
import unittest
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "_kit")
for path in (HERE, KIT):
    if path not in sys.path:
        sys.path.insert(0, path)

# pylint: disable=wrong-import-position
from labkit.testing import live_enabled, load_impl, module_name  # noqa: E402

import router_data as rd  # noqa: E402

mod = load_impl()

NO_LIVE = "No live-model checks in this lab (T0); Layer 1 is the full check."
VERDICTS = ["BASELINE", "FAIL", "PASS", "FAIL", "PASS", "FAIL", "PASS"]
CORRECT = [946, 934, 949, 871, 946, 822, 943]  # out of 1000 packets
DROPS = [0.0, 1.2, -0.3, 7.5, 0.0, 12.4, 0.3]
AGREEMENT = [100.0, 97.8, 99.3, 89.1, 98.1, 84.0, 98.7]
RANGES = {  # scheme id: (input amax, hidden amax)
    4: (40.0, 182.964761),
    5: (2.169993, 43.097737),
    6: (0.749733, 14.647669),
}


@lru_cache(maxsize=None)
def model_and_data():
    """Built once; no test changes them."""
    return rd.build_model(), rd.datasets()


@lru_cache(maxsize=None)
def bench_rows():
    """The bench, run once. Raises NotImplementedError while a TODO is open."""
    rows = mod.bench(*model_and_data(), verbose=False)
    for row in rows:
        if row["todo"]:
            raise NotImplementedError(row["todo"])
    return rows


def ordinary(values):
    """Drop the two planted rows."""
    return [v for i, v in enumerate(values) if i not in rd.PLANTED_ROWS]


def e4m3_codes():
    """Every non-negative finite E4M3 value, built from its bit fields."""
    values = [m / 8 * 2.0**-6 for m in range(8)]  # exponent 0000: subnormals
    for exponent in range(1, 16):
        for mantissa in range(8):
            if (exponent, mantissa) != (15, 7):  # that code is NaN
                values.append((1 + mantissa / 8) * 2.0 ** (exponent - 7))
    return values


class TestGuided(unittest.TestCase):
    """The provided code from the We Do section. These pass from the start."""

    def test_data_is_deterministic(self):
        _, data = model_and_data()
        packets, labels = data["eval"]
        self.assertEqual(len(packets), 1000)
        self.assertEqual([labels.count(q) for q in range(4)], [250] * 4)
        calib = data["calib_rep"]
        self.assertEqual(len(calib), 512)
        glitches = [
            (i, j, v)
            for i, x in enumerate(calib)
            for j, v in enumerate(x)
            if abs(v) >= 10
        ]
        self.assertEqual(glitches, [(100, 28, 40.0), (356, 28, -40.0)])
        mismatch = rd.flatten(data["calib_mismatch"])
        self.assertAlmostEqual(rd.abs_max(mismatch), 0.858694, delta=1e-6)
        # Pinned values: any drift between Python versions shows up here.
        self.assertAlmostEqual(packets[0][0], 0.4838684158363111, delta=1e-12)
        total = math.fsum(rd.flatten(packets))
        self.assertAlmostEqual(total, 1885.4819882996655, delta=1e-9)

    def test_planted_rows_preserve_predictions(self):
        model, data = model_and_data()
        packets, labels = data["eval"]
        for i, row in enumerate(model.W1):
            if i in rd.PLANTED_ROWS:
                self.assertGreater(rd.abs_max(row), 10)
            else:
                self.assertLess(rd.abs_max(row), 1)
        planted = rd.predict_all(model, packets)
        self.assertEqual(planted, rd.predict_all(rd.build_model(plant=False), packets))
        self.assertEqual(sum(p == y for p, y in zip(planted, labels)), 946)

    def test_e4m3_round(self):
        cases = [
            (448.0, 448.0),
            (500.0, 448.0),
            (1.06, 1.0),
            (1.07, 1.125),
            (0.3, 0.3125),
            (300.0, 288.0),
            (250.0, 256.0),
            (0.001, 0.001953125),
            (0.0009, 0.0),
            (-3.3, -3.25),
            (math.inf, 448.0),
        ]
        for value, expected in cases:
            self.assertEqual(rd.e4m3_round(value), expected, f"e4m3_round({value})")
        self.assertTrue(math.isnan(rd.e4m3_round(math.nan)))
        codes = e4m3_codes()
        self.assertEqual((len(codes), codes[-1]), (127, 448.0))
        for index, (low, high) in enumerate(zip(codes, codes[1:])):
            self.assertEqual(rd.e4m3_round(low), low)
            even = low if index % 2 == 0 else high  # ties: even mantissa
            self.assertEqual(rd.e4m3_round((low + high) / 2), even)

    def test_fp8_scheme_runs_without_todos(self):
        model, data = model_and_data()
        result = mod.run_scheme(model, data, mod.SCHEMES[6])
        self.assertEqual(result["correct"], 943)
        top = rd.abs_max(rd.flatten(model.W1))
        hat = [rd.fp8_fake_quant(row, top) for row in model.W1]
        for db in mod.row_sqnr(model.W1, hat):
            self.assertTrue(29.5 <= db <= 34.0, f"FP8 row SQNR {db:.2f} dB")


class TestTodo1QuantizeSymmetric(unittest.TestCase):
    """TODO 1: symmetric integer codes and a scale."""

    def test_todo1_codes_and_scale(self):
        codes, scale = mod.quantize_symmetric([0.0, 0.25, -1.0, 1.0, 2.0], 1.0)
        self.assertEqual(codes, [0, 32, -127, 127, 127])  # 2.0 is clipped
        self.assertAlmostEqual(scale, 1.0 / 127, delta=1e-15)
        # With amax 127 the scale is exactly 1, so these are exact ties.
        codes, _ = mod.quantize_symmetric([0.5, 1.5, 2.5, -0.5, -2.5], 127.0)
        self.assertEqual(codes, [0, 2, 2, 0, -2], "ties round to the even code")

    def test_todo1_roundtrip_error_bounded(self):
        rng = random.Random(74)  # nosec B311
        values = [rng.uniform(-3.0, 3.0) for _ in range(200)]
        codes, scale = mod.quantize_symmetric(values, 3.0)
        self.assertEqual(len(codes), 200)
        self.assertTrue(all(isinstance(code, int) for code in codes))
        for value, restored in zip(values, mod.dequantize(codes, scale)):
            self.assertLessEqual(abs(value - restored), scale / 2 + 1e-12)

    def test_todo1_int4(self):
        codes, scale = mod.quantize_symmetric([0.0, 0.25, -1.0, 1.0, 2.0], 1.0, 4)
        self.assertEqual(codes, [0, 2, -7, 7, 7])
        self.assertAlmostEqual(scale, 1.0 / 7, delta=1e-15)

    def test_todo1_zero_amax(self):
        self.assertEqual(mod.quantize_symmetric([0.3, -0.2], 0.0), ([0, 0], 1.0))

    def test_todo1_invalid_args(self):
        for bits in (1, 9):
            with self.assertRaises(ValueError, msg=f"bits={bits}"):
                mod.quantize_symmetric([1.0], 1.0, bits)
        for amax in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError, msg=f"amax={amax}"):
                mod.quantize_symmetric([1.0], amax)
        for value in (math.nan, math.inf):
            for amax in (1.0, 0.0):
                with self.assertRaises(ValueError, msg=f"value={value}"):
                    mod.quantize_symmetric([value], amax)


class TestTodo2QuantizeMatrix(unittest.TestCase):
    """TODO 2: one scale per tensor, or one per output channel."""

    def test_todo2_per_tensor_one_scale(self):
        w1 = model_and_data()[0].W1
        hat, scales = mod.quantize_matrix(w1, "per_tensor")
        self.assertEqual(len(scales), 1)
        top = rd.abs_max(rd.flatten(w1))
        self.assertAlmostEqual(scales[0], top / 127, delta=1e-12)
        self.assertAlmostEqual(scales[0], 0.116091, delta=1e-6)
        self.assertEqual([len(row) for row in hat], [32] * 16)

    def test_todo2_per_channel_scales(self):
        w1 = model_and_data()[0].W1
        _, scales = mod.quantize_matrix(w1, "per_channel")
        self.assertEqual(len(scales), 16)
        for row, scale in zip(w1, scales):
            self.assertAlmostEqual(scale, rd.abs_max(row) / 127, delta=1e-12)
        # Row 3 holds the largest weight, so it also sets the per-tensor scale.
        tensor_scale = mod.quantize_matrix(w1, "per_tensor")[1][0]
        self.assertAlmostEqual(scales[3], tensor_scale, delta=1e-12)

    def test_todo2_outlier_rows_hurt_per_tensor(self):
        w1 = model_and_data()[0].W1
        tensor = mod.row_sqnr(w1, mod.quantize_matrix(w1, "per_tensor")[0])
        channel = mod.row_sqnr(w1, mod.quantize_matrix(w1, "per_channel")[0])
        mean = math.fsum(ordinary(tensor)) / 14
        self.assertAlmostEqual(mean, 16.98, delta=0.05)
        self.assertGreaterEqual(min(channel), 43.0)

    def test_todo2_errors(self):
        bad = [
            ([[1.0]], "per_row"),
            ([], "per_tensor"),
            ([[]], "per_channel"),
            ([[1.0, 2.0], [1.0]], "per_channel"),
            ([[1.0, math.nan]], "per_tensor"),
        ]
        for matrix, granularity in bad:
            with self.assertRaises(ValueError, msg=f"{matrix} {granularity}"):
                mod.quantize_matrix(matrix, granularity)
        hat, scales = mod.quantize_matrix([[0.0, 0.0], [1.0, -1.0]], "per_channel")
        self.assertEqual(hat[0], [0.0, 0.0])
        self.assertEqual(scales[0], 1.0)


class TestTodo3Calibrate(unittest.TestCase):
    """TODO 3: minmax and nearest-rank percentile calibration."""

    def test_todo3_minmax(self):
        self.assertEqual(mod.calibrate_amax([-5.0, 1.0, 2.0], "minmax"), 5.0)
        inputs = rd.flatten(model_and_data()[1]["calib_rep"])
        self.assertEqual(mod.calibrate_amax(inputs, "minmax"), 40.0)
        for method in ("minmax", "percentile"):
            self.assertEqual(mod.calibrate_amax([0.0, 0.0], method), 0.0)
            self.assertEqual(mod.calibrate_amax([-3.0, -3.0], method), 3.0)

    def test_todo3_percentile_nearest_rank(self):
        ramp = [float(v) for v in range(1, 1001)]
        for pct, expected in ((99.9, 999.0), (99.0, 990.0), (100.0, 1000.0)):
            self.assertEqual(mod.calibrate_amax(ramp, "percentile", pct), expected)
        self.assertEqual(mod.calibrate_amax([-5.0, 1.0, 2.0], "percentile", 50), 2.0)

    def test_todo3_percentile_ignores_glitches(self):
        model, data = model_and_data()
        samples = [
            (rd.flatten(data["calib_rep"]), RANGES[5][0]),
            (rd.hidden_values(model, data["calib_rep"]), RANGES[5][1]),
            (rd.flatten(data["calib_mismatch"]), RANGES[6][0]),
        ]
        for values, expected in samples:
            got = mod.calibrate_amax(values, "percentile")
            self.assertAlmostEqual(got, expected, delta=1e-6)

    def test_todo3_errors(self):
        with self.assertRaises(ValueError):
            mod.calibrate_amax([], "minmax")
        with self.assertRaises(ValueError) as caught:
            mod.calibrate_amax([1.0], "entropy")
        self.assertIn("minmax", str(caught.exception))
        self.assertIn("percentile", str(caught.exception))
        for pct in (0.0, 100.5, math.nan):
            with self.assertRaises(ValueError, msg=f"pct={pct}"):
                mod.calibrate_amax([1.0], "percentile", pct)
        for value in (math.nan, math.inf):
            with self.assertRaises(ValueError, msg=f"sample={value}"):
                mod.calibrate_amax([1.0, value], "minmax")


def wrong_at(labels, indices):
    """Predictions that are right everywhere except at `indices`."""
    return [(y + 1) % 4 if i in indices else y for i, y in enumerate(labels)]


class TestTodo4ComparePredictions(unittest.TestCase):
    """TODO 4: the accuracy gate."""

    def test_todo4_basic(self):
        labels = [0, 1, 2, 3] * 25
        report = mod.compare_predictions(
            wrong_at(labels, range(5)), wrong_at(labels, range(10)), labels
        )
        expected = {
            "baseline_acc": 95.0,
            "quant_acc": 90.0,
            "drop_points": 5.0,
            "agreement": 95.0,
            "verdict": "FAIL",
        }
        self.assertEqual({key: report.get(key) for key in expected}, expected)

    def test_todo4_boundary_and_negative_drop(self):
        labels = [0, 1, 2, 3] * 250
        base = wrong_at(labels, range(54))  # 946 correct
        edge = mod.compare_predictions(base, wrong_at(labels, range(64)), labels)
        self.assertEqual((edge["drop_points"], edge["verdict"]), (1.0, "PASS"))
        over = mod.compare_predictions(base, wrong_at(labels, range(65)), labels)
        self.assertEqual((over["drop_points"], over["verdict"]), (1.1, "FAIL"))
        better = mod.compare_predictions(base, wrong_at(labels, range(51)), labels)
        self.assertEqual((better["drop_points"], better["verdict"]), (-0.3, "PASS"))

    def test_todo4_errors(self):
        for lists in (([0], [0, 1], [0]), ([0], [0], [0, 1]), ([], [], [])):
            with self.assertRaises(ValueError, msg=str(lists)):
                mod.compare_predictions(*lists)
        with self.assertRaises(ValueError):
            mod.compare_predictions([0], [0], [0], max_drop_points=math.nan)


class TestTodo4Bench(unittest.TestCase):
    """All four TODOs together: the seven-scheme bench."""

    def test_todo4_bench_verdicts(self):
        rows = bench_rows()
        self.assertEqual([r["verdict"] for r in rows], VERDICTS)
        for row, expected in zip(rows, CORRECT):
            self.assertAlmostEqual(row["correct"], expected, delta=2)
        if module_name() == "solution":  # the reference must match exactly
            self.assertEqual([r["correct"] for r in rows], CORRECT)
            self.assertEqual([r["drop_points"] for r in rows], DROPS)
            self.assertEqual([r["agreement"] for r in rows], AGREEMENT)

    def test_todo4_bench_calibration_ranges(self):
        rows = {r["id"]: r for r in bench_rows()}
        for scheme_id, (inputs, hidden) in RANGES.items():
            self.assertAlmostEqual(rows[scheme_id]["ax"], inputs, delta=1e-6)
            self.assertAlmostEqual(rows[scheme_id]["ah"], hidden, delta=1e-6)


if __name__ == "__main__":
    if live_enabled():
        print(NO_LIVE, flush=True)
    unittest.main(argv=[a for a in sys.argv if a != "--live"], verbosity=2)
