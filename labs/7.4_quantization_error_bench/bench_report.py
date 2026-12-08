"""
Chapter 7.4 Lab: the bench and its printed reports (provided, do not edit).

starter.py and solution.py call these functions and pass themselves in as `impl`,
so every report that needs a quantizer or a gate uses *your* code. A report that
reaches an unfinished TODO says so instead of crashing.
"""

# W and W_hat are the usual names for weight matrices.
# pylint: disable=invalid-name

from __future__ import annotations

import struct
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import router_data as rd

KEYS = ("id", "label", "weights", "acts", "calib")
SCHEMES = [
    dict(zip(KEYS, row))
    for row in [
        (1, "baseline", None, None, "calib_rep"),
        (2, "per-tensor weights", "per_tensor", None, "calib_rep"),
        (3, "per-channel weights", "per_channel", None, "calib_rep"),
        (4, "+ minmax activations", "per_channel", "minmax", "calib_rep"),
        (5, "+ p99.9 activations", "per_channel", "percentile", "calib_rep"),
        (6, "+ p99.9, wrong data", "per_channel", "percentile", "calib_mismatch"),
        (7, "FP8 E4M3", "fp8", "fp8_minmax", "calib_rep"),
    ]
]
WEIGHT_NAMES = {
    None: "FP64",
    "per_tensor": "INT8 per-tensor",
    "per_channel": "INT8 per-channel",
    "fp8": "FP8 per-tensor",
}
ACT_NAMES = {
    "minmax": "INT8 minmax",
    "percentile": "INT8 p99.9",
    "fp8_minmax": "FP8 minmax",
}


def row_sqnr(W: rd.Matrix, W_hat: rd.Matrix) -> List[float]:
    """SQNR in dB for each row of a matrix."""
    return [rd.sqnr_db(row, hat) for row, hat in zip(W, W_hat)]


def _correct(preds: List[int], labels: List[int]) -> int:
    return sum(p == y for p, y in zip(preds, labels))


def run_scheme(  # pylint: disable=too-many-locals
    impl: Any, model: rd.Model, data: Dict[str, Any], scheme: Dict[str, Any]
) -> Dict[str, Any]:
    """Apply one scheme and predict every evaluation packet."""
    weights, acts = scheme["weights"], scheme["acts"]
    used = model
    if weights == "fp8":
        pair = []
        for matrix in (model.W1, model.W2):
            top = rd.abs_max(rd.flatten(matrix))
            pair.append([rd.fp8_fake_quant(row, top) for row in matrix])
        used = rd.Model(pair[0], pair[1], model.b2)
    elif weights is not None:
        w1, w2 = (impl.quantize_matrix(m, weights)[0] for m in (model.W1, model.W2))
        used = rd.Model(w1, w2, model.b2)
    ax = ah = None
    x_q: Optional[rd.VectorOp] = None
    h_q: Optional[rd.VectorOp] = None
    if acts is not None:  # static ranges, fixed from calibration data beforehand
        calib = data[scheme["calib"]]
        xs, hs = rd.flatten(calib), rd.hidden_values(model, calib)
        if acts == "fp8_minmax":
            ax, ah = rd.abs_max(xs), rd.abs_max(hs)
            x_q = partial(rd.fp8_fake_quant, amax=ax)
            h_q = partial(rd.fp8_fake_quant, amax=ah)
        else:
            ax = impl.calibrate_amax(xs, acts)
            ah = impl.calibrate_amax(hs, acts)
            x_q = partial(impl.fake_quant, amax=ax)
            h_q = partial(impl.fake_quant, amax=ah)
    packets, labels = data["eval"]
    preds = rd.predict_all(used, packets, x_q, h_q)
    return {"preds": preds, "correct": _correct(preds, labels), "ax": ax, "ah": ah}


def bench(
    impl: Any,
    model: Optional[rd.Model] = None,
    data: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run all seven schemes against the baseline; unfinished TODOs are marked."""
    model = model or rd.build_model()
    data = data or rd.datasets()
    labels = data["eval"][1]
    baseline = run_scheme(impl, model, data, SCHEMES[0])["preds"]
    rows = []
    for scheme in SCHEMES:
        blank = ("preds", "correct", "ax", "ah", "acc")
        gate = ("drop_points", "agreement", "verdict")
        row: Dict[str, Any] = {**scheme, **dict.fromkeys(blank + gate + ("todo",))}
        try:
            row.update(run_scheme(impl, model, data, scheme))
            row["acc"] = round(100.0 * row["correct"] / len(labels), 1)
            report = impl.compare_predictions(baseline, row["preds"], labels)
            row.update({key: report[key] for key in gate})
            if scheme["id"] == 1:
                row["verdict"] = "BASELINE"
        except NotImplementedError as exc:
            row["todo"] = str(exc)
        rows.append(row)
    if verbose:
        _print_bench(rows)
    return rows


def _print_bench(rows: List[Dict[str, Any]]) -> None:
    line = "{:<2}{:<22}{:<18}{:<28}{:>6}{:>9}{:>8}  {}"
    head = ("#", "scheme", "weights", "activations (calibration)")
    print(line.format(*head, "acc %", "drop pts", "agree %", "verdict"))
    for r in rows:
        acts = "FP64"
        if r["acts"]:
            acts = f"{ACT_NAMES[r['acts']]} ({r['calib']})"
        acc = "-" if r["acc"] is None else f"{r['acc']:.1f}"
        drop, agree, verdict = "-", "-", r["todo"]
        if r["todo"] and r["acc"] is not None:
            drop = r["todo"]
        elif not r["todo"]:
            drop = "-" if r["id"] == 1 else f"{r['drop_points']:.1f}"
            agree, verdict = f"{r['agreement']:.1f}", r["verdict"]
        cells = (r["id"], r["label"], WEIGHT_NAMES[r["weights"]], acts)
        print(line.format(*cells, acc, drop, agree, verdict))


def _step_near(value: float, rounder: Callable[[float], float]) -> float:
    """Gap from the representable number at `value` to the next one up."""
    base, step = rounder(value), 2.0**-24
    while rounder(base + step) != base + step:
        step *= 2
    return step


def show_formats() -> None:
    """We Do 1: how far apart neighboring numbers are in each format."""

    def fp16(v: float) -> float:
        return struct.unpack("<e", struct.pack("<e", v))[0]

    line = "{:<16}{:>5}{:>15}{:>15}{:>15}"
    head = ("format", "bits", "largest value", "step near 1", "step near 300")
    print(line.format(*head))
    rows = [("FP16", 16, "65504", fp16), ("FP8 E4M3", 8, "448", rd.e4m3_round)]
    for name, bits, largest, rounder in rows:
        steps = (f"{_step_near(v, rounder):g}" for v in (1.0, 300.0))
        print(line.format(name, bits, largest, *steps))
    print(line.format("INT8 symmetric", 8, "amax", "amax/127", "amax/127"))
    print("INT8 codes run from -127 to 127 (255 levels), so 0.0 is stored exactly.")
    for amax in (2.0, 40.0):
        print(f"  INT8 with amax = {amax:g}: every step is {amax / 127:.4f}")


def show_model(impl: Any) -> None:  # pylint: disable=too-many-locals
    """We Do 2: the outlier rows, and the calibration data's two glitches."""
    model, plain, data = rd.build_model(), rd.build_model(plant=False), rd.datasets()
    print("Largest |weight| in each W1 row (hidden unit):")
    for i, row in enumerate(model.W1):
        mark = "  <- planted outlier" if i in rd.PLANTED_ROWS else ""
        print(f"  row {i:>2}: {rd.abs_max(row):>7.3f}{mark}")
    packets, labels = data["eval"]
    preds = rd.predict_all(model, packets)
    same = _correct(preds, rd.predict_all(plain, packets))
    acc = 100.0 * _correct(preds, labels) / len(labels)
    print(f"Planted and unplanted predictions agree: {same}/{len(labels)}")
    print(f"Full-precision baseline accuracy: {acc:.1f}%")
    calib = data["calib_rep"]
    count = len(rd.flatten(calib))
    print(f"calib_rep: {len(calib)} packets, {count:,} input values")
    for i, x in enumerate(calib):
        for j, v in enumerate(x):
            if abs(v) >= rd.GLITCH:
                print(f"  glitch: packet {i}, feature {j}, value {v:+.1f}")
    try:
        mismatch = rd.flatten(data["calib_mismatch"])
        narrow = impl.calibrate_amax(mismatch, "percentile")
        seen = rd.flatten(packets)
        share = 100.0 * sum(abs(v) > narrow for v in seen) / len(seen)
        print(f"calib_mismatch p99.9 input range: {narrow:.6f}")
        print(f"  eval input values beyond it (they would clip): {share:.1f}%")
    except NotImplementedError as exc:
        print(f"calib_mismatch p99.9 input range: needs {exc}")


def fp8_row_report() -> None:
    """We Do 3: FP8 error on each W1 row, outlier rows included."""
    w1 = rd.build_model().W1
    top = rd.abs_max(rd.flatten(w1))
    ratios = row_sqnr(w1, [rd.fp8_fake_quant(row, top) for row in w1])
    print("FP8 E4M3, one scale for all of W1:")
    for i, db in enumerate(ratios):
        mark = "  <- planted outlier" if i in rd.PLANTED_ROWS else ""
        print(f"  row {i:>2}: SQNR {db:5.1f} dB{mark}")
    print(f"All rows: {min(ratios):.1f} to {max(ratios):.1f} dB")


def row_report(impl: Any) -> None:
    """After TODO 2: per-row error, one INT8 scale versus one scale per row."""
    w1 = rd.build_model().W1
    try:
        tensor = row_sqnr(w1, impl.quantize_matrix(w1, "per_tensor")[0])
        channel = row_sqnr(w1, impl.quantize_matrix(w1, "per_channel")[0])
        top = rd.abs_max(rd.flatten(w1))
        codes = [impl.quantize_symmetric(row, top)[0] for row in w1]
    except NotImplementedError as exc:
        print(f"row_report: {exc} is not finished")
        return
    line = "{:>3}  {:<20}{:>15}{:>17}  {}"
    head = ("row", "per-tensor codes", "per-tensor dB", "per-channel dB", "")
    print(line.format(*head))
    for i, row in enumerate(codes):
        span = f"{min(row)} to {max(row)}"
        mark = "planted" if i in rd.PLANTED_ROWS else ""
        print(line.format(i, span, f"{tensor[i]:.1f}", f"{channel[i]:.1f}", mark))
    rest = [db for i, db in enumerate(tensor) if i not in rd.PLANTED_ROWS]
    print(f"Ordinary rows, per-tensor: {min(rest):.1f} to {max(rest):.1f} dB")
    print(f"Every row, per-channel: at least {min(channel):.1f} dB")


def activation_report(impl: Any) -> None:  # pylint: disable=too-many-locals
    """After TODO 3: which activation range costs the accuracy in rows 4 to 6?"""
    model, data = rd.build_model(), rd.datasets()
    packets, labels = data["eval"]
    base = _correct(rd.predict_all(model, packets), labels)
    lines = []
    try:
        w1, w2 = (
            impl.quantize_matrix(m, "per_channel")[0] for m in (model.W1, model.W2)
        )
        used = rd.Model(w1, w2, model.b2)
        for scheme in SCHEMES[3:6]:
            result = run_scheme(impl, model, data, scheme)
            ax, ah = result["ax"], result["ah"]
            x_q = partial(impl.fake_quant, amax=ax)
            h_q = partial(impl.fake_quant, amax=ah)
            counts = (
                _correct(rd.predict_all(used, packets, x_q=x_q), labels),
                _correct(rd.predict_all(used, packets, h_q=h_q), labels),
                result["correct"],
            )
            drops = [f"{100.0 * (base - n) / len(labels):.1f}" for n in counts]
            ranges = (f"{ax:.2f}", f"{ax / 127:.4f}", f"{ah:.2f}", f"{ah / 127:.4f}")
            lines.append((scheme["id"], *ranges, *drops))
    except NotImplementedError as exc:
        print(f"activation_report: {exc} is not finished")
        return
    print("Rows 4 to 6, quantizing one activation tensor at a time")
    print("(per-channel INT8 weights; drop is in points against the baseline):")
    line = "{:>2}{:>12}{:>8}{:>13}{:>8}{:>14}{:>13}{:>7}"
    head = ("#", "input amax", "step", "hidden amax", "step")
    print(line.format(*head, "drop: inputs", "drop: hidden", "both"))
    for cells in lines:
        print(line.format(*cells))


def todo_status(impl: Any) -> None:
    """Which TODOs still raise NotImplementedError."""
    probes: List[Tuple[str, Callable[[], Any]]] = [
        ("quantize_symmetric", lambda: impl.quantize_symmetric([1.0], 1.0)),
        ("quantize_matrix", lambda: impl.quantize_matrix([[1.0]], "per_tensor")),
        ("calibrate_amax", lambda: impl.calibrate_amax([1.0], "minmax")),
        ("compare_predictions", lambda: impl.compare_predictions([0], [0], [0])),
    ]
    for number, (name, probe) in enumerate(probes, start=1):
        try:
            probe()
            state = "written (check it with test_lab.py)"
        except NotImplementedError as exc:
            # One function may call another: name the one that actually stopped.
            own = str(exc) == f"TODO {number}"
            state = "not written yet" if own else f"waiting on {exc}"
        print(f"TODO {number} {name}: {state}")


def main(impl: Any) -> None:
    """The We Do reports, the bench, and the TODO list."""
    show_formats()
    print()
    show_model(impl)
    print()
    fp8_row_report()
    print()
    row_report(impl)
    print()
    bench(impl)
    print()
    activation_report(impl)
    print()
    todo_status(impl)
