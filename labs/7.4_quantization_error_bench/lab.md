---
title: "Build a Quantization Bench That Shows Where INT8 Loses Accuracy"
chapter: "7.4"
knowledge_items:
  - "7.4: INT8 quantization maps floating-point values to integer levels through a calibrated scaling factor; reconstruction error depends on the scale"
  - "7.4: activation and weight outliers: naive per-tensor quantization wastes quantization levels on outliers; per-channel strategies recover them"
  - "7.4: post-training quantization calibration: representative calibration data and the minmax versus 99.9th-percentile methods"
  - "7.4: FP8 E4M3 keeps a per-value exponent, giving more dynamic range than INT8 for outlier-heavy distributions"
  - "7.4: accuracy validation of a quantized model against the higher-precision baseline with a less-than-1-point degradation bar"
prerequisites:
  - "Chapter 7.4 read first (the quantization half; PagedAttention is not needed)"
  - "Comfortable reading Python functions, lists, and loops; no linear-algebra library needed"
  - "A Google account for Colab, or Python 3.10+ locally; no GPU, API key, or model backend is needed"
learning_objectives:
  - "Quantize a list of values to symmetric INT8 or INT4 codes with a scale, dequantize them, and bound the reconstruction error"
  - "Quantize a weight matrix per tensor and per channel, and use per-row SQNR to show how two outlier rows starve the other rows of levels"
  - "Calibrate static activation ranges with minmax and 99.9th-percentile methods, and show the effect of rare glitches and of mismatched calibration data"
  - "Validate seven quantization schemes against the full-precision baseline with a 1-point accuracy gate and prediction agreement, and choose one"
estimated_lab_time: "40-50 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/8.2B_circuit_breaker/lab.md"
---

# Lab 7.4: Quantization Error Bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/7.4_quantization_error_bench/lab.ipynb)

> **Synthetic data only.** Every packet, queue, and office in this lab is made
> up. Do not paste agency data into the lab or the notebook.

## Objectives

By the end of this lab you will be able to:

1. Turn a list of numbers into 8-bit or 4-bit integer codes with a scale, turn
   them back, and say how large the error can be.
2. Quantize a weight matrix with one scale or with one scale per row, and show
   with a per-row error measure how two outlier rows starve all the others.
3. Choose activation ranges from calibration data with the minmax and
   99.9th-percentile methods, and show what rare glitches and the wrong
   calibration data do.
4. Judge seven quantization schemes against the full-precision model with a
   1-point accuracy gate and prediction agreement, and pick one.

## Scenario

You are on the platform team for *FormRoute*, a fictional state licensing
office's intake system. A router model sorts application packets into four
queues, and the team will soon run a larger language model on cheaper GPUs in
INT8 or FP8. Before trusting any toolchain's calibration step, leadership wants a
bench that shows where 8-bit precision loses accuracy. Real intake data has two
traps: a few internal channels run far larger than the rest, and a corrupted
page-count field occasionally reads 40. Approve the wrong scheme and the router
silently misfiles up to one more packet in eight.

The router here has 32 input features, 16 hidden units and 4 queues
(`router_data.py`). It is a teaching stand-in for one layer of a language model,
small enough that every number can be inspected.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. It
copies this lab and installs `requirements.txt`, which needs nothing.
`labkit.doctor()` may report any model backend or none: this lab never calls a
model and needs no GPU. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** you need Python 3.10+ and nothing else.

```bash
cd labs/7.4_quantization_error_bench
python3 starter.py     # prints the guided reports and marks unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

Two ideas the bench rests on:

- **Fake quantization** (quantize, immediately dequantize, then compute in
  floating point) is how post-training quantization tools estimate the error a
  real INT8 kernel would add.
- Python floats are 64-bit, so the **FP64 baseline** here stands in for the
  chapter's FP16 baseline.

What the simulation simplifies: each activation tensor gets one static scale;
the bias stays in full precision; the FP8 simulation saturates at plus or minus
448 and gives each weight matrix and activation tensor one scale; and real
toolchains add per-token scales, SmoothQuant, or AWQ on top of what you build
here.

## We Do (Guided)

Open `starter.py`. Run each step in the notebook, or in a Python shell started in
the lab folder (`from starter import *`).

**Step 1: compare the formats.** Run `show_formats()`. FP16 reaches 65504 with a
step of about 0.001 near 1 and 0.25 near 300. FP8 E4M3 reaches 448 with a step
of 0.125 near 1 and 32 near 300 (computed live with `router_data.e4m3_round`,
which is worth reading). Symmetric INT8 reaches `amax`, whatever you choose, with
a step of `amax/127` everywhere. *Why this matters:* integer steps are uniform,
so one large value that stretches `amax` widens every step. Floating-point steps
grow with the size of the number, which is the chapter's "per-value exponent."
Symmetric INT8 uses codes -127 to 127, which is 255 levels rather than 256, so
zero is stored exactly.

**Step 2: find the two traps.** Run `show_model()`. Hidden units 3 and 11 have
weights up to 14.744 and 12.879; the other 14 rows stay between 0.434 and 0.731.
The planted model and an unplanted copy agree on all 1000 evaluation packets
(94.6% accurate). The calibration set has 512 packets (16,384 input values) with
exactly two glitches, +40 and -40 in feature 28. The last line needs TODO 3; come
back to it later. *Why this matters:* the outliers change the ranges, not the
behavior. Only quantization makes them matter.

**Step 3: see FP8 first.** Run `fp8_row_report()`. With one scale for the whole
of W1, E4M3 keeps every row between 29.9 and 33.8 dB of signal-to-quantization
noise (SQNR; higher is better, and every 10 dB is ten times less noise),
outlier rows included. *Why this matters:* a per-value exponent keeps the
relative error roughly constant. Use it as the yardstick for INT8, which will do
better than this with a well-fitted scale and much worse with a badly fitted one.

**Step 4: look at the empty bench.** Run `bench()`. Rows 1 (baseline) and 7 (FP8)
show their accuracy, with `TODO 4` where the verdict belongs. Rows 2 to 6 name
the TODO they are waiting for.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing
and 18 tests reported as `ERROR` with `NotImplementedError: TODO n`. The errors
are your worklist.

## You Do (Independent)

### Task

Implement the four functions marked TODO in `starter.py` without changing their
names or signatures. `math` is already imported, and `router_data` (as `rd`) has
`rd.abs_max`, `rd.flatten` and `rd.require_finite`, which raises `ValueError`
for NaN or infinity.

- **TODO 1,
  `quantize_symmetric(values, amax, bits=8) -> (codes, scale)`.**
  - `qmax = 2**(bits-1) - 1` and `scale = amax / qmax`.
  - Each code is `max(-qmax, min(qmax, round(v / scale)))`, a Python `int`. Use
    Python's `round`, which sends an exact tie to the even code (0.5 gives 0,
    1.5 gives 2). Values beyond plus or minus `amax` are clipped.
  - `amax == 0` returns zero codes and `scale = 1.0`.
  - Raise `ValueError` if `bits` is not 2 to 8, if `amax` is negative, NaN or
    infinite, or if any value is NaN or infinite.
- **TODO 2, `quantize_matrix(W, granularity, bits=8) -> (W_hat, scales)`.**
  - Return the dequantized matrix (same shape as `W`) and a list of scales.
  - `"per_tensor"`: one `amax` over all entries, and one scale.
  - `"per_channel"`: one `amax` per row (output channel), and one scale per row.
  - Use the provided `fake_quant`, which wraps TODO 1. An all-zero row gets
    scale 1.0.
  - Raise `ValueError` for an unknown granularity, an empty matrix (no rows, or
    no columns as in `[[]]`), ragged rows, or non-finite entries.
- **TODO 3, `calibrate_amax(samples, method, pct=99.9) -> amax`.**
  - `"minmax"`: the largest absolute value.
  - `"percentile"`: the nearest rank over absolute values.
    `a = sorted(abs(v) for v in samples)`,
    `k = max(1, math.ceil(pct * len(a) / 100 - 1e-9))`, and return `a[k-1]`.
  - Raise `ValueError` for empty or non-finite samples, an unknown method (the
    message names both supported methods), or `pct` outside (0, 100] (NaN counts
    as outside).
- **TODO 4,
  `compare_predictions(baseline, quantized, labels, max_drop_points=1.0) -> dict`.**
  - `baseline` and `quantized` are predicted queues; `labels` are the true ones.
  - Return `baseline_acc` and `quant_acc` (percent correct, 1 decimal);
    `drop_points`, which is
    `round(100.0 * (n_base_correct - n_quant_correct) / n, 1)`; `agreement`
    (percent of positions where the two prediction lists match, 1 decimal); and
    `verdict`, which is `"PASS"` if `drop_points <= max_drop_points`, else
    `"FAIL"`.
  - Raise `ValueError` if the three lengths differ, the lists are empty, or
    `max_drop_points` is not finite.

Then run `row_report()`, `bench()` and `activation_report()`.

- `row_report()` shows each W1 row's error with one scale and with one per row.
- `bench()` runs seven schemes. The gate is this lab's reading of the chapter's
  bar: **PASS** when accuracy drops by at most 1.0 point. A negative drop means
  the quantized model got a few more packets right by luck, not that it is
  better.
- `activation_report()` quantizes one activation tensor at a time in rows 4 to 6,
  so you can see which one causes each loss.

### Hint Ladder

**Hint 1 (Gentle):** A scale is a promise: every value up to `amax` gets a slot
no wider than `scale`. Who sets `amax`, and what happens to everyone else when
one value is huge, or when `amax` is too small for production?

**Hint 2 (Moderate):**
- TODO 1 is three operations: divide, round, and clamp. Check the arguments
  first.
- TODO 2's two granularities differ only in where `amax` comes from.
- TODO 3 sorts the absolute values; the rank formula is in the task.
- TODO 4 counts with `zip`, works from integer counts, and rounds last.

**Hint 3 (Strong):**
- TODO 1: check `bits` and `amax` (`math.isfinite(amax) and amax >= 0`), then
  call `rd.require_finite(values)`. After that:
  `if amax == 0: return [0] * len(values), 1.0`, `s = amax / qmax`, and
  `return [max(-qmax, min(qmax, round(v / s))) for v in values], s`.
- TODO 2: `amaxes = [rd.abs_max(rd.flatten(W))] * len(W)` or
  `[rd.abs_max(row) for row in W]`. Then
  `W_hat = [fake_quant(r, a, bits) for r, a in zip(W, amaxes)]`. A scale is
  `quantize_symmetric([], a, bits)[1]`; per tensor there is only one.
- TODO 3: raise for a bad method, empty list or bad `pct` before sorting
  (`not 0 < pct <= 100` also catches NaN). `"minmax"` is `a[-1]`.
- TODO 4: `nb = sum(p == y for p, y in zip(baseline, labels))`, and the same for
  the quantized list. A negative drop is still a PASS. Then count `agreement`.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

In Colab, run `!python3 test_lab.py`.

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 22 tests` and `OK`, with no edits to
      `test_lab.py`.
- [ ] The `bench()` verdicts read, from row 1 to row 7: BASELINE, FAIL, PASS,
      FAIL, PASS, FAIL, PASS. Row 5 shows 94.6% accuracy, a 0.0 drop, and 98.1%
      agreement.
- [ ] `row_report()` shows 14.9 to 18.6 dB per tensor on the 14 ordinary rows,
      and at least 43.5 dB on every row per channel.
- [ ] `python3 test_lab.py --live` (in Colab: `%run test_lab.py --live`) prints
      `No live-model checks in this lab (T0); Layer 1 is the full check.` and
      then the same 22 passing tests.

Failing tests are named after their TODO: `test_todo1_*` checks TODO 1, and so
on. The `TestTodo4Bench` tests need all four.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The "Analyst path" cell runs
the reference solution and prints the seven-scheme bench and the
one-tensor-at-a-time table. Read them and answer:

1. Which INT8 scheme would you approve?
2. Rows 5 and 6 use the same format and the same method, yet row 6 drops 12.4
   points. Why?
3. Row 4 uses minmax, which never clips the calibration data. Why does it fail?

<details>
<summary>Answers</summary>

1. Row 5, per-channel weights with 99.9th-percentile activations: 94.6%
   accuracy, 0.0 drop, 98.1% agreement. (Row 3 passes too, but it quantizes only
   the weights.) Row 7, FP8, also passes if your hardware supports FP8.
2. Only the calibration data changed. The mismatched intake channel runs at
   0.35 times the production scale, so the input range came out as 0.75 instead
   of 2.17 and production inputs were clipped. Quantizing the inputs alone with
   that range costs 11.7 of the 12.4 points.
3. Losing resolution, not clipping. One glitched packet passes through an outlier
   hidden unit and produces a hidden value of 182.96. Minmax makes that the
   hidden range (the percentile range is 43.10), so every hidden step is 4.2
   times wider and ordinary values lose their precision: 6.4 points on its own.
   The input range also grew 18 times, from 2.17 to 40, but that alone costs only
   0.1 points. The tensor that looks worst is not always the one that hurts, so
   measure them one at a time.

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the tables your run printed and nothing else: "Here is a
table comparing seven 8-bit quantization schemes for a small classifier against
its full-precision baseline. As my advisor, which scheme should we approve, what
should our calibration-data policy say, and what one check should we run before
each model update?"

## Independent challenge (optional, no solution provided)

1. **A real INT8 model.** On a Colab T4 (free GPU access is not guaranteed),
   follow the Hugging Face bitsandbytes guide below. Load a small ungated model
   with `BitsAndBytesConfig(load_in_8bit=True)` and compare
   `get_memory_footprint()` and greedy outputs on five synthetic prompts with the
   same model in FP16. No notebook cell is provided.
2. **Entropy calibration.** Add KL-divergence calibration (Wu et al. describe it
   as TensorRT's default) for the hidden values and compare it with the
   percentile.
3. **SmoothQuant-style migration.** Divide hidden unit `h_j` by
   `s_j = sqrt(max|h_j| / max|W2[:, j]|)`, multiply column `j` of W2 by `s_j`,
   and rerun row 4. Then try zero-point (asymmetric) codes on the non-negative
   `h`.
4. **INT4.** Compare one INT4 scale per row with one per group of 8 columns.
5. **PagedAttention.** For the chapter's sequences of 5, 100, 50 and 10 tokens,
   count blocks and wasted slots with 16-, 64- and 128-token blocks, and compare
   with reserving 2048 tokens each.

## Key Points

- Symmetric INT8 stores `round(x / scale)` in -127 to 127. Inside the range the
  error is at most half a step; values beyond `amax` are clipped.
- One outlier row sets the per-tensor scale for every row. Here each of the 14
  ordinary rows is squeezed into at most 12 of the 255 codes (row 8 uses only -3
  to 4), and the model loses 1.2 points. Per-channel scales lift those rows from
  about 17 dB to about 46 dB.
- Minmax lets two glitches among 16,384 input values set the ranges: the input
  step grows 18 times, and one of them, amplified by an outlier hidden unit,
  makes the hidden step 4.2 times wider. The row loses 7.5 points, mostly through
  the hidden range. The 99.9th percentile ignores both glitches (0.0 drop).
- Calibration data matters as much as the method. A mismatched intake channel
  clips 27.9% of production input values and loses 12.4 points, the worst row on
  the bench.
- FP8 E4M3 passes even with minmax ranges (0.3 drop), but it needs FP8 hardware.
  TensorRT-LLM's support matrix lists FP8 for Ada and Hopper GPUs and not for
  Ampere, so the chapter's "Hopper only" is out of date.
- Gate on the accuracy drop, then read agreement: a net drop of -0.3 still
  changed 7 of 1000 decisions.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Quantize, dequantize, bound the error | 7.4: INT8 maps floats to integer levels through a calibrated scale | We Do, Step 1; You Do, TODO 1 | `test_lab.py::TestTodo1QuantizeSymmetric` (all 5) |
| Per-tensor versus per-channel on outlier rows | 7.4: per-tensor wastes levels on outliers; per-channel | We Do, Steps 2 and 3; You Do, TODO 2; `row_report()` | `test_lab.py::TestTodo2QuantizeMatrix` (all 4); Self-Check `row_report()` line |
| Calibrate with minmax and percentile, representative versus mismatched | 7.4: PTQ calibration data and methods | You Do, TODO 3; bench rows 4 to 6; `activation_report()` | `test_lab.py::TestTodo3Calibrate` (all 4); `TestTodo4Bench.test_todo4_bench_calibration_ranges` |
| Validate seven schemes and choose one | 7.4: accuracy validation against the baseline; FP8 E4M3 dynamic range | We Do, Steps 3 and 4; You Do, TODO 4; `bench()` | `test_lab.py::TestTodo4ComparePredictions` (all 3); `TestTodo4Bench.test_todo4_bench_verdicts`; `TestGuided.test_fp8_scheme_runs_without_todos` |

## Further reading

- Hao Wu et al., "Integer Quantization for Deep Learning Inference: Principles
  and Empirical Evaluation," <https://arxiv.org/abs/2004.09602>. Scales, zero
  points, and calibration methods.
- Paulius Micikevicius et al., "FP8 Formats for Deep Learning,"
  <https://arxiv.org/abs/2209.05433>. The E4M3 and E5M2 formats.
- Tim Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication for Transformers
  at Scale," <https://arxiv.org/abs/2208.07339>. Handling outlier features.
- Guangxuan Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training
  Quantization for Large Language Models," <https://arxiv.org/abs/2211.10438>.
- NVIDIA Model Optimizer, "ONNX Quantization,"
  <https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html>.
- NVIDIA TensorRT-LLM, "Support Matrix,"
  <https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html>.
- Hugging Face Transformers, "Bitsandbytes,"
  <https://huggingface.co/docs/transformers/quantization/bitsandbytes>.
