# Lab 7.4: Quantization Error Bench

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rUf1aSzaPoBHaCTZWuWST0cbKbyZb10_)

**Open the lab in Colab: https://colab.research.google.com/drive/1rUf1aSzaPoBHaCTZWuWST0cbKbyZb10_**

The live lab runs there: a hosted notebook with the FormRoute scenario, the four guided We Do steps (compare the formats, find the two traps, see FP8 first, and look at the empty bench), a checkpoint, the four TODOs with the full task and a hint ladder, the reports cell, the self-check, an analyst path with answers, a marked reference solution, and the independent challenge.

> **Synthetic data only.** Every packet, queue, and office in this lab is made up. Do not paste agency data into the lab or the notebook.

## What you will learn

You are on the platform team for *FormRoute*, a fictional state licensing office's intake system. A router model sorts application packets into four queues, and the team will soon run a larger language model on cheaper GPUs in INT8 or FP8. Before trusting any toolchain's calibration step, leadership wants a bench that shows where 8-bit precision loses accuracy. The intake data has two traps: a few internal channels run far larger than the rest, and a corrupted page-count field occasionally reads 40. You build the bench and decide which quantization scheme to approve:

1. Turn a list of numbers into 8-bit or 4-bit integer codes with a scale, turn them back, and say how large the error can be.
2. Quantize a weight matrix with one scale or with one scale per row, and show with a per-row error measure how two outlier rows starve all the others.
3. Choose activation ranges from calibration data with the minmax and 99.9th-percentile methods, and show what rare glitches and the wrong calibration data do.
4. Judge seven quantization schemes against the full-precision model with a 1-point accuracy gate and prediction agreement, and pick one.

Estimated time: 40-50 minutes. Status in `lab.md`: `maturity: draft`. No GPU, API key, or model call is needed: the four TODOs and the self-check run offline with the Python standard library.

## Run it in Colab

1. Open the link above and choose **Runtime > Run all** (or run the setup cell, then the rest in order). The setup cell sparse-clones this repo (`labs/_kit` and this lab) and checks that the lab files arrived, so re-running it is safe and keeps your edits to `starter.py`.
2. No key is needed. `requirements.txt` has no third-party dependencies. The setup cell uses a call budget of 0; `labkit.doctor()` may report any model backend or none, and this lab never calls a model.
3. Open the Files pane, go to `repo/labs/7.4_quantization_error_bench/`, edit `starter.py` (TODO 1 `quantize_symmetric`, TODO 2 `quantize_matrix`, TODO 3 `calibrate_amax`, TODO 4 `compare_predictions`), and re-run the reports cell after each change.
4. Self-check (offline): `!python3 test_lab.py`. Before editing, expect `Ran 22 tests` and `FAILED (errors=18)` (the 4 guided tests pass; the 18 errors are your worklist); when finished, `Ran 22 tests` and `OK`.
5. This lab has no live-model checks: `%run test_lab.py --live` prints `No live-model checks in this lab (T0); Layer 1 is the full check.` and runs the same 22 tests.
6. The Colab machine is temporary: download `starter.py` when you finish.

## Run it locally (offline)

From a clone of this repo (so `labs/_kit` exists), Python 3.10+:

```bash
cd labs/7.4_quantization_error_bench
pip install -r requirements.txt              # nothing to install; standard library only
python3 starter.py                          # walks through the We Do steps, then lists unfinished TODOs
python3 test_lab.py                         # self-check, offline
LAB_MODULE=solution python3 test_lab.py     # check the reference solution
```

## Files in this folder

| File | What it is |
| --- | --- |
| [`lab.md`](lab.md) | The full lab text: objectives, scenario, setup, We Do, You Do, hints, self-check, analyst path, independent challenge |
| [`lab.ipynb`](lab.ipynb) | Short official notebook shipped in the repo (GitHub bootstrap). The [hosted Colab](https://colab.research.google.com/drive/1rUf1aSzaPoBHaCTZWuWST0cbKbyZb10_) is the live, more complete walkthrough |
| [`starter.py`](starter.py) | Your working copy: the four TODO functions, plus provided helpers (`dequantize`, `fake_quant`) and report wrappers |
| [`solution.py`](solution.py) | Reference implementation. Try to pass the tests with your own code first |
| [`test_lab.py`](test_lab.py) | Self-check: 22 offline tests (4 guided, 5 for TODO 1, 4 for TODO 2, 4 for TODO 3, 3 for TODO 4, 2 for the bench verdicts). No live-model tests |
| [`router_data.py`](router_data.py) | Provided: the router model, the planted outlier rows, the calibration sets (representative, with two glitches, and mismatched), the evaluation packets, and the FP8 E4M3 simulation |
| [`bench_report.py`](bench_report.py) | Provided: the seven-scheme bench and the printed reports |
| [`requirements.txt`](requirements.txt) | No third-party dependencies (standard library only, Python 3.10+) |
