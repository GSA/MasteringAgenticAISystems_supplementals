---
title: "Pick a TensorRT-LLM Serving Configuration from a Benchmark Ledger"
chapter: "4.6"
knowledge_items:
  - "4.6: precision reduction (FP32, FP16, 8-bit, 4-bit weights) and quantized KV cache, and their effect on per-GPU memory"
  - "4.6: KV cache memory in multi-user serving: paged allocation and max batch and sequence settings set concurrent-request capacity"
  - "4.6: tensor parallelism for models that exceed one GPU, trading GPUs and communication latency for memory headroom"
  - "4.6: engine portability: engines are GPU-architecture specific and must be built for each target platform"
  - "4.6: accuracy-performance trade-off: calibration data must match the production distribution, so judge quantized builds on production-like evaluation"
  - "4.6: when to apply TensorRT-LLM optimization: latency-sensitive versus high-throughput deployments"
prerequisites:
  - "Chapter 4.6 read first (the TensorRT-LLM half; the Fleet Command half is not needed)"
  - "Comfortable reading Python functions, dicts, and a table of numbers"
  - "A Google account for Colab, or Python 3.10+ locally; no GPU, API key, or TensorRT-LLM install is needed for any graded part"
learning_objectives:
  - "Compute per-GPU weight memory, KV-cache bytes per token, the KV pool, and concurrent-sequence capacity for a serving configuration, and reproduce every out-of-memory verdict in a benchmark ledger"
  - "Name the blockers that stop a recorded configuration from running on a target GPU: architecture mismatch and unsupported precision"
  - "Recommend a configuration under latency, capacity, and production-accuracy constraints, with a logged reason for every rejected configuration"
  - "Explain why a latency-first and a throughput-first workload choose different configurations from the same ledger"
estimated_lab_time: "30-40 minutes"
frameworks:
  - "none, Python 3.10+ standard library only"
maturity: "draft"
related_reference_lab: "labs/3.2_repeated_trial_reliability/lab.md"
---

# Lab 4.6: Pick a TensorRT-LLM Serving Configuration

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GSA/MasteringAgenticAISystems_supplementals/blob/master/labs/4.6_trtllm_config_recommender/lab.ipynb)

> **Synthetic data only.** The agency, workloads, models and GPU profiles in this
> lab are made up. Do not paste agency data into the lab, a prompt, or the
> notebook.

## Objectives

By the end of this lab you will be able to:

1. Work out how much GPU memory a serving setup needs for the model weights and
   for the conversation cache, how many users it can hold at once, and which
   benchmarked setups run out of memory.
2. Say why a result measured on one GPU type cannot be used on another.
3. Pick a setup that meets limits on speed, capacity and accuracy, and record
   why every other setup lost.
4. Explain why a chat service and an overnight job choose different setups from
   the same benchmark results.

## Scenario

You are on the AI platform team for *CareerLink Assist*, a fictional state
workforce help-desk agent. Last quarter the team benchmarked 22 TensorRT-LLM
serving configurations for two models on three GPU types, and the results sit in
one ledger. Now three workloads need a configuration by Friday: the interactive
help desk, an overnight batch that summarizes case notes, and a policy-review
assistant on a 70-billion-parameter model. Pick by headline throughput and you
ship a chat that feels sluggish, a quantized model that misreads real applicant
questions, or a build that will not even load on the servers you own.

## Setup

**In Colab (recommended):** click the badge above and run the first cell. No
graded part needs a model. The Colab machine is temporary, so download your
`starter.py` when you finish.

**Locally:** you need Python 3.10+ and this repository's `labs/` folder. There
is nothing to install for the graded parts.

```bash
cd labs/4.6_trtllm_config_recommender
python3 starter.py     # walks through the We Do steps, then shows unfinished TODOs
python3 test_lab.py    # run the self-check now, before changing anything
```

The one optional model step needs a backend from `labs/_kit/README.md`. Locally,
also run `pip install -r ../_kit/requirements.txt`.

> **Every number in `data/ledger.json` is synthetic and illustrative, generated
> by the rule in `data/ABOUT.md`. It is not a measurement of any real GPU or
> TensorRT-LLM release.**

The chapter describes building TensorRT engines; current TensorRT-LLM releases
run on a PyTorch backend without an engine file, but the same settings still
decide memory and speed. The ledger's column names are the lab's own. The
closest current settings are `tensor_parallel_size` (`tp`), `max_batch_size`,
`max_seq_len`, and `KvCacheConfig` with its `dtype` and
`free_gpu_memory_fraction` (checked against NVIDIA's documentation on
2026-12-07).

## We Do (Guided)

About 8 minutes. Run each step in the notebook, or in a Python shell started in
the lab folder (`from starter import *`).

**Step 1: read the ledger.** Run `show_ledger(load_ledger())`. It prints 22
rows: the configuration, its status, p95 inter-token latency (ITL), tokens per
second per GPU, and the accuracy drop against FP16 on a production-like and a
generic test set. *Why this matters:* teams decide from ledgers like this one.
Three runs already failed (E10 `unsupported_precision`, E14 `oom`, E19
`kv_insufficient`), and the two accuracy columns do not always agree.

**Step 2: check the chapter's weight arithmetic.** Run
`weights_gb(7, "fp32")` (28.0), `weights_gb(70, "fp32")` (280.0), and
`weights_gb(70, "fp16", tp=4)` (35.0). *Why this matters:* weight memory is
parameters × bytes per weight ÷ the number of GPUs sharing them. So a 70B model
needs 280 GB in FP32; the chapter's "140GB FP32" is really the FP16 figure.

**Step 3: try to move a result to another GPU.** Run
`deploy_blockers(rec("E04"), "ampere-80")`. It returns two blockers: E04 was
built for `sm89`, and its FP8 weights need `sm89` or newer. Then run it for E09,
which was benchmarked on `ampere-80`: it returns `[]`. *Why this matters:* this
is the chapter's story of an engine built on an RTX 4090 and shipped to an A100.
Even without an engine file, a benchmark row is evidence only for its own GPU
architecture. The minimum-architecture table in `ledger_data.py` is a
simplification of NVIDIA's support matrix, which also varies by model.

**Checkpoint:** `python3 test_lab.py` shows the four `TestGuided` tests passing,
12 tests reported as `ERROR` with `NotImplementedError: TODO n`, and one
`TestLive` test skipped. The errors are your worklist.

## You Do (Independent)

### Task

Implement TODO 1 and TODO 2 in `starter.py`. Keep the names and signatures:
`test_lab.py` calls them directly. Constants come from `ledger_data.py`. Units
are decimal: 1 GB = 10⁹ bytes.

**TODO 1, part 1: `kv_bytes_per_token(model, kv_dtype, tp=1) -> int`.** The bytes
one token of one sequence takes in the KV cache of one GPU:
2 (keys and values) × `layers` × (`kv_heads` ÷ `tp`) × `head_dim` ×
`KV_BYTES[kv_dtype]`. Use `kv_heads`, not `heads`: grouped-query attention stores
fewer KV heads than it has attention heads. Raise `ValueError` if `tp` does not
divide `kv_heads` (a lab simplification) or the dtype is unknown.

**TODO 1, part 2: `memory_budget(model, cfg, gpu) -> Budget`.** `cfg` has the
keys `precision`, `kv_cache_dtype`, `tp`, `max_batch_size`, `max_seq_len` and
`paged_kv`, so a ledger record works as `cfg`.

1. Weights per GPU: `weights_gb(params_b, precision, tp)`.
2. Free memory: `memory_gb` − weights − `RESERVE_GB` (3.0). If it is zero or
   less, the verdict is `"oom"`, and the pool, full-length sequences and
   concurrency are all 0.
3. KV pool: `KV_FRACTION` (0.9) × free memory, in GB.
4. `max_seqs_at_max_len`: how many sequences of `max_seq_len` tokens fit in the
   pool (round down). If none fits, the verdict is `"kv_insufficient"`,
   otherwise `"fits"`.
5. `concurrency`: the smaller of `max_batch_size` and the number of sequences
   that fit when each one holds L tokens (round down). Paged cache: L is the
   smaller of `AVG_SEQ_LEN` (1,280) and `max_seq_len`. Not paged: L is
   `max_seq_len`, reserved whether it is used or not. (Compute it for a
   `kv_insufficient` build too: E19 could hold 15 average-length sequences but
   not one at its own 65,536-token limit.)

One test applies your first function to the chapter's "per request" claim: a
Llama-2-7B-shaped model (`CLAIM_7B_MHA`) at FP16 holding 2,048 tokens needs
about 1.07 GB, less than the chapter's 2–4 GB.

**TODO 2: `recommend(ledger, need) -> Recommendation`.** For each record whose
`model` equals `need.model`, collect its reasons for rejection in this order:

1. `"blocked: " + b` for each `b` in `deploy_blockers(record, need.gpu)`.
2. If it is not blocked: `"memory: <verdict>"` when `memory_budget` (with
   `MODELS[record["model"]]` and `GPUS[record["gpu"]]`) does not return
   `"fits"`.
3. If there is still no reason, every check that fails on the record's own
   values (a record can have several):
   - `"latency: p95 X ms > Y ms"` using `p95_itl_ms`; skip this check when
     `max_p95_itl_ms` is `None`.
   - `"capacity: N < M concurrent"` using the record's `concurrency`.
   - `"accuracy: production-eval drop X pp > Y pp"` using `acc_drop_prod_pp`,
     never the generic column.

A value equal to a limit passes. Records with no reason are the survivors; rank
them by tokens per second per GPU (highest first), then fewer GPUs (`tp`), then
`id`. Return `Recommendation(best, ranked, rejections)`: `ranked` is the list of
surviving IDs, `best` is its first entry or `None`, and `rejections` maps each
rejected ID to its reasons.

Then run `compare()` (provided). It prints one row per workload: the winner, its
settings, p95 ITL, tokens per second per GPU, production accuracy drop, and how
many records each kind of reason rejected.

### Hint Ladder

**Hint 1 (Gentle):** A GPU's memory pays for three things in order: the weights,
a fixed runtime reserve, and then the KV cache for every sequence in flight.
Which of those grows with users?

**Hint 2 (Moderate):**
- TODO 1: compute `free_gb` first and return early on `oom`; work in bytes for
  the floors (`pool_gb * 1e9`).
- TODO 2: build `reasons` as a list, stop adding new kinds once a record is
  blocked or out of memory (its metrics are not valid on your GPU), then filter
  and sort with a key tuple.

**Hint 3 (Strong):**
- TODO 1: `kv = kv_bytes_per_token(model, cfg["kv_cache_dtype"], cfg["tp"])`;
  `pool = KV_FRACTION * free_gb * 1e9` (bytes, so `kv_pool_gb` is `pool / 1e9`);
  `full = math.floor(pool / (kv * cfg["max_seq_len"]))`;
  `L = min(AVG_SEQ_LEN, cfg["max_seq_len"]) if cfg["paged_kv"] else cfg["max_seq_len"]`.
- TODO 2: sort survivors with
  `key=lambda r: (-r["tok_s_per_gpu"], r["tp"], r["id"])`.
- Check: E01 gives a pool of about 26.1 GB, 48 full-length sequences, and a
  concurrency of 64.

**Solution:** see `solution.py` for a complete reference implementation. Try to
get your own version passing first.

## Self-Check

Run:

```bash
python3 test_lab.py
```

You have succeeded if:

- [ ] `python3 test_lab.py` ends with `Ran 17 tests` and `OK (skipped=1)`: all 16
      Layer 1 tests print `ok` (4 guided, 6 for TODO 1, 6 for TODO 2), with no
      edits to `test_lab.py` or the ledger.
- [ ] `compare()` prints the winners **E03** (interactive help desk), **E07**
      (overnight batch) and **E18** (policy review), with no `TODO`.

Optional, not required for success: `python3 test_lab.py --live` (in Colab,
`%run test_lab.py --live`) asks a real model to word the decision in a short memo
and checks that the memo names all three winners, in at most 3 calls. It passes,
or skips with a reason when no model is available. Together with the memo cell
in the notebook, the lab makes at most 4 model calls. The model writes the memo;
your calculator makes the decision.

## Analyst path (no coding)

Open the notebook and choose **Runtime → Run all**. The Analyst path cell runs
the reference solution's `compare()`. Read its table, look up rows in the ledger
printed near the top, and answer:

1. For the interactive help desk on the `ada-48` servers, which configuration
   wins, and why not E04, which has almost three times the throughput?
2. E08 shows the best throughput on `ada-48` and only a 2.0-point drop on the
   generic test. Why is it rejected for the overnight batch?
3. For policy review, why choose E18 (FP8, 2 GPUs) over E16 (FP16, 4 GPUs)?

<details>
<summary>Answers</summary>

1. E03: FP8 weights and FP8 KV cache with a batch limit of 16, p95 ITL 16.9 ms.
   E04 is the same build with a batch limit of 64, and its p95 rises to 23.1 ms,
   over the 20 ms target.
2. It was calibrated on generic web text and loses 9.7 points on
   production-like questions. E07, the same format calibrated on a production
   mix, loses 2.5 and wins.
3. Both meet the limits, and E18 delivers 1,666 tokens per second per GPU against
   807: about the same service with half the GPUs per replica. (E14, FP16 on one
   GPU, cannot even load its 140 GB of weights.)

</details>

**Chat companion (optional):** paste this into your own ChatGPT, Claude, or
Gemini, together with the table your run printed: "Here is a table of three
inference workloads and the serving configuration a calculator picked for each.
All numbers are synthetic. As my advisor, what one risk should we monitor after
launch for each choice, and when would TensorRT-LLM optimization not be worth it
at all?"

## Independent challenge (optional, no solution provided)

1. **A real run (supported NVIDIA GPU needed).** Follow the official TensorRT-LLM
   Quick Start Guide: start the NGC release container, then run
   `trtllm-serve "TinyLlama/TinyLlama-1.1B-Chat-v1.0"`. Set
   `TLLM_LOG_LEVEL=info` first (the default level shows errors only) and look for
   the startup lines about KV cache memory; they report GiB (1 GiB is about
   1.074 GB), and their wording can change between releases. Record one ledger
   row and compare the server's KV cache size with your `memory_budget`, using
   the layer and head counts from the model's `config.json`.
2. **Pipeline parallelism.** Add it to `memory_budget` (split layers across GPUs
   instead of heads) and compare it with tensor parallelism for `policy-70b`.
3. **Fleet Command high availability.** Write
   `tolerated_failures(n) = n - (n // 2 + 1)` and explain why a two-system
   cluster tolerates no failures.
4. **Is it worth it?** Add a fictional price per GPU hour. At what request rate
   does the effort of optimizing start to pay for itself?

## Key Points

- Weights are a fixed cost per GPU; the KV cache grows with users and sequence
  length, so KV dtype, paged allocation and maximum sequence length set capacity.
  Paged capacity is planned on the average length: E01 admits 64 sequences,
  although only 48 could all reach 4,096 tokens at once.
- A benchmark row is valid only on the architecture it was run on, and some
  formats need newer architectures.
- Tensor parallelism buys memory headroom with more GPUs and some latency; judge
  it by tokens per second per GPU.
- Judge quantized builds on production-like evaluation: a build calibrated on
  generic text can look fine on a generic test and fail on real questions.
- Latency-first and throughput-first workloads pick different configurations from
  the same ledger, and neither picks the fastest row outright.

## Citation: Objectives → Practice → Check

| Objective | Chapter knowledge item | Practiced in | Verified by |
|---|---|---|---|
| Compute the memory budget and reproduce ledger verdicts | 4.6: precision reduction and quantized KV cache; 4.6: KV cache memory in multi-user serving | We Do, Step 2; You Do, TODO 1 | `test_lab.py::TestTodo1MemoryBudget` (all 6) |
| Name deploy blockers | 4.6: engine portability | We Do, Step 3; You Do, TODO 2 (blocked records) | `TestGuided.test_deploy_blockers_dev_to_prod`; `TestTodo2Recommend.test_todo2_portability_rejects_other_arch` |
| Recommend under constraints with logged reasons | 4.6: tensor parallelism; 4.6: accuracy-performance trade-off | You Do, TODO 2 | `TestTodo2Recommend`: `policy_picks_e18`, `batch_picks_e07_not_e08`, `every_candidate_accounted`, `no_survivor_returns_none` |
| Explain latency-first versus throughput-first choices | 4.6: when to apply TensorRT-LLM optimization | `compare()`; Analyst path | `test_todo2_interactive_picks_e03` with `test_todo2_batch_picks_e07_not_e08`; the `compare()` winners |

## Further reading

- NVIDIA, TensorRT-LLM
  [Quick Start Guide](https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html).
- NVIDIA, [KV Cache System](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html)
  and the
  [KvCacheConfig reference](https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/KvCacheConfig.html).
- NVIDIA, [Quantization](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html)
  (current formats and GPU support matrix) and
  [Numerical Precision](https://nvidia.github.io/TensorRT-LLM/latest/legacy/reference/precision.html)
  (kept for reference from the removed TensorRT backend).
- NVIDIA,
  [Migration Guide: TensorRT Backend Removed](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html).
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with
  PagedAttention," [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Xiao et al., "SmoothQuant: Accurate and Efficient Post-Training Quantization for
  Large Language Models," [arXiv:2211.10438](https://arxiv.org/abs/2211.10438).
- Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and
  Acceleration," [arXiv:2306.00978](https://arxiv.org/abs/2306.00978).
