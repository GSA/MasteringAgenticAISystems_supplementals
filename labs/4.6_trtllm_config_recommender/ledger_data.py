"""
Chapter 4.6 Lab: constants, hardware profiles and workloads (provided, read only).

Every value here is an input to the lab's teaching rules. The GPU profiles are
fictional, and nothing in this file or in data/ledger.json is a measurement of a
real GPU or TensorRT-LLM release. This file holds no budget or performance math:
writing that math is your job.

Units are decimal: 1 GB = 10**9 bytes.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9

# Lab assumption: memory the runtime itself needs on each GPU.
RESERVE_GB = 3.0

# Share of the memory left over that goes to the KV cache. 0.9 is the documented
# default of KvCacheConfig.free_gpu_memory_fraction (checked 2026-12-07).
KV_FRACTION = 0.9

# Average tokens held per sequence when the KV cache is paged: 1,024 in + 256 out.
AVG_SEQ_LEN = 1280

# Bytes per weight. The names are ledger labels, not TensorRT-LLM option values.
W_BYTES = {"fp32": 4, "fp16": 2, "fp8": 1, "int8_sq": 1, "int4_awq": 0.5}

# Bytes per cached key or value element.
KV_BYTES = {"fp16": 2, "fp8": 1, "int8": 1}

# Lowest GPU architecture (the NN in smNN) for each weight format and for each KV
# cache type. A teaching simplification of NVIDIA's support matrix, which also
# varies by model: FP8 weights need Ada (sm89) or newer, while an FP8 KV cache
# is listed for Ampere (sm80) too.
MIN_ARCH = {"fp32": 80, "fp16": 80, "fp8": 89, "int8_sq": 80, "int4_awq": 80}
MIN_KV_ARCH = {"fp16": 80, "fp8": 80, "int8": 80}

MODELS: dict[str, dict] = {
    "helpdesk-8b": {
        "params_b": 8.0,
        "layers": 32,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
    },
    "policy-70b": {
        "params_b": 70.0,
        "layers": 80,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 128,
    },
}

# A Llama-2-7B-shaped model (one KV head per attention head), used to check the
# chapter's "per request" KV cache figure.
CLAIM_7B_MHA: dict = {
    "params_b": 7.0,
    "layers": 32,
    "heads": 32,
    "kv_heads": 32,
    "head_dim": 128,
}

# Fictional GPU profiles. Memory bandwidth is an illustrative input to the
# synthetic performance numbers.
GPUS: dict[str, dict] = {
    "ada-48": {"memory_gb": 48, "arch": "sm89", "bw_gbps": 864},
    "ampere-80": {"memory_gb": 80, "arch": "sm80", "bw_gbps": 2039},
    "hopper-80": {"memory_gb": 80, "arch": "sm90", "bw_gbps": 3350},
}


@dataclass(frozen=True)
class Need:
    """What one workload requires from a serving configuration."""

    model: str
    gpu: str
    max_p95_itl_ms: float | None  # None: no latency bound
    min_concurrency: int
    max_acc_drop_pp: float  # on the production-like evaluation set


SCENARIOS: dict[str, Need] = {
    "interactive_helpdesk": Need("helpdesk-8b", "ada-48", 20.0, 16, 2.0),
    "overnight_batch": Need("helpdesk-8b", "ada-48", None, 32, 3.0),
    "policy_review": Need("policy-70b", "hopper-80", 40.0, 32, 1.0),
}
