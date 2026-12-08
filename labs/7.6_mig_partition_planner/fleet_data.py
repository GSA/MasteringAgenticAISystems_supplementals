"""
Chapter 7.6 Lab: the synthetic fleet (provided, read-only).

Every workload, office and tenant here is made up. This file holds data only; the
planning logic is in starter.py / solution.py and mig_provided.py.
"""

from __future__ import annotations

from dataclasses import dataclass

# Bytes per model parameter for each weight precision.
BYTES = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}


@dataclass(frozen=True)
class Workload:  # pylint: disable=too-many-instance-attributes
    """One agent workload that asks for a share of a GPU."""

    id: str
    name: str
    params_b: float  # model size in billions of parameters
    precision: str  # a key of BYTES
    kv_gib: float  # KV-cache and runtime headroom, GiB (given, not computed here)
    min_compute: int  # fewest compute slices that meet its throughput target
    isolation: str  # "hardware" (needs MIG) or "none" (may be time-sliced)
    needs_media: bool = False  # needs the hardware JPEG/video decoder

    @property
    def need_gib(self) -> float:
        """Memory the workload needs: weights plus headroom, in GiB."""
        weights = self.params_b * BYTES[self.precision] * 1e9 / 2**30
        return round(weights + self.kv_gib, 2)


# The 16 workloads of the fictional Commonwealth Agent Hub.
FLEET = [
    Workload("W01", "benefits-faq", 8, "int4", 4.0, 1, "hardware"),
    Workload("W02", "permit-status", 8, "int4", 4.5, 1, "hardware"),
    Workload("W03", "tax-helpdesk", 8, "int8", 5.0, 1, "hardware"),
    Workload("W04", "license-renewal", 8, "int8", 5.0, 2, "hardware"),
    Workload("W05", "grants-reviewer", 13, "int8", 5.0, 2, "hardware"),
    Workload("W06", "policy-analyst", 34, "int8", 4.0, 3, "hardware"),
    Workload("W07", "legal-research", 34, "int4", 12.0, 3, "hardware"),
    Workload("W08", "fraud-screen", 13, "fp16", 6.0, 4, "hardware"),
    Workload("W09", "doc-intake", 3, "fp16", 2.0, 1, "hardware", needs_media=True),
    Workload("W10", "embedder-a", 0.3, "fp16", 0.5, 1, "hardware"),
    Workload("W11", "embedder-b", 0.3, "fp16", 0.5, 1, "hardware"),
    Workload("W12", "reranker", 1, "fp16", 1.0, 1, "hardware"),
    Workload("W13", "translation", 8, "int4", 3.0, 1, "hardware"),
    Workload("W14", "planning-70b", 70, "int8", 8.0, 7, "hardware"),
    Workload("W15", "nightly-summarizer", 8, "fp16", 10.0, 2, "none"),
    Workload("W16", "dev-sandbox", 8, "int8", 4.0, 1, "none"),
]

# A request that no A100 80GB profile can hold.
W99 = Workload("W99", "planning-70b-fp16", 70, "fp16", 10.0, 1, "hardware")


def _starter_tenant(tenant_id: str) -> Workload:
    """A small 7B tenant, 4-bit weights."""
    return Workload(tenant_id, "starter", 7, "int4", 3.0, 1, "hardware")


# The chapter's three-tier example: 5 enterprise, 15 professional, 40 starter.
TIERS = (
    [
        Workload(f"E{i:02d}", "enterprise", 30, "int8", 4.0, 3, "hardware")
        for i in range(1, 6)
    ]
    + [
        Workload(f"P{i:02d}", "professional", 13, "int8", 4.0, 2, "hardware")
        for i in range(1, 16)
    ]
    + [_starter_tenant(f"S{i:02d}") for i in range(1, 41)]
)

# The GPUs the chapter assigns to those tiers: (number of GPUs, instances per GPU).
CHAPTER_TIER_CONFIG = [
    (2, {"3g.40gb": 2}),
    (3, {"2g.20gb": 3}),
    (5, {"1g.10gb": 7}),
]

# Study Plan question 10: 20 small tenants on 3 GPUs, then one more asks for 2g.
FULL_CLUSTER = [_starter_tenant(f"T{i:02d}") for i in range(1, 21)] + [
    Workload("NEW", "new-enterprise", 13, "int8", 4.0, 2, "hardware")
]

# The chapter's opening example: 50 small tenants.
FIFTY = [_starter_tenant(f"S{i:02d}") for i in range(1, 51)]
