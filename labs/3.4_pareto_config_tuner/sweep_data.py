"""
Chapter 3.4 Lab: the recorded configuration sweep (simulated and seeded).

`generate()` returns the same table on every machine: 72 configurations of the
fictional ClaimHelp assistant, each run once on each of 120 questions. No model
is called.

The table is shaped after Chapter 3.4 (complex questions need more iterations,
retrieval stops helping, higher temperature costs a little accuracy). It is
teaching data, not a finding about any real model.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

MODELS = ["small", "large"]
TEMPS = [0.0, 0.2, 0.3, 0.7]
KS = [2, 5, 10]  # documents retrieved
ITERS = [3, 6, 10]  # iteration budget

# Chance of a correct answer by question type, before penalties.
BASE_P = {
    "small": {"simple": 0.95, "moderate": 0.82, "complex": 0.55},
    "large": {"simple": 0.97, "moderate": 0.92, "complex": 0.85},
}
TEMP_PEN = {0.0: 0.0, 0.2: 0.005, 0.3: 0.01, 0.7: 0.06}
PRICE = {"small": (0.00015, 0.0006), "large": (0.0025, 0.01)}  # $/1K tokens in, out
STEP_S = {"small": 0.30, "large": 0.55}  # seconds per reasoning step
TOK_S = {"small": 0.00002, "large": 0.00005}  # seconds per input token


def config_id(m: str, t: float, k: int, i: int) -> str:
    """The name of one configuration, for example small-t0.3-k5-i10."""
    return f"{m}-t{t:.1f}-k{k}-i{i}"


@dataclass
class Sweep:
    """Every recorded run, the questions, and the tuning / holdout split."""

    records: List[Dict[str, Any]]
    queries: List[Dict[str, Any]]
    tune_ids: List[str]
    holdout_ids: List[str]
    config_ids: List[str]


def _queries(seed: int, n: int, mix: Tuple[float, float, float]) -> List[dict]:
    rng = random.Random(seed)  # nosec B311
    queries = []
    for number in range(1, n + 1):
        u, v = rng.random(), rng.random()
        if u < mix[0]:
            kind, need_it, need_k = "simple", 2, 1
        elif u < mix[0] + mix[1]:
            kind, need_it, need_k = "moderate", 4 + (v < 0.5), 3
        else:
            kind, need_it, need_k = "complex", 7 + int(v * 3), 4
        need = {"need_it": need_it, "need_k": need_k}
        queries.append({"qid": f"Q{number:03d}", "type": kind, **need})
    return queries


def _run(  # pylint: disable=too-many-locals
    m: str, t: float, k: int, i: int, query: dict, r: float, noise: float
) -> dict:
    """One configuration answering one question."""
    p = BASE_P[m][query["type"]] - TEMP_PEN[t]
    if k < query["need_k"]:
        p -= 0.30  # not enough documents retrieved
    if i < query["need_it"]:
        correct, outcome, used = False, "timeout", i
    else:
        correct = r < p
        outcome = "correct" if correct else "wrong"
        used = query["need_it"] if correct else i  # a wrong run burns the budget
    step_tokens = 400 + 250 * k
    tokens_in, tokens_out = used * step_tokens, used * 50 + 100
    price_in, price_out = PRICE[m]
    cost = tokens_in / 1000 * price_in + tokens_out / 1000 * price_out
    latency = used * (STEP_S[m] + step_tokens * TOK_S[m]) * (0.85 + 0.5 * noise) + 0.2
    return {
        "config_id": config_id(m, t, k, i),
        "model": m,
        "temperature": t,
        "retrieval_k": k,
        "max_iterations": i,
        "qid": query["qid"],
        "correct": correct,
        "outcome": outcome,
        "iterations_used": used,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": round(cost, 6),
        "latency_s": round(latency, 3),
    }


def generate(  # pylint: disable=too-many-locals
    query_seed: int = 3400,
    record_seed: int = 3401,
    n_queries: int = 120,
    n_tune: int = 40,
    mix: Tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> Sweep:
    """Build the sweep. `mix` is the share of simple, moderate, complex questions."""
    queries = _queries(query_seed, n_queries, mix)
    rng = random.Random(record_seed)  # nosec B311
    records, config_ids = [], []
    for m, t, k, i in itertools.product(MODELS, TEMPS, KS, ITERS):
        config_ids.append(config_id(m, t, k, i))
        for query in queries:
            r, noise = rng.random(), rng.random()
            records.append(_run(m, t, k, i, query, r, noise))
    ids = [q["qid"] for q in queries]
    return Sweep(records, queries, ids[:n_tune], ids[n_tune:], config_ids)
