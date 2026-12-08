"""Chapter 7.1A Lab: speculative decoding advisor (your work goes here).

Verify drafted tokens, price the speedup, measure what a free prompt-lookup
draft predicts on your own traffic, and recommend enable, reduce K or disable.

Fill in TODO 1, 2 and 3. Keep the names and signatures. `python3 starter.py`
runs the We Do steps; `python3 test_lab.py` checks your work. lab.md has the
full rules.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

# Unused until you write them: TODO 3 needs ngram_draft, TODO 1 needs sample.
from spec_env import ngram_draft  # noqa: F401  # pylint: disable=unused-import
from spec_env import sample  # noqa: F401  # pylint: disable=unused-import
from spec_env import (
    BATCH_BASE,
    DRAFTS,
    PLACEHOLDERS,
    PROMPTS,
    TARGET,
    WORKLOAD,
    SpecStats,
    acceptance_rate,
    decide,
    generate_targets,
    k_table,
    pool,
    show_drafts,
    show_proposals,
    show_row,
    tokenize,
    usable,
)

sys.path.append(str(Path(__file__).resolve().parent.parent / "_kit"))  # labkit


def verify_draft(
    draft_tokens: list[str],
    q_dists: list[dict[str, float]],
    p_dists: list[dict[str, float]],
    p_bonus: dict[str, float],
    rng: Any,
) -> list[str]:
    """TODO 1: the tokens one verification step emits.

    ValueError if the three lists differ in length, or a draft token has zero
    probability under its q. Accept x if p[x] >= q[x] (no draw), else if
    rng.random() < p[x]/q[x]. First rejection: sample max(0, p - q), normalized,
    and stop. All accepted: add one sample(p_bonus, rng).
    """
    raise NotImplementedError("TODO 1")


def expected_tokens(alpha: float, k: int) -> float:
    """TODO 2: (1 - alpha^(k+1)) / (1 - alpha); exactly k + 1 when alpha is 1.

    ValueError unless 0 <= alpha <= 1 and k >= 1.
    """
    raise NotImplementedError("TODO 2")


def speedup(alpha: float, k: int, c: float) -> float:
    """TODO 2: expected_tokens / (k*c + 1). ValueError if c is negative."""
    raise NotImplementedError("TODO 2")


def net_throughput(
    alpha: float, k: int, c: float, batch_base: int, batch_spec: int
) -> float:
    """TODO 2: speedup x batch_spec/batch_base. ValueError if a batch <= 0."""
    raise NotImplementedError("TODO 2")


def best_k(alpha: float, c: float, k_max: int = 8, tolerance: float = 0.05) -> int:
    """TODO 2: smallest k in 1..k_max with speedup >= (1-tolerance) x the maximum.

    Compare values rounded to 6 decimals. ValueError if k_max < 1.
    """
    raise NotImplementedError("TODO 2")


def replay_prompt_lookup(
    prompt_tokens: list[str],
    output_tokens: list[str],
    k: int = 4,
    max_ngram: int = 3,
) -> SpecStats:
    """TODO 3: replay an output as a greedy target, drafting by prompt lookup.

    Each step drafts from prompt + output so far, accepts the matching prefix
    and adds one target token (never past the end). ValueError if k or
    max_ngram < 1. alpha and tokens_per_step: 4 decimals, 0.0 if undefined.
    """
    raise NotImplementedError("TODO 3")


def replay_text(prompt_id: str, text: str, k: int = 4) -> SpecStats:
    """Provided: tokenize one prompt and its output, then replay it."""
    return replay_prompt_lookup(tokenize(PROMPTS[prompt_id]), tokenize(text), k)


def advise(  # pylint: disable=too-many-locals
    targets: dict[str, str], k: int = 4
) -> list[dict]:
    """Provided: print and return one row per draft option and workload."""
    names = "option workload alpha k per_token batch net decision".split()
    titles = "Option Workload alpha K* per-token batch net Decision".split()
    show_row(dict(zip(names, titles)))
    rows: list[dict] = []
    try:
        for name, d in DRAFTS.items():
            alpha, c, batch = acceptance_rate(TARGET, d["q"]), d["c"], d["batch"]
            net = net_throughput(alpha, k, c, BATCH_BASE, batch)
            per, verdict = speedup(alpha, k, c), decide(alpha, net)
            values = (name, "any (toy)", alpha, best_k(alpha, c), per, batch, net)
            rows.append(dict(zip(names, (*values, verdict))))
            show_row(rows[-1])
    except NotImplementedError as exc:
        print(f"vendor drafts: {exc} not finished")
    for workload in ("grounded", "open"):
        ids = [i for i in targets if WORKLOAD[i] == workload]
        row = dict.fromkeys(names) | {"option": "prompt lookup", "workload": workload}
        row.update(batch=BATCH_BASE, decision="DISABLE (no usable output)")
        try:
            if ids and all(usable(targets[i]) for i in ids):
                s = pool([replay_text(i, targets[i], k) for i in ids])
                row.update(alpha=s.alpha, per_token=s.tokens_per_step)
                row.update(net=s.tokens_per_step)
                row.update(decision=decide(s.alpha, s.tokens_per_step))
            rows.append(row)
            show_row(row)
        except NotImplementedError as exc:
            print(f"prompt lookup, {workload}: {exc} not finished")
    print(f"Rows use K = {k}; K* is the suggested draft length. Word tokens stand in")
    print("for model tokens. Prompt lookup: per-token = tokens per verification step.")
    if any(targets[i] == PLACEHOLDERS[i] for i in targets):
        print("WARNING: placeholder text; the lookup rows say nothing about any model.")
    return rows


def main() -> None:
    """Provided: walk through the We Do steps, then show which TODOs are done."""
    print("We Do 1: alignment, not benchmark score")
    show_drafts()
    print("\nWe Do 2: longer drafts stop paying")
    k_table(0.8, 0.1)
    print("\nWe Do 3: collect traffic and draft by prompt lookup")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=12, required=False)
    targets = generate_targets(llm)
    show_proposals(targets["G1"])
    print()
    rng = random.Random(0)  # nosec B311
    checks = (
        lambda: verify_draft([], [], [], {"a": 1.0}, rng),
        lambda: best_k(0.8, 0.1),
        lambda: replay_prompt_lookup(["a"], ["a"]),
    )
    for number, check in enumerate(checks, 1):
        try:
            check()
            print(f"TODO {number}: done")
        except NotImplementedError:
            print(f"TODO {number}: not finished")
    print()
    advise(targets)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
