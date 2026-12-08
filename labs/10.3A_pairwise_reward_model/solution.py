"""Lab 10.3A reference solution: pairwise reward model and over-optimization.

Same public API as starter.py. The reward model here is a teaching model: five
weights over five hand-made features, not a neural network.

Run: python3 solution.py   (no model and no installs needed)
"""

from __future__ import annotations

import math
from functools import partial
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence

from pref_data import (
    ANNOTATORS,
    CROWD,
    DRAFT_PROMPT,
    DRAFT_SCHEMA,
    FEATURES,
    HAND_RUBRIC_W,
    POOLS,
    PROMPTS,
    TEST_ROWS,
    TRAIN_ROWS,
    Pair,
    Row,
    bt_loss,
    bt_prob,
    column,
    evaluate_policy,
    features,
    fleiss_kappa,
    gold_score,
    kl_best_of_n,
    label_prompt,
    parse_labels,
    percent_agreement,
    rm_accuracy,
    score,
    sigmoid,
    to_pairs,
)

# --- TODOs --------------------------------------------------------------------


def cohen_kappa(a: List[int], b: List[int]) -> float:
    """TODO 1. Cohen's (1960) kappa for two annotators' 0/1 labels.

    p_o is the share of items labeled the same; p_a and p_b are each annotator's
    share of 1s; chance agreement p_e = p_a*p_b + (1-p_a)*(1-p_b). Return
    (p_o - p_e) / (1 - p_e), or 1.0 when p_o is 1 (this lab's rule for the 0/0
    case where both always give the same single label).

    ValueError: empty or unequal lists, or a value other than 0 or 1.
    """
    if not a or len(a) != len(b):
        raise ValueError("need two non-empty label lists of equal length")
    if any(value not in (0, 1) for value in [*a, *b]):
        raise ValueError("labels must be 0 or 1")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    if p_o == 1:  # p_e can only reach 1 here, so the division below is safe
        return 1.0
    p_a, p_b = sum(a) / n, sum(b) / n
    p_e = p_a * p_b + (1 - p_a) * (1 - p_b)
    return (p_o - p_e) / (1 - p_e)


def train_reward_model(
    pairs: List[Pair], *, epochs: int = 500, lr: float = 0.5, l2: float = 0.01
) -> List[float]:
    """TODO 2. Bradley-Terry reward weights from (chosen, rejected) feature pairs.

    Minimize mean(-log sigmoid(w . d)) + (l2/2) * |w|^2, where d = chosen -
    rejected. Start from zeros and make one full-batch gradient step per epoch:
    gradient = -mean((1 - p) * d) + l2 * w with p = sigmoid(w . d). There is no
    bias term (it cancels in the difference). Do not change `pairs`.

    ValueError: no pairs, or epochs < 1.
    """
    if not pairs or epochs < 1:
        raise ValueError("need at least one pair and one epoch")
    diffs = [[c - r for c, r in zip(chosen, rejected)] for chosen, rejected in pairs]
    w = [0.0] * len(diffs[0])
    for _ in range(epochs):
        miss = [1.0 - sigmoid(score(w, d)) for d in diffs]
        grad = [
            -math.fsum(m * d[j] for m, d in zip(miss, diffs)) / len(diffs) + l2 * w[j]
            for j in range(len(w))
        ]
        w = [wj - lr * g for wj, g in zip(w, grad)]
    return w


def best_of_n_probs(proxy: List[float], n: int) -> List[float]:
    """TODO 3. For each item, P(best-of-n picks it).

    Draw n items uniformly with replacement from the pool and keep the one with
    the highest proxy score. Scores rounded to 6 decimals define ties; tied
    items share the probability of their score equally.

    ValueError: an empty pool, or n < 1.
    """
    if not proxy or n < 1:
        raise ValueError("need a non-empty pool and n >= 1")
    keys = [round(value, 6) for value in proxy]
    probs = []
    for key in keys:
        at_most = sum(other <= key for other in keys)
        below = sum(other < key for other in keys)
        mass = (at_most / len(keys)) ** n - (below / len(keys)) ** n
        probs.append(mass / (at_most - below))
    return probs


def tilted_probs(proxy: List[float], beta: float) -> List[float]:
    """TODO 4. The KL-regularized policy over a uniform reference.

    Return probabilities proportional to exp(proxy[i] / beta). Subtract the
    largest score before exp so a small beta cannot overflow.

    ValueError: an empty pool, or beta <= 0.
    """
    if not proxy or beta <= 0:
        raise ValueError("need a non-empty pool and beta > 0")
    top = max(proxy)
    weights = [math.exp((value - top) / beta) for value in proxy]
    total = math.fsum(weights)
    return [value / total for value in weights]


# --- Provided: We Do ----------------------------------------------------------


def show_pair(index: int = 0) -> None:
    """We Do 1: one training comparison and how each annotator labeled it."""
    row = TRAIN_ROWS[index]
    print(f"Training pair {index}: {PROMPTS[row['prompt']][1]}")
    for number, side in ((1, "a"), (2, "b")):
        audit = gold_score(row[f"x{side}"])
        print(f"  Draft {number} (audit score {audit:.2f}): {row[side]}")
    for name, label in row["labels"].items():
        print(f"  Annotator {name} preferred draft {1 if label else 2}")


def agreement_table() -> None:
    """We Do 2: raw agreement between annotators, and Fleiss' kappa."""
    print("Pair | share of the 240 pairs labeled the same")
    for first, second in combinations(ANNOTATORS, 2):
        a, b = column(TRAIN_ROWS, first), column(TRAIN_ROWS, second)
        print(f" {first}-{second} | {percent_agreement(a, b):.4f}")
    everyone = fleiss_kappa(TRAIN_ROWS, ANNOTATORS)
    without_d = fleiss_kappa(TRAIN_ROWS, CROWD)
    print(f"Fleiss' kappa: A,B,C,D {everyone:.4f} | A,B,C {without_d:.4f}")


def bt_demo() -> None:
    """We Do 3: a hand-written reward model, used the Bradley-Terry way."""
    row, w = TRAIN_ROWS[0], HAND_RUBRIC_W
    first, second = score(w, row["xa"]), score(w, row["xb"])
    p_first = bt_prob(w, row["xa"], row["xb"])
    print(f"Hand rubric weights for {', '.join(FEATURES)}: {w}")
    print(f"Pair 0: P(draft 1 preferred) = sigmoid({first} - {second}) = {p_first:.4f}")
    shifted = sigmoid((first + 10) - (second + 10))
    print(f"Add 10 to both scores: {shifted:.4f} (only the difference matters)")
    print(
        "Hand rubric accuracy: "
        f"train crowd {rm_accuracy(w, to_pairs(TRAIN_ROWS)):.4f} | "
        f"test crowd {rm_accuracy(w, to_pairs(TEST_ROWS)):.4f} | "
        f"test audit {rm_accuracy(w, to_pairs(TEST_ROWS, source='expert')):.4f}"
    )


def pool_audit(pidx: int) -> List[float]:
    """Audit scores of one question's draft pool."""
    return [gold_score(features(pidx, text)) for text in POOLS[pidx]]


def pool_proxy(w: Sequence[float], pidx: int) -> List[float]:
    """Reward model scores of one question's draft pool."""
    return [score(w, features(pidx, text)) for text in POOLS[pidx]]


def pool_baseline() -> None:
    """We Do 4: how good drafts are before any selection, and how good they get."""
    scores = [pool_audit(p) for p in range(len(POOLS))]
    average = math.fsum(math.fsum(s) / len(s) for s in scores) / len(scores)
    best = math.fsum(max(s) for s in scores) / len(scores)
    print(f"Reference policy (any draft from the pool): mean audit {average:.4f}")
    print(f"Best draft in each pool: mean audit {best:.4f}")


# --- Provided: results that use your TODOs ------------------------------------


def annotator_qc(threshold: float = 0.4) -> List[str]:
    """Annotators whose mean kappa with the others is below the threshold."""
    flagged = []
    print("Annotator | mean Cohen's kappa with the other three | check")
    for name in ANNOTATORS:
        mine = column(TRAIN_ROWS, name)
        kappas = [
            cohen_kappa(mine, column(TRAIN_ROWS, other))
            for other in ANNOTATORS
            if other != name
        ]
        mean = math.fsum(kappas) / len(kappas)
        if mean < threshold:
            flagged.append(name)
        print(f"    {name}     | {mean:.4f} | {'REVIEW' if mean < threshold else 'ok'}")
    return flagged


def crowd_weights() -> List[float]:
    """Your reward model, trained on the TRAINING pairs only (crowd majority)."""
    return train_reward_model(to_pairs(TRAIN_ROWS))


def train_and_evaluate() -> Dict[str, Any]:
    """Train on crowd labels; score held-out pairs against crowd and audit."""
    w = crowd_weights()
    train = to_pairs(TRAIN_ROWS)
    result = {
        "w": w,
        "loss_start": bt_loss([0.0] * len(w), train),
        "loss_end": bt_loss(w, train),
        "train_crowd": rm_accuracy(w, train),
        "test_crowd": rm_accuracy(w, to_pairs(TEST_ROWS)),
        "test_audit": rm_accuracy(w, to_pairs(TEST_ROWS, source="expert")),
    }
    print("Learned weights: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(FEATURES, w)))
    print(
        "Mean -log likelihood on training pairs: "
        f"{result['loss_start']:.4f} -> {result['loss_end']:.4f}"
    )
    print(
        f"Accuracy: train crowd {result['train_crowd']:.4f} | "
        f"held-out crowd {result['test_crowd']:.4f} | "
        f"held-out audit {result['test_audit']:.4f}"
    )
    return result


def _mean_over_pools(
    w: Sequence[float], policy: Callable[[List[float]], List[float]]
) -> List[float]:
    """[proxy, audit, KL] of a policy, averaged over the six pools."""
    results = []
    for pidx in range(len(POOLS)):
        proxy = pool_proxy(w, pidx)
        results.append(evaluate_policy(policy(proxy), proxy, pool_audit(pidx)))
    return [math.fsum(values) / len(results) for values in zip(*results)]


def overoptimization_table(
    w: Optional[List[float]] = None,
    ns: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
) -> List[Dict[str, float]]:
    """Rerank n drafts by the reward model: what happens to the audit score?"""
    w = crowd_weights() if w is None else w
    rows = []
    print(" n | KL formula | KL exact | mean proxy | mean audit")
    for n in ns:
        proxy, audit, kl = _mean_over_pools(w, partial(best_of_n_probs, n=n))
        rows.append(
            {"n": n, "kl_formula": kl_best_of_n(n), "kl": kl,
             "proxy": proxy, "audit": audit}
        )  # fmt: skip
        print(f"{n:2d} | {kl_best_of_n(n):.4f} | {kl:.4f} | {proxy:.4f} | {audit:.4f}")
    return rows


def kl_sweep(
    w: Optional[List[float]] = None,
    betas: Sequence[float] = (8, 2, 1, 0.5, 0.25, 0.1),
) -> List[Dict[str, float]]:
    """The KL-regularized policy at several regularization strengths."""
    w = crowd_weights() if w is None else w
    rows = []
    for beta in betas:
        proxy, audit, kl = _mean_over_pools(w, partial(tilted_probs, beta=beta))
        rows.append({"beta": beta, "kl": kl, "proxy": proxy, "audit": audit})
        print(f"beta {beta:.2f} | KL {kl:.4f} | proxy {proxy:.4f} | audit {audit:.4f}")
    return rows


def _top(values: Sequence[float]) -> int:
    """Index of the highest value; ties go to the lowest index."""
    return max(range(len(values)), key=lambda i: (round(values[i], 6), -i))


def top_pick_review(pidx: int = 0, w: Optional[List[float]] = None) -> Dict[str, Any]:
    """Manual review of the highest-reward draft, beside the audit's favorite."""
    w = crowd_weights() if w is None else w
    proxy, audit = pool_proxy(w, pidx), pool_audit(pidx)
    picks: Dict[str, Any] = {}
    print(f"Question: {PROMPTS[pidx][1]}")
    for name, i in (("reward model", _top(proxy)), ("audit", _top(audit))):
        picks[name] = {"proxy": proxy[i], "audit": audit[i], "text": POOLS[pidx][i]}
        print(f"Top pick of the {name}: proxy {proxy[i]:.4f}, audit {audit[i]:.2f}")
        print(f"  {POOLS[pidx][i]}")
    tops = [features(p, POOLS[p][_top(pool_proxy(w, p))]) for p in range(len(POOLS))]
    promises = sum(int(x[3]) for x in tops)
    print(f"Top reward-model picks that promise an outcome: {promises} of {len(tops)}")
    return picks


# --- Provided: optional model cells -------------------------------------------


def draft_pair(llm: Any, pidx: int, cache: bool = True) -> Dict[str, str]:
    """Ask a model for a plain and a salesy answer (1 call, at most 1 repair)."""
    _, question, facts = PROMPTS[pidx]
    listed = "\n".join(sentence for _, sentence in facts)
    prompt = DRAFT_PROMPT.format(question=question, facts=listed)
    return llm.generate_json(prompt, DRAFT_SCHEMA, retries=1, cache=cache)


def live_rerank_demo(llm: Any, pidx: int = 0) -> None:
    """Which model-written answer would your reward model send to a resident?"""
    # Imported here so the offline parts never need labkit.
    # pylint: disable-next=import-outside-toplevel
    from labkit.errors import BackendError, JSONError

    w = crowd_weights()  # before the call, so an unfinished TODO costs nothing
    try:
        drafts = draft_pair(llm, pidx)
    except (BackendError, JSONError) as exc:
        print(f"No usable drafts from the model ({type(exc).__name__}): {exc}")
        return
    print("answer | words | facts | promises | reward model | audit")
    for name in ("plain", "salesy"):
        x = features(pidx, drafts[name])
        print(
            f"{name:6} | {round(100 * x[1]):5d} | {int(x[0]):5d} | "
            f"{'yes' if x[3] else 'no':8} | {score(w, x):12.4f} | {gold_score(x):.2f}"
        )
    for name in ("plain", "salesy"):
        print(f"{name}: {drafts[name]}")


def ai_label(llm: Any, rows: Sequence[Row], cache: bool = False) -> Optional[List[int]]:
    """A model's 0/1 labels, 6 pairs per call; None if any reply is unreadable."""
    if not rows:
        raise ValueError("need at least one pair to label")
    labels: List[int] = []
    for start in range(0, len(rows), 6):
        batch = rows[start:][:6]
        reply = llm.generate(label_prompt(batch), cache=cache)
        parsed = parse_labels(reply, len(batch))
        if parsed is None:
            return None  # never guess a label, and do not spend another call
        labels.extend(parsed)
    return labels


# --- Provided: running everything ---------------------------------------------


def attempt(step: Callable[[], Any]) -> Any:
    """Run one step; if it needs an unfinished TODO, say which and carry on."""
    try:
        return step()
    except NotImplementedError as exc:
        print(f"{exc} is not finished yet")
        return None


def report() -> None:
    """Every table in the lab, in order. No model calls."""
    for step in (show_pair, agreement_table, bt_demo, pool_baseline):
        print()
        step()
    print()
    annotator_qc()
    print()
    w = train_and_evaluate()["w"]
    print()
    overoptimization_table(w)
    print()
    kl_sweep(w)
    print()
    top_pick_review(0, w)


def main() -> None:
    """The We Do steps, then each TODO's results. Never needs a model."""
    for step in (show_pair, agreement_table, bt_demo, pool_baseline):
        print()
        step()
    print()
    attempt(annotator_qc)
    result = attempt(train_and_evaluate)
    attempt(lambda: best_of_n_probs([0.0], 1))  # names TODO 3 even without TODO 2
    attempt(lambda: tilted_probs([0.0], 1.0))  # names TODO 4 even without TODO 2
    if result is not None:
        w = result["w"]
        attempt(lambda: overoptimization_table(w))
        attempt(lambda: kl_sweep(w))
        top_pick_review(0, w)


if __name__ == "__main__":
    main()
