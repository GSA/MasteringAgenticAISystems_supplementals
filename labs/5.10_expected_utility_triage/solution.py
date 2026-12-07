"""
Chapter 5.10 Lab: Expected-Utility Triage Agent (reference solution)

GrantDesk (fictional) pays $3,000 flood-recovery grants. For each application the
agent may APPROVE, REQUEST_DOCS, or ESCALATE; only a caseworker may deny. This
module scores each action by expected utility, checks that the choice survives a
small error in the probability, and compares it with the old rule "auto-approve
at 0.80 or higher".

Run `python3 solution.py` for the We Do walkthrough and the reports. No model is
needed: only estimate_p and calibration_report ever call one.
"""

from __future__ import annotations

import math
import sys
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from grant_data import (
    BAND,
    BEST,
    CASES,
    CONSERVATIVE_ORDER,
    DOC_CHECK,
    DOC_COST,
    DOCS_PARTS,
    ESTIMATE_PROMPT,
    ESTIMATE_SCHEMA,
    OUTCOME_PARTS,
    OUTCOMES,
    PORTFOLIOS,
    PROFILES,
    THRESHOLD,
    WORST,
    Case,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

Lottery = list[tuple[float, float]]  # (probability, dollars) pairs

# ---------------------------------------------------------------------------
# Provided: the building blocks used in We Do
# ---------------------------------------------------------------------------


def expected_utility(
    lottery: Lottery,  # pylint: disable=redefined-outer-name
    ufunc: Callable[[float], float],
) -> float:
    """Sum of probability * ufunc(dollars) over the lottery's outcomes."""
    if any(p < 0 for p, _ in lottery) or abs(sum(p for p, _ in lottery) - 1) > 1e-9:
        raise ValueError("probabilities must be non-negative and sum to 1")
    return sum(p * ufunc(x) for p, x in lottery)


def lottery(action: str, p_valid: float, shift: float = 0.0) -> Lottery:
    """The bet behind APPROVE or ESCALATE; `shift` adds a cost paid either way."""
    if (action, "valid") not in OUTCOMES:
        raise ValueError(f"no outcome table for action {action!r}")
    return [
        (p_valid, OUTCOMES[action, "valid"] + shift),
        (1 - p_valid, OUTCOMES[action, "invalid"] + shift),
    ]


def posterior(p_valid: float, signal: str) -> tuple[float, float]:
    """Bayes update from the document check: (P(valid | signal), P(signal))."""
    if signal not in ("PASS", "FLAG"):
        raise ValueError("signal must be 'PASS' or 'FLAG'")
    if_valid = DOC_CHECK["p_pass_if_valid"]
    if_invalid = DOC_CHECK["p_pass_if_invalid"]
    if signal == "FLAG":
        if_valid, if_invalid = 1 - if_valid, 1 - if_invalid
    joint = if_valid * p_valid
    chance = joint + if_invalid * (1 - p_valid)
    return (joint / chance if chance else 0.0), chance


def show_outcomes() -> None:
    """Print what each action costs for a valid and an invalid applicant."""
    print(
        f"{'Action':<10}{'Applicant':<10}{'Payment':>8}{'Staff':>7}"
        f"{'Delay days':>11}{'Total $':>9}"
    )
    for (action, state), parts in OUTCOME_PARTS.items():
        print(
            f"{action:<10}{state:<10}{parts['payment_loss']:>8}{parts['staff']:>7}"
            f"{parts['delay_days']:>11}{OUTCOMES[action, state]:>9.0f}"
        )
    print(
        f"REQUEST_DOCS first costs {DOC_COST:.0f} (staff {DOCS_PARTS['staff']}, "
        f"{DOCS_PARTS['delay_days']} delay days), then APPROVE or ESCALATE."
    )
    print(
        f"The document check says PASS for {DOC_CHECK['p_pass_if_valid']:.0%} of "
        f"valid and {DOC_CHECK['p_pass_if_invalid']:.0%} of invalid applications."
    )


def threshold_rule(p_valid: float, cutoff: float = THRESHOLD) -> str:
    """The old policy: auto-approve at or above the cut-off, else escalate."""
    return "APPROVE" if p_valid >= cutoff else "ESCALATE"


# ---------------------------------------------------------------------------
# TODO 1: risk attitude
# ---------------------------------------------------------------------------


def utility(x: float, rho: float = 1.0) -> float:
    """Utility of a dollar result: ((x - WORST) / (BEST - WORST)) ** rho."""
    if rho <= 0:
        raise ValueError("rho must be positive")
    if not WORST - 1e-9 <= x <= BEST + 1e-9:
        raise ValueError(f"x must be between {WORST} and {BEST} dollars")
    share = (x - WORST) / (BEST - WORST)
    return min(max(share, 0.0), 1.0) ** rho


def certainty_equivalent(eu: float, rho: float = 1.0) -> float:
    """The sure dollar result whose utility equals `eu` (the inverse of utility)."""
    if rho <= 0:
        raise ValueError("rho must be positive")
    if not -1e-12 <= eu <= 1 + 1e-12:
        raise ValueError("expected utility must be between 0 and 1")
    return WORST + (BEST - WORST) * min(max(eu, 0.0), 1.0) ** (1 / rho)


# ---------------------------------------------------------------------------
# TODO 2: expected utility of all three actions
# ---------------------------------------------------------------------------


def follow_up(q: float, rho: float = 1.0) -> tuple[str, float]:
    """After the check: the better of APPROVE and ESCALATE, and its utility."""
    u = partial(utility, rho=rho)
    approve = expected_utility(lottery("APPROVE", q, DOC_COST), u)
    escalate = expected_utility(lottery("ESCALATE", q, DOC_COST), u)
    if approve > escalate + 1e-12:
        return "APPROVE", approve
    return "ESCALATE", escalate


def evaluate_actions(p_valid: float, rho: float = 1.0) -> dict[str, float]:
    """Expected utility of APPROVE, ESCALATE, and REQUEST_DOCS."""
    if not 0.0 <= p_valid <= 1.0:
        raise ValueError("p_valid must be between 0 and 1")
    u = partial(utility, rho=rho)
    eus = {a: expected_utility(lottery(a, p_valid), u) for a in ("APPROVE", "ESCALATE")}
    docs = 0.0
    for signal in ("PASS", "FLAG"):
        q, chance = posterior(p_valid, signal)
        docs += chance * follow_up(q, rho)[1]
    eus["REQUEST_DOCS"] = docs
    return eus


# ---------------------------------------------------------------------------
# TODO 3: choose, then stress-test the choice
# ---------------------------------------------------------------------------


def pick(eus: dict[str, float]) -> str:
    """The highest-utility action; a tie goes to the more conservative one."""
    if not eus or set(eus) - set(CONSERVATIVE_ORDER):
        raise ValueError(f"need one or more of {CONSERVATIVE_ORDER}")
    best = max(eus.values())
    return next(a for a in CONSERVATIVE_ORDER if a in eus and best - eus[a] <= 1e-12)


def sensitivity(p_valid: float, rho: float = 1.0, band: float = BAND) -> dict:
    """Does the choice survive an error of up to `band` in the probability?"""
    if not 0.0 <= p_valid <= 1.0:
        raise ValueError("p_valid must be between 0 and 1")
    if band < 0:
        raise ValueError("band must not be negative")
    k_lo = math.ceil(round(max(0.0, p_valid - band) * 1000, 6))
    k_hi = math.floor(round(min(1.0, p_valid + band) * 1000, 6))
    action = choose(p_valid, rho)
    seen = {choose(k / 1000, rho) for k in range(k_lo, k_hi + 1)} | {action}
    in_band = [a for a in CONSERVATIVE_ORDER if a in seen]
    robust = len(in_band) == 1
    return {
        "action": action,
        "actions_in_band": in_band,
        "robust": robust,
        "safe_action": action if robust else in_band[0],
    }


# ---------------------------------------------------------------------------
# Provided: decisions and reports
# ---------------------------------------------------------------------------


def expected_dollars(action: str, p_valid: float, rho: float = 1.0) -> float:
    """Expected dollar result of an action (REQUEST_DOCS needs follow_up)."""
    if action != "REQUEST_DOCS":
        return sum(p * x for p, x in lottery(action, p_valid))
    total = 0.0
    for signal in ("PASS", "FLAG"):
        q, chance = posterior(p_valid, signal)
        then, _ = follow_up(q, rho)
        total += chance * sum(p * x for p, x in lottery(then, q, DOC_COST))
    return total


def choose(p: float, rho: float = 1.0) -> str:
    """The maximum-expected-utility action at probability p."""
    return pick(evaluate_actions(p, rho))


def value_of_information(p: float, rho: float = 1.0) -> float:
    """Dollars gained (net of its cost) by asking first instead of acting now."""
    eus = evaluate_actions(p, rho)
    act_now = max(eus["APPROVE"], eus["ESCALATE"])
    asking = certainty_equivalent(eus["REQUEST_DOCS"], rho)
    return asking - certainty_equivalent(act_now, rho)


def decision_regions(
    rho: float = 1.0, step: float = 0.001
) -> list[tuple[float, float, str]]:
    """(lowest p, highest p, action) for each stretch of the probability grid."""
    n = round(1 / step)
    regions: list[tuple[float, float, str]] = []
    for k in range(n + 1):
        p = k / n
        action = choose(p, rho)
        if regions and regions[-1][2] == action:
            regions[-1] = (regions[-1][0], p, action)
        else:
            regions.append((p, p, action))
    return regions


def decision_regions_table() -> None:
    """Print which action wins where, for the three risk attitudes."""
    print("Winning action by probability that the application is valid")
    for name, rho in PROFILES.items():
        stretches = ", ".join(
            f"{a} {lo:.3f}-{hi:.3f}" for lo, hi, a in decision_regions(rho)
        )
        print(f"{name:<8}(rho {rho}): {stretches}")


def triage_report(profile: str, band: float = BAND) -> list[dict]:
    """Print and return the decision for every case under one risk attitude."""
    rho = PROFILES[profile]
    print(f"Triage, {profile} program (rho {rho}), stress test p_ref +/- {band}")
    print("CE = certainty equivalent in $; Ask $ = value of asking first, net of cost")
    print(
        f"{'Case':<6}{'p_ref':>6}  {'Action':<13}{'CE appr':>9}{'CE esc':>9}"
        f"{'CE docs':>9}{'Ask $':>9}  {'Status':<8}Safe action"
    )
    rows = []
    for case in CASES:
        eus = evaluate_actions(case.p_ref, rho)
        ces = {a: certainty_equivalent(eu, rho) for a, eu in eus.items()}
        row = {
            "id": case.id,
            "p_ref": case.p_ref,
            "ce": ces,
            "value_of_asking": value_of_information(case.p_ref, rho),
            **sensitivity(case.p_ref, rho, band),
        }
        rows.append(row)
        print(
            f"{case.id:<6}{case.p_ref:>6.2f}  {row['action']:<13}"
            f"{ces['APPROVE']:>9.2f}{ces['ESCALATE']:>9.2f}"
            f"{ces['REQUEST_DOCS']:>9.2f}{row['value_of_asking']:>9.2f}  "
            f"{'ROBUST' if row['robust'] else 'FRAGILE':<8}{row['safe_action']}"
        )
    return rows


def compare_policies(rho: float = 1.0) -> dict:
    """Print the 0.80 rule against maximum expected utility, in expected dollars."""
    print(f"Expected $ per case: 'approve at {THRESHOLD:.2f}' vs utility (rho {rho})")
    print(
        f"{'Case':<6}{'p_ref':>6}  {'Threshold':<10}{'$':>8}  "
        f"{'Max utility':<13}{'$':>8}  Safe action"
    )
    rows = []
    for case in CASES:
        old, new = threshold_rule(case.p_ref), choose(case.p_ref, rho)
        row = {
            "id": case.id,
            "p_ref": case.p_ref,
            "threshold_action": old,
            "threshold_dollars": expected_dollars(old, case.p_ref, rho),
            "meu_action": new,
            "meu_dollars": expected_dollars(new, case.p_ref, rho),
            "safe_action": sensitivity(case.p_ref, rho)["safe_action"],
        }
        rows.append(row)
        print(
            f"{case.id:<6}{case.p_ref:>6.2f}  {old:<10}"
            f"{row['threshold_dollars']:>8.2f}  {new:<13}"
            f"{row['meu_dollars']:>8.2f}  {row['safe_action']}"
        )
    old_total = sum(r["threshold_dollars"] for r in rows)
    new_total = sum(r["meu_dollars"] for r in rows)
    print(f"threshold total {old_total:.2f}")
    print(f"expected-utility total {new_total:.2f}")
    print(f"saved {new_total - old_total:.2f}")
    return {"rows": rows, "threshold_total": old_total, "meu_total": new_total}


def estimate_p(llm: Any, case: Case, cache: bool = True) -> float:
    """Ask the model for P(valid) from the note alone (1 call, plus 1 JSON retry)."""
    prompt = ESTIMATE_PROMPT.format(id=case.id, text=case.text)
    reply = llm.generate_json(prompt, ESTIMATE_SCHEMA, retries=1, cache=cache)
    p = float(reply["p_valid"])
    if not 0.0 <= p <= 1.0:  # also rejects NaN, which passes a min/max schema
        raise ValueError(f"model probability {p} is not between 0 and 1")
    return p


def calibration_report(
    llm: Any,
    cases: tuple[Case, ...] = CASES,
    rho: float = 1.0,
    band: float = BAND,
    cache: bool = True,
) -> Optional[dict]:
    """Compare decisions from model-written probabilities with the audit rates."""
    if llm is None:
        print("SKIP calibration: no model backend")
        return None
    from labkit import LabkitError  # pylint: disable=import-outside-toplevel

    # Decide from the audit rates first: an unfinished TODO then costs no quota.
    refs = {c.id: sensitivity(c.p_ref, rho, band)["action"] for c in cases}
    print(
        f"{'Case':<6}{'p_ref':>6}{'p_llm':>7}  {'From p_ref':<13}{'From p_llm':<13}"
        f"{'Flip':<5}{'Status':<8}Safe action"
    )
    rows, failed = [], []
    for case in cases:
        try:
            p_llm = estimate_p(llm, case, cache=cache)
        except (LabkitError, ValueError) as exc:
            failed.append(case.id)
            print(f"{case.id:<6} NO ESTIMATE ({type(exc).__name__}: {exc})")
            continue
        check = sensitivity(p_llm, rho, band)
        row = {
            "id": case.id,
            "p_ref": case.p_ref,
            "p_llm": p_llm,
            "action_ref": refs[case.id],
            "action_llm": check["action"],
            "flip": check["action"] != refs[case.id],
            "robust_llm": check["robust"],
            "safe_action_llm": check["safe_action"],
        }
        rows.append(row)
        print(
            f"{case.id:<6}{case.p_ref:>6.2f}{p_llm:>7.2f}  {row['action_ref']:<13}"
            f"{row['action_llm']:<13}{'yes' if row['flip'] else 'no':<5}"
            f"{'ROBUST' if row['robust_llm'] else 'FRAGILE':<8}{check['safe_action']}"
        )
    flips = sum(r["flip"] for r in rows)
    gap = None
    if rows:
        gap = round(sum(abs(r["p_llm"] - r["p_ref"]) for r in rows) / len(rows), 4)
    print(f"estimates {len(rows)} of {len(cases)}; flips {flips}; mean gap {gap}")
    print("p_llm is a written guess, not an audited frequency.")
    return {"rows": rows, "flips": flips, "mean_abs_gap": gap, "failed": failed}


def run_reports() -> None:
    """Run the four reports; say which TODO is missing instead of crashing."""
    for report in (
        decision_regions_table,
        partial(triage_report, "neutral"),
        partial(triage_report, "averse"),
        compare_policies,
    ):
        print()
        try:
            report()
        except NotImplementedError as exc:
            print(f"Report skipped: {exc} not done yet")
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            print(f"Report stopped by a bug: {type(exc).__name__}: {exc}")


def main() -> None:
    """Walk through the We Do steps, show TODO status, then run the reports."""
    print("We Do 1: expected utility of the chapter's three portfolios")
    for name, bet in PORTFOLIOS.items():
        print(
            f"  {name}: sqrt utility {expected_utility(bet, math.sqrt):.2f}, "
            f"linear (expected value) {expected_utility(bet, lambda x: x):,.0f}"
        )
    print("\nWe Do 2: the triage problem")
    show_outcomes()
    print(f"threshold_rule(0.85) -> {threshold_rule(0.85)}; expected dollars at 0.85:")
    for action in ("APPROVE", "ESCALATE"):
        print(f"  {action:<9}{expected_dollars(action, 0.85):.2f}")
    print("\nWe Do 3: how the document check updates a 0.90 belief")
    for signal in ("PASS", "FLAG"):
        q, chance = posterior(0.90, signal)
        print(f"  {signal}: P(valid) becomes {q:.6f}; seen {chance:.3f} of the time")
    print()
    checks: dict[int, Callable[[], object]] = {
        1: lambda: certainty_equivalent(utility(-250.0)),
        2: lambda: (follow_up(0.9), evaluate_actions(0.9)),
        3: lambda: (pick({"APPROVE": 1.0}), sensitivity(0.9)),
    }
    for number, check in checks.items():
        try:
            check()
            print(f"TODO {number} runs (python3 test_lab.py checks the answers)")
        except NotImplementedError as exc:
            if str(exc) == f"TODO {number}":
                print(f"TODO {number} not done yet")
            else:
                print(f"TODO {number} cannot run until {exc} is done")
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            print(f"TODO {number} raised {type(exc).__name__}: {exc}")
    run_reports()


if __name__ == "__main__":
    main()
