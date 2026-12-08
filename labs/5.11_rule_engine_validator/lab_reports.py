"""
Chapter 5.11 Lab: provided printing code (do not edit).

starter.py and solution.py call these functions with themselves as `impl`, so
every table shows what YOUR resolve, run, explain, and validate do.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from policy_data import (
    AGENDA3_WM,
    BASE_RULES,
    CASE_A,
    CASE_B,
    GRID,
    INPUTS,
    fixed_rules,
)
from rules_kit import (
    Finding,
    RunResult,
    activations,
    grid_cases,
    naive_run,
    print_findings,
    propose_rules,
    prove,
    show_proof,
    show_rules,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))


def strategy_table(impl: Any) -> None:
    """CASE_A under each conflict-resolution strategy."""
    print(f"{'strategy':<13}{'firing order':<25}{'decision':<19}{'tier':<10}clashes")
    for strategy in impl.STRATEGIES:
        result = impl.run(BASE_RULES, CASE_A, strategy)
        order = " ".join(f.rule_id for f in result.trace)
        print(
            f"{strategy:<13}{order:<25}{result.wm.get('decision', '-'):<19}"
            f"{result.wm.get('tier', '-'):<10}{len(result.contradictions)}"
        )


def contradiction_table(impl: Any) -> None:
    """CASE_B under each contradiction policy."""
    print(f"{'policy':<11}{'firing order':<25}{'decision':<19}{'reason':<18}stopped")
    for policy in impl.POLICIES:
        result = impl.run(BASE_RULES, CASE_B, on_contradiction=policy)
        order = " ".join(f.rule_id for f in result.trace)
        print(
            f"{policy:<11}{order:<25}{result.wm.get('decision', '-'):<19}"
            f"{result.wm.get('reason', '-'):<18}{result.stopped_reason}"
        )


def amendment_review(impl: Any, llm: Any) -> list[Finding]:
    """Have a model translate the amendment, then show what the validator says.

    At most 3 model calls. Only the findings that name a candidate are printed.
    """
    if llm is None:
        print("SKIP: no model backend, so there is no translation to review")
        return []
    try:
        impl.validate(BASE_RULES, INPUTS, GRID)  # spend no calls on unfinished code
    except NotImplementedError as exc:
        print(f"{exc} not finished: amendment review skipped, no model calls made")
        return []
    from labkit import BackendError  # pylint: disable=import-outside-toplevel

    try:
        candidates, rejected = propose_rules(llm)
    except BackendError as exc:
        print(f"FAIL: the model call failed, so nothing was reviewed: {exc}")
        return []
    for reason in rejected:
        print(f"REJECTED before review: {reason}")
    if not candidates:
        print("FAIL: there is no candidate rule to review")
        return []
    print("Candidate rules (from the model, not approved):")
    show_rules(candidates)
    rules = fixed_rules() + candidates
    traces = [impl.run(rules, case).trace for case in grid_cases(GRID)]
    for rule in candidates:
        hits = sum(any(f.rule_id == rule.id for f in trace) for trace in traces)
        inert = "" if hits else " (inert: check its attribute names and value types)"
        print(f"{rule.id} fires in {hits} of {len(traces)} cases{inert}")
    ids = {rule.id for rule in candidates}
    findings = impl.validate(rules, INPUTS, GRID)
    named = [f for f in findings if ids & set(f.rules)]
    if named:
        print_findings(named)
    else:
        print("No finding names a candidate. That is not approval: review them.")
    return named


def report(impl: Any, llm: Any = None) -> None:
    """The analyst summary: strategies, policies, one explanation, findings."""
    print("1. CASE_A by conflict-resolution strategy")
    strategy_table(impl)
    print("\n2. CASE_B by contradiction policy")
    contradiction_table(impl)
    print("\n3. Why was CASE_B decided that way?")
    print("\n".join(impl.explain(impl.run(BASE_RULES, CASE_B), "decision")))
    print("\n4. Validator on the 12 base rules, 96 cases")
    print_findings(impl.validate(BASE_RULES, INPUTS, GRID))
    print("\n5. Validator after R02 is corrected to <= 150")
    print_findings(impl.validate(fixed_rules(), INPUTS, GRID))
    print("\n6. The LLM-translated amendment")
    amendment_review(impl, llm)


def _we_do() -> None:
    print("We Do 1: the rule base")
    show_rules(BASE_RULES)
    ids, reason = naive_run(BASE_RULES, CASE_A)
    print(f"\nWe Do 2: no refraction: {' '.join(ids)} (stopped: {reason})")
    print("\nWe Do 3: agendas")
    first = activations(BASE_RULES, CASE_A, set())
    print(f"CASE_A, nothing fired yet: {', '.join(a.rule.id for a in first)}")
    third = activations(BASE_RULES, AGENDA3_WM, {a.key for a in first})
    print(f"AGENDA3_WM, those two fired: {', '.join(a.rule.id for a in third)}")
    print("\nWe Do 4: backward chaining on CASE_B, goal approve_expedited")
    show_proof(prove(BASE_RULES, ("decision", "approve_expedited"), INPUTS, CASE_B.get))


def main(impl: Any) -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    _we_do()
    print()
    checks = (
        lambda: impl.resolve(activations(BASE_RULES, CASE_A, set()), "hybrid"),
        lambda: impl.run(BASE_RULES, CASE_A),
        lambda: impl.explain(RunResult({}, [], [], {}, "quiescence"), "decision"),
        lambda: impl.validate(BASE_RULES, INPUTS, GRID),
    )
    done = 0
    for number, check in enumerate(checks, 1):
        try:
            check()
            done += 1
            print(f"TODO {number}: done")
        except NotImplementedError:
            print(f"TODO {number}: not finished")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=20, required=False)
    print()
    if done == len(checks):
        report(impl, llm)
    else:
        amendment_review(impl, llm)
    if llm is not None:
        labkit.report()
