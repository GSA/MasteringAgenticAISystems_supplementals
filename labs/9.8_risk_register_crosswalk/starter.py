"""
Chapter 9.8 lab: validate, score, and crosswalk an AI risk register.

Implement TODO 1 to TODO 4 without changing any signature.
Run: python3 starter.py   (no model needed; model steps print SKIP)
Test: python3 test_lab.py

Everything graded is deterministic: committed data, a simulated date, and no
network. The rule throughout is fail closed: anything missing, unknown, or out
of date never counts as treated or covered.

The crosswalk is a teaching map. It is not an official equivalence between
frameworks, not proof of compliance, and not legal advice.
"""

# The imports are ready for your code, so some are unused until you finish.
# pylint: disable=unused-import,unused-argument,import-error
# The TODO headings are part of the lab, and READINGS is only ever read.
# pylint: disable=fixme,dangerous-default-value

from __future__ import annotations

import math  # noqa: F401
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set  # noqa: F401

from register_data import (  # noqa: F401
    ANNEX_A,
    CATALOG,
    CROSSWALK,
    POLICY,
    PROFILE,
    READINGS,
    REGISTER,
    TODAY,
    Reading,
)
from register_tools import (  # noqa: F401
    FUNCTIONS,
    OPS,
    PROPOSAL_SCHEMA,
    RISK_FIELDS,
    TREATED,
    TREATMENTS,
    Assessment,
    band,
    check_scale,
    eu_obligations,
    eu_tier,
    format_report,
    heat_map,
    is_draft,
    load_fixture_proposals,
    normalize_ref,
    proposal_prompt,
    show_catalog,
    show_profile,
    show_proposals,
    show_triage,
    sort_codes,
    todo_status,
    triage,
)

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

__all__ = [
    "CATALOG",
    "Assessment",
    "assess_risk",
    "check_scale",
    "crosswalk_coverage",
    "eu_obligations",
    "eu_tier",
    "heat_map",
    "load_fixture_proposals",
    "mitigation_status",
    "normalize_ref",
    "propose_and_triage",
    "propose_risks",
    "register_report",
    "show_catalog",
    "show_profile",
    "show_proposals",
    "show_triage",
    "validate_risk",
]


# ---------------------------------------------------------------------------
# TODO 1: validate one register entry
# ---------------------------------------------------------------------------


def validate_risk(
    risk: Any,
    catalog: Any = CATALOG,
    profile: Dict[str, Any] = PROFILE,
    policy: Dict[str, Any] = POLICY,
) -> List[str]:
    """One message per problem, each starting with its code. [] means valid.

    Messages look like check_scale's: the code, a space, then the detail.
    Order does not matter. This function never raises, whatever it is given.

    A value that is not a dict gives ["E_MISSING risk is not an object"].

    E_MISSING      a field in RISK_FIELDS is absent (check nothing else about
                   it); id or title is not a non-empty string; affected is not
                   a non-empty list; a mitigation has no id or no action.
    E_AFFECTED     an affected group is not in policy["affected_groups"].
    E_FEATURE      feature is not in profile["features"].
    E_CATEGORY     category is not in policy["appetite"].
    E_TREATMENT    treatment is not in TREATMENTS.
    E_SCALE        use check_scale.
    E_REF          rmf_refs is not a non-empty list (one message), or one
                   entry's normalize_ref is not in catalog (one per entry).
    E_MITIGATION   mitigations is not a list; it is empty although treatment is
                   avoid, mitigate, or transfer; an entry is not a dict; or two
                   entries share one id.

    For each mitigation that is a dict:
    E_OWNER        owner is not in profile["roles"].
    E_MEASURABLE   one message if any of these fails: metric is a string of at
                   least 3 words; target is a dict whose op is in
                   policy["comparators"], whose value is a finite int or float
                   (not bool), and whose unit is in
                   policy["measurable_units"]; review_every_days is an int
                   from 1 to 365.
    E_REDUCTION    reduces_likelihood or reduces_impact is not an int 0 to 4.

    E_ACCEPT       treatment is "accept" but acceptance is not a dict with a
                   role as approver and an ISO date as accepted_until.
    """
    raise NotImplementedError("TODO 1")


# ---------------------------------------------------------------------------
# TODO 2: is this control working, on recent evidence?
# ---------------------------------------------------------------------------


def mitigation_status(
    mitigation: Dict[str, Any], readings: Sequence[Reading], today: date
) -> str:
    """'effective', 'failing', 'stale', or 'no_data' on the given date.

    Use only this mitigation's readings dated on or before `today`; none gives
    "no_data". If the latest one is more than review_every_days old, the answer
    is "stale". Otherwise it is "effective" when every reading on that latest
    date meets the target (see OPS), and "failing" when one does not.
    """
    raise NotImplementedError("TODO 2")


# ---------------------------------------------------------------------------
# TODO 3: score one risk and decide
# ---------------------------------------------------------------------------


def assess_risk(
    risk: Any,
    readings: Sequence[Reading],
    policy: Dict[str, Any] = POLICY,
    today: date = TODAY,
) -> Assessment:
    """Inherent and residual risk, and the decision against appetite.

    An entry with validate_risk problems gets decision "invalid" and no scores:
    return Assessment(risk_id, "invalid"), with "?" if there is no id.

    inherent = likelihood x impact. Only "effective" mitigations reduce:
    residual likelihood = max(1, likelihood - their reduces_likelihood), and
    the same for impact. band() names a score.

    The first rule that matches decides:
      "blocked"             residual impact reaches the hard limit in
                            policy["hard_limit"] and one of its groups is
                            affected
      "within_appetite"     residual <= policy["appetite"][category]
      "accepted_exception"  treatment is "accept", the approver's
                            policy["acceptance_authority"] >= residual, and
                            accepted_until >= today
      "action_required"     everything else

    Fill statuses with {mitigation id: mitigation_status}. The budget
    (financial_reserve_usd) plays no part.
    """
    raise NotImplementedError("TODO 3")


# ---------------------------------------------------------------------------
# TODO 4: crosswalk the register
# ---------------------------------------------------------------------------


def crosswalk_coverage(
    risks: Sequence[Any],
    crosswalk: Dict[str, Dict[str, List[str]]] = CROSSWALK,
    profile: Dict[str, Any] = PROFILE,
    readings: Sequence[Reading] = READINGS,
    policy: Dict[str, Any] = POLICY,
    today: date = TODAY,
) -> Dict[str, Any]:
    """What the register points at, and what current evidence actually backs.

    Skip entries with validate_risk problems. For each ref of a valid entry,
    take crosswalk["MEASURE 2.8"] if it exists, else crosswalk["MEASURE 2"]
    (replace, never merge).

    "Mapped" means any valid entry points at a target. "Covered" means a
    backed entry points at it. An entry is backed when all three are true:
      - its decision (assess_risk) is in TREATED;
      - it has at least one mitigation, and every one is "effective" today;
      - it is not a model draft (is_draft).
    A feature appears in the eu_ results if any entry names it, even an invalid
    one.

    Return a dict with these keys:
      functions          {function: number of refs}, all of FUNCTIONS
      missing_functions  functions with no ref
      iso_covered        sort_codes of the covered ISO codes
      iso_gaps           ANNEX_A areas not covered, in ANNEX_A order
      iso_claimed        the iso_gaps that are mapped
      eu_covered         {feature: sort_codes of the covered EU codes}
      eu_gaps            {feature: eu_obligations not covered, in that order}
      eu_claimed         {feature: the eu_gaps that are mapped}
    """
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: report, model proposals, and the command-line walkthrough
# ---------------------------------------------------------------------------


def register_report(
    risks: Sequence[Any] = REGISTER,
    readings: Sequence[Reading] = READINGS,
    today: date = TODAY,
) -> Dict[str, Any]:
    """Print the board report and return its parts."""
    invalid: Dict[str, List[str]] = {}
    assessed = []
    for risk in risks:
        problems = validate_risk(risk)
        if problems:
            invalid[str(risk.get("id", "?"))] = problems
        else:
            assessed.append((risk, assess_risk(risk, readings, POLICY, today)))
    coverage = crosswalk_coverage(risks, readings=readings, today=today)
    print(format_report(assessed, invalid, coverage, today))
    return {
        "assessments": {result.risk_id: result for _, result in assessed},
        "invalid": invalid,
        "coverage": coverage,
    }


def propose_risks(
    llm: Any, feature_id: str, n: int = 5, cache: Optional[bool] = None
) -> List[Any]:
    """Ask the model for candidate risks. Nothing is checked here."""
    reply = llm.generate_json(
        proposal_prompt(feature_id, n), PROPOSAL_SCHEMA, retries=1, cache=cache
    )
    return list(reply)


def propose_and_triage(
    llm: Any,
    feature_id: str,
    proposals: Optional[List[Any]] = None,
    cache: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run proposals through validate_risk, with one request for repairs."""
    return triage(llm, feature_id, validate_risk, proposals, cache)


def main() -> None:
    """The We Do steps, the TODO status, and the report."""
    import labkit  # pylint: disable=import-outside-toplevel

    show_profile()
    print()
    show_catalog()
    print()
    heat_map(REGISTER)
    print(f"\ncheck_scale(R-10): {check_scale(REGISTER[9])}\n")
    llm = labkit.connect(needs={"text"}, call_budget=25, required=False)
    if llm is None:
        print("SKIP We Do 5: no model, so nothing is proposed.\n")
    else:
        try:
            show_proposals(propose_risks(llm, "document_followup"))
        except labkit.LabkitError as exc:
            print(f"SKIP We Do 5: the model request failed ({exc})")
    todo_status(
        (
            lambda: validate_risk(REGISTER[0]),
            lambda: mitigation_status(REGISTER[0]["mitigations"][0], READINGS, TODAY),
            lambda: assess_risk(REGISTER[0], READINGS),
            lambda: crosswalk_coverage(REGISTER),
        )
    )
    try:
        print()
        register_report()
    except NotImplementedError as exc:
        print(f"The register report needs {exc}.")
    try:
        print("\nTriage of proposals for document_followup")
        fixture = load_fixture_proposals() if llm is None else None
        if llm is None:
            print("(no model: using hand-written sample proposals, no repair)")
        show_triage(propose_and_triage(llm, "document_followup", fixture))
    except NotImplementedError as exc:
        print(f"Triage needs {exc}.")
    except labkit.LabkitError as exc:
        print(f"SKIP triage: the model request failed ({exc})")
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
