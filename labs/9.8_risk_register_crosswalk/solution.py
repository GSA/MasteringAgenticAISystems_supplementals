"""
Chapter 9.8 lab, reference solution: validate, score, and crosswalk a register.

Run: python3 solution.py   (no model needed; model steps print SKIP)

Everything graded here is deterministic: committed data, a simulated date, and
no network. The rule throughout is fail closed: anything missing, unknown, or
out of date never counts as treated or covered.

The crosswalk is a teaching map. It is not an official equivalence between
frameworks, not proof of compliance, and not legal advice.
"""

# The TODO headings are part of the lab, and READINGS is only ever read.
# pylint: disable=fixme,dangerous-default-value

from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from register_data import (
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
from register_tools import (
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


def _is_int_in(value: Any, low: int, high: int) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    )


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_number(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _is_measurable(mitigation: Dict[str, Any], policy: Dict[str, Any]) -> bool:
    metric, target = mitigation.get("metric"), mitigation.get("target")
    return (
        isinstance(metric, str)
        and len(metric.split()) >= 3
        and isinstance(target, dict)
        and target.get("op") in policy["comparators"]
        and _is_number(target.get("value"))
        and target.get("unit") in policy["measurable_units"]
        and _is_int_in(mitigation.get("review_every_days"), 1, 365)
    )


def _check_mitigation(
    number: int, item: Any, profile: Dict[str, Any], policy: Dict[str, Any]
) -> List[str]:
    if not isinstance(item, dict):
        return [f"E_MITIGATION entry {number} is not an object: {item!r}"]
    name = item["id"] if _has_text(item.get("id")) else f"entry {number}"
    errors = [
        f"E_MISSING {name} has no {key}"
        for key in ("id", "action")
        if not _has_text(item.get(key))
    ]
    if item.get("owner") not in profile["roles"]:
        errors.append(f"E_OWNER {name} owner={item.get('owner')!r} is not a role")
    if not _is_measurable(item, policy):
        errors.append(f"E_MEASURABLE {name} cannot be measured and re-checked")
    errors += [
        f"E_REDUCTION {name} {key} must be an integer 0-4"
        for key in ("reduces_likelihood", "reduces_impact")
        if not _is_int_in(item.get(key), 0, 4)
    ]
    return errors


def _acceptance_ok(acceptance: Any, profile: Dict[str, Any]) -> bool:
    if not isinstance(acceptance, dict):
        return False
    if acceptance.get("approver") not in profile["roles"]:
        return False
    try:
        date.fromisoformat(acceptance.get("accepted_until"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


def _check_identity(
    risk: Dict[str, Any], profile: Dict[str, Any], policy: Dict[str, Any]
) -> List[str]:
    errors = [
        f"E_MISSING {key} is empty"
        for key in ("id", "title")
        if key in risk and not _has_text(risk[key])
    ]
    if "affected" in risk:
        affected = risk["affected"]
        if not isinstance(affected, list) or not affected:
            errors.append("E_MISSING affected must be a non-empty list")
        else:
            errors += [
                f"E_AFFECTED {group!r} is not a known group"
                for group in affected
                if group not in policy["affected_groups"]
            ]
    feature, category = risk.get("feature"), risk.get("category")
    if "feature" in risk and not (
        isinstance(feature, str) and feature in profile["features"]
    ):
        errors.append(f"E_FEATURE {feature!r} is not a feature of the system")
    if "category" in risk and not (
        isinstance(category, str) and category in policy["appetite"]
    ):
        errors.append(f"E_CATEGORY {category!r} has no risk appetite")
    if "treatment" in risk and risk["treatment"] not in TREATMENTS:
        errors.append(f"E_TREATMENT {risk['treatment']!r} is not a treatment")
    return errors


def validate_risk(
    risk: Any,
    catalog: Any = CATALOG,
    profile: Dict[str, Any] = PROFILE,
    policy: Dict[str, Any] = POLICY,
) -> List[str]:
    """One message per problem, each starting with its code. [] means valid."""
    if not isinstance(risk, dict):
        return ["E_MISSING risk is not an object"]
    errors = [f"E_MISSING {key}" for key in RISK_FIELDS if key not in risk]
    errors += _check_identity(risk, profile, policy)
    errors += check_scale(risk)
    if "rmf_refs" in risk:
        refs = risk["rmf_refs"]
        if not isinstance(refs, list) or not refs:
            errors.append("E_REF rmf_refs must be a non-empty list")
        else:
            errors += [
                f"E_REF {ref!r} is not a NIST AI RMF 1.0 subcategory"
                for ref in refs
                if normalize_ref(ref) not in catalog
            ]
    if "mitigations" in risk:
        items = risk["mitigations"]
        if not isinstance(items, list):
            errors.append("E_MITIGATION mitigations must be a list")
        else:
            if not items and risk.get("treatment") in TREATMENTS[:3]:
                errors.append(f"E_MITIGATION {risk['treatment']} needs a mitigation")
            for number, item in enumerate(items, start=1):
                errors += _check_mitigation(number, item, profile, policy)
            ids = [
                m["id"] for m in items if isinstance(m, dict) and _has_text(m.get("id"))
            ]
            if len(ids) != len(set(ids)):
                errors.append("E_MITIGATION two mitigations share one id")
    if risk.get("treatment") == "accept" and not _acceptance_ok(
        risk.get("acceptance"), profile
    ):
        errors.append("E_ACCEPT needs a role as approver and an accepted_until date")
    return errors


# ---------------------------------------------------------------------------
# TODO 2: is this control working, on recent evidence?
# ---------------------------------------------------------------------------


def mitigation_status(
    mitigation: Dict[str, Any], readings: Sequence[Reading], today: date
) -> str:
    """'effective', 'failing', 'stale', or 'no_data' on the given date."""
    seen = [
        (day, value)
        for name, day, value in readings
        if name == mitigation["id"] and day <= today
    ]
    if not seen:
        return "no_data"
    latest = max(day for day, _ in seen)
    if (today - latest).days > mitigation["review_every_days"]:
        return "stale"
    target = mitigation["target"]
    met = all(
        OPS[target["op"]](value, target["value"])
        for day, value in seen
        if day == latest
    )
    return "effective" if met else "failing"


# ---------------------------------------------------------------------------
# TODO 3: score one risk and decide
# ---------------------------------------------------------------------------


def assess_risk(
    risk: Any,
    readings: Sequence[Reading],
    policy: Dict[str, Any] = POLICY,
    today: date = TODAY,
) -> Assessment:
    """Inherent and residual risk, and the decision against appetite."""
    if validate_risk(risk, CATALOG, PROFILE, policy):
        risk_id = str(risk.get("id", "?")) if isinstance(risk, dict) else "?"
        return Assessment(risk_id, "invalid")
    statuses = {
        m["id"]: mitigation_status(m, readings, today) for m in risk["mitigations"]
    }
    working = [m for m in risk["mitigations"] if statuses[m["id"]] == "effective"]
    likelihood = max(
        1, risk["likelihood"] - sum(m["reduces_likelihood"] for m in working)
    )
    impact = max(1, risk["impact"] - sum(m["reduces_impact"] for m in working))
    residual = likelihood * impact
    limit = policy["hard_limit"]
    if impact >= limit["residual_impact"] and set(risk["affected"]) & set(
        limit["affected"]
    ):
        decision = "blocked"
    elif residual <= policy["appetite"][risk["category"]]:
        decision = "within_appetite"
    elif _exception_holds(risk, residual, policy, today):
        decision = "accepted_exception"
    else:
        decision = "action_required"
    inherent = risk["likelihood"] * risk["impact"]
    return Assessment(
        risk["id"],
        decision,
        inherent,
        band(inherent, policy),
        likelihood,
        impact,
        residual,
        band(residual, policy),
        statuses,
    )


def _exception_holds(
    risk: Dict[str, Any], residual: int, policy: Dict[str, Any], today: date
) -> bool:
    if risk["treatment"] != "accept":
        return False
    acceptance = risk["acceptance"]
    authority = policy["acceptance_authority"].get(acceptance["approver"], 0)
    until = date.fromisoformat(acceptance["accepted_until"])
    return bool(authority >= residual and until >= today)


# ---------------------------------------------------------------------------
# TODO 4: crosswalk the register
# ---------------------------------------------------------------------------


def crosswalk_coverage(  # pylint: disable=too-many-locals
    risks: Sequence[Any],
    crosswalk: Dict[str, Dict[str, List[str]]] = CROSSWALK,
    profile: Dict[str, Any] = PROFILE,
    readings: Sequence[Reading] = READINGS,
    policy: Dict[str, Any] = POLICY,
    today: date = TODAY,
) -> Dict[str, Any]:
    """What the register points at, and what current evidence actually backs."""
    functions = dict.fromkeys(FUNCTIONS, 0)
    iso_mapped: Set[str] = set()
    iso_covered: Set[str] = set()
    eu_mapped: Dict[str, Set[str]] = {}
    eu_covered: Dict[str, Set[str]] = {}
    for risk in risks:
        feature: Optional[Any] = risk.get("feature") if isinstance(risk, dict) else None
        # A feature named only by invalid entries must still show its gaps.
        if isinstance(feature, str) and feature in profile["features"]:
            eu_mapped.setdefault(feature, set())
            eu_covered.setdefault(feature, set())
        if validate_risk(risk, CATALOG, profile, policy):
            continue
        result = assess_risk(risk, readings, policy, today)
        backed = (
            result.decision in TREATED
            # at least one control, and every control passing today
            and set(result.statuses.values()) == {"effective"}
            and not is_draft(risk)
        )
        for raw in risk["rmf_refs"]:
            ref = str(normalize_ref(raw))
            functions[ref.split()[0]] += 1
            row = crosswalk.get(ref, crosswalk.get(ref.rsplit(".", 1)[0], {}))
            iso_mapped.update(row.get("iso", []))
            eu_mapped[risk["feature"]].update(row.get("eu", []))
            if backed:
                iso_covered.update(row.get("iso", []))
                eu_covered[risk["feature"]].update(row.get("eu", []))
    iso_gaps = [area for area in ANNEX_A if area not in iso_covered]
    eu_gaps = {
        name: [
            duty
            for duty in eu_obligations(profile["features"][name])
            if duty not in covered
        ]
        for name, covered in eu_covered.items()
    }
    return {
        "functions": functions,
        "missing_functions": [f for f in FUNCTIONS if not functions[f]],
        "iso_covered": sort_codes(iso_covered),
        "iso_gaps": iso_gaps,
        "iso_claimed": [area for area in iso_gaps if area in iso_mapped],
        "eu_covered": {name: sort_codes(v) for name, v in eu_covered.items()},
        "eu_gaps": eu_gaps,
        "eu_claimed": {
            name: [duty for duty in gaps if duty in eu_mapped[name]]
            for name, gaps in eu_gaps.items()
        },
    }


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
