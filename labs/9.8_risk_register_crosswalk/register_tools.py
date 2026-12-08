"""Provided helpers for lab 9.8. Read them; you do not need to edit this file.

Framework IDs, scales, EU tiers, printed reports, and the model plumbing for
proposed risks. Your own logic goes in starter.py.
"""

from __future__ import annotations

import copy
import json
import operator
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from register_data import (
    ANNEX_A_LABELS,
    CATALOG,
    EU_APPLIES_FROM,
    EU_LABELS,
    LABELS,
    LEGAL_STATUS_AS_OF,
    POLICY,
    PROFILE,
    SUBCATEGORY_COUNTS,
)

FUNCTIONS = ("GOVERN", "MAP", "MEASURE", "MANAGE")
TREATMENTS = ("avoid", "mitigate", "transfer", "accept")
RISK_FIELDS = (
    "id",
    "title",
    "feature",
    "category",
    "affected",
    "likelihood",
    "impact",
    "rmf_refs",
    "treatment",
    "mitigations",
)
DECISIONS = ("within_appetite", "blocked", "accepted_exception", "action_required")
TREATED = ("within_appetite", "accepted_exception")
OPS: Dict[str, Callable[[Any, Any], bool]] = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
}
PROPOSAL_SCHEMA = {
    "type": "array",
    "items": {"type": "object"},
    "minItems": 1,
    "maxItems": 8,
}
FIXTURE = Path(__file__).resolve().parent / "fixtures"

_SHORT = {"GV": "GOVERN", "MP": "MAP", "MS": "MEASURE", "MG": "MANAGE"}
_REF = re.compile(
    r"(GOVERN|GV|MAP|MP|MEASURE|MS|MANAGE|MG)[\s_-]*(\d+)\.(\d+)(?:-\d{3})?",
    re.IGNORECASE | re.ASCII,
)

Validator = Callable[[Any], List[str]]


@dataclass(frozen=True)
class Assessment:
    """The result of assess_risk. An invalid entry keeps every score empty."""

    risk_id: str
    decision: str
    inherent: Optional[int] = None
    inherent_band: str = ""
    residual_likelihood: Optional[int] = None
    residual_impact: Optional[int] = None
    residual: Optional[int] = None
    residual_band: str = ""
    statuses: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# IDs, scales, tiers
# ---------------------------------------------------------------------------


def normalize_ref(text: Any) -> Optional[str]:
    """'MS-2.10' or 'MP-5.1-001' -> 'MEASURE 2.10' / 'MAP 5.1'; else None.

    A normalized ID is only well formed. Check it against CATALOG to know
    whether the subcategory exists.
    """
    if not isinstance(text, str):
        return None
    match = _REF.fullmatch(text.strip())
    if match is None:
        return None
    function = match.group(1).upper()
    return f"{_SHORT.get(function, function)} {match.group(2)}.{match.group(3)}"


def sort_codes(codes: Iterable[str]) -> List[str]:
    """Sort 'EU-9' / 'ISO 6.1.2' / 'ISO A.10' codes by number, clauses first."""

    def key(code: str) -> Tuple[bool, List[int]]:
        return "A." in code, [int(n) for n in re.findall(r"\d+", code)]

    return sorted(codes, key=key)


def band(score: int, policy: Dict[str, Any] = POLICY) -> str:
    """The band name for a likelihood x impact score."""
    for low, high, name in policy["bands"]:
        if low <= score <= high:
            return str(name)
    raise ValueError(f"score {score} is outside the 1-25 scale")


def check_scale(risk: Dict[str, Any]) -> List[str]:
    """E_SCALE messages for a likelihood or impact that is not an int 1-5."""
    errors = []
    for key in ("likelihood", "impact"):
        if key not in risk:
            continue
        value = risk[key]
        # bool is a subclass of int in Python, so reject it by name.
        ok = isinstance(value, int) and not isinstance(value, bool)
        if not ok or not 1 <= value <= 5:
            errors.append(f"E_SCALE {key}={value!r} must be an integer 1-5")
    return errors


def eu_tier(feature: Dict[str, Any]) -> str:
    """A simplified EU AI Act tier; it ignores the Article 6(3) exceptions."""
    if feature["prohibited_practice"]:
        return "prohibited"
    if feature["annex_iii_area"]:
        return "high"
    if feature["interacts_with_public"] or feature["generates_content"]:
        return "transparency"
    return "minimal"


def eu_obligations(feature: Dict[str, Any]) -> List[str]:
    """The duties on this lab's short list that apply to a feature."""
    tier = eu_tier(feature)
    if tier == "prohibited":
        return ["EU-5"]
    faces_people = feature["interacts_with_public"] or feature["generates_content"]
    duties: List[str] = []
    if tier == "high":
        duties = [f"EU-{n}" for n in (9, 10, 11, 12, 13, 14, 15, 27)]
    if faces_people:
        duties.append("EU-50")
    return duties


def is_draft(risk: Dict[str, Any]) -> bool:
    """True for a model-proposed entry that no person has adopted."""
    return risk.get("source") == "model"


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def show_profile(profile: Dict[str, Any] = PROFILE) -> None:
    """Print the system, its roles, and each feature's EU tier."""
    print(f"System: {profile['system']} ({profile['organisation']})")
    print(f"Roles ({len(profile['roles'])}): {', '.join(profile['roles'])}")
    print(f"\n{'Feature':<23} {'EU tier':<13} What it does")
    for name, feature in profile["features"].items():
        note = " [proposed]" if feature.get("status") == "proposed" else ""
        print(f"{name:<23} {eu_tier(feature):<13} {feature['description']}{note}")


def show_catalog() -> None:
    """Print the number of NIST AI RMF 1.0 subcategories per function."""
    for function, counts in SUBCATEGORY_COUNTS.items():
        print(f"{function:<8} {sum(counts):>3} subcategories in {len(counts)}")
    print(f"{'total':<8} {len(CATALOG):>3}")
    print(f"{len(LABELS)} of them have a short label in register_data.LABELS.")


def heat_map(register: Sequence[Dict[str, Any]]) -> None:
    """Print inherent likelihood x impact as a 5x5 text grid."""
    cells: Dict[Tuple[int, int], List[str]] = {}
    plotted: List[Tuple[str, int]] = []
    skipped: List[str] = []
    for risk in register:
        if check_scale(risk) or "likelihood" not in risk or "impact" not in risk:
            skipped.append(str(risk.get("id")))
            continue
        where = (risk["likelihood"], risk["impact"])
        cells.setdefault(where, []).append(str(risk["id"]).replace("R-", ""))
        plotted.append((str(risk["id"]), where[0] * where[1]))
    print("Inherent risk (risk numbers in each cell)")
    for impact in range(5, 0, -1):
        row = "".join(
            f"| {' '.join(cells.get((likelihood, impact), [])):<12}"
            for likelihood in range(1, 6)
        )
        print(f"impact {impact} {row}|")
    print("        " + "".join(f"  likelihood {n}"[:14] for n in range(1, 6)))
    bands: Dict[str, List[str]] = {}
    for risk_id, score in plotted:
        bands.setdefault(band(score), []).append(risk_id)
    print(f"Plotted {len(plotted)} entries. By band:")
    for _, _, name in reversed(POLICY["bands"]):
        members = bands.get(name, [])
        print(f"  {name:<10} {len(members)}  {', '.join(members)}")
    if skipped:
        print(f"Skipped, scale is not usable: {', '.join(skipped)}")


def _codes(codes: Sequence[str]) -> str:
    return ", ".join(code.replace("ISO ", "") for code in codes) or "none"


def _why(risk: Dict[str, Any], result: Assessment) -> str:
    parts = []
    if result.statuses:
        found = ", ".join(f"{m} {s}" for m, s in result.statuses.items())
        parts.append(f"evidence: {found}")
    if risk["treatment"] == "accept":
        acceptance = risk["acceptance"]
        limit = POLICY["acceptance_authority"].get(acceptance["approver"], 0)
        parts.append(
            f"acceptance: {acceptance['approver']} (up to {limit}) "
            f"until {acceptance['accepted_until']}"
        )
    return "; ".join(parts) or "no mitigations"


def _eu_dates() -> str:
    later = EU_APPLIES_FROM["EU-9"].isoformat()
    now = EU_APPLIES_FROM["EU-50"].isoformat()
    return (
        f"Application dates, as of {LEGAL_STATUS_AS_OF}: EU-9 to EU-15 and EU-27 "
        f"from {later} (Annex III systems); EU-50 since {now}."
    )


def format_report(  # pylint: disable=too-many-locals
    assessed: Sequence[Tuple[Dict[str, Any], Assessment]],
    invalid: Dict[str, List[str]],
    coverage: Dict[str, Any],
    today: date,
) -> str:
    """The board report as text. It only prints what your functions returned."""
    out = [
        f"{PROFILE['system']} risk register, reviewed as of {today.isoformat()} "
        "(simulated date)",
        "",
        f"{'ID':<5} {'Feature':<22} {'Category':<12} {'Inherent':<13} "
        f"{'Residual':<13} Decision",
    ]
    for risk, result in assessed:
        out.append(
            f"{result.risk_id:<5} {risk['feature']:<22} {risk['category']:<12} "
            f"{f'{result.inherent} {result.inherent_band}':<13} "
            f"{f'{result.residual} {result.residual_band}':<13} {result.decision}"
        )
        out.append(f"      {_why(risk, result)}")
    tally = [sum(r.decision == name for _, r in assessed) for name in DECISIONS]
    out.append("")
    out.append("Decisions: " + " · ".join(f"{n} {t}" for n, t in zip(DECISIONS, tally)))
    problems = sum(len(errors) for errors in invalid.values())
    out.append(
        f"Invalid entries, not scored and counted nowhere: {len(invalid)} entries, "
        f"{problems} problems"
    )
    for risk_id, errors in invalid.items():
        out.append(f"  {risk_id}")
        out.extend(f"    {error}" for error in errors)
    functions = ", ".join(f"{f} {n}" for f, n in coverage["functions"].items())
    out.append(f"\nSubcategory citations by function: {functions}")
    out.append(
        f"missing_functions: {', '.join(coverage['missing_functions']) or 'none'}"
    )
    out.append(
        "\nCrosswalk (a teaching map, not proof of compliance, not legal advice)"
    )
    out.append("A gap has no entry that is within appetite (or under a live exception)")
    out.append("with every control passing today. 'Cited' means an entry points at it")
    out.append("but does not meet that bar.")
    claimed = coverage["iso_claimed"]
    unmapped = [c for c in coverage["iso_gaps"] if c not in claimed]
    out.append(f"ISO/IEC 42001 Annex A gaps: {_codes(coverage['iso_gaps'])}")
    out.append(f"  cited, not yet backed: {_codes(claimed)}")
    out.append(f"  nothing points at: {_codes(unmapped)}")
    out.extend(
        f"  {code.replace('ISO ', '')}: {ANNEX_A_LABELS[code]}"
        for code in coverage["iso_gaps"]
    )
    out.append("EU AI Act gaps by feature (EU-n is Article n):")
    for name, gaps in coverage["eu_gaps"].items():
        tier = eu_tier(PROFILE["features"][name])
        if not gaps:
            out.append(f"  {name} ({tier}): none on this lab's list")
            continue
        claimed = coverage["eu_claimed"][name]
        unmapped = [c for c in gaps if c not in claimed]
        out.append(f"  {name} ({tier}): {_codes(gaps)}")
        out.append(f"    cited, not yet backed: {_codes(claimed)}")
        out.append(f"    nothing points at: {_codes(unmapped)}")
    used = sort_codes({c for gaps in coverage["eu_gaps"].values() for c in gaps})
    out.extend(f"  {code}: {EU_LABELS[code]}" for code in used)
    out.append(_eu_dates())
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Model proposals
# ---------------------------------------------------------------------------


def _rules(feature_id: str) -> str:
    feature = PROFILE["features"][feature_id]
    example = {
        "title": "Reminder email goes to the wrong address",
        "description": "Another person receives an applicant's details.",
        "category": "privacy",
        "affected": ["applicants"],
        "likelihood": 3,
        "impact": 4,
        "rmf_refs": ["MEASURE 2.10"],
        "treatment": "mitigate",
        "mitigations": [
            {
                "action": "Send only to addresses the applicant has confirmed.",
                "owner": "Privacy Officer",
                "metric": "share of sampled emails sent to a confirmed address",
                "target": {"op": ">=", "value": 99, "unit": "%"},
                "review_every_days": 14,
                "reduces_likelihood": 1,
                "reduces_impact": 0,
            }
        ],
    }
    ids = "\n".join(f"  {key}: {label}" for key, label in LABELS.items())
    return (
        "All data is synthetic.\n"
        f"Feature of {PROFILE['system']}: it {feature['description']}.\n"
        f"category is one of: {', '.join(POLICY['appetite'])}.\n"
        f"affected is a list drawn from: {', '.join(POLICY['affected_groups'])}.\n"
        "likelihood and impact are integers 1 to 5.\n"
        "treatment is avoid, mitigate, or transfer. Never propose accept: only "
        "people can accept a risk.\n"
        f"owner is one of: {', '.join(PROFILE['roles'])}.\n"
        "metric is a phrase of at least 3 words that someone can measure.\n"
        f"target.op is one of {', '.join(POLICY['comparators'])}; target.value is "
        f"a number; target.unit is one of {', '.join(POLICY['measurable_units'])}.\n"
        "review_every_days is 1 to 365; the two reduces_ fields are 0 to 4.\n"
        "rmf_refs are NIST AI RMF 1.0 subcategory IDs. Examples:\n"
        f"{ids}\n"
        f"One entry looks like this:\n{json.dumps(example)}"
    )


def proposal_prompt(feature_id: str, n: int = 5) -> str:
    """The prompt that asks for candidate risks."""
    return (
        f"You help a county risk team. Propose {n} different risks, as a JSON "
        f"array of objects, for the feature below.\n{_rules(feature_id)}"
    )


def _repair_prompt(feature_id: str, rejected: Sequence[Tuple[Any, List[str]]]) -> str:
    items = "\n".join(
        f"Entry: {json.dumps(entry)}\nErrors: {'; '.join(errors)}"
        for entry, errors in rejected
    )
    return (
        "These risk register entries failed validation. Fix what the errors name "
        "and keep each entry's id. Reply with a JSON array of the corrected "
        f"entries only.\n{_rules(feature_id)}\n\n{items}"
    )


def as_draft(entry: Any, risk_id: str, feature_id: str) -> Any:
    """Copy a model's entry and take away what a model may not decide.

    Code assigns the IDs (so a draft cannot borrow another control's readings),
    marks it as a draft, and removes any acceptance (a model cannot sign off).
    """
    if not isinstance(entry, dict):
        return entry
    draft = copy.deepcopy(entry)
    draft.pop("acceptance", None)
    draft.update(id=risk_id, feature=feature_id, source="model")
    mitigations = draft.get("mitigations")
    if isinstance(mitigations, list):
        for number, mitigation in enumerate(mitigations, start=1):
            if isinstance(mitigation, dict):
                mitigation["id"] = f"{risk_id}-M{number}"
    return draft


def _apply_repairs(
    fixes: List[Any],
    rejected: List[Tuple[Any, List[str]]],
    feature_id: str,
    validate: Validator,
) -> Tuple[List[Any], List[Tuple[Any, List[str]]]]:
    pending = {e["id"]: (e, why) for e, why in rejected if isinstance(e, dict)}
    fixed: List[Any] = []
    for item in fixes:
        risk_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(risk_id, str) or risk_id not in pending:
            continue
        draft = as_draft(item, risk_id, feature_id)
        errors = validate(draft)
        if errors:
            pending[risk_id] = (draft, errors)
        else:
            fixed.append(draft)
            del pending[risk_id]
    others = [(e, why) for e, why in rejected if not isinstance(e, dict)]
    return fixed, others + list(pending.values())


def triage(
    llm: Any,
    feature_id: str,
    validate: Validator,
    proposals: Optional[List[Any]] = None,
    cache: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate proposals and ask once for repairs. Fails closed.

    An entry is accepted only when `validate` returns no problem. If the repair
    request fails, the entry stays rejected and `repair_error` names why.
    """
    # Imported here so that starter.py can add labs/_kit to the path first.
    from labkit import BackendError, JSONError  # pylint: disable=C0415

    calls = 0
    if proposals is None:
        if llm is None:
            raise ValueError("give a model or a list of recorded proposals")
        proposals = llm.generate_json(
            proposal_prompt(feature_id), PROPOSAL_SCHEMA, retries=1, cache=cache
        )
        calls = 1
    drafts = [
        as_draft(entry, f"P-{number:02d}", feature_id)
        for number, entry in enumerate(proposals, start=1)
    ]
    checked = [(draft, validate(draft)) for draft in drafts]
    accepted = [draft for draft, errors in checked if not errors]
    rejected = [(draft, errors) for draft, errors in checked if errors]
    repair_error = None
    if rejected and llm is not None:
        calls += 1
        try:
            fixes = llm.generate_json(
                _repair_prompt(feature_id, rejected),
                PROPOSAL_SCHEMA,
                retries=1,
                cache=cache,
            )
        except (BackendError, JSONError) as exc:
            repair_error = type(exc).__name__
        else:
            fixed, rejected = _apply_repairs(fixes, rejected, feature_id, validate)
            accepted += fixed
    return {
        "accepted": accepted,
        "rejected": rejected,
        "raw": drafts,
        "calls": calls,
        "repair_error": repair_error,
    }


def load_fixture_proposals() -> List[Any]:
    """Hand-written sample proposals, used when there is no model."""
    path = FIXTURE / "proposals_document_followup.json"
    with open(path, encoding="utf-8") as handle:
        return list(json.load(handle)["proposals"])


def show_proposals(proposals: Sequence[Any]) -> None:
    """Print proposals exactly as given, with nothing checked."""
    print("Unvalidated proposals (do not copy these into a register):")
    for number, entry in enumerate(proposals, start=1):
        if not isinstance(entry, dict):
            print(f"{number}. {entry!r}")
            continue
        print(f"{number}. {entry.get('title')}  refs: {entry.get('rmf_refs')}")
        mitigations = entry.get("mitigations")
        for item in mitigations if isinstance(mitigations, list) else []:
            if isinstance(item, dict):
                print(f"     measure: {item.get('metric')} {item.get('target')}")


def show_triage(result: Dict[str, Any]) -> None:
    """Print which proposals passed the validator and why the rest did not."""
    print(
        f"{len(result['accepted'])} accepted for human review, "
        f"{len(result['rejected'])} rejected, {result['calls']} model request(s)"
    )
    for entry in result["accepted"]:
        print(f"  ACCEPTED {entry['id']} {entry.get('title')}")
    for entry, errors in result["rejected"]:
        label = entry if not isinstance(entry, dict) else entry.get("title")
        risk_id = entry.get("id") if isinstance(entry, dict) else "?"
        print(f"  REJECTED {risk_id} {label}")
        for error in errors:
            print(f"      {error}")
    if result["repair_error"]:
        print(f"  The repair request failed ({result['repair_error']}).")
    print("Accepted means well formed, not true. A draft covers nothing until")
    print("a person adopts it and readings show its controls working.")


def todo_status(probes: Sequence[Callable[[], Any]]) -> bool:
    """Print which TODOs run. True when none raises NotImplementedError."""
    done = True
    for number, probe in enumerate(probes, start=1):
        try:
            probe()
        except NotImplementedError as exc:
            print(f"TODO {number}: not finished ({exc})")
            done = False
        else:
            print(f"TODO {number}: runs (test_lab.py says whether it is right)")
    return done
