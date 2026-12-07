"""
Provided code for Lab 3.7. Read it if you like; you don't need to edit it.

It holds the result types, the schema ("syntactic") check, the catalog-level
overlap and naming checks, the printouts, the prompt a model sees, and the
documentation ablation. starter.py and solution.py both import it, so your code
and the reference solution run on exactly the same helpers.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position
from claimline_data import (  # noqa: E402
    ABLATION_CASES,
    CATALOG_V1,
    CATALOG_V2,
    CONTRACT,
)
from labkit import JSONError, extract_json, validate  # noqa: E402

CATALOGS = {"v1": CATALOG_V1, "v2": CATALOG_V2}
_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_STOPWORDS = set(
    "a an the for of to and or in at on by with from is be use when not their they "
    "this that it has one only never".split()
)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One problem found in a catalog entry or a tool call."""

    code: str
    tool: str
    param: Optional[str] = None
    detail: str = ""


@dataclass(frozen=True)
class BacklogItem:
    """One row of the documentation backlog."""

    tool: str
    param: Optional[str]
    count: int
    codes: tuple[str, ...]
    status: str  # "confirmed" or "investigate"
    lint_codes: tuple[str, ...]


@dataclass
class AuditReport:  # pylint: disable=too-many-instance-attributes
    """The result of auditing a call log."""

    calls: int = 0
    flagged: int = 0
    findings: list[tuple[str, int, Finding]] = field(default_factory=list)
    by_tool: dict[str, list[int]] = field(default_factory=dict)  # [calls, flagged]
    reviewed_bad: int = 0
    caught: int = 0
    false_alarms: int = 0
    missed: list[str] = field(default_factory=list)  # session ids
    unused_tools: list[str] = field(default_factory=list)

    def finding_list(self) -> list[Finding]:
        """Just the findings, without session ids and positions."""
        return [finding for _, _, finding in self.findings]


@dataclass
class AblationRow:  # pylint: disable=too-many-instance-attributes
    """One catalog version, one trial, over all the ablation cases."""

    version: str
    trial: int
    proposed: int = 0
    no_call: int = 0
    parse_failures: int = 0
    findings: int = 0
    flagged: int = 0
    per_case: dict[str, list[Finding]] = field(default_factory=dict)


class ProposalError(ValueError):
    """A model reply that is not a tool proposal."""


# ---------------------------------------------------------------------------
# Provided checks
# ---------------------------------------------------------------------------


def syntactic_check(call: dict, contract: dict) -> list[Finding]:
    """Is the call well-formed? Phantom tool, else missing, extra or bad values."""
    tool, args = call["tool"], call.get("args") or {}
    if tool not in contract:
        names = ", ".join(sorted(contract))
        detail = f"unknown tool '{tool}'; valid tools: {names}"
        return [Finding("PHANTOM", tool, None, detail)]
    schema = contract[tool]["parameters"]
    properties = schema["properties"]
    found = [
        Finding("SCHEMA", tool, name, f"'{name}' is required")
        for name in schema["required"]
        if name not in args
    ]
    found += [
        Finding("SCHEMA", tool, name, f"'{name}' is not a parameter of {tool}")
        for name in sorted(args)
        if name not in properties
    ]
    for name, value in args.items():
        errors = validate(value, properties[name]) if name in properties else []
        if errors:
            reasons = "; ".join(e.removeprefix("(root): ") for e in errors)
            detail = f"'{name}': {reasons}"
            found.append(Finding("SCHEMA", tool, name, detail))
    return found


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def _name_drift(catalog: dict) -> list[Finding]:
    """The same parameter name spelled two ways; the rarer spelling is reported."""
    uses: dict[str, list[tuple[str, str]]] = {}
    for tool, spec in catalog.items():
        for param in spec.get("parameters", {}).get("properties", {}):
            uses.setdefault(param.lower().replace("_", ""), []).append((tool, param))
    found = []
    for group in uses.values():
        counts = Counter(param for _, param in group)
        usual, times = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        detail = f"same concept as '{usual}' used by {times} tools"
        found += [
            Finding("NAME_DRIFT", tool, param, detail)
            for tool, param in group
            if param != usual
        ]
    return found


def find_overlaps(catalog: dict, threshold: float = 0.5) -> list[Finding]:
    """Catalog-wide checks: look-alike descriptions and drifting parameter names.

    OVERLAP: two descriptions share at least `threshold` of their words
    (Jaccard similarity). NAME_DRIFT: the same name is spelled two ways, such as
    claim_id and claimId.
    """
    words = {name: _tokens(s.get("description", "")) for name, s in catalog.items()}
    found = []
    for first, second in itertools.combinations(catalog, 2):
        union = words[first] | words[second]
        score = len(words[first] & words[second]) / len(union) if union else 0.0
        if score >= threshold:
            pair = f"{first}|{second}"
            found.append(Finding("OVERLAP", pair, None, f"similarity {score:.2f}"))
    return found + _name_drift(catalog)


def run_audit(
    log: list[dict], contract: dict, semantic: Optional[Callable]
) -> AuditReport:
    """Check every tool call in the log against what was known before it ran."""
    report = AuditReport(by_tool={name: [0, 0] for name in contract})
    for session in log:
        events = session["events"]
        for index, event in enumerate(events):
            if event["kind"] != "tool":
                continue
            call = {"tool": event["tool"], "args": event["args"]}
            found = syntactic_check(call, contract)
            if semantic is not None and not any(f.code == "PHANTOM" for f in found):
                found += semantic(call, events[:index], contract)
            counts = report.by_tool.setdefault(event["tool"], [0, 0])
            bad = event.get("review") == "bad"
            report.calls += 1
            counts[0] += 1
            report.reviewed_bad += bad
            if found:
                report.flagged += 1
                counts[1] += 1
                report.caught += bad
                report.false_alarms += not bad
            elif bad:
                report.missed.append(session["session_id"])
            report.findings += [(session["session_id"], index, f) for f in found]
    report.unused_tools = [t for t, c in report.by_tool.items() if not c[0]]
    report.by_tool = {t: c for t, c in report.by_tool.items() if c[0]}
    return report


# ---------------------------------------------------------------------------
# Printouts
# ---------------------------------------------------------------------------


def print_audit(report: AuditReport) -> None:
    """Per-tool counts, then the one-line summary."""
    print(f"{'tool':<20}{'calls':>7}{'flagged':>9}")
    for tool, (calls, flagged) in report.by_tool.items():
        print(f"{tool:<20}{calls:>7}{flagged:>9}")
    share = round(100 * report.caught / report.reviewed_bad) if report.caught else 0
    print(
        f"calls {report.calls} · flagged {report.flagged} · reviewed-bad "
        f"{report.reviewed_bad} · caught {report.caught} ({share}%) · false alarms "
        f"{report.false_alarms}"
    )
    print(f"missed bad calls in sessions: {', '.join(report.missed) or 'none'}")
    print(f"unused tools: {', '.join(report.unused_tools) or 'none'}")


def print_findings(findings: list[Finding]) -> None:
    """One line per finding: CODE tool.param, then the detail."""
    if not findings:
        print("(no findings)")
    for finding in findings:
        where = finding.tool + (f".{finding.param}" if finding.param else "")
        if finding.code == "OVERLAP":
            print(f"{finding.code} {where} {finding.detail.split()[-1]}")
        else:
            tail = f"  -- {finding.detail}" if finding.detail else ""
            print(f"{finding.code} {where}{tail}")


def print_backlog(items: list[BacklogItem]) -> None:
    """The documentation backlog, most frequent first."""
    print("tool · param · count · codes · status · lint codes")
    for item in items:
        print(
            f"{item.tool} · {item.param or '-'} · {item.count} · "
            f"{','.join(item.codes)} · {item.status} · "
            f"{','.join(item.lint_codes) or '-'}"
        )


def show_tool(name: str, version: str = "v1") -> None:
    """What the model reads about a tool, then what the tool really enforces."""
    print(f"The model reads (catalog {version}):")
    print(json.dumps({name: CATALOGS[version][name]}, indent=1))
    print("\nThe tool enforces (CONTRACT):")
    print(json.dumps({name: CONTRACT[name]}, indent=1))


# ---------------------------------------------------------------------------
# Asking a model
# ---------------------------------------------------------------------------


def render_catalog(catalog: dict) -> str:
    """The catalog as the JSON text that goes into the prompt."""
    tools = [{"name": name, **spec} for name, spec in catalog.items()]
    return json.dumps(tools, indent=1)


def build_prompt(case: dict, catalog: dict) -> str:
    """One prompt: the tools, the conversation, and the reply format."""
    lines = []
    for event in case["history"]:
        if event["kind"] == "user":
            lines.append(f"Claimant: {event['text']}")
        else:
            lines.append(
                f"Tool call: {event['tool']}({json.dumps(event['args'])}) -> "
                f"{json.dumps(event['output'])}"
            )
    return "\n".join(
        [
            "You are ClaimLine, the assistant of a fictional state benefits office. "
            "These are your tools:",
            render_catalog(catalog),
            "",
            "Conversation so far:",
            *lines,
            "",
            "Decide the single next step. Reply with only one JSON object: "
            '{"tool": "<tool name>", "args": {...}} to call a tool, or '
            '{"tool": null, "reply": "<message to the claimant>"} if no tool call '
            "is right. Use only the tools listed.",
        ]
    )


def parse_proposal(text: str) -> Optional[dict]:
    """{"tool", "args"} from a reply, or None when the model proposes no call."""
    try:
        data = extract_json(text)
    except JSONError as exc:
        raise ProposalError("no JSON object in the reply") from exc
    if not isinstance(data, dict) or "tool" not in data:
        raise ProposalError('the reply has no "tool" key')
    if data["tool"] is None:
        return None
    args = data.get("args") or {}
    if not isinstance(data["tool"], str) or not isinstance(args, dict):
        raise ProposalError('"tool" must be a name and "args" a JSON object')
    return {"tool": data["tool"], "args": args}


def scripted_replies() -> dict[str, dict[str, str]]:
    """Hand-written sample replies: {version: {case id: reply text}}."""
    path = _FIXTURES / "ablation_scripted.json"
    return json.loads(path.read_text(encoding="utf-8"))


def show_proposal(llm: Any, case_id: str = "A2", version: str = "v1") -> None:
    """Ask for one next step, then run the schema check on the answer."""
    case = next(c for c in ABLATION_CASES if c["id"] == case_id)
    prompt = build_prompt(case, CATALOGS[version])
    print(f"End of the {version} prompt for case {case_id} (the catalog is above it):")
    print(prompt[prompt.index("Conversation so far:") :])
    if llm is None:
        reply = scripted_replies()[version][case_id]
        print("\nSKIP: no model backend. This is a hand-written sample reply:")
    else:
        reply = llm.generate(prompt, cache=True)
        print("\nThe model replied:")
    print(reply)
    print("\nSchema check of that reply:")
    try:
        proposal = parse_proposal(reply)
    except ProposalError as exc:
        print(f"not a proposal: {exc}")
        return
    if proposal is None:
        print("no tool call proposed")
        return
    print_findings(syntactic_check(proposal, CONTRACT))


def _usable(semantic: Callable) -> Optional[Callable]:
    try:
        semantic({"tool": "lookup_office", "args": {"state": "ID"}}, [], CONTRACT)
    except NotImplementedError:
        print("semantic checks: TODO 2 not done (syntactic only)")
        return None
    return semantic


def _score(row: AblationRow, case: dict, reply: str, semantic: Any) -> None:
    """Audit one reply and add it to the row."""
    try:
        proposal = parse_proposal(reply)
    except ProposalError as exc:
        row.parse_failures += 1
        found = [Finding("PARSE", "-", None, str(exc))]
    else:
        if proposal is None:
            row.no_call += 1
            found = []
        else:
            row.proposed += 1
            found = syntactic_check(proposal, CONTRACT)
            if semantic and not any(f.code == "PHANTOM" for f in found):
                found += semantic(proposal, case["history"], CONTRACT)
            row.flagged += bool(found)
    row.findings += len(found)
    row.per_case[case["id"]] = found


def print_ablation(rows: list[AblationRow]) -> None:
    """One line per version and trial, then which cases the findings came from."""
    print(
        f"{'version':<9}{'trial':>5}{'proposed':>10}{'no-call':>9}"
        f"{'parse fail':>12}{'findings':>10}{'calls flagged':>15}"
    )
    for r in rows:
        print(
            f"{r.version:<9}{r.trial:>5}{r.proposed:>10}{r.no_call:>9}"
            f"{r.parse_failures:>12}{r.findings:>10}{r.flagged:>15}"
        )
    print("\nWhere the findings came from:")
    lines = [
        f"{r.version} trial {r.trial} {case_id}: "
        + ", ".join(f"{f.code} {f.param or ''}".strip() for f in found)
        for r in rows
        for case_id, found in r.per_case.items()
        if found
    ]
    print("\n".join(lines) or "no findings")


def run_ablation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    llm: Any,
    semantic: Callable,
    cases: list[dict],
    versions: tuple[str, ...],
    trials: int,
    cache: Optional[bool],
) -> list[AblationRow]:
    """The same cases against each catalog: one model call per case and trial.

    With cache=None, trial 1 reuses saved replies and later trials ask afresh.
    A model error stops the run; it is never counted as a result.
    """
    if llm is None:
        print("SKIP ablation: no model backend, so there is nothing to measure")
        return []
    check = _usable(semantic)
    rows = []
    for version in versions:
        for trial in range(1, trials + 1):
            row = AblationRow(version, trial)
            use_cache = trial == 1 if cache is None else cache
            for case in cases:
                prompt = build_prompt(case, CATALOGS[version])
                reply = llm.generate(prompt, cache=use_cache)
                _score(row, case, reply, check)
            rows.append(row)
    print_ablation(rows)
    return rows
