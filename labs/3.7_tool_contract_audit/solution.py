"""
Chapter 3.7 Lab: Tool Contract Audit (reference solution)

ClaimLine's tools work when they are called properly, and a schema check was
already in place, yet a reviewer marked 26 of its 93 calls as wrong. This module
lints the tool documentation, adds the checks a schema cannot make, and turns the
results into a ranked list of documentation fixes.

Run `python3 solution.py` to walk through the lab, or call `analyst_report(llm)`
for the summary.
"""

# The "TODO n" headings are the learner's worklist, and starter.py repeats the
# provided code of solution.py on purpose.
# pylint: disable=fixme,duplicate-code

from __future__ import annotations

import json  # noqa: F401  # pylint: disable=unused-import
from collections import defaultdict  # noqa: F401  # pylint: disable=unused-import
from typing import Any, Callable, Optional

from audit_tools import (  # noqa: F401  # pylint: disable=unused-import
    AblationRow,
    AuditReport,
    BacklogItem,
    Finding,
    ProposalError,
    build_prompt,
    find_overlaps,
    parse_proposal,
    print_audit,
    print_backlog,
    print_findings,
    render_catalog,
    run_ablation,
    run_audit,
    show_proposal,
    show_tool,
    syntactic_check,
)
from claimline_data import (  # noqa: F401  # pylint: disable=unused-import
    ABLATION_CASES,
    CATALOG_V1,
    CATALOG_V2,
    CONTRACT,
    LOG,
)

# ---------------------------------------------------------------------------
# TODO 1: lint one catalog entry
# ---------------------------------------------------------------------------


def lint_tool(name: str, spec: dict) -> list[Finding]:
    """Documentation gaps in one catalog entry ([] = complete).

    Raise TypeError if spec is not a dict. Rules, in this order:
    1. DESC_SHORT: the description has fewer than 8 words (missing = "").
    2. NO_WHEN: the description does not contain "use when" (any case).
    3. NO_RETURNS: "returns" is missing or empty.
    4. For each parameter in spec["parameters"]["properties"], in order:
       PARAM_NO_DESC (no description, or a blank one), then PARAM_LOOSE (a
       string with none of enum, pattern, format, examples, minLength,
       maxLength). "A string" means type is "string" or a list containing it.
    Findings about the whole tool have param=None.
    """
    if not isinstance(spec, dict):
        raise TypeError("spec must be a dict")
    description = spec.get("description") or ""
    found = []
    words = len(description.split())
    if words < 8:
        detail = f"the description has {words} words; say more than a name does"
        found.append(Finding("DESC_SHORT", name, None, detail))
    if "use when" not in description.lower():
        detail = "the description never says when to use this tool"
        found.append(Finding("NO_WHEN", name, None, detail))
    if not spec.get("returns"):
        detail = "nothing says what the tool returns"
        found.append(Finding("NO_RETURNS", name, None, detail))
    limits = ("enum", "pattern", "format", "examples", "minLength", "maxLength")
    properties = spec.get("parameters", {}).get("properties", {})
    for param, schema in properties.items():
        if not str(schema.get("description") or "").strip():
            detail = f"'{param}' has no description"
            found.append(Finding("PARAM_NO_DESC", name, param, detail))
        kind = schema.get("type")
        is_string = kind == "string" or (isinstance(kind, list) and "string" in kind)
        if is_string and not any(key in schema for key in limits):
            detail = f"'{param}' is a bare string: no examples or limits"
            found.append(Finding("PARAM_LOOSE", name, param, detail))
    return found


def lint_catalog(catalog: dict) -> list[Finding]:
    """Every tool's gaps, in catalog order, then the catalog-wide findings."""
    found = [f for name, spec in catalog.items() for f in lint_tool(name, spec)]
    return found + find_overlaps(catalog)


# ---------------------------------------------------------------------------
# TODO 2: the checks a schema cannot make
# ---------------------------------------------------------------------------


def semantic_check(call: dict, history: list[dict], contract: dict) -> list[Finding]:
    """Does a call make sense at this point in the conversation?

    call is {"tool", "args"}. history holds the earlier events of the session:
    {"kind": "user", "text"} or {"kind": "tool", "tool", "args", "ok", "output"}.
    An unknown tool returns [] (the schema check reports it). In this order:
    1. UNGROUNDED, per "x-grounded" parameter present in args whose str(value)
       is blank, or is not found (any case) in the evidence: the user's messages
       plus json.dumps(output, sort_keys=True) of earlier successful calls.
    2. PRECONDITION (param=None), per "x-requires" tool with no earlier success.
    3. DUPLICATE (param=None) if "x-idempotent" is False and an earlier
       successful call has the same tool and equal args.
    Do not change the inputs.
    """
    tool = call["tool"]
    if tool not in contract:
        return []
    rules, args = contract[tool], call.get("args") or {}
    succeeded = [e for e in history if e["kind"] == "tool" and e["ok"]]
    evidence = "\n".join(
        [e["text"] for e in history if e["kind"] == "user"]
        + [json.dumps(e["output"], sort_keys=True) for e in succeeded]
    ).lower()
    found = []
    for param in rules["x-grounded"]:
        if param not in args:
            continue
        value = str(args[param])
        if not value.strip() or value.lower() not in evidence:
            detail = (
                f"'{param}' value {args[param]!r} does not appear in the claimant's "
                "messages or earlier successful tool outputs"
            )
            found.append(Finding("UNGROUNDED", tool, param, detail))
    for needed in rules["x-requires"]:
        if not any(e["tool"] == needed for e in succeeded):
            detail = f"requires a successful {needed} earlier in this session"
            found.append(Finding("PRECONDITION", tool, None, detail))
    if not rules["x-idempotent"]:
        if any(e["tool"] == tool and e["args"] == args for e in succeeded):
            detail = (
                f"same call already succeeded in this session; {tool} is not "
                "idempotent"
            )
            found.append(Finding("DUPLICATE", tool, None, detail))
    return found


def audit_log(
    log: list[dict], contract: dict, semantic: Optional[Callable] = semantic_check
) -> AuditReport:
    """Audit every call. semantic=None runs the schema check only."""
    return run_audit(log, contract, semantic)


# ---------------------------------------------------------------------------
# TODO 3: the documentation backlog
# ---------------------------------------------------------------------------


def doc_backlog(
    log_findings: list[Finding], lint_findings: list[Finding], min_count: int = 3
) -> list[BacklogItem]:
    """Rank the places where calls keep going wrong, and say what the docs lack.

    Raise ValueError if min_count < 1. Group log_findings by (tool, param) and
    keep groups with at least min_count findings. A lint finding matches a group
    when it has the same tool and the same param. Each BacklogItem holds the
    group's count, its codes and the matching lint_codes (both sorted tuples with
    no repeats), and status "confirmed" if any lint finding matches, else
    "investigate". Sort by count (largest first), then tool, then param or "".
    """
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    groups: defaultdict[tuple[str, Optional[str]], list[str]] = defaultdict(list)
    for finding in log_findings:
        groups[(finding.tool, finding.param)].append(finding.code)
    items = []
    for (tool, param), codes in groups.items():
        if len(codes) < min_count:
            continue
        lint = sorted(
            {f.code for f in lint_findings if (f.tool, f.param) == (tool, param)}
        )
        status = "confirmed" if lint else "investigate"
        unique = tuple(sorted(set(codes)))
        items.append(BacklogItem(tool, param, len(codes), unique, status, tuple(lint)))
    return sorted(items, key=lambda i: (-i.count, i.tool, i.param or ""))


# ---------------------------------------------------------------------------
# Provided: the ablation, the analyst report, and the walkthrough
# ---------------------------------------------------------------------------


# The shared case list is only read, so it is a safe default.
# pylint: disable-next=dangerous-default-value
def ablate(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    llm: Any,
    cases: list[dict] = ABLATION_CASES,
    versions: tuple[str, ...] = ("v1", "v2"),
    trials: int = 1,
    cache: Optional[bool] = None,
    semantic: Optional[Callable] = None,
) -> list[AblationRow]:
    """Replay the cases against each catalog and audit what the model proposes.

    One model call per case, version and trial. semantic=None means this file's
    semantic_check. With cache=None, trial 1 reuses saved replies.
    """
    check = semantic or semantic_check
    return run_ablation(llm, check, cases, versions, trials, cache)


def analyst_report(llm: Any = None) -> None:
    """Both audits, the backlog, and the ablation, with no code to edit."""
    print("A. Schema checks only\n")
    print_audit(audit_log(LOG, CONTRACT, semantic=None))
    print("\nB. Schema checks plus semantic checks\n")
    full = audit_log(LOG, CONTRACT)
    print_audit(full)
    print("\nC. Documentation backlog\n")
    print_backlog(doc_backlog(full.finding_list(), lint_catalog(CATALOG_V1)))
    print("\nD. Documentation ablation: shipped (v1) against fixed (v2) catalog\n")
    ablate(llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    print("We Do 1: what the model reads and what the tool enforces\n")
    show_tool("schedule_callback")
    print("\nWe Do 2: the month's calls through the schema check only\n")
    print_audit(audit_log(LOG, CONTRACT, semantic=None))
    print("\nWe Do 3: checks across the whole catalog\n")
    print_findings(find_overlaps(CATALOG_V1))
    print("\nWe Do 4: one live proposal\n")
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=50, required=False)
    show_proposal(llm, "A2", "v1")
    print()
    checks = [
        ("TODO 1", lambda: lint_tool("lookup_office", CATALOG_V1["lookup_office"])),
        ("TODO 2", lambda: semantic_check({"tool": "x", "args": {}}, [], CONTRACT)),
        ("TODO 3", lambda: doc_backlog([], [])),
    ]
    done = True
    for name, check in checks:
        try:
            check()
            print(f"{name}: done")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done:
        print()
        analyst_report(llm)
    if llm is not None:
        labkit.report()


if __name__ == "__main__":
    main()
