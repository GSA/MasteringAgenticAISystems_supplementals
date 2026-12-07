"""
Chapter 3.7 Lab: Tool Contract Audit (your working file)

ClaimLine's tools work when they are called properly, and a schema check was
already in place, yet a reviewer marked 26 of its 93 calls as wrong. You will
lint the tool documentation, add the checks a schema cannot make, and turn the
results into a ranked list of documentation fixes.

Implement the three functions marked TODO (see lab.md, "You Do"). Everything
else is provided and runs as given. Run `python3 starter.py` to walk through the
lab and `python3 test_lab.py` to check your work.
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
    raise NotImplementedError("TODO 1")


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
    raise NotImplementedError("TODO 2")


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
    raise NotImplementedError("TODO 3")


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
