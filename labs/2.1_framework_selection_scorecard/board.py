"""
Chapter 2.1 Lab: the printed views (provided; you don't need to edit this).

starter.py and solution.py call these. build_board() takes your functions as
arguments, so the same table code serves both files.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from selection_data import (
    DIMENSIONS,
    EQUAL_WEIGHTS,
    FIT,
    FIT_SOURCES,
    FRAMEWORKS,
    MISMATCH_TEXT,
    PROJECTS,
    STATUS_AS_OF,
    STATUS_NOTES,
    TIE_BREAK_SOURCE,
    VETO_SOURCES,
    VETOES,
    WHAT_IFS,
)
from spike import apply_evidence

ROW = "{:<3} {:<15} {:<21} {:<21} {:<23} {:<15} {}"
HEADINGS = (
    "ID",
    "proposed",
    "recommended",
    "runner-up",
    "flags",
    "stability",
    "spike",
)


def show_portfolio() -> None:
    """Print the eight proposals and their workflow profiles."""
    for pid, p in PROJECTS.items():
        spike = f"; spike: {p['spike']}" if p["spike"] else ""
        determinism = "yes" if p["determinism_required"] else "no"
        print(f"{pid} {p['name']} (proposed: {p['proposed']}{spike})")
        print(f"    {p['summary']}")
        print("    " + ", ".join(f"{d}={p[d]}" for d in DIMENSIONS))
        print(f"    determinism required: {determinism}")


def show_matrix() -> None:
    """Print every score and the chapter sentence behind each non-zero cell."""
    print("2 = named fit, 1 = overhead or workaround, 0 = struggles or not addressed")
    for dim in DIMENSIONS:
        for value, row in FIT[dim].items():
            scores = ", ".join(f"{f} {row[f]}" for f in FRAMEWORKS)
            print(f"\n{dim} = {value}: {scores}")
            for name in (f for f in FRAMEWORKS if row[f]):
                section, quote = FIT_SOURCES[(dim, value, name)]
                print(f'  {name} {row[name]} [{section}]: "{quote}"')
    for flag, removed in VETOES.items():
        section, quote = VETO_SOURCES[flag]
        print(f"\nVeto: {flag} removes {', '.join(removed)}")
        print(f'  [{section}]: "{quote}"')
    section, quote = TIE_BREAK_SOURCE
    print(f"Tie-break, simplest first: {', '.join(FRAMEWORKS)}")
    print(f'  [{section}]: "{quote}"')
    print("  (the order of the last three is a convention of this lab)")


def _optional(missing: dict, label: str, func: Callable, *args: Any) -> Any:
    """func(*args), or None (noting the label) if that TODO is still open."""
    try:
        return func(*args)
    except NotImplementedError:
        missing[label] = None
        return None


def _print_rows(rows: list[dict]) -> None:
    print(ROW.format(*HEADINGS))
    for r in rows:
        flags = "?" if r["flags"] is None else ", ".join(r["flags"]) or "none"
        stable = "?" if r["share"] is None else f"{r['share']:.3f} {r['label']}"
        best = f"{r['recommended']} {r['top_score']:.3f}"
        second = f"{r['runner_up']} {r['runner_up_score']:.3f}"
        cells = (r["id"], r["proposed"], best, second, flags, stable, r["verdict"])
        print(ROW.format(*cells))
    for r in rows:
        for code in r["flags"] or []:
            section, _, advice = MISMATCH_TEXT[code]
            print(f"{r['id']} {code} [{section}]: {advice}")


def _print_what_ifs(rank: Callable, recommend: Callable) -> None:
    print("\nWhat-ifs (equal weights except for the one change):")
    for case in WHAT_IFS:
        profile = {**PROJECTS[case["project"]], **case["profile"]}
        weights = {**EQUAL_WEIGHTS, **case["weights"]}
        ranked = rank(profile, weights)
        winner = recommend(profile, weights)
        tied = sum(1 for _, value in ranked if value == ranked[0][1])
        if winner == "NO_FIT":
            result = f"NO_FIT (best {ranked[0][0]} {ranked[0][1]:.3f})"
        else:
            top = ", ".join(f"{f} {v:.3f}" for f, v in ranked[: max(2, tied)])
            note = " (tie: simplest first)" if tied > 1 else ""
            result = f"{top} -> {winner}{note}"
        print(f"{case['id']} {case['project']}, {case['change']}: {result}")


def build_board(
    evidence: Optional[dict],
    weights: Optional[dict],
    *,
    rank: Callable,
    recommend: Callable,
    audit: Callable,
    weight_stability: Callable,
) -> list[dict]:
    """Print the scorecard and what-ifs; return one dict per project."""
    evidence = evidence or {}
    for pid, found in evidence.items():
        if pid not in PROJECTS or PROJECTS[pid]["spike"] != found.kind:
            raise ValueError(f"{pid!r} has no {found.kind!r} spike")
    rows: list[dict] = []
    missing: dict[str, None] = {}
    for pid, project in PROJECTS.items():
        profile, verdict = project, "spike not run" if project["spike"] else "-"
        if pid in evidence:
            profile, verdict = apply_evidence(project, evidence[pid])
        try:
            ranked = rank(profile, weights)
        except NotImplementedError:
            print("TODO 1 (rank) not implemented yet")
            return []
        flags = _optional(
            missing, "TODO 2 (audit)", audit, profile, project["proposed"]
        )
        stable = _optional(
            missing, "TODO 3 (weight_stability)", weight_stability, profile
        )
        rows.append(
            {
                "id": pid,
                "proposed": project["proposed"],
                "recommended": recommend(profile, weights),
                "top_score": ranked[0][1],
                "runner_up": ranked[1][0],
                "runner_up_score": ranked[1][1],
                "flags": flags,
                "share": stable["share"] if stable else None,
                "label": stable["label"] if stable else None,
                "verdict": verdict,
            }
        )
    for label in missing:
        print(f"{label} not implemented yet")
    _print_rows(rows)
    _print_what_ifs(rank, recommend)
    print(f"\nProject status, checked {STATUS_AS_OF} (not part of any score):")
    for name, note in STATUS_NOTES.items():
        print(f"- {name}: {note}")
    return rows
