"""
Chapter 1.5A Lab: demos and reports (provided; you do not need to edit this).

starter.py and solution.py both use these. A function that takes `impl` runs
*your* engine: `impl` is the starter (or solution) module itself.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from typing import Any, Callable, List, Optional

from permit_env import (
    DOCS,
    EXPECTED_OUTCOMES,
    PERMIT_SCHEMA,
    TERMINAL,
    TRANSITIONS,
    RecordsService,
    RunResult,
    list_paths,
    make_nodes,
    new_state,
    run_stateless,
)

STRATEGIES = {
    "restart": "restart from scratch",
    "resume_no_key": "checkpoint + resume, no key",
    "resume_key": "checkpoint + resume + idempotency key",
}

CLASSIFY_PROMPT = (
    "Classify this permit application. Reply with exactly one word: "
    "building, vendor, or unknown.\n\n{text}\n\nAnswer:"
)


def show_machine() -> None:
    """Print the state schema, the transition table and every path through it."""
    print(f"State schema ({len(PERMIT_SCHEMA)} typed fields):")
    for name, kind in PERMIT_SCHEMA.items():
        print(f"  {name:<12} {kind.__name__}")
    print(f"\nTransition table ({len(TRANSITIONS)} rows):")
    print(f"  {'from':<18}{'event':<13}to")
    for (stage, event), nxt in TRANSITIONS.items():
        print(f"  {stage:<18}{event:<13}{nxt}")
    paths = list_paths(TRANSITIONS)
    print(f"\nPaths from INGESTING to a terminal stage ({len(paths)}):")
    for number, path in enumerate(paths, 1):
        print(f"  {number}. {' -> '.join(path)}")
    print(f"Terminal stages: {', '.join(sorted(TERMINAL))}")


def run_batch(
    impl: Any, strategy: str, workdir: Optional[str] = None, show: bool = True
) -> dict:
    """Process all six applications; the acknowledgement for P-104 is lost once.

    `strategy` is "restart", "resume_no_key" or "resume_key". A resume strategy
    calls impl.run a second time for a run that failed.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {list(STRATEGIES)}")
    records = RecordsService(ack_lost_once={"P-104"})
    key_fn = impl.idempotency_key if strategy == "resume_key" else None
    nodes, counts = make_nodes(records, key_fn=key_fn)
    folder = tempfile.mkdtemp() if workdir is None else workdir
    outcomes = {}
    try:
        for doc_id in DOCS:
            if strategy == "restart":
                result = run_stateless(doc_id, nodes)
            else:
                path = os.path.join(folder, f"{doc_id}.json")
                result = impl.run(doc_id, nodes, path)
                if result.status == "failed":
                    result = impl.run(doc_id, nodes, path)
            outcomes[doc_id] = result.status
    finally:
        if workdir is None:
            shutil.rmtree(folder)
    copies = {d: records.count(d) for d in DOCS if records.count(d) > 1}
    summary = {
        "classify": counts["CLASSIFYING"],
        "nodes": sum(counts.values()),
        "records": len(records.rows),
        "duplicates": sum(n - 1 for n in copies.values()),
        "copies": copies,
        "outcomes": outcomes,
    }
    summary["pass"] = summary["duplicates"] == 0 and outcomes == EXPECTED_OUTCOMES
    if show:
        _print_batch(strategy, summary, records)
    return summary


def _print_batch(strategy: str, summary: dict, records: RecordsService) -> None:
    print(f"Strategy: {STRATEGIES[strategy]}")
    for doc_id, status in summary["outcomes"].items():
        print(f"  {doc_id}  {status:<14} records filed: {records.count(doc_id)}")
    repeated = ", ".join(f"{d} ×{n}" for d, n in summary["copies"].items())
    print(
        f"classify calls {summary['classify']} · node calls {summary['nodes']} · "
        f"records {summary['records']} · duplicates {summary['duplicates']}"
        + (f" ({repeated})" if repeated else "")
    )


def compare(impl: Any) -> None:
    """Print the three recovery strategies side by side."""
    print(
        "| Strategy | Classify calls | Node calls | Records filed | Duplicates "
        "| Result |"
    )
    print("|---|---|---|---|---|---|")
    for strategy, label in STRATEGIES.items():
        try:
            row = run_batch(impl, strategy, show=False)
        except NotImplementedError as exc:
            print(f"| {label} | {exc} not done yet | - | - | - | - |")
            continue
        print(
            f"| {label} | {row['classify']} | {row['nodes']} | {row['records']} "
            f"| {row['duplicates']} | {'PASS' if row['pass'] else 'FAIL'} |"
        )


def demo_p104(impl: Any, workdir: Optional[str] = None) -> List[RunResult]:
    """Run P-104 until the lost acknowledgement stops it, then run it again.

    With `workdir`, the checkpoint stays on disk as <workdir>/P-104.json (any
    earlier one is replaced, so the demo always starts fresh).
    """
    folder = tempfile.mkdtemp() if workdir is None else workdir
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "P-104.json")
    if os.path.exists(path):
        os.remove(path)
    nodes, _ = make_nodes(
        RecordsService(ack_lost_once={"P-104"}), key_fn=impl.idempotency_key
    )
    try:
        return [impl.run("P-104", nodes, path), impl.run("P-104", nodes, path)]
    finally:
        if workdir is None:
            shutil.rmtree(folder)


def print_trace(results: List[RunResult]) -> None:
    """Print the audit log of successive runs of one application."""
    shown = 0
    for number, result in enumerate(results, 1):
        how = "resumed from checkpoint" if result.resumed else "new run"
        print(f"Run {number} for {result.state['doc_id']}: {how}")
        print(f"  {'seq':<5}{'from':<18}{'event':<13}{'to':<18}changed")
        for entry in result.log[shown:]:
            print(
                f"  {entry['seq']:<5}{entry['from']:<18}{entry['event']:<13}"
                f"{entry['to']:<18}{', '.join(entry['changed'])}"
            )
        if len(result.log) == shown:
            print("  (no new transitions)")
        shown = len(result.log)
        if result.status == "failed":
            print(f"  failed at {result.state['stage']}: {result.error}")
        else:
            record = result.state["record_id"] or "none"
            print(f"  finished: {result.status} · record_id {record}")


def llm_classifier(llm: Any) -> Callable[[str], str]:
    """A classify function that asks a model for one word (never cached)."""

    def classify(text: str) -> str:
        reply = llm.generate(CLASSIFY_PROMPT.format(text=text), cache=False)
        word = re.search(r"\b(building|vendor|unknown)\b", reply.lower())
        return word.group(1) if word else "unknown"

    return classify


def demo_llm_classifier(impl: Any, llm: Any) -> None:
    """Optional: P-104 with a model as classifier, resumed and then restarted."""
    if llm is None:
        print("SKIP: no model backend. This optional demo is not graded.")
        return
    labels: dict = {"resume": [], "restart": []}

    def recording(strategy: str) -> Callable[[str], str]:
        ask = llm_classifier(llm)

        def classify(text: str) -> str:
            labels[strategy].append(ask(text))
            return labels[strategy][-1]

        return classify

    folder = tempfile.mkdtemp()
    try:
        impl.idempotency_key(new_state("P-104"))  # fail before spending a call
        nodes, _ = make_nodes(
            RecordsService(ack_lost_once={"P-104"}),
            classifier=recording("resume"),
            key_fn=impl.idempotency_key,
        )
        path = os.path.join(folder, "P-104.json")
        if impl.run("P-104", nodes, path).status == "failed":
            impl.run("P-104", nodes, path)
    except NotImplementedError as exc:
        print(f"{exc} not done yet; finish the TODOs first.")
        return
    finally:
        shutil.rmtree(folder)
    nodes, _ = make_nodes(
        RecordsService(ack_lost_once={"P-104"}), classifier=recording("restart")
    )
    run_stateless("P-104", nodes)
    for strategy, name in (("resume", "checkpoint + resume"), ("restart", "restart")):
        got = labels[strategy]
        print(f"{name:<20} model calls: {len(got)} · labels: {', '.join(got)}")
    if "building" not in labels["resume"][:1] + labels["restart"][:1]:
        print("The label was not building; there was no failure to recover from.")
    elif labels["resume"][:1] != ["building"] or labels["restart"][:1] != ["building"]:
        print(
            "One first label was not building, so that run had no failure to "
            "recover from."
        )


def walkthrough(impl: Any) -> None:
    """What `python3 starter.py` prints: the We Do steps, then your progress."""
    print("We Do 1: read the machine\n")
    show_machine()
    print("\nWe Do 2: run one node by hand\n")
    nodes, _ = make_nodes(RecordsService())
    event, update = nodes["INGESTING"](new_state("P-104"))
    print(f"event:  {event}\nupdate: {update}")
    print("\nWe Do 3: restart from scratch\n")
    run_batch(impl, "restart")
    print("\nComparison\n")
    compare(impl)

    def try_run() -> None:
        folder = tempfile.mkdtemp()
        try:
            impl.run("P-105", nodes, os.path.join(folder, "P-105.json"))
        finally:
            shutil.rmtree(folder)

    probes = {
        "TODO 1": lambda: impl.apply_update(new_state("P-101"), {}, PERMIT_SCHEMA),
        "TODO 2": lambda: impl.step(
            new_state("P-101"), nodes, TRANSITIONS, PERMIT_SCHEMA, [], time.time
        ),
        "TODO 3": try_run,
        "TODO 4": lambda: impl.idempotency_key(new_state("P-101")),
    }
    print("\nProgress (python3 test_lab.py checks correctness):")
    done = True
    for name, probe in probes.items():
        try:
            probe()
            print(f"  {name}: implemented")
        except NotImplementedError as exc:
            done = False
            waiting = "" if str(exc) == name else f" (needs {exc} first)"
            print(f"  {name}: not finished{waiting}")
    if done:
        print()
        print_trace(demo_p104(impl))
