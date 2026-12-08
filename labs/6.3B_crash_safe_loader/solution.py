"""Chapter 6.3B Lab: crash-safe knowledge-base loader (reference solution).

TODO 1 is load_batches, TODO 2 is finalize_document; the rest is provided.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import kb_tools
from kb_env import (  # noqa: F401  # pylint: disable=unused-import
    Doc,
    FaultPlan,
    LoadAborted,
    MetaStore,
    RejectedBatch,
    Row,
    SourceFeed,
    VectorStore,
    chunk_rows,
    hours_before,
)
from kb_tools import (  # noqa: F401  # pylint: disable=unused-import
    Hit,
    LoadResult,
    MatrixResult,
    Report,
    answer_prompt,
    answer_with_citations,
    check_index,
    demo_commit_point,
    lineage,
    naive_run,
    retry_transient,
    scenario_naive,
    search_all,
    search_current,
    seed_day1,
    show_cited_answers,
    show_naive,
    verify_citations,
)


# ---------------------------------------------------------------- TODO 1
def load_batches(
    vstore: VectorStore,
    rows: List[Row],
    *,
    batch_size: int = 4,
    sleep: Callable[[float], Any] = time.sleep,
) -> LoadResult:
    """Upsert rows in batches; retry timeouts and isolate rejected rows.

    Split rows, in order, into batches of batch_size (ValueError if below 1) and
    write each with retry_transient(lambda: vstore.upsert(batch), sleep=sleep).
    LoadAborted goes to the caller. On RejectedBatch, a one-row batch goes to
    result.dead[chunk_id] = str(exc); a longer one is split at len(batch) // 2
    and each half is written by the same rules, first half first. The chunk IDs
    of every successful write go to result.loaded.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    result = LoadResult()

    def put(batch: List[Row]) -> None:
        try:
            retry_transient(lambda: vstore.upsert(batch), sleep=sleep)
        except RejectedBatch as exc:
            if len(batch) == 1:
                result.dead[batch[0]["chunk_id"]] = str(exc)
                return
            middle = len(batch) // 2
            put(batch[:middle])
            put(batch[middle:])
            return
        result.loaded.extend(row["chunk_id"] for row in batch)

    for start in range(0, len(rows), batch_size):
        put(rows[start : start + batch_size])
    return result


# ---------------------------------------------------------------- TODO 2
def finalize_document(
    vstore: VectorStore,
    meta: MetaStore,
    doc: Doc,
    rows: List[Row],
    dead: Dict[str, str],
    *,
    run_id: str,
) -> str:
    """Make one loaded document visible, or remove it, or quarantine it.

    `rows` are this document's new chunk rows; `dead` is LoadResult.dead.
    - Tombstone (doc["deleted"]): commit status "deleted" with no chunk IDs,
      then vstore.delete_source(doc_id). Return "deleted".
    - Any new chunk ID in `dead`: meta.dead_letter(...) for each, then delete
      the other new IDs, except any the committed pointer already lists. Leave
      the pointer alone. Return "quarantined".
    - Otherwise: commit status "current" with the new IDs, then
      vstore.delete_source(doc_id, keep=new_ids). Return "current".
    """
    doc_id, version = doc["doc_id"], doc["version"]
    if doc["deleted"]:
        meta.commit_document(doc_id, version, "deleted", [], run_id)
        vstore.delete_source(doc_id)
        return "deleted"
    ids = [row["chunk_id"] for row in rows]
    bad = [chunk_id for chunk_id in ids if chunk_id in dead]
    if bad:
        for chunk_id in bad:
            meta.dead_letter(doc_id, version, chunk_id, dead[chunk_id], run_id)
        serving = (meta.current(doc_id) or {}).get("chunk_ids", [])
        vstore.delete([i for i in ids if i not in dead and i not in serving])
        return "quarantined"
    meta.commit_document(doc_id, version, "current", ids, run_id)  # first
    vstore.delete_source(doc_id, keep=ids)  # then remove what nobody points at
    return "current"


# ---------------------------------------------------------------- provided
def run_pipeline(
    source: SourceFeed,
    vstore: VectorStore,
    meta: MetaStore,
    *,
    run_id: str,
    as_of: str,
    faults: Optional[FaultPlan] = None,
    batch_size: int = 4,
    sleep: Optional[Callable[[float], Any]] = None,
    lookback_hours: Optional[int] = None,
) -> Report:
    """One nightly run: extract, load, finalize, check, then advance the state.

    With no watermark yet, everything is loaded; lookback_hours applies the
    chapter's first-run lookback window instead. Backoff waits are only recorded
    unless you pass `sleep`.
    """
    vstore.faults = meta.faults = faults
    vstore.upsert_calls = 0
    waits: List[float] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        if sleep is not None:
            sleep(seconds)

    since = meta.get_watermark()
    if since is None:
        since = "" if lookback_hours is None else hours_before(as_of, lookback_hours)
    docs = source.changed_since(since, as_of)
    report = kb_tools.new_report(run_id, as_of, since, len(docs))
    if not docs:
        return report  # nothing changed: write nothing
    rows = {doc["doc_id"]: chunk_rows(doc, run_id) for doc in docs}
    batch = [row for doc in docs for row in rows[doc["doc_id"]]]
    report["chunks"] = len(batch)
    try:
        result = load_batches(vstore, batch, batch_size=batch_size, sleep=wait)
    except LoadAborted:
        report.update(status="failed_transient", retries=len(waits))
        report["upsert_calls"] = vstore.upsert_calls
        return report  # the watermark stays, so the next run covers this window
    for doc in docs:
        outcome = finalize_document(
            vstore, meta, doc, rows[doc["doc_id"]], result.dead, run_id=run_id
        )
        report[outcome] += 1
    report.update(
        loaded=len(result.loaded),
        dead_lettered=len(result.dead),
        upsert_calls=vstore.upsert_calls,
        retries=len(waits),
        problems=check_index(vstore, meta),
    )
    if report["problems"]:
        report["status"] = "inconsistent"
    else:
        meta.set_watermark(as_of)  # the window's upper bound, not the clock
        report["status"] = "ok"
    return report


def scenario_safe(
    crash: Optional[Tuple[str, int]] = None, *, mode="before", error=False
) -> Tuple[VectorStore, MetaStore, List[Report]]:
    """R1, R2, R3 with your loader; crash=(run_id, k) fails write k, then retries."""
    return kb_tools.scenario_safe(run_pipeline, crash, mode=mode, error=error)


def crash_matrix(*, mode: str = "before", error: bool = False) -> MatrixResult:
    """Fail at every write in turn and compare each result with a clean run."""
    return kb_tools.crash_matrix(run_pipeline, mode=mode, error=error)


def batch_size_table() -> Dict[int, int]:
    """Upsert calls for day 1 at batch sizes 1, 4, and 8."""
    return kb_tools.batch_size_table(run_pipeline)


def pipeline_report() -> None:
    """Three nights with your loader, the audit, and the crash matrix."""
    kb_tools.pipeline_report(run_pipeline)


def main() -> None:
    """Show the old loader's damage and which TODOs are still open."""
    show_naive()
    print()
    kb_tools.show_todo_status(load_batches, finalize_document)


if __name__ == "__main__":
    main()
