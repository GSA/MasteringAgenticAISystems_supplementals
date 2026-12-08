"""
Chapter 6.3A Lab: Idempotent Extract-and-Transform Stage (starter)

The nightly job behind ClaimHelp, a fictional benefits help assistant: extract
five source types, clean them, strip boilerplate, drop exact and near
duplicates, and plan which documents really changed since the last good run.

Read lab.md first. Your job: implement the five functions marked TODO below
(TODO 1 to TODO 4), in order. Do not change their names or signatures, because
test_lab.py calls them directly.

Run `python3 starter.py` at any point. It prints the We Do steps and lists the
TODOs that are not done. No model, no network.
"""

# Some imports below are for the TODOs you have not written yet.
# pylint: disable=unused-import

from __future__ import annotations

import hashlib  # noqa: F401  (TODO 3)
import re  # noqa: F401  (TODO 1 and TODO 2)
import unicodedata  # noqa: F401  (TODO 1)
from pathlib import Path
from typing import Any, Optional, Union

from etl_env import (  # noqa: F401  (some are for TODO 3)
    METADATA_PROMPT,
    METADATA_SCHEMA,
    SNAPSHOT_1,
    SOURCE_PRIORITY,
    PipelineCrash,
    build_records,
    checked_metadata,
    commit_state,
    content_hash,
    epoch,
    estimate_similarity,
    extract_all,
    load_state,
    prepare,
    shingles,
    show_agreement,
    show_comparison,
    show_runs,
    show_we_do,
    transform_stats,
    write_outputs,
)

# ---------------------------------------------------------------------------
# The Transform stage and the change plan: your TODOs
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Normalize characters and whitespace but keep line and paragraph breaks.

    In this order:
      1. Unicode NFKC normalization.
      2. "\\r\\n" and "\\r" become "\\n".
      3. Delete characters of Unicode category Cc or Cf, except "\\n" and "\\t".
      4. Rejoin words hyphenated across a line break: "eligi-\\nble" -> "eligible".
      5. On each line: tabs become spaces, runs of spaces become one, strip.
      6. Three or more newlines become exactly two; strip the result.
    Single newlines stay. Never raises.
    """
    raise NotImplementedError("TODO 1")


def strip_boilerplate(
    texts: dict[str, str], min_share: float = 0.5, min_docs: int = 3
) -> tuple[dict[str, str], list[str]]:
    """Remove lines that repeat across one source's documents.

    texts maps doc_key to cleaned text, all from the same source. A non-empty
    line is boilerplate if the number of documents containing it (count each
    document once) is >= min_docs AND count / len(texts) >= min_share.

    Return (new_texts, sorted_boilerplate_lines). In new_texts those lines are
    gone, runs of 3+ newlines are collapsed to two, and each text is stripped.
    A group with fewer than min_docs documents comes back as an unchanged copy
    with []. Do not change the input dict.
    """
    raise NotImplementedError("TODO 2")


def minhash_signature(shingle_set: set[str], num_perm: int = 64) -> list[int]:
    """For each of num_perm salted hashes, the smallest value over the set.

    Position i holds the minimum, over every shingle s, of
    int.from_bytes(hashlib.blake2b(f"{i}|{s}".encode("utf-8"),
                                   digest_size=8).digest(), "big").
    An empty set gives [2**64 - 1] * num_perm. Never use the built-in hash():
    its value for a string changes from one Python process to the next.
    """
    raise NotImplementedError("TODO 3")


def dedupe(
    records: list[dict], threshold: float = 0.8, num_perm: int = 64
) -> tuple[list[dict], list[dict]]:
    """Keep the newest copy of each document; log every drop.

    Visit records newest first (updated_at descending), ties by SOURCE_PRIORITY
    ascending, then doc_key ascending. For each record:
      - if content_hash(text) equals a kept record's, drop it:
        {"doc_key", "duplicate_of", "kind": "exact", "similarity": 1.0}
      - else compare minhash_signature(shingles(text), num_perm) with every
        kept record, in visit order; the first one with estimate_similarity >=
        threshold makes it "kind": "near", similarity rounded to 3 places
      - else keep it.
    Return (kept_records, dropped_entries), each sorted by doc_key.
    """
    raise NotImplementedError("TODO 3")


def plan_changes(records: list[dict], state: dict) -> tuple[dict, dict]:
    """Compare content hashes with the last committed state.

    state["docs"] maps doc_key to the content_hash of the last committed run.
    Return (changes, new_state):
      changes = {"added", "changed", "deleted", "unchanged"}: sorted doc_keys
      new_state = {"version": 1, "committed_at": None,
                   "docs": {doc_key: content_hash} for these records}
    Raise ValueError if two records share a doc_key. Do not change `state`.
    Committing is not your job: run_pipeline commits after writing the outputs.
    """
    raise NotImplementedError("TODO 4")


# ---------------------------------------------------------------------------
# Provided: the pipeline, the demos and the optional model cell
# ---------------------------------------------------------------------------


def transform(root: Union[str, Path] = SNAPSHOT_1) -> dict:
    """Extract, clean, strip, describe, check and deduplicate one snapshot."""
    docs, errors = extract_all(root)
    cleaned = {d["doc_key"]: clean_text(prepare(d)) for d in docs}
    stripped: dict[str, str] = {}
    boilerplate: dict[str, list[str]] = {}
    for source in sorted({d["source"] for d in docs}):
        group = {k: v for k, v in cleaned.items() if k.startswith(f"{source}:")}
        texts, boilerplate[source] = strip_boilerplate(group)
        stripped.update(texts)
    valid, rejected = build_records(docs, cleaned, stripped)
    kept, dropped = dedupe(valid)
    result = {
        "docs": docs,
        "errors": errors,
        "cleaned": cleaned,
        "stripped": stripped,
        "boilerplate": boilerplate,
        "valid": valid,
        "rejected": rejected,
        "kept": kept,
        "dropped": dropped,
    }
    return {**result, "stats": transform_stats(result)}


def run_pipeline(
    root: Union[str, Path],
    state_path: Union[str, Path],
    out_dir: Union[str, Path],
    now: str,
    fail_at: Optional[str] = None,
) -> dict:
    """One nightly run: write the outputs first, commit the state last."""
    if fail_at not in (None, "before_commit"):
        raise ValueError(f"unknown fail_at: {fail_at!r}")
    result = transform(root)
    changes, new_state = plan_changes(result["kept"], load_state(state_path))
    write_outputs(out_dir, result["kept"], changes)
    if fail_at == "before_commit":
        raise PipelineCrash("simulated crash before the state commit")
    commit_state(state_path, new_state, now)
    return {"stats": result["stats"], "changes": changes}


def demo_runs(workdir: Optional[str] = None) -> tuple[list[dict], list[dict]]:
    """Three nightly runs, then timestamps versus hashes for night 2."""
    return show_runs(run_pipeline, workdir)


def compare_pipelines(root: Union[str, Path] = SNAPSHOT_1) -> list[dict]:
    """The chapter-style baseline against your stage, on the same input."""
    return show_comparison(root, transform(root))


def llm_metadata(llm: Any, text: str, retries: int = 2) -> dict:
    """Ask a model for a memo's metadata, then apply the boundary check."""
    prompt = METADATA_PROMPT.format(text=text)
    return checked_metadata(llm.generate_json(prompt, METADATA_SCHEMA, retries=retries))


def metadata_agreement(llm: Any) -> list[dict]:
    """Optional: model versus rules on the three memos and the PDF."""
    return show_agreement(llm, llm_metadata, clean_text)


def main() -> None:
    """The We Do output, then your TODOs, then the demos once all four work."""
    missing = show_we_do(
        (
            lambda: clean_text("x"),
            lambda: strip_boilerplate({}),
            lambda: (minhash_signature(set(), 1), dedupe([])),
            lambda: plan_changes([], {"docs": {}}),
        )
    )
    if not missing:
        print("== Your stage on snapshot_1 ==")
        print(transform()["stats"])
        print()
        demo_runs()
        print()
        compare_pipelines()


if __name__ == "__main__":
    main()
