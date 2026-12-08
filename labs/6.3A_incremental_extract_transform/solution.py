"""
Chapter 6.3A Lab: Idempotent Extract-and-Transform Stage (reference solution)

The nightly job behind ClaimHelp, a fictional benefits help assistant: extract
five source types, clean them, strip boilerplate, drop exact and near
duplicates, and plan which documents really changed since the last good run.

Run `python3 solution.py` to print the whole walkthrough. No model, no network.
"""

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
    """Normalize characters and whitespace but keep line and paragraph breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf")
    )
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def strip_boilerplate(
    texts: dict[str, str], min_share: float = 0.5, min_docs: int = 3
) -> tuple[dict[str, str], list[str]]:
    """Remove lines that repeat across one source's documents."""
    if len(texts) < min_docs:
        return dict(texts), []
    counts: dict[str, int] = {}
    for text in texts.values():
        for line in set(text.split("\n")):
            if line.strip():
                counts[line] = counts.get(line, 0) + 1
    boilerplate = {
        line
        for line, count in counts.items()
        if count >= min_docs and count / len(texts) >= min_share
    }
    stripped = {}
    for key, text in texts.items():
        kept = "\n".join(x for x in text.split("\n") if x not in boilerplate)
        stripped[key] = re.sub(r"\n{3,}", "\n\n", kept).strip()
    return stripped, sorted(boilerplate)


def minhash_signature(shingle_set: set[str], num_perm: int = 64) -> list[int]:
    """For each of num_perm salted hashes, the smallest value over the set."""

    def value(salted: str) -> int:
        digest = hashlib.blake2b(salted.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big")

    return [
        min((value(f"{i}|{s}") for s in shingle_set), default=2**64 - 1)
        for i in range(num_perm)
    ]


def dedupe(
    records: list[dict], threshold: float = 0.8, num_perm: int = 64
) -> tuple[list[dict], list[dict]]:
    """Keep the newest copy of each document; log every drop."""

    def newest_first(r: dict) -> tuple:
        return -epoch(r["updated_at"]), SOURCE_PRIORITY[r["source"]], r["doc_key"]

    kept: list[dict] = []
    signatures: list[list[int]] = []
    by_hash: dict[str, str] = {}
    dropped: list[dict] = []
    for record in sorted(records, key=newest_first):
        digest = content_hash(record["text"])
        match = (by_hash[digest], "exact", 1.0) if digest in by_hash else None
        if match is None:
            signature = minhash_signature(shingles(record["text"]), num_perm)
            for other, seen in zip(kept, signatures):
                similarity = estimate_similarity(signature, seen)
                if similarity >= threshold:
                    match = (other["doc_key"], "near", round(similarity, 3))
                    break
        if match is None:
            kept.append(record)
            signatures.append(signature)
            by_hash[digest] = record["doc_key"]
        else:
            names = ("duplicate_of", "kind", "similarity")
            dropped.append({"doc_key": record["doc_key"], **dict(zip(names, match))})
    return (
        sorted(kept, key=lambda r: r["doc_key"]),
        sorted(dropped, key=lambda d: d["doc_key"]),
    )


def plan_changes(records: list[dict], state: dict) -> tuple[dict, dict]:
    """Compare content hashes with the last committed state."""
    new = {r["doc_key"]: r["content_hash"] for r in records}
    if len(new) != len(records):
        raise ValueError("duplicate doc_key in records")
    old = state["docs"]
    both = new.keys() & old.keys()
    changes = {
        "added": sorted(new.keys() - old.keys()),
        "changed": sorted(k for k in both if new[k] != old[k]),
        "deleted": sorted(old.keys() - new.keys()),
        "unchanged": sorted(k for k in both if new[k] == old[k]),
    }
    return changes, {"version": 1, "committed_at": None, "docs": new}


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
