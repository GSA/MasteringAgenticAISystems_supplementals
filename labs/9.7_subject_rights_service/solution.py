"""
Chapter 9.7 Lab: subject-rights service (reference solution).

Same public API as starter.py. The four functions marked TODO in the starter are
complete here; everything else is provided and identical in both files.
Run:  python3 solution.py. Teaching simplification, not legal advice.
"""

from __future__ import annotations

# REGISTER is a planned default, never changed; erase_subject keeps 7 steps in order.
# pylint: disable=dangerous-default-value,too-many-locals,too-many-branches
# pylint: disable=unused-import
import json
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple

import harbor_service
from harbor_data import (
    PRIMARY_STORES,
    REGISTER,
    TEXT_FIELDS,
    VALID_GRANT_METHODS,
    Hit,
    Receipt,
    Stores,
    Subject,
    Verdict,
    hold_reason,
    mentions,
    origin,
    rebuild_index,
    redact,
    retained_entry,
    subject_ref,
)

# Re-exported: this module holds the whole API the tests and notebook use.
from harbor_service import build_digest_prompt, recall, regenerate_digest  # noqa: F401


def may_process(
    record: Dict[str, Any],
    purpose: str,
    stores: Stores,
    now: datetime,
    register: Dict[str, Any] = REGISTER,
) -> Tuple[bool, str]:
    """TODO 1: may this record be used for this purpose right now?"""
    for field in ("subject_id", "purpose", "at"):
        if not record.get(field):
            raise ValueError(f"record is missing {field}")
    if purpose not in register:
        return False, "unknown_purpose"
    if record["purpose"] != purpose:
        return False, "purpose_mismatch"
    keep = timedelta(days=register[purpose]["retention_days"])
    if now >= datetime.fromisoformat(record["at"]) + keep:
        return False, "retention_expired"
    if register[purpose]["basis"] != "consent":
        return True, "ok"
    events = [
        event
        for event in stores["consents"].values()
        if event["subject_id"] == record["subject_id"]
        and event["purpose"] == purpose
        and datetime.fromisoformat(event["at"]) <= now
    ]
    if not events:
        return False, "no_valid_consent"
    latest = max(events, key=lambda e: (datetime.fromisoformat(e["at"]), e["id"]))
    if latest["action"] == "withdraw":
        return False, "consent_withdrawn"
    if latest["action"] != "grant" or latest["method"] not in VALID_GRANT_METHODS:
        return False, "no_valid_consent"
    return True, "ok"


def find_subject_data(stores: Stores, subject: Subject) -> List[Hit]:
    """TODO 2: every record that holds this person's data."""
    strength = {"key": 0, "identifier": 1, "lineage": 2}
    found: Dict[Tuple[str, str], str] = {}

    def add(store: str, record_id: str, how: str) -> None:
        old = found.get((store, record_id))
        if old is None or strength[how] < strength[old]:
            found[(store, record_id)] = how

    sid = subject.subject_id
    for store in (*PRIMARY_STORES, "index_docs"):
        for record_id, record in stores[store].items():
            if record["subject_id"] == sid:
                add(store, record_id, "key")
    for record_id, record in stores["audit"].items():
        if record["subject_ref"] == sid:
            add("audit", record_id, "key")
    for record_id, record in stores["backups"].items():
        if sid in record["subject_ids"]:
            add("backups", record_id, "key")
    for store, field in TEXT_FIELDS.items():
        for record_id, record in stores[store].items():
            if mentions(record[field], subject):
                add(store, record_id, "identifier")
    for record_id, record in stores["summaries"].items():
        if sid in record["source_subjects"]:
            add("summaries", record_id, "lineage")
    return sorted(Hit(store, rid, how) for (store, rid), how in found.items())


def erase_subject(
    stores: Stores,
    subject: Subject,
    now: datetime,
    register: Dict[str, Any] = REGISTER,
) -> Receipt:
    """TODO 3: erase this person everywhere the law allows, and say what you did."""
    sid, ref = subject.subject_id, subject_ref(subject.subject_id)
    deleted: Dict[str, List[str]] = {store: [] for store in PRIMARY_STORES}
    redacted: Dict[str, List[str]] = {}
    retained: List[Dict[str, str]] = []
    processors: set = set()

    # 1. Their own records: keep what is under legal hold, delete the rest.
    for store in PRIMARY_STORES:
        for record_id, record in list(stores[store].items()):
            if record["subject_id"] != sid:
                continue
            if reason := hold_reason(record, subject, register):
                retained.append(retained_entry(store, record_id, reason))
                continue
            del stores[store][record_id]
            deleted[store].append(record_id)
            processors.update(register[record["purpose"]]["processors"])
    # 2. Other people's records that name them: remove the identifiers only,
    # unless the record must stay as it is (legal hold, or maybe someone else).
    for store in ("episodes", "facts", "chat"):
        field = TEXT_FIELDS[store]
        for record_id, record in stores[store].items():
            if record["subject_id"] == sid or not mentions(record[field], subject):
                continue
            if reason := hold_reason(record, subject, register):
                retained.append(retained_entry(store, record_id, reason))
            else:
                record[field] = redact(record[field], subject)
                redacted.setdefault(store, []).append(record_id)
    # 3. Audit log: keep the event, remove who it was.
    for record_id, record in stores["audit"].items():
        keyed, named = record["subject_ref"] == sid, mentions(record["note"], subject)
        if named and (reason := hold_reason(record, subject, register)):
            retained.append(retained_entry("audit", record_id, reason))
        elif keyed or named:
            record["subject_ref"] = ref if keyed else record["subject_ref"]
            record["note"] = redact(record["note"], subject)  # no-op if not named
            redacted.setdefault("audit", []).append(record_id)
    # 4. Digests built from their data go, and are queued to be rebuilt.
    invalidated = []
    for record_id, record in sorted(stores["summaries"].items()):
        if sid in record["source_subjects"] or mentions(record["text"], subject):
            del stores["summaries"][record_id]
            invalidated.append(record_id)
            if record["week"] not in stores["regen_queue"]:
                stores["regen_queue"].append(record["week"])
    # 5. The search index is rebuilt from what is left.
    docs_before = len(stores["index_docs"])
    rebuild_index(stores)
    # 6. Backups cannot be edited: remember to erase again after a restore.
    backups = sorted(
        record_id
        for record_id, record in stores["backups"].items()
        if sid in record["subject_ids"]
    )
    if backups and ref not in stores["suppression"]:
        stores["suppression"].append(ref)
    # 7. The receipt.
    return Receipt(
        subject_ref=ref,
        deleted={store: sorted(ids) for store, ids in deleted.items()},
        redacted={store: sorted(ids) for store, ids in sorted(redacted.items())},
        retained=sorted(retained, key=lambda r: (r["store"], r["record_id"])),
        invalidated=invalidated,
        index_docs_before=docs_before,
        index_docs_after=len(stores["index_docs"]),
        backups_beyond_use=backups,
        to_notify=sorted(processors),
        completed_at=now.isoformat(),
    )


def verify_erasure(
    stores: Stores, subject: Subject, receipt: Receipt, before: Dict[str, Any]
) -> Verdict:
    """TODO 4: search again and judge what is left, what is gone and what leaked."""
    held = {
        (i["store"], i["record_id"])
        for i in before["items"]
        if i["legal_hold"] or i["needs_review"]
    }
    kept = {(r["store"], r["record_id"]) for r in receipt.retained} & held
    hits = find_subject_data(stores, subject)
    suppressed = receipt.subject_ref in stores["suppression"]
    exceptions = [
        h
        for h in hits
        if origin(h.store, h.record_id) in kept or (h.store == "backups" and suppressed)
    ]
    residues = [h for h in hits if h not in exceptions]
    # A held record that the search no longer finds was deleted or rewritten.
    found = {(h.store, h.record_id) for h in hits}
    over_deleted = sorted(f"{store}:{rid}" for store, rid in held - found)
    filed = json.dumps(asdict(receipt), ensure_ascii=False)
    leaks = mentions(filed, subject) or subject.subject_id in filed
    return Verdict(
        passed=not (residues or over_deleted or leaks),
        residues=residues,
        exceptions=exceptions,
        over_deleted=over_deleted,
        receipt_leaks=leaks,
    )


# --- Provided: do not edit below this line ---------------------------------


def access_export(
    stores: Stores,
    subject: Subject,
    now: datetime,
    register: Dict[str, Any] = REGISTER,
) -> Dict[str, Any]:
    """The access export: everything find_subject_data locates, with context."""
    return harbor_service.build_export(
        find_subject_data, stores, subject, now, register
    )


def report(llm: Any = None) -> None:
    """Print the access export, two erasure verdicts and the receipt."""
    harbor_service.report(sys.modules[__name__], llm)


def main() -> None:
    """Walk through the We Do steps, show TODO status, and print the report."""
    harbor_service.walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
