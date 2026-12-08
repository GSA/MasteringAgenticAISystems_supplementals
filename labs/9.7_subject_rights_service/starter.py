"""
Chapter 9.7 Lab: subject-rights service (your file).

Implement the four functions marked TODO. Keep their names and signatures:
test_lab.py and the front door in intake.py call them. The task text, the hint
ladder and the pass conditions are in lab.md.

Provided, and ready to use: the data and text helpers in harbor_data.py
(mentions, redact, subject_ref, hold_reason, retained_entry, origin,
rebuild_index, TEXT_FIELDS, PRIMARY_STORES, Hit, Receipt, Verdict) and the
service code in harbor_service.py.

Run:  python3 starter.py

Teaching simplification, not legal advice.
"""

from __future__ import annotations

# Some imports wait for your code, and the provided part matches solution.py.
# pylint: disable=unused-import,unused-argument,dangerous-default-value
# pylint: disable=duplicate-code
import json  # noqa: F401  # you will need it in TODO 4
import sys
from dataclasses import asdict  # noqa: F401  # you will need it in TODO 4
from datetime import datetime, timedelta  # noqa: F401  # timedelta: TODO 1
from typing import Any, Dict, List, Tuple

import harbor_service
from harbor_data import (  # noqa: F401  # helpers for your TODOs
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

# Re-exported so that this module holds the whole API the tests and notebook use.
from harbor_service import build_digest_prompt, recall, regenerate_digest  # noqa: F401


def may_process(
    record: Dict[str, Any],
    purpose: str,
    stores: Stores,
    now: datetime,
    register: Dict[str, Any] = REGISTER,
) -> Tuple[bool, str]:
    """TODO 1: may this record be used for this purpose right now?"""
    raise NotImplementedError("TODO 1")


def find_subject_data(stores: Stores, subject: Subject) -> List[Hit]:
    """TODO 2: every record that holds this person's data."""
    raise NotImplementedError("TODO 2")


def erase_subject(
    stores: Stores,
    subject: Subject,
    now: datetime,
    register: Dict[str, Any] = REGISTER,
) -> Receipt:
    """TODO 3: erase this person everywhere the law allows, and say what you did."""
    raise NotImplementedError("TODO 3")


def verify_erasure(
    stores: Stores, subject: Subject, receipt: Receipt, before: Dict[str, Any]
) -> Verdict:
    """TODO 4: search again and judge what is left, what is gone and what leaked."""
    raise NotImplementedError("TODO 4")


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
