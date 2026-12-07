"""
Chapter 1.5A Lab: the PermitDesk world (provided; read it, do not edit it).

Everything here is synthetic and deterministic: the state schema, the transition
table, six made-up permit applications, the workflow nodes, a records service
that can lose an acknowledgement, the old restart-from-scratch runner, and the
checkpoint file helpers.
"""

from __future__ import annotations

import copy
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple, TypedDict


class SchemaError(Exception):
    """A state update names an unknown field or has the wrong type."""


class InvalidTransition(Exception):
    """The transition table does not allow this move."""


class TransientError(Exception):
    """A temporary failure that is worth retrying."""


@dataclass
class RunResult:
    """How one run of the workflow ended."""

    status: str  # "done", "manual_review" or "failed"
    state: dict
    log: list
    resumed: bool
    error: Optional[str] = None


PERMIT_SCHEMA: Dict[str, type] = {
    "doc_id": str,
    "stage": str,
    "text": str,
    "line_count": int,
    "permit_type": str,
    "fields": dict,
    "errors": list,
    "record_id": str,
}


class PermitState(TypedDict):
    """The same schema for type checkers.

    Only tools such as mypy read this. At run time a TypedDict is a plain dict
    and nothing is checked, so the engine enforces PERMIT_SCHEMA itself.
    """

    doc_id: str
    stage: str
    text: str
    line_count: int
    permit_type: str
    fields: dict
    errors: list
    record_id: str


def new_state(doc_id: str) -> dict:
    """The starting state for one application."""
    return {
        "doc_id": doc_id,
        "stage": "INGESTING",
        "text": "",
        "line_count": 0,
        "permit_type": "",
        "fields": {},
        "errors": [],
        "record_id": "",
    }


TERMINAL = {"DONE", "MANUAL_REVIEW"}

# (stage, event) -> next stage. A move that is not listed here cannot happen.
TRANSITIONS: Dict[Tuple[str, str], str] = {
    ("INGESTING", "file_ready"): "CLASSIFYING",
    ("CLASSIFYING", "is_building"): "EXTRACT_BUILDING",
    ("CLASSIFYING", "is_vendor"): "EXTRACT_VENDOR",
    ("CLASSIFYING", "is_unknown"): "MANUAL_REVIEW",
    ("EXTRACT_BUILDING", "extracted"): "VALIDATING",
    ("EXTRACT_VENDOR", "extracted"): "VALIDATING",
    ("VALIDATING", "valid"): "STORING",
    ("VALIDATING", "invalid"): "MANUAL_REVIEW",
    ("STORING", "stored"): "DONE",
}


def list_paths(
    transitions: Dict[Tuple[str, str], str], start: str = "INGESTING"
) -> List[List[str]]:
    """Every route from `start` to a terminal stage (depth-first, sorted)."""
    if start in TERMINAL:
        return [[start]]
    paths = []
    for (stage, _event), nxt in transitions.items():
        if stage == start:
            paths += [[start, *rest] for rest in list_paths(transitions, nxt)]
    return sorted(paths)


DOCS: Dict[str, str] = {
    "P-101": "Application type: BUILDING PERMIT\n"
    "Applicant: Bayview Bakery LLC\n"
    "Parcel: PCL-2041\n"
    "Estimated cost: 18500\n"
    "Description: Replace rear loading ramp.",
    "P-102": "Application type: FOOD VENDOR LICENSE\n"
    "Applicant: Northside Tacos\n"
    "Cart: CART-077\n"
    "Location: Zone B\n"
    "Description: Weekday lunch service.",
    "P-103": "Application type: BUILDING PERMIT\n"
    "Applicant: Elm Street Dental\n"
    "Parcel: PCL-20X1\n"
    "Estimated cost: 7200\n"
    "Description: Interior partition wall.",
    "P-104": "Application type: BUILDING PERMIT\n"
    "Applicant: Riverside Daycare\n"
    "Parcel: PCL-3307\n"
    "Estimated cost: 42000\n"
    "Description: Add accessible entrance.",
    "P-105": "Application type: NOISE VARIANCE\n"
    "Applicant: Summer Night Market\n"
    "Description: Amplified music until 11 pm on two Saturdays.",
    "P-106": "Application type: FOOD VENDOR LICENSE\n"
    "Applicant: Corner Coffee Cart\n"
    "Cart: CART-112\n"
    "Location: Zone Q\n"
    "Description: Morning service near the library.",
}

EXPECTED_OUTCOMES = {
    "P-101": "done",
    "P-102": "done",
    "P-103": "manual_review",
    "P-104": "done",
    "P-105": "manual_review",
    "P-106": "manual_review",
}

VENDOR_ZONES = {"Zone A", "Zone B", "Zone C"}


def rule_classify(text: str) -> str:
    """The deterministic classifier used by every graded part."""
    if "BUILDING PERMIT" in text:
        return "building"
    if "FOOD VENDOR LICENSE" in text:
        return "vendor"
    return "unknown"


def _form(text: str) -> Dict[str, str]:
    """The "Name: value" lines of an application."""
    pairs = (line.split(":", 1) for line in text.splitlines() if ":" in line)
    return {name.strip(): value.strip() for name, value in pairs}


class RecordsService:
    """The county records service (a stand-in that lives in memory).

    A `put` with an idempotency key the service has already seen returns the
    first record's id and files nothing. For a doc_id in `ack_lost_once`, the
    first filing is saved and then the call times out, so the caller cannot
    tell that it worked.
    """

    def __init__(self, ack_lost_once: Iterable[str] = ()):
        self._ack_to_lose = set(ack_lost_once)
        self._by_key: Dict[str, str] = {}
        self.rows: List[dict] = []
        self.calls = 0

    def put(self, record: dict, idempotency_key: Optional[str] = None) -> str:
        """File a record and return its id."""
        self.calls += 1
        if idempotency_key is not None and idempotency_key in self._by_key:
            return self._by_key[idempotency_key]
        record_id = f"R-{len(self.rows) + 1:03d}"
        self.rows.append({"record_id": record_id, **copy.deepcopy(record)})
        if idempotency_key is not None:
            self._by_key[idempotency_key] = record_id
        if record["doc_id"] in self._ack_to_lose:
            self._ack_to_lose.remove(record["doc_id"])
            raise TransientError("records service timed out after commit (ack lost)")
        return record_id

    def count(self, doc_id: str) -> int:
        """How many records exist for one application."""
        return sum(row["doc_id"] == doc_id for row in self.rows)


# A node reads the state and returns (event, update). It never assigns to state.
Node = Callable[[dict], Tuple[str, dict]]


def ingest(state: dict) -> Tuple[str, dict]:
    """Read the uploaded application."""
    text = DOCS[state["doc_id"]]
    return "file_ready", {"text": text, "line_count": len(text.splitlines())}


def extract_building(state: dict) -> Tuple[str, dict]:
    """Pull the building-permit fields out of the text."""
    form = _form(state["text"])
    fields = {
        "applicant": form.get("Applicant", ""),
        "parcel_id": form.get("Parcel", ""),
        "est_cost": int(form.get("Estimated cost", "0")),
    }
    return "extracted", {"fields": fields}


def extract_vendor(state: dict) -> Tuple[str, dict]:
    """Pull the vendor-license fields out of the text."""
    form = _form(state["text"])
    fields = {
        "applicant": form.get("Applicant", ""),
        "cart_id": form.get("Cart", ""),
        "location": form.get("Location", ""),
    }
    return "extracted", {"fields": fields}


def validate(state: dict) -> Tuple[str, dict]:
    """Apply the filing rules for the permit type."""
    fields, errors = state["fields"], []
    if state["permit_type"] == "building":
        if not re.fullmatch(r"PCL-\d{4}", fields["parcel_id"]):
            errors.append(f"parcel_id {fields['parcel_id']!r} does not match PCL-NNNN")
        if fields["est_cost"] <= 0:
            errors.append(f"est_cost {fields['est_cost']} is not above zero")
    else:
        if not re.fullmatch(r"CART-\d{3}", fields["cart_id"]):
            errors.append(f"cart_id {fields['cart_id']!r} does not match CART-NNN")
        if fields["location"] not in VENDOR_ZONES:
            errors.append(
                f"location {fields['location']!r} is not a permitted vending zone"
            )
    return ("invalid" if errors else "valid"), {"errors": errors}


def make_nodes(
    records: RecordsService,
    classifier: Callable[[str], str] = rule_classify,
    key_fn: Optional[Callable[[dict], str]] = None,
) -> Tuple[Dict[str, Node], Counter]:
    """The node for each non-terminal stage, plus a count of calls per stage."""

    def classify(state: dict) -> Tuple[str, dict]:
        label = classifier(state["text"])
        return f"is_{label}", {"permit_type": label}

    def store(state: dict) -> Tuple[str, dict]:
        record = {name: state[name] for name in ("doc_id", "permit_type", "fields")}
        key = key_fn(state) if key_fn else None
        return "stored", {"record_id": records.put(record, idempotency_key=key)}

    counts: Counter = Counter()

    def counted(stage: str, node: Node) -> Node:
        def call(state: dict) -> Tuple[str, dict]:
            counts[stage] += 1  # counted even if the node then raises
            return node(state)

        return call

    plain = {
        "INGESTING": ingest,
        "CLASSIFYING": classify,
        "EXTRACT_BUILDING": extract_building,
        "EXTRACT_VENDOR": extract_vendor,
        "VALIDATING": validate,
        "STORING": store,
    }
    return {stage: counted(stage, node) for stage, node in plain.items()}, counts


def run_stateless(
    doc_id: str, nodes: Dict[str, Node], max_restarts: int = 1
) -> RunResult:
    """The old script: state lives only in memory, and a failure starts over."""
    restarts = 0
    while True:
        state = new_state(doc_id)
        try:
            while state["stage"] not in TERMINAL:
                event, update = nodes[state["stage"]](state)
                state.update(update)  # deliberately implicit: no checks, no log
                state["stage"] = TRANSITIONS[(state["stage"], event)]
        except TransientError as exc:
            if restarts >= max_restarts:
                return RunResult("failed", state, [], False, str(exc))
            restarts += 1
            continue
        status = "done" if state["stage"] == "DONE" else "manual_review"
        return RunResult(status, state, [], False)


def save_checkpoint(path: str, state: dict, log: list) -> None:
    """Write state and log as JSON, then swap the file into place in one step.

    A process that dies while writing leaves the previous checkpoint intact.
    """
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump({"state": state, "log": log}, handle, indent=2)
    os.replace(path + ".tmp", path)


def load_checkpoint(path: str) -> Tuple[dict, list]:
    """Read back (state, log) from a checkpoint file."""
    with open(path, encoding="utf-8") as handle:
        saved = json.load(handle)
    return saved["state"], saved["log"]
