"""
Synthetic data and rules for Lab 4.1. You read this file; you do not edit it.

IntakeHub, the records office, every vendor, price, latency, and token count are
made up. The rules below are deterministic, so every run prints the same numbers.
"""

from __future__ import annotations

import math
import re
from typing import List, Tuple

from backbone import Message

TYPES = ("invoice", "contract", "receipt")
BASE_SECONDS = {"invoice": 0.8, "contract": 1.5, "receipt": 0.6}
PRICE_PER_1K = {"prompt": 0.002, "completion": 0.008}  # fictional US dollars
INTAKE_BUCKETS = (0.5, 1.0, 2.0, 4.0, 8.0, math.inf)
LIVE_BUCKETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, math.inf)

# (queue, binding pattern), in the order the queues are drained.
BINDINGS = (
    ("invoices", "doc.invoice.*"),
    ("contracts", "doc.contract.#"),
    ("receipts", "doc.receipt.*"),
    ("urgent", "doc.*.urgent"),
)
NOTIFY_ONLY = "urgent"  # this queue's consumer notifies a person; no model
SAMPLE_KEYS = (
    "doc.invoice.routine",
    "doc.invoice.urgent",
    "doc.contract",
    "doc.contract.urgent.legal",
    "doc.receipt.urgent",
    "doc.receipt.urgent.extra",
    "doc.permit.routine",
)

WORKERS = {
    "invoices": ("invoice-agent-1",),
    "contracts": ("contract-agent-1", "contract-agent-2"),
    "receipts": ("receipt-agent-1",),
    "urgent": ("notifier-1",),
}
CRASH_PLAN = {"contract-agent-1": 2}  # crashes while holding its 2nd batch
PREFETCH = 2
DELIVERY_LIMIT = 2  # small on purpose; see lab.md

# Two releases of the extraction agent. Only the prompt differs.
RELEASES = {
    "v2": {"model": "intake-extractor-small", "prompt": "extract-v2"},
    "v3": {"model": "intake-extractor-small", "prompt": "extract-v3"},
}

# A separate synthetic sample: p95 latency, one value per minute.
P95_SERIES = tuple(
    (60 * minute, value)
    for minute, value in enumerate((1.8, 2.1, 4.9, 2.0, 1.9, 3.4, 3.6, 3.8, 3.5, 2.2))
)
ALERT_THRESHOLD_S = 3.0
ALERT_FOR_S = 120

# The optional live section.
LIVE_DOCS = ("D01", "D02", "D03", "D04", "D05", "D06")
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "doc_type": {"type": "string", "enum": list(TYPES)},
        "amount": {"type": "number"},
        "counterparty": {"type": "string"},
    },
    "required": ["doc_type", "amount", "counterparty"],
}
LIVE_PROMPT = (
    "Extract fields from this synthetic intake document.\n"
    "Document: {text}\n"
    "Return doc_type (invoice, contract, or receipt), amount (number, US dollars), "
    "and counterparty."
)


def doc_number(doc_id: str) -> int:
    """`"D07"` -> 7."""
    return int(doc_id[1:])


def doc_type(number: int) -> str:
    """Document 24 is a permit, which no queue is bound to."""
    return "permit" if number == 24 else TYPES[(number - 1) % 3]


def doc_text(number: int) -> str:
    """The scanned text. Document 7 scanned blank: it is the poison message."""
    doc_id = f"D{number:02d}"
    if number == 7:
        return ""
    return {
        "invoice": (
            f"INVOICE {doc_id}. Vendor: Vendor-{number:02d} Supplies. "
            f"Amount due: ${100 + 37 * number}.00. Terms: net 30."
        ),
        "contract": (
            f"SERVICE CONTRACT {doc_id} between the Records Office and "
            f"Contractor-{number:02d} LLC. Total value: ${1000 + 250 * number}.00."
        ),
        "receipt": (
            f"RECEIPT {doc_id}. Paid to Shop-{number:02d}. "
            f"Total paid: ${10 + 3 * number}.00."
        ),
        "permit": f"PERMIT APPLICATION {doc_id}.",
    }[doc_type(number)]


def amount_in(text: str) -> float:
    """The dollar figure written in a document (what extraction must return)."""
    found = re.search(r"\$(\d+\.\d\d)", text)
    if found is None:
        raise ValueError("no dollar figure in the document")
    return float(found.group(1))


def intake_messages() -> List[Message]:
    """The day's 24 documents, as the ingestion agent publishes them."""
    messages = []
    for number in range(1, 25):
        doc_id, kind = f"D{number:02d}", doc_type(number)
        urgent = number % 5 == 0 and kind != "permit"
        key = f"doc.{kind}.{'urgent' if urgent else 'routine'}"
        body = {"doc_id": doc_id, "type": kind, "text": doc_text(number)}
        messages.append(Message(doc_id, key, body))
    return messages


def latency_s(number: int) -> float:
    """Injected extraction latency. Document 15 is the slow outlier."""
    if number == 15:
        return 9.0
    return round(BASE_SECONDS[doc_type(number)] + ((number * 137) % 500) / 1000, 3)


def tokens(number: int) -> Tuple[int, int]:
    """Injected (prompt, completion) token counts."""
    return 120 + (number * 29) % 80, 30 + (number * 13) % 20


def intake_latencies() -> List[float]:
    """The 22 latencies a correct intake day records (not 7: blank; not 24: lost)."""
    return [latency_s(number) for number in range(1, 24) if number != 7]
