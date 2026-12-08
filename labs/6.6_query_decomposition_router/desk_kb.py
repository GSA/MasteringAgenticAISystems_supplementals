"""
Synthetic data for lab 6.6 (read-only).

Commonwealth Compute Exchange, its prices, and its GPU instance types are made
up. Every item here is hand-written: the knowledge base, the questions, the
confidence labels, the "answered from memory" texts, and the sample
decomposition reply. None of it was recorded from a model or a real system.
"""

from __future__ import annotations

from typing import NamedTuple

STOPWORDS = frozenset(
    """
    a an the of to for in on at by is are was be it its i my me we you your do
    does did can how what when which who will if and or with this that as from
    after before about any per all s there their our much many must should
    """.split()
)

# chunk id -> (title, text). Only the text is searched.
CHUNKS: dict[str, tuple[str, str]] = {
    "C01": (
        "Kestrel K8 pricing",
        "Kestrel K8 pricing: $6.40 per GPU hour on demand, billed per minute.",
    ),
    "C02": (
        "Osprey O4 rates",
        "An Osprey O4 instance costs $2.90 per GPU hour on demand, billed per minute.",
    ),
    "C03": (
        "Fine-tuning benchmark",
        "Program fine-tuning benchmark: the standard 7B adapter job takes 3.0 hours "
        "on Kestrel K8 and 8.0 hours on Osprey O4, so K8 performance is 2.7x faster.",
    ),
    "C04": (
        "Cost per job",
        "Cost per fine-tuning job, including storage and setup fees: $21.40 on "
        "Kestrel K8 versus $24.60 on Osprey O4 for the standard 7B adapter job, so "
        "K8 is the cheaper choice per job.",
    ),
    "C05": (
        "Catalog overview",
        "Kestrel K8 and Osprey O4 are the two GPU instance types in the catalog. "
        "Kestrel K8 targets large training and fine-tuning; Osprey O4 targets "
        "inference and offers better value for small models.",
    ),
    "C06": (
        "Memory comparison",
        "Kestrel K8 versus Osprey O4 memory: the difference is 80 GB per GPU on K8 "
        "and 40 GB per GPU on O4.",
    ),
    "C07": (
        "Reservations",
        "Reservations for Kestrel K8 or Osprey O4 must be booked 5 business days "
        "ahead. Reserved pricing is 30 percent below on-demand pricing.",
    ),
    "C08": (
        "Quota increases",
        "To request a quota increase, open a Compute Desk ticket with the project "
        "code and the GPU count. Approvals take 2 business days.",
    ),
    "C09": (
        "Job log retention",
        "Job logs are retained for 400 days, then deleted. Export logs before the "
        "retention period ends.",
    ),
    "C10": (
        "Storage pricing",
        "Scratch storage pricing is $0.02 per GB per day. Storage is deleted 14 "
        "days after a job ends.",
    ),
    "C11": (
        "Inference latency",
        "Inference latency on Osprey O4 is 35 ms per token for a 7B model; Kestrel "
        "K8 is 15 ms per token.",
    ),
    "C12": (
        "Support hours",
        "The Compute Desk answers tickets from 7 am to 7 pm on business days.",
    ),
}


class Question(NamedTuple):
    """One workload question.

    needs: one set of chunk ids per information need (any id in a set covers it).
    facts: strings a correct answer must contain.
    label, param_answer: hand-written stand-ins for "the model rated itself and
    answered from memory", used only by the offline strategy table.
    """

    qid: str
    query: str
    needs: tuple[frozenset[str], ...]
    facts: tuple[str, ...]
    label: str | None
    param_answer: str | None


def _needs(*ids: str) -> tuple[frozenset[str], ...]:
    return tuple(frozenset({chunk_id}) for chunk_id in ids)


W1 = (
    "What's the difference between Kestrel K8 and Osprey O4 pricing, and which "
    "offers better value for fine-tuning?"
)

WORKLOAD: tuple[Question, ...] = (
    Question(
        "W1",
        W1,
        _needs("C01", "C02", "C03", "C04"),
        ("6.40", "2.90"),
        None,
        None,
    ),
    Question(
        "W2",
        "How much does an Osprey O4 instance cost per GPU hour?",
        _needs("C02"),
        (),
        None,
        None,
    ),
    Question(
        "W3",
        "How do I request a quota increase for Kestrel K8 instances?",
        _needs("C08"),
        (),
        None,
        None,
    ),
    Question(
        "W4",
        "What is 15 percent of 240?",
        (),
        ("36",),
        "HIGH",
        "15 percent of 240 is 36.",
    ),
    Question(
        "W5",
        "Who wrote Romeo and Juliet?",
        (),
        ("shakespeare",),
        "HIGH",
        "William Shakespeare wrote it.",
    ),
    Question(
        "W6",
        "How many days ahead must a reservation be booked?",
        _needs("C07"),
        ("5",),
        "MEDIUM",
        "Usually 24 hours ahead.",
    ),
    Question(
        "W7",
        "How long does the program keep job logs?",
        _needs("C09"),
        ("400",),
        "HIGH",
        "Job logs are kept for 30 days.",
    ),
    Question(
        "W8",
        "What is RAG?",
        (),
        ("retrieval",),
        "HIGH",
        "RAG means retrieval-augmented generation.",
    ),
)

SUBQUERIES_W1: tuple[str, ...] = (
    "Kestrel K8 GPU pricing per hour",
    "Osprey O4 GPU pricing per hour",
    "Kestrel K8 vs Osprey O4 performance (fine-tuning)",
    "Cost per fine-tuning job comparison Kestrel K8 Osprey O4",
)

# A hand-written model reply with the formats that trip up a simple list parser.
DECOMP_REPLY = """4 sub-queries cover this question:
1. Kestrel K8 GPU pricing per hour
2) Osprey O4 GPU pricing per hour
3. Kestrel K8 vs Osprey O4 performance (fine-tuning)
- Cost per fine-tuning job comparison Kestrel K8 Osprey O4"""

# A question matching one of these is always retrieved, whatever the confidence.
ALWAYS_RETRIEVE: tuple[str, ...] = (r"kestrel|osprey", r"quota|pricing")

# A teaching cost model in milliseconds, not a measurement.
LATENCY_MS: dict[str, int] = {
    "retrieval": 200,
    "answer": 600,
    "confidence": 500,
    "decompose": 400,
    "synthesis": 800,
}

CONF_SCORE: dict[str, float] = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
