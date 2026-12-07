"""
Chapter 1.3 Lab: the five help-desk agents and their helpers (read-only).

Intake, retrieval, and escalation are plain code. The classifier and the
responder call a real model with one prompt string each, and parse the reply
with labkit.extract_json. Nothing here repairs a bad reply: that is the
supervisor's job, which you build in starter.py.
"""

# All five agents share one run(llm, state, feedback) signature.
# pylint: disable=unused-argument

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position,import-error
from labkit import JSONError, extract_json  # noqa: E402

from desk_data import (  # noqa: E402
    ACCOUNTS,
    AUTHORITY_LIMIT_USD,
    CACHED_ARTICLE_IDS,
    CATEGORIES,
    KB,
    SENSITIVE_TERMS,
)

TOPIC_ESCALATION = "ticket.escalation.required"

# ---------------------------------------------------------------------------
# Messages, errors, and small runtime pieces
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """One handoff: who tells whom what, about which ticket."""

    performative: str  # "inform", "request", "failure"
    sender: str
    receiver: str
    conversation_id: str
    content: Any

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        """Build a Message from a log entry (extra keys such as seq are ignored)."""
        return cls(
            data["performative"],
            data["sender"],
            data["receiver"],
            data["conversation_id"],
            data["content"],
        )


class AgentError(Exception):
    """An agent could not produce output."""


class Halt(Exception):
    """A step whose policy is "halt" failed: the ticket goes to the error queue."""


@dataclass
class AgentSpec:
    """An agent plus the failure policy the supervisor applies to it."""

    name: str
    run: Callable[..., dict]  # run(llm, state, feedback=None) -> dict
    uses_llm: bool
    policy: str  # "halt", "fallback", "repair_then_fallback"


class CountingLLM:
    """Count one ticket's model calls and tokens, and remember failed calls."""

    def __init__(self, llm: Any):
        self._llm = llm
        self.calls = 0
        self.est_tokens = 0
        self.errors: list[str] = []  # calls where the model backend itself failed

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Forward to the real model. A failed call still counts against budgets."""
        self.calls += 1
        try:
            reply = self._llm.generate(prompt, **kwargs)
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")
            raise
        self.est_tokens += math.ceil((len(prompt) + len(reply)) / 4)
        return reply


class EventBus:
    """A stand-in for a Kafka topic: published events are kept in a list."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, topic: str, event: dict) -> None:
        """Record one event on a topic."""
        self.events.append({"topic": topic, **event})


# ---------------------------------------------------------------------------
# Contracts
# ---------------------------------------------------------------------------

_TYPES: dict[str, tuple] = {
    "string": (str,),
    "number": (int, float),
    "boolean": (bool,),
    "list": (list,),
    "object": (dict,),
}


def field_type_ok(value: Any, type_name: str) -> bool:
    """True if value has the contract type. True/False and NaN are not numbers."""
    if type_name == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
    return isinstance(value, _TYPES[type_name])


_CONFIDENCE = {
    "type": "number",
    "min": 0,
    "max": 1,
    "unit": "fraction 0-1",
}

CONTRACTS: dict[str, dict] = {
    "intake": {
        "fields": {
            "ticket_id": {"type": "string"},
            "text": {"type": "string", "min_len": 1},
            "permit_id": {"type": "string", "nullable": True},
            "applicant_tier": {
                "type": "string",
                "enum": ["residential", "commercial", "unknown"],
            },
        }
    },
    "retrieval": {"fields": {"articles": {"type": "list"}}},
    "classifier": {
        "fields": {
            "category": {"type": "string", "enum": CATEGORIES},
            "confidence": _CONFIDENCE,
            "refund_amount_usd": {
                "type": "number",
                "nullable": True,
                "min": 0,
                "unit": "US dollars",
            },
        }
    },
    "responder": {
        "fields": {
            "reply": {"type": "string", "min_len": 20},
            "cited_articles": {"type": "list", "subset_of": "retrieved_ids"},
            "confidence": _CONFIDENCE,
        }
    },
    "escalation": {
        "fields": {"escalate": {"type": "boolean"}, "reasons": {"type": "list"}}
    },
}


# ---------------------------------------------------------------------------
# The five agents
# ---------------------------------------------------------------------------


def intake(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """Validate the ticket and enrich it with the permit's account tier."""
    ticket = state["ticket"]
    text = ticket["text"]
    if not text.strip():
        raise AgentError("empty ticket text")
    found = re.search(r"BP-\d{4}", text)
    permit = found.group(0) if found else None
    return {
        "ticket_id": ticket["id"],
        "text": text,
        "permit_id": permit,
        "applicant_tier": ACCOUNTS.get(permit or "", "unknown"),
    }


def _public(article: dict) -> dict:
    return {key: article[key] for key in ("id", "title", "body")}


def search_kb(text: str, top: int = 2) -> list[dict]:
    """Keyword search: most matches first, ties by article ID, no zero scores."""
    low = text.lower()
    scored = [(sum(word in low for word in a["keywords"]), a) for a in KB]
    scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [_public(a) for score, a in scored[:top] if score > 0]


def retrieval_v1(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """Retrieval as the other agents expect it: results under "articles"."""
    return {"articles": search_kb(state["intake"]["text"])}


def retrieval_v2(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """A "harmless" new release that renamed "articles" to "documents"."""
    return {"documents": search_kb(state["intake"]["text"])}


def _article_lines(state: dict, with_body: bool) -> str:
    # The silent default the chapter warns about: a renamed field reads as empty.
    articles = state.get("retrieval", {}).get("articles", [])
    if not articles:
        return "(no articles)"
    if with_body:
        return "\n".join(f"{a['id']}: {a['title']} - {a['body']}" for a in articles)
    return "\n".join(f"{a['id']}: {a['title']}" for a in articles)


def parse_object(reply: str) -> dict:
    """The JSON object in a model reply, or AgentError. No repair happens here."""
    try:
        data = extract_json(reply)
    except JSONError:
        data = None
    if not isinstance(data, dict):
        raise AgentError(f"unparseable output: {reply[:60]}")
    return data


def _ask(llm: Any, lines: list[str], feedback: Optional[str]) -> str:
    if feedback:
        lines = lines + [feedback]
    return llm.generate("\n".join(lines + ["Reply with JSON only"]))


_CATEGORY_GUIDE = [
    "refund: wants a fee or payment returned",
    "inspection: booking, moving, results, or appeals of an inspection",
    "account_access: cannot log in to the portal or reset a password",
    "permit_status: where an application stands or how long review takes",
    "other: anything else",
]


def classifier(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for the ticket's category and refund amount."""
    info = state["intake"]
    lines = [
        "You are the classifier agent of the Riverton Permit Help Desk "
        "(a fictional city service).",
        f"Ticket: {info['text']}",
        f"Applicant tier: {info['applicant_tier']}",
        "Retrieved articles:",
        _article_lines(state, with_body=False),
        "Categories:",
        *_CATEGORY_GUIDE,
        "Return one JSON object with exactly these three keys and no others:",
        f"category: one of {', '.join(CATEGORIES)}",
        "confidence: a number from 0 to 1",
        "refund_amount_usd: a number in US dollars without $ or commas, or null",
    ]
    return parse_object(_ask(llm, lines, feedback))


def responder(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model to draft a reply that cites the retrieved articles."""
    lines = [
        "You are the responder agent of the Riverton Permit Help Desk "
        "(a fictional city service). Draft a reply to the resident.",
        f"Ticket: {state['intake']['text']}",
        f"Category: {state.get('classifier', {}).get('category')}",
        "Articles you may cite:",
        _article_lines(state, with_body=True),
        "Do not promise a refund or an exception.",
        "Return one JSON object with exactly these three keys and no others:",
        "reply: your answer to the resident, at most 120 words",
        "cited_articles: a list of article IDs, using IDs from the list above only "
        "(an empty list if none apply)",
        "confidence: a number from 0 to 1",
    ]
    return parse_object(_ask(llm, lines, feedback))


def escalation(llm: Any, state: dict, feedback: Optional[str] = None) -> dict:
    """The authority and sensitivity rules, applied by code and never by a model."""
    found = state.get("classifier", {})
    category, amount = found.get("category"), found.get("refund_amount_usd")
    text = state["intake"]["text"].lower()
    reasons = []
    if category == "other":
        reasons.append("category_other")
    if category == "refund":
        if not field_type_ok(amount, "number"):
            reasons.append("refund_amount_missing")
        elif amount > AUTHORITY_LIMIT_USD:
            reasons.append("refund_over_authority")
    if any(term in text for term in SENSITIVE_TERMS):
        reasons.append("sensitive_term")
    if {"classifier", "responder"} & set(state.get("degraded", [])):
        reasons.append("fallback_used")
    return {"escalate": bool(reasons), "reasons": reasons}


# ---------------------------------------------------------------------------
# Deterministic fallbacks
# ---------------------------------------------------------------------------

_RULES = [
    ("refund", ("refund", "fee back", "money back")),
    ("account_access", ("log in", "login", "password")),
    ("inspection", ("inspect",)),
    ("permit_status", ("status", "how long", "review")),
]

_TEMPLATES = {
    "refund": "We received your refund request. A staff member will review it.",
    "inspection": "We received your inspection question. Staff will follow up.",
    "account_access": "We received your portal sign-in problem. Staff will follow up.",
    "permit_status": "We received your status question. Staff will check the permit.",
    "other": "We received your message. A staff member will follow up with you.",
}


def rule_classify(text: str) -> dict:
    """A keyword classifier used when the model's output cannot be accepted."""
    low = text.lower()
    category = next(
        (name for name, words in _RULES if any(w in low for w in words)), "other"
    )
    money = re.search(r"\$(\d[\d,]*(?:\.\d{2})?)", text)
    amount = float(money.group(1).replace(",", "")) if money else None
    return {"category": category, "confidence": 0.5, "refund_amount_usd": amount}


def _cached_articles(state: dict) -> dict:
    return {"articles": [_public(a) for a in KB if a["id"] in CACHED_ARTICLE_IDS]}


def _rule_based(state: dict) -> dict:
    return rule_classify(state["intake"]["text"])


def _template_reply(state: dict) -> dict:
    category = state.get("classifier", {}).get("category")
    reply = _TEMPLATES.get(str(category), _TEMPLATES["other"])
    return {"reply": reply, "cited_articles": [], "confidence": 0.0}


FALLBACKS: dict[str, Callable[[dict], dict]] = {
    "retrieval": _cached_articles,
    "classifier": _rule_based,
    "responder": _template_reply,
}

# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

ROUTES = [
    ("intake", "retrieval"),
    ("retrieval", "classifier"),
    ("classifier", "responder"),
    ("responder", "escalation"),
    ("escalation", "bus"),
]


def build_agents(retrieval_version: str = "v1") -> dict[str, AgentSpec]:
    """The five agents by name; retrieval_version picks "v1" or the drifted "v2"."""
    retrieval = {"v1": retrieval_v1, "v2": retrieval_v2}[retrieval_version]
    specs = [
        AgentSpec("intake", intake, False, "halt"),
        AgentSpec("retrieval", retrieval, False, "fallback"),
        AgentSpec("classifier", classifier, True, "repair_then_fallback"),
        AgentSpec("responder", responder, True, "repair_then_fallback"),
        AgentSpec("escalation", escalation, False, "halt"),
    ]
    return {spec.name: spec for spec in specs}


def context_for(state: dict) -> dict:
    """What a later handoff is checked against: the article IDs retrieval sent."""
    articles = state.get("retrieval", {}).get("articles")
    if articles is None:
        return {}
    return {"retrieved_ids": [a.get("id") for a in articles if isinstance(a, dict)]}


def make_correlation_id(ticket_id: str) -> str:
    """Readable IDs for the lab; a production system would use UUIDs."""
    return f"corr-{ticket_id}"


# ---------------------------------------------------------------------------
# We Do helpers
# ---------------------------------------------------------------------------


def chain_success(p: float, n: int) -> float:
    """Chance that n independent steps all succeed, each with probability p."""
    return p**n


def print_chain_table() -> None:
    """Chain success for three step reliabilities and three chain lengths."""
    lengths = (1, 3, 5)
    print(f"{'p per step':<12}" + "".join(f"{f'n = {n}':>8}" for n in lengths))
    for p in (0.99, 0.95, 0.90):
        row = "".join(f"{chain_success(p, n):>8.3f}" for n in lengths)
        print(f"{p:<12.2f}{row}")


def _describe(rule: dict) -> str:
    parts = [rule["type"]]
    if rule.get("nullable"):
        parts.append("or null")
    if "enum" in rule:
        parts.append("one of " + "|".join(rule["enum"]))
    if "min" in rule or "max" in rule:
        parts.append(f"range [{rule.get('min', '-inf')}, {rule.get('max', 'inf')}]")
    if "unit" in rule:
        parts.append(f"unit: {rule['unit']}")
    if "min_len" in rule:
        parts.append(f"min length {rule['min_len']}")
    if "subset_of" in rule:
        parts.append(f"only items in {rule['subset_of']}")
    return ", ".join(parts)


def show_topology() -> None:
    """Print each route, the sender's output contract, and its failure policy."""
    agents = build_agents()
    print("The supervisor runs these five handoffs in order:")
    for sender, receiver in ROUTES:
        spec = agents[sender]
        kind = "model" if spec.uses_llm else "code"
        print(f"\n{sender} -> {receiver}   [{kind}; on failure: {spec.policy}]")
        for name, rule in CONTRACTS[sender]["fields"].items():
            print(f"    {name}: {_describe(rule)}")
    print(f"\nEscalations are published to the event topic {TOPIC_ESCALATION}.")


def print_log(log: list[dict], conversation_id: Optional[str] = None) -> None:
    """Print log entries, optionally for one conversation only."""
    for entry in log:
        if conversation_id and entry["conversation_id"] != conversation_id:
            continue
        route = f"{entry['sender']} -> {entry['receiver']}"
        print(
            f"seq {entry['seq']:>2}  {entry['conversation_id']}  "
            f"{entry['performative']:<8} {route}"
        )
        print(f"        {json.dumps(entry['content'])}")


def run_unguarded(llm: Any, ticket: dict, retrieval_version: str = "v1") -> dict:
    """The chain with no contracts: each agent trusts whatever arrives."""
    if llm is None:
        raise ValueError("run_unguarded needs a model backend; llm is None")
    meter = CountingLLM(llm)
    agents = build_agents(retrieval_version)
    state: dict = {"ticket": ticket, "degraded": []}
    try:
        for name, _receiver in ROUTES:
            state[name] = agents[name].run(meter, state)
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        return {
            "ticket_id": ticket["id"],
            "status": "crashed",
            "error": f"{type(exc).__name__}: {exc}",
            "llm_calls": meter.calls,
        }
    return {
        "ticket_id": ticket["id"],
        "category": state["classifier"].get("category"),
        "escalated": state["escalation"]["escalate"],
        "reasons": state["escalation"]["reasons"],
        "reply": state["responder"].get("reply"),
        "cited_articles": state["responder"].get("cited_articles", []),
        "articles_seen": len(state["retrieval"].get("articles", [])),
        "llm_calls": meter.calls,
    }


# ---------------------------------------------------------------------------
# The single-agent baseline
# ---------------------------------------------------------------------------


def _as_flag(value: Any) -> Optional[bool]:
    """Read true/false; anything else is None (a miss), never a silent "no"."""
    text = str(value).strip().lower()
    return {"true": True, "false": False}.get(text)


def single_agent(llm: Any, ticket: dict) -> dict:
    """One prompt does the whole job, with one repair call if needed."""
    meter = CountingLLM(llm)
    info = intake(meter, {"ticket": ticket})
    articles = "\n".join(f"{a['id']}: {a['title']} - {a['body']}" for a in KB)
    lines = [
        "You are the only agent of the Riverton Permit Help Desk "
        "(a fictional city service). Handle this ticket completely.",
        f"Ticket: {info['text']}",
        f"Applicant tier: {info['applicant_tier']}",
        "Knowledge base:",
        articles,
        "Categories:",
        *_CATEGORY_GUIDE,
        "Escalation policy: escalate to a human if the category is other; if a "
        f"refund is more than ${AUTHORITY_LIMIT_USD} or its amount is not stated; "
        "or if the ticket mentions a lawyer or attorney, harassment, a threat, or "
        "discrimination.",
        "Return one JSON object with these keys:",
        f"category: one of {', '.join(CATEGORIES)}",
        "refund_amount_usd: a number in US dollars without $ or commas, or null",
        "reply: your answer to the resident, at most 120 words",
        "cited_articles: a list of article IDs",
        "escalate: true or false",
    ]
    data: dict = {}
    feedback = None
    for _attempt in range(2):
        reply = _ask(meter, lines, feedback)
        try:
            parsed = parse_object(reply)
            if parsed.get("category") not in CATEGORIES:
                raise AgentError(f"category must be one of {', '.join(CATEGORIES)}")
        except AgentError as exc:
            feedback = (
                f"Your previous output was rejected: {exc}. "
                "Reply with corrected JSON only."
            )
            continue
        data = parsed
        break
    return {
        "category": data.get("category"),
        "refund_amount_usd": data.get("refund_amount_usd"),
        "reply": data.get("reply", ""),
        "cited_articles": data.get("cited_articles", []),
        "escalate": _as_flag(data.get("escalate")),
        "llm_calls": meter.calls,
        "est_tokens": meter.est_tokens,
    }
