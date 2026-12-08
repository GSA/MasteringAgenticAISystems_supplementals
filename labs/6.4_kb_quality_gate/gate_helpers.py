"""
Chapter 6.4 Lab: provided code (read it, but you don't need to edit it).

starter.py and solution.py both import from here, so the only difference between
them is the three functions you write. Standard library only: value
normalization, hashing and similarity, the TF-IDF retriever, the smoke test, the
answer checker, the SLA scorecard, the printed tables, and the gate pipeline.

One rule runs through all of it: when something cannot be read or measured, it
does not pass.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Dict, List, Optional, Tuple, Union

from kb_snapshot import (
    ANSWER_PROMPT,
    AUTHORITY,
    DOCS,
    FACT_TYPES,
    GOLDEN,
    LIVE_PATTERNS,
    NOW,
    POLICY,
    REQUIRED_TOPICS,
    SLA,
    STOPWORDS,
    SUITE,
)

Doc = Dict[str, Any]
Value = Union[float, str]

ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
INDEXED_ACTIONS = ("accept", "accept_flagged", "fixed")
MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()


@dataclass(frozen=True)
class Finding:
    """One thing a check found wrong with one document."""

    doc_id: str
    rule_id: str
    dimension: str
    severity: str  # "ERROR" or "WARNING"
    field: str
    message: str
    fixable: bool = False


# ---------------------------------------------------------------------------
# Reading values
# ---------------------------------------------------------------------------


def p_at_least_one(p: float, k: int) -> float:
    """Chance that k independent draws include at least one defective item."""
    return round(1 - (1 - p) ** k, 6)


def parse_iso(value: Any) -> Optional[date]:
    """The date for a real YYYY-MM-DD string, else None (2026-02-30 is not real)."""
    if not isinstance(value, str) or not ISO.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def normalize_text(text: Optional[str]) -> str:
    """Lowercase with runs of whitespace collapsed."""
    return " ".join((text or "").lower().split())


def normalize_value(key: str, raw: Any) -> Optional[Value]:
    """A fact in canonical form (by FACT_TYPES), or None if it cannot be read."""
    if raw is None:
        return None
    text = str(raw)
    kind = FACT_TYPES.get(key, "text")
    if kind in ("money", "days"):
        pattern = r"-?\d+(\.\d+)?" if kind == "money" else r"\d+"
        match = re.search(pattern, text.replace(",", "").replace("-$", "$-"))
        number = float(match.group()) if match else math.nan
        return number if math.isfinite(number) else None
    if kind == "phone":
        digits = re.sub(r"\D", "", text)
        if len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
        return digits or None
    return normalize_text(text) or None


def get_value(doc: Doc, field: str) -> Any:
    """A field, or a normalized fact for "fact:<key>"; None if missing or blank."""
    if field.startswith("fact:"):
        key = field[len("fact:") :]
        return normalize_value(key, doc.get("facts", {}).get(key))
    value = doc.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return value


def is_unreadable_fact(doc: Doc, field: str) -> bool:
    """True when the document states a fact that cannot be read as a value."""
    if not field.startswith("fact:"):
        return False
    key = field[len("fact:") :]
    return key in doc.get("facts", {}) and get_value(doc, field) is None


# ---------------------------------------------------------------------------
# Duplicates and fixes
# ---------------------------------------------------------------------------


def content_hash(doc: Doc) -> str:
    """SHA-256 of the normalized body: level 1, exact duplicates."""
    body = normalize_text(doc.get("body"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            swap = previous[j - 1] + (char_a != char_b)
            current.append(min(previous[j] + 1, current[j - 1] + 1, swap))
        previous = current
    return previous[-1]


def similarity(a: Optional[str], b: Optional[str]) -> float:
    """1 - edit distance / longer length, on normalized text: level 2, fuzzy."""
    a, b = normalize_text(a), normalize_text(b)
    longest = max(len(a), len(b))
    return round(1 - _levenshtein(a, b) / longest, 6) if longest else 1.0


def canonical_order(docs: List[Doc]) -> List[Doc]:
    """Most trustworthy first: source authority, then newest update, then ID."""
    ordered = sorted(docs, key=lambda d: d["id"])
    ordered.sort(
        key=lambda d: d["updated"] if parse_iso(d.get("updated")) else "",
        reverse=True,
    )
    ordered.sort(key=lambda d: AUTHORITY.get(str(d.get("source")), 0), reverse=True)
    return ordered


def normalize_date(value: Any) -> Any:
    """ "March 3, 2025" or M/D/YYYY to ISO 8601; anything else comes back as is."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    named = re.fullmatch(r"([A-Za-z]+) (\d{1,2}), (\d{4})", text)
    slashed = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if named and named.group(1).lower() in MONTHS:
        month = MONTHS.index(named.group(1).lower()) + 1
        day, year = int(named.group(2)), int(named.group(3))
    elif slashed:
        month, day, year = (int(part) for part in slashed.groups())
    else:
        return value
    iso = f"{year:04d}-{month:02d}-{day:02d}"
    return iso if parse_iso(iso) else value


def apply_fixes(doc: Doc) -> Doc:
    """A copy of the document with its dates normalized (the only auto-fix)."""
    fixed = dict(doc)
    for field in ("published", "updated", "expires"):
        if field in fixed:
            fixed[field] = normalize_date(fixed[field])
    return fixed


def check_required(doc: Doc, rule: Dict[str, Any]) -> List[Finding]:
    """The "required" rule kind: one finding per missing or blank field."""
    return [
        Finding(
            doc["id"],
            rule["id"],
            rule["dimension"],
            rule["severity"],
            field,
            f"required field '{field}' is missing or empty",
            rule.get("fixable", False),
        )
        for field in rule["fields"]
        if get_value(doc, field) is None
    ]


# ---------------------------------------------------------------------------
# Profiling, retrieval, and the golden-set smoke test
# ---------------------------------------------------------------------------


def profile(docs: List[Doc]) -> Dict[str, Any]:
    """Counts that tell you which rules are worth writing."""
    fields = "title source topic body published updated expires owner_email".split()
    keys = dict.fromkeys(key for doc in docs for key in doc["facts"])
    variants = {}
    for key in keys:
        raw = [doc["facts"][key] for doc in docs if key in doc["facts"]]
        variants[key] = (len(set(raw)), len({normalize_value(key, r) for r in raw}))
    return {
        "n": len(docs),
        "by_source": dict(Counter(doc["source"] for doc in docs)),
        "by_topic": dict(Counter(doc["topic"] for doc in docs)),
        "filled": {f: sum(get_value(d, f) is not None for d in docs) for f in fields},
        "non_iso_dates": {
            field: [
                d["id"]
                for d in docs
                if get_value(d, field) is not None and not parse_iso(d[field])
            ]
            for field in ("published", "updated")
        },
        "fact_variants": variants,
    }


def show_profile(docs: List[Doc]) -> None:
    """Print the profile."""
    info = profile(docs)
    print(f"documents: {info['n']}")
    for name in ("by_source", "by_topic", "filled"):
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in info[name].items()))
    for field, ids in info["non_iso_dates"].items():
        print(f"non-ISO {field} dates: {', '.join(ids) or 'none'}")
    print(f"{'fact':<20}{'spellings':>10}{'values':>8}")
    for key, (raw, normalized) in info["fact_variants"].items():
        print(f"{key:<20}{raw:>10}{normalized:>8}")


def tokenize(text: str) -> List[str]:
    """Lowercase words and numbers, minus stopwords."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def search(query: str, docs: List[Doc], k: int = 3) -> List[Tuple[str, float]]:
    """TF-IDF cosine over title plus body: the top k (doc_id, score) pairs."""
    counts = {
        d["id"]: Counter(tokenize(f"{d.get('title') or ''} {d.get('body') or ''}"))
        for d in docs
    }
    seen = Counter(word for words in counts.values() for word in words)
    idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in seen.items()}
    wanted = {w: c * idf[w] for w, c in Counter(tokenize(query)).items() if w in idf}
    wanted_norm = math.sqrt(sum(v * v for v in wanted.values()))
    ranked = []
    for doc_id, words in counts.items():
        vector = {w: c * idf[w] for w, c in words.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) * wanted_norm
        dot = sum(weight * vector.get(w, 0.0) for w, weight in wanted.items())
        score = round(dot / norm, 6) if norm else 0.0
        if score > 0:
            ranked.append((doc_id, score))
    ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return ranked[:k]


def smoke_test(docs: List[Doc]) -> List[Dict[str, Any]]:
    """For each golden question, does the top passage state the current value?"""
    by_id = {d["id"]: d for d in docs}
    rows = []
    for item in GOLDEN:
        top = search(item["question"], docs)
        value = get_value(by_id[top[0][0]], f"fact:{item['fact']}") if top else None
        rows.append(
            {
                "gid": item["gid"],
                "top_ids": [doc_id for doc_id, _ in top],
                "top1_value": value,
                "expected": item["expected"],
                "pass": value is not None and value == item["expected"],
            }
        )
    return rows


def show_smoke(docs: List[Doc]) -> None:
    """Print the smoke test: top passages, the top value, PASS or FAIL."""
    rows = smoke_test(docs)
    print(f"{'gid':<5}{'top 3 passages':<22}{'top-1 value':<22}result")
    for row in rows:
        ids = " ".join(row["top_ids"]) or "(nothing retrieved)"
        if len(ids) > 20:
            ids = " ".join(i.replace("KB-", "") for i in row["top_ids"])
            ids = f"KB {ids}"
        value = "-" if row["top1_value"] is None else str(row["top1_value"])
        verdict = "PASS" if row["pass"] else "FAIL"
        print(f"{row['gid']:<5}{ids:<22}{value:<22}{verdict}")
    print(f"smoke test: {sum(r['pass'] for r in rows)}/{len(rows)} pass")


# ---------------------------------------------------------------------------
# Asking a model
# ---------------------------------------------------------------------------


def check_answer(gid: str, text: Any) -> Dict[str, bool]:
    """Does the reply state the current value, and does it state the stale one?"""
    if gid not in LIVE_PATTERNS:
        raise ValueError(f"no answer patterns for {gid!r}")
    reply = text if isinstance(text, str) else ""
    return {
        f"has_{name}": bool(re.search(pattern, reply, re.IGNORECASE))
        for name, pattern in LIVE_PATTERNS[gid].items()
    }


def answer(llm: Any, gid: str, docs: List[Doc], k: int = 3) -> Dict[str, Any]:
    """Ask one golden question over the top-k passages (at most one model call)."""
    if gid not in LIVE_PATTERNS:
        raise ValueError(f"no answer patterns for {gid!r}")
    question = next(item["question"] for item in GOLDEN if item["gid"] == gid)
    by_id = {d["id"]: d for d in docs}
    context = [by_id[doc_id] for doc_id, _ in search(question, docs, k)]
    if context:
        passages = "\n".join(
            f"[{d['id']}] ({d['title']}) {normalize_space(d['body'])}" for d in context
        )
        prompt = ANSWER_PROMPT.format(passages=passages, question=question)
        reply = llm.generate(prompt)
    else:
        reply = "NOT FOUND"  # nothing to read, so don't let a model improvise
    return {
        "gid": gid,
        "context_ids": [d["id"] for d in context],
        "answer": reply,
        **check_answer(gid, reply),
    }


def normalize_space(text: str) -> str:
    """One passage per line: collapse newlines and double spaces."""
    return " ".join(text.split())


def show_answer(result: Dict[str, Any]) -> None:
    """Print one answer and what the checker saw in it."""
    print(f"passages sent: {', '.join(result['context_ids']) or 'none'}")
    print(f"answer: {result['answer']}")
    yes_no = {True: "yes", False: "no"}
    print(
        f"states the current value: {yes_no[result['has_current']]} · "
        f"states the stale value: {yes_no[result['has_stale']]}"
    )


# ---------------------------------------------------------------------------
# Scorecard and tables
# ---------------------------------------------------------------------------


def sla_status(value: Any, comparison: str, target: float) -> str:
    """PASS or FAIL. A value that is missing or not a finite number is a FAIL."""
    if comparison not in (">=", "<="):
        raise ValueError(f"unknown comparison {comparison!r}")
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "FAIL"
    met = value >= target if comparison == ">=" else value <= target
    return "PASS" if met else "FAIL"


def build_scorecard(docs: List[Doc], findings: List[Finding]) -> List[Dict[str, Any]]:
    """SLA rows {metric, value, target, status}. No documents means no passes."""
    total = len(docs)

    def share_with_error(dimension: str) -> int:
        return len(
            {
                f.doc_id
                for f in findings
                if f.dimension == dimension and f.severity == "ERROR"
            }
        )

    values: Dict[str, Optional[float]] = {metric: None for metric in SLA}
    if total:
        for dimension in ("completeness", "validity", "timeliness"):
            clean = total - share_with_error(dimension)
            values[f"{dimension}_pct"] = 100 * clean / total
        values["duplicate_rate_pct"] = 100 * share_with_error("uniqueness") / total
        values["open_conflicts"] = len(
            {
                f.field
                for f in findings
                if f.dimension == "consistency" and f.severity == "ERROR"
            }
        )
        rows = smoke_test(docs)
        if rows:
            values["smoke_accuracy_pct"] = (
                100 * sum(r["pass"] for r in rows) / len(rows)
            )
        topics = {d.get("topic") for d in docs}
        values["topic_coverage"] = sum(t in topics for t in REQUIRED_TOPICS)
    card = []
    for metric, (comparison, target) in SLA.items():
        value = values[metric]
        status = sla_status(value, comparison, target)  # judged before rounding
        if metric.endswith("_pct") and value is not None:
            value = round(value, 1)
        card.append(
            {
                "metric": metric,
                "value": value,
                "target": f"{comparison} {target}",
                "status": status,
            }
        )
    return card


def failing_metrics(card: List[Dict[str, Any]]) -> List[str]:
    """SLA metrics that do not pass, including any the scorecard left out."""
    passed = {
        row["metric"]
        for row in card
        if row["metric"] in SLA
        and sla_status(row["value"], *SLA[row["metric"]]) == "PASS"
    }
    return [metric for metric in SLA if metric not in passed]


def show_comparison(
    raw: List[Dict[str, Any]], gated: List[Dict[str, Any]], sizes: Tuple[int, int]
) -> None:
    """Print the raw and gated scorecards side by side."""

    def cell(row: Dict[str, Any]) -> str:
        value = "n/a" if row["value"] is None else row["value"]
        return f"{value} {row['status']}"

    heads = (f"raw (n={sizes[0]})", f"gated (n={sizes[1]})")
    print(f"{'metric':<22}{'target':<10}{heads[0]:<16}{heads[1]}")
    for before, after in zip(raw, gated):
        print(
            f"{before['metric']:<22}{before['target']:<10}"
            f"{cell(before):<16}{cell(after)}"
        )
    for name, card in (("raw", raw), ("gated", gated)):
        failing = failing_metrics(card)
        print(
            f"{name}: {len(failing)} of {len(SLA)} SLA rows FAIL"
            + (f" ({', '.join(failing)})" if failing else "")
        )


def show_decisions(result: Dict[str, Any]) -> None:
    """Print the gate's action for every document, with the reasons."""
    print(f"{'doc':<7}{'action':<16}findings")
    for doc_id in sorted(result["actions"]):
        found = [f for f in result["findings"] if f.doc_id == doc_id]
        none = "-"
        if result["actions"][doc_id] == "fixed":
            none = "auto-fixed: dates rewritten as ISO 8601"
        first, *rest = [
            f"{f.rule_id} {f.severity} {f.field}: {f.message}" for f in found
        ] or [none]
        print(f"{doc_id:<7}{result['actions'][doc_id]:<16}{first}")
        for line in rest:
            print(f"{'':<23}{line}")
    totals = Counter(result["actions"].values())
    print("totals: " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items())))
    print(f"indexed: {', '.join(d['id'] for d in result['indexed']) or 'nothing'}")


def show_suite() -> None:
    """Print the rule suite and the enforcement policy."""
    print(f"{'rule':<6}{'kind':<11}{'dimension':<14}{'severity':<10}parameters")
    for rule in SUITE:
        params = {
            k: v
            for k, v in rule.items()
            if k not in ("id", "kind", "dimension", "severity")
        }
        text = "; ".join(f"{k}={v}" for k, v in params.items())
        print(
            f"{rule['id']:<6}{rule['kind']:<11}{rule['dimension']:<14}"
            f"{rule['severity']:<10}{text}"
        )
    print("\npolicy for an ERROR in each dimension:")
    for dimension, action in POLICY.items():
        print(f"  {dimension:<14}{action}")


# ---------------------------------------------------------------------------
# The gate itself. `gate` is your module (starter or solution): these functions
# call its check_doc, cross_doc_findings, and decide_actions.
# ---------------------------------------------------------------------------


def run_gate_with(gate: Any, docs: List[Doc], now: date) -> Dict[str, Any]:
    """Check, auto-fix, check across documents, then decide what gets indexed."""
    current = {d["id"]: d for d in docs}
    if len(current) != len(docs):
        raise ValueError("document IDs must be unique")
    per_doc = {i: gate.check_doc(d, SUITE, now) for i, d in current.items()}
    first = gate.decide_actions(
        [f for found in per_doc.values() for f in found], list(current)
    )
    to_fix = [i for i, action in first.items() if action == "fix"]
    for i in to_fix:
        current[i] = apply_fixes(current[i])
        per_doc[i] = gate.check_doc(current[i], SUITE, now)
    # Fail fast: only documents with no ERROR take part in cross-document checks.
    clean = [
        current[i]
        for i, found in per_doc.items()
        if all(f.severity != "ERROR" for f in found)
    ]
    findings = [f for found in per_doc.values() for f in found]
    findings += gate.cross_doc_findings(clean)
    actions = gate.decide_actions(findings, list(current))
    for i, action in actions.items():
        if action == "fix":  # the auto-fix did not work, so the policy applies
            stuck = [replace(f, fixable=False) for f in findings if f.doc_id == i]
            actions[i] = gate.decide_actions(stuck, [i])[i]
        elif i in to_fix and action in ("accept", "accept_flagged"):
            actions[i] = "fixed"
    return {
        "actions": actions,
        "findings": findings,
        "docs": list(current.values()),
        "indexed": [
            current[i] for i in sorted(current) if actions[i] in INDEXED_ACTIONS
        ],
    }


def scorecard_with(gate: Any, docs: List[Doc], now: date) -> List[Dict[str, Any]]:
    """SLA rows for a set of documents, with every check run over all of them."""
    findings = [f for d in docs for f in gate.check_doc(d, SUITE, now)]
    return build_scorecard(docs, findings + gate.cross_doc_findings(docs))


def compare_with(gate: Any, now: date) -> Dict[str, List[Dict[str, Any]]]:
    """Print the raw and gated scorecards side by side."""
    gated = run_gate_with(gate, DOCS, now)["indexed"]
    cards = {
        "raw": scorecard_with(gate, DOCS, now),
        "gated": scorecard_with(gate, gated, now),
    }
    show_comparison(cards["raw"], cards["gated"], (len(DOCS), len(gated)))
    return cards


def walkthrough(gate: Any) -> None:
    """What `python3 starter.py` prints: We Do, then the gate once TODOs work."""
    import labkit  # pylint: disable=import-outside-toplevel

    print("We Do 1: why 5% is not small")
    print(f"  5% defective, top 10 read: {p_at_least_one(0.05, 10)}")
    print(f"  11 of 20 defective, top 3 read: {p_at_least_one(0.55, 3)}")
    print("\nWe Do 2: profile first")
    show_profile(DOCS)
    print("\nWe Do 3: smoke-test the raw index")
    show_smoke(DOCS)
    print("\nWe Do 4: ask a model, raw context")
    llm = labkit.connect(needs={"text"}, call_budget=15, required=False)
    if llm is None:
        print("SKIP: We Do 4 needs a model backend")
    else:
        show_answer(answer(llm, "G1", DOCS))
    print("\nWe Do 5: rules are data")
    show_suite()
    household = next(d for d in DOCS if d["id"] == "KB-12")
    print(f"\nKB-12: {check_required(household, SUITE[0])}\n")

    finished = True
    for name, probe in (
        ("TODO 1", lambda: gate.check_doc(DOCS[0], SUITE, NOW)),
        ("TODO 2", lambda: gate.cross_doc_findings(DOCS[:2])),
        ("TODO 3", lambda: gate.decide_actions([], [])),
    ):
        try:
            probe()
            print(f"{name}: done")
        except NotImplementedError:
            finished = False
            print(f"{name}: not finished")
    if finished:
        result = run_gate_with(gate, DOCS, NOW)
        print()
        show_decisions(result)
        print()
        compare_with(gate, NOW)
        print("\nSmoke test, gated index")
        show_smoke(result["indexed"])
        print("\nThe same question, gated context")
        if llm is None:
            print("SKIP: this step needs a model backend")
        else:
            show_answer(answer(llm, "G1", result["indexed"]))
    if llm is not None:
        labkit.report()
