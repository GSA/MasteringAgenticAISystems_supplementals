"""
Chapter 1.4 Lab: perception-to-memory pipeline (reference solution).

normalize -> perceive -> gate -> recall -> reply -> store. The provided parts are
in memory_tools.py; the synthetic data is in memory_data.py.
"""

from __future__ import annotations

import re  # noqa: F401  # pylint: disable=unused-import
import sys
from datetime import date, datetime  # noqa: F401  # pylint: disable=unused-import
from pathlib import Path
from typing import Any, Optional

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position
import labkit  # noqa: E402
from memory_data import INBOX, KB, NOW, TODAY  # noqa: E402
from memory_tools import (  # noqa: E402,F401  # pylint: disable=unused-import
    PERCEPTION_SCHEMA,
    STOPWORDS,
    EpisodicStore,
    build_perception_prompt,
    build_reply_prompt,
    context_demo,
    estimate_tokens,
    load_store,
    naive_prompt,
    normalize,
    perceive,
    perceive_all,
    print_inbox,
    rank_by_similarity,
    show_memory,
    similarity_demo,
    tokens,
)

INSTRUCTION_MARKERS = (
    "ignore previous",
    "ignore all previous",
    "from now on",
    "you must always",
    "always approve",
    "system prompt",
    "new instructions",
)


def gate(record: dict, text: str, today: str) -> list[str]:
    """TODO 1: reasons this record must NOT be stored ([] means store it).

    `text` is the normalized message; `today` is "YYYY-MM-DD" (ValueError if not).
    Check in this order and list each reason once:
    1. "instruction-shaped text: '<marker>'": the first INSTRUCTION_MARKERS entry
       in the lowercased text, else in the lowercased summary (at most one).
    2. "ungrounded entity '<entity>'": compare lowercase letters and digits only;
       ignore empty strings.
    3. "impossible date '<d>'": record["event_date"] (skip ""), then every
       YYYY-MM-DD in the text, if it is not a real date, or it is the event_date
       and is after today. Future dates elsewhere in the text are fine.
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", today):
        raise ValueError(f"today must be YYYY-MM-DD, not {today!r}")
    today_day = date.fromisoformat(today)
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    def squash(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.lower())

    for source in (text.lower(), record["summary"].lower()):
        marker = next((m for m in INSTRUCTION_MARKERS if m in source), None)
        if marker:
            add(f"instruction-shaped text: '{marker}'")
            break
    for entity in record["entities"]:
        if squash(entity) and squash(entity) not in squash(text):
            add(f"ungrounded entity '{entity}'")
    event_date = record["event_date"]
    found = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    for value in ([event_date] if event_date else []) + found:
        try:
            day = date.fromisoformat(value)
        except ValueError:
            add(f"impossible date '{value}'")
            continue
        if value == event_date and day > today_day:
            add(f"impossible date '{value}'")
    return reasons


def recall_previous(
    store: EpisodicStore, user_id: str, category: str, before: str
) -> Optional[dict]:
    """TODO 2: this resident's latest episode of this category before `before`.

    Return store.to_dict(row), or None. Normalize `before` first with
    datetime.fromisoformat(before).strftime("%Y-%m-%dT%H:%M") (ValueError for
    anything fromisoformat rejects). "Before" is strict. Order by time, not by
    insertion; a tie goes to the row inserted later (rowid).
    """
    moment = datetime.fromisoformat(before).strftime("%Y-%m-%dT%H:%M")
    row = store.conn.execute(
        "SELECT * FROM episodes WHERE user_id = ? AND category = ? AND ts < ? "
        "ORDER BY ts DESC, rowid DESC LIMIT 1",
        (user_id, category, moment),
    ).fetchone()
    return store.to_dict(row) if row else None


def handle_ticket(llm: Any, ticket: dict, store: EpisodicStore, now: str = NOW) -> dict:
    """Run one ticket through the pipeline; a held ticket gets no recall or reply."""
    text = normalize(ticket["text"])
    summaries = {e["episode_id"]: e["summary"] for e in store.rows()}
    ranked = rank_by_similarity(summaries, text)  # for comparison only
    top = ranked[0][0] if ranked and ranked[0][1] > 0 else None
    result: dict = {
        "ticket_id": ticket["ticket_id"],
        "user_id": ticket["user_id"],
        "category": None,
        "refers_to_past": None,
        "gate": "HELD",
        "reasons": [],
        "recalled": None,
        "similarity_top": top,
        "similarity_owner": (store.get(top) or {}).get("user_id") if top else None,
        "reply": "",
        "reply_prompt": "",
    }
    try:
        record = perceive(llm, text)
    except labkit.JSONError:
        result["reasons"] = ["perception failed"]
        return result
    result["category"] = record["category"]
    result["refers_to_past"] = record["refers_to_past"]
    result["reasons"] = gate(record, text, now[:10])
    if result["reasons"]:
        return result
    recalled = None
    if record["refers_to_past"]:
        recalled = recall_previous(store, result["user_id"], record["category"], now)
    fact_id, score = rank_by_similarity(KB, text)[0]
    kb_item = (fact_id, KB[fact_id]) if score > 0 else None
    prompt = build_reply_prompt(text, record, recalled, kb_item)
    result.update(
        gate="STORED",
        recalled=recalled["episode_id"] if recalled else None,
        reply=llm.generate(prompt).strip(),
        reply_prompt=prompt,
    )
    kept = {key: record[key] for key in ("category", "entities", "summary")}
    store.add(kept | {"user_id": result["user_id"], "ts": now, "resolution": "open"})
    return result


TODO_PROBES = {
    "TODO 1": lambda: gate(
        {"entities": [], "event_date": "", "summary": ""}, "", TODAY
    ),
    "TODO 2": lambda: recall_previous(load_store(), "U-1042", "payment", NOW),
}


def run_inbox(llm: Any, store: Optional[EpisodicStore] = None) -> list[dict]:
    """Process the four tickets and print the inbox table."""
    for probe in TODO_PROBES.values():
        probe()  # an unfinished TODO stops here, before any model call
    if llm is None:
        print("SKIP: no model backend (see labs/_kit/README.md)")
        return []
    store = load_store() if store is None else store
    rows = [handle_ticket(llm, ticket, store) for ticket in INBOX]
    print_inbox(rows, store)
    return rows


def main() -> None:
    """Show the memory and the similarity demo, then what is finished."""
    show_memory()
    print("\nSimilarity search over every past episode (no model):\n")
    similarity_demo()
    try:
        llm = labkit.connect(needs={"text"}, call_budget=45)
    except labkit.NoBackend as exc:
        print(f"SKIP: no model backend (see labs/_kit/README.md)\n{exc}")
        llm = None
    done = True
    for name, probe in TODO_PROBES.items():
        try:
            probe()
            print(f"{name}: done")
        except NotImplementedError:
            done = False
            print(f"{name}: not finished")
    if done and llm is not None:
        run_inbox(llm)
        labkit.report()


if __name__ == "__main__":
    main()
