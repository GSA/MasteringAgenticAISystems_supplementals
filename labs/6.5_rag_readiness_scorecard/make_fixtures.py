"""
Rebuild the two exported log files in fixtures/ (provided; you need not run it).

    python3 make_fixtures.py

SYNTHETIC DATA: every log line is invented for this lab. Nothing was recorded
from a real service or a real model. The answers come from rag_env.ANSWERS, the
retrieved sections and scores are what the provided retriever returns on the
live index, and the latencies and token counts are made up.
"""

from __future__ import annotations

import json

from rag_env import ABSTAIN, ANSWERS, HERE, QUESTIONS, is_abstain

# question_id -> "section score ..." as the retriever returned it
RETRIEVED = {
    "Q01": "GH-01 0.41",
    "Q02": "GH-02 0.38",
    "Q03": "GH-03 0.48",
    "Q04": "GH-04 0.44 GH-09 0.22",
    "Q05": "GH-05 0.67",
    "Q06": "GH-06 0.30",
    "Q07": "GH-07 0.41",
    "Q08": "GH-08 0.46",
    "Q09": "GH-09 0.63",
    "Q10": "GH-03 0.38 GH-02 0.24",
    "Q11": "GH-07 0.30 GH-06 0.27",
    "Q12": "",
    "Q13": "GH-04 0.52",
    "Q14": "GH-03 0.33",
    "Q15": "GH-02 0.30 GH-04 0.17",
    "Q16": "GH-05 0.47",
    "Q17": "GH-10 0.67",
}

# Two seeded generation faults: the model changed a figure.
ALTER = {"Q08": ("90 days", "60 days"), "Q09": ("10%", "5%")}

# One row per log line: question, kind, retrieve ms, generate ms.
# Kinds: g generated, a generated with the ALTER fault, h cache hit,
# x nothing retrieved, so the service abstained without a model call.
WEEKS = {
    "week1": (
        "W1",
        "Q01 g 160 820; Q02 g 150 760; Q03 g 170 910; Q04 g 190 1040; "
        "Q05 g 140 700; Q06 g 150 880; Q07 g 180 950; Q08 a 160 990; "
        "Q09 g 140 730; Q10 g 210 1380; Q11 g 230 1460; Q12 x 130; Q17 g 150 690; "
        "Q03 h; Q04 h; Q02 h; Q07 h; Q01 g 170 1720; Q09 g 150 800; Q05 h",
    ),
    "week5": (
        "W5",
        "Q13 g 180 940; Q14 g 170 900; Q15 g 200 1100; Q13 h; Q16 g 160 860; "
        "Q01 g 160 830; Q05 g 150 720; Q06 g 150 870; Q07 g 170 960; "
        "Q08 g 160 1010; Q09 a 140 760; Q11 g 240 1490; Q12 x 120; Q17 g 150 700; "
        "Q07 h; Q08 h; Q01 h; Q06 g 160 1650; Q17 h; Q05 h",
    ),
}


def retrieved_for(qid: str) -> list:
    """[[section, score], ...] from the table above."""
    parts = RETRIEVED[qid].split()
    return [[parts[i], float(parts[i + 1])] for i in range(0, len(parts), 2)]


def make_trace(line_id: str, row: str) -> dict:
    """One log line from a row such as "Q03 g 170 910"."""
    qid, kind, *times = row.split()
    retrieved = retrieved_for(qid)
    answer = ANSWERS[qid]
    stages: dict[str, int] = {"cache": 2}
    tokens_in = tokens_out = 0
    if kind == "h":
        stages = {"cache": 9}
    elif kind == "x":
        stages["retrieve"] = int(times[0])
        retrieved, answer = [], ABSTAIN
    else:
        stages["retrieve"], stages["generate"] = int(times[0]), int(times[1])
        tokens_in, tokens_out = 650 + 300 * len(retrieved), 120
        if kind == "a":
            answer = answer.replace(*ALTER[qid])
    return {
        "qid": line_id,
        "question_id": qid,
        "query": QUESTIONS[qid]["text"],
        "status": "ok",
        "cache_hit": kind == "h",
        "abstained": is_abstain(answer),
        "retrieved": retrieved,
        "answer": answer,
        "stages_ms": stages,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "source": "synthetic",
    }


def build(week: str) -> list[dict]:
    """Every log line of one week, in order."""
    prefix, rows = WEEKS[week]
    return [
        make_trace(f"{prefix}-{number:02d}", row.strip())
        for number, row in enumerate(rows.split(";"), 1)
    ]


def main() -> None:
    """Write both files."""
    folder = HERE / "fixtures"
    folder.mkdir(exist_ok=True)
    for week in WEEKS:
        lines = [json.dumps(trace) for trace in build(week)]
        path = folder / f"traces_{week}.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote fixtures/{path.name}: {len(lines)} lines")


if __name__ == "__main__":
    main()
