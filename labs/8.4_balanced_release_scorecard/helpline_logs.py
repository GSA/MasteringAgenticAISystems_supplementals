"""Synthetic conversation logs for Lab 8.4 (provided; you do not need to edit it).

AnswerDesk is a made-up virtual assistant. The 3,000 records are built from the
count tables below with no randomness, so every run and every Python version
gives the same logs. v1 reproduces the chapter's baseline and v2 its "after two
weeks" state; v3 is an invented build that was piloted during a busy season.
"""

from __future__ import annotations

import csv

SEGMENTS = ["lookup", "service", "multistep"]
VERSIONS = ["v1", "v2", "v3"]
PERIODS = {
    "v1": "Oct weeks 1-2",
    "v2": "Oct weeks 3-4",
    "v3": "Nov weeks 1-2 (renewal season)",
}
FIELDS = [
    "id",
    "version",
    "segment",
    "status",
    "escalated",
    "csat",
    "nps",
    "ces",
    "handle_s",
    "tokens",
]

# TABLE[version][segment] =
#     (conversations, success, partial, failed, escalated, handle seconds, tokens)
TABLE = {
    "v1": {
        "lookup": (700, 679, 14, 7, 35, 150, 1400),
        "service": (250, 225, 15, 10, 50, 300, 2600),
        "multistep": (50, 16, 21, 13, 35, 540, 4800),
    },
    "v2": {
        "lookup": (700, 693, 5, 2, 60, 90, 900),
        "service": (250, 243, 5, 2, 75, 150, 1500),
        "multistep": (50, 44, 5, 1, 45, 200, 2000),
    },
    "v3": {
        "lookup": (400, 392, 6, 2, 16, 150, 1400),
        "service": (300, 276, 16, 8, 39, 300, 2600),
        "multistep": (300, 114, 116, 70, 75, 540, 4800),
    },
}

# Survey answers per version, as {score: number of people who gave it}.
CSAT_DIST = {
    "v1": {1: 10, 2: 40, 3: 100, 4: 250, 5: 600},
    "v2": {1: 60, 2: 100, 3: 160, 4: 330, 5: 350},
    "v3": {1: 12, 2: 44, 3: 104, 4: 300, 5: 540},
}
NPS_DIST = {
    "v1": dict(enumerate([2, 3, 5, 10, 20, 40, 70, 180, 220, 200, 250])),
    "v2": dict(enumerate([5, 10, 15, 20, 40, 60, 100, 200, 250, 180, 120])),
    "v3": dict(enumerate([2, 2, 5, 10, 18, 38, 65, 190, 230, 200, 240])),
}
CES_DIST = {
    "v1": {1: 200, 2: 250, 3: 250, 4: 200, 5: 60, 6: 30, 7: 10},
    "v2": {1: 50, 2: 80, 3: 120, 4: 220, 5: 230, 6: 200, 7: 100},
    "v3": {1: 200, 2: 200, 3: 250, 4: 250, 5: 60, 6: 30, 7: 10},
}


def _scores(dist: dict[int, int], reverse: bool = False) -> list[int]:
    return [
        score for score in sorted(dist, reverse=reverse) for _ in range(dist[score])
    ]


def _experience(record: dict) -> tuple[int, str]:
    """Sort key: the worst experiences come first."""
    if record["status"] == "failed":
        rank = 0
    elif record["status"] == "partial":
        rank = 1
    else:
        rank = 2 if record["escalated"] else 3
    return rank, record["id"]


def _segment_logs(version: str, segment: str, start: int) -> list[dict]:
    """One version-and-segment cell of TABLE, numbered from start."""
    _, success, partial, failed, escalations, handle_s, tokens = TABLE[version][segment]
    statuses = ["success"] * success + ["partial"] * partial + ["failed"] * failed
    cell = [
        {
            "id": f"{version}-{number:04d}",
            "version": version,
            "segment": segment,
            "status": status,
            "escalated": False,
            "csat": None,
            "nps": None,
            "ces": None,
            "handle_s": handle_s,
            "tokens": tokens,
        }
        for number, status in enumerate(statuses, start=start)
    ]
    # Failed conversations escalate first, then partial ones, then successes.
    order = sorted(
        cell, key=lambda r: ("failed", "partial", "success").index(r["status"])
    )
    for record in order[:escalations]:
        record["escalated"] = True
    return cell


def _version_logs(version: str) -> list[dict]:
    records: list[dict] = []
    for segment in SEGMENTS:
        records.extend(_segment_logs(version, segment, len(records) + 1))

    answers = zip(
        sorted(records, key=_experience),
        _scores(CSAT_DIST[version]),
        _scores(NPS_DIST[version]),
        _scores(CES_DIST[version], reverse=True),  # on CES, high is bad
    )
    for record, csat, nps, ces in answers:
        record.update(csat=csat, nps=nps, ces=ces)
    return records


def generate_logs() -> list[dict]:
    """All 3,000 records, in id order."""
    return [record for version in VERSIONS for record in _version_logs(version)]


def by_version(records: list[dict], version: str) -> list[dict]:
    """The records of one release."""
    return [record for record in records if record["version"] == version]


def write_csv(path: str = "helpline_logs.csv") -> str:
    """Save the logs as a spreadsheet file and return its path."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(generate_logs())
    return path
