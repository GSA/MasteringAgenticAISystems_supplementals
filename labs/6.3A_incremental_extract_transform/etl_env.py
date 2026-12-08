"""
Chapter 6.3A Lab: the provided half of the ClaimHelp pipeline (read, don't edit).

It holds one extraction connector per source type, the format-aware preparation
step, metadata normalization, the chapter-style baseline you will measure
against, the state file, and the printing and plumbing helpers.

Standard library only. The "database export" (faq.csv), the "REST API"
(api/page_*.json) and the "PDF export" (pdf_text/) are committed files under
data/, so every run is offline and gives the same result.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Optional, Union

HERE = Path(__file__).resolve().parent
SNAPSHOT_1 = "data/snapshot_1"

# Which copy wins when two duplicates carry the same date (lower wins).
SOURCE_PRIORITY = {"memo": 0, "api": 1, "web": 2, "faq": 3, "pdf": 4}
MIN_WORDS = 20
MAX_WORDS = 5000

# The three nightly runs of the demo: (snapshot folder, run time).
RUNS = (
    ("data/snapshot_1", "2026-03-31T06:00:00Z"),
    ("data/snapshot_2", "2026-04-02T06:00:00Z"),
    ("data/snapshot_2", "2026-04-02T07:00:00Z"),
)
# The answer key for night 2: what the authors of snapshot_2 actually did.
SNAPSHOT_2_EDITS = {
    "api:A-104": "new article",
    "web:weekly-certification": "deadline edited",
    "web:appeals": "republished; only boilerplate changed",
    "web:direct-deposit": "republished; only boilerplate changed",
    "web:identity-check": "republished; only boilerplate changed",
    "faq:F-03": "edited without a date change",
    "faq:F-01": "row removed",
}
REAL_CHANGES = {"api:A-104", "web:weekly-certification", "faq:F-03", "faq:F-01"}

METADATA_FIELDS = ("title", "effective_date", "issuing_office")
METADATA_PROMPT = (
    "Extract metadata from this policy memo. Return JSON with title, "
    "effective_date as YYYY-MM-DD or null, and issuing_office or null.\n"
    "Memo:\n<<<\n{text}\n>>>"
)
METADATA_SCHEMA = {
    "type": "object",
    "required": list(METADATA_FIELDS),
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "effective_date": {"type": ["string", "null"]},
        "issuing_office": {"type": ["string", "null"]},
    },
}


class PipelineCrash(RuntimeError):
    """A simulated crash after the outputs are written, before state commits."""


def _resolve(root: Union[str, Path]) -> Path:
    """A relative data folder means "relative to this lab folder"."""
    path = Path(root)
    return path if path.is_absolute() else HERE / path


# ---------------------------------------------------------------------------
# Extract: one connector per source type
# ---------------------------------------------------------------------------


def _document(source: str, name: str, fmt: str, raw: str, fields: dict) -> dict:
    return {
        "doc_key": f"{source}:{name}",
        "source": source,
        "fmt": fmt,
        "raw": raw,
        "fields": fields,
    }


def _read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _web_document(path: Path) -> dict:
    raw = _read_text(path)
    title = re.search(r"<title>(.*?)</title>", raw, re.S)
    modified = re.search(r'<meta name="last-modified" content="([^"]*)"', raw)
    fields = {
        "title": unescape(title.group(1)) if title else None,
        "last_modified": modified.group(1) if modified else None,
    }
    return _document("web", path.stem, "html", raw, fields)


def _memo_document(path: Path) -> dict:
    raw = _read_text(path)
    fields, body = {}, raw
    if raw.startswith("---\n"):
        head, body = raw[4:].split("\n---\n", 1)
        for line in head.split("\n"):
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return _document("memo", path.stem, "markdown", body, fields)


def _pdf_document(path: Path) -> dict:
    return _document("pdf", path.stem, "pdf_text", _read_text(path), {})


def _file_documents(base: Path) -> tuple[list[dict], list[dict]]:
    """File sources: one bad file is logged and skipped, never fatal."""
    connectors: tuple[tuple[str, str, Callable[[Path], dict]], ...] = (
        ("web", "*.html", _web_document),
        ("memos", "*.md", _memo_document),
        ("pdf_text", "*.txt", _pdf_document),
    )
    docs, errors = [], []
    for folder, pattern, load in connectors:
        if not (base / folder).is_dir():
            # A missing folder must stop the run: otherwise every document in
            # it would look deleted to the change plan.
            raise FileNotFoundError(f"source folder not found: {base / folder}")
        for path in sorted((base / folder).glob(pattern)):
            try:
                docs.append(load(path))
            except (OSError, ValueError) as exc:
                reason = getattr(exc, "reason", exc)
                errors.append(
                    {
                        "path": f"{folder}/{path.name}",
                        "error": f"{type(exc).__name__}: {reason}",
                    }
                )
    return docs, errors


def _faq_documents(base: Path) -> list[dict]:
    with open(base / "faq.csv", encoding="utf-8", newline="") as handle:
        return [
            _document(
                "faq",
                row["id"],
                "text",
                row["answer"],
                {
                    "title": row["question"],
                    "category": row["category"],
                    "last_modified": row["last_modified"],
                },
            )
            for row in csv.DictReader(handle)
        ]


def _api_documents(base: Path) -> list[dict]:
    """Follow next_cursor until it is null. A failed page stops the whole run."""
    docs: list[dict] = []
    cursor: Optional[str] = "1"
    visited: set[str] = set()
    while cursor is not None:
        if cursor in visited:
            raise ValueError(f"API pagination loops at cursor {cursor!r}")
        visited.add(cursor)
        page = json.loads(_read_text(base / "api" / f"page_{cursor}.json"))
        for item in page["articles"]:
            fields = {k: item[k] for k in ("title", "category", "tags", "updated_at")}
            docs.append(_document("api", item["id"], "html", item["body_html"], fields))
        cursor = page["next_cursor"]
    return docs


def extract_all(root: Union[str, Path]) -> tuple[list[dict], list[dict]]:
    """Every document under `root`, sorted by doc_key, plus per-file errors."""
    base = _resolve(root)
    docs, errors = _file_documents(base)
    docs += _faq_documents(base) + _api_documents(base)
    return sorted(docs, key=lambda d: d["doc_key"]), errors


def doc(key: str, root: Union[str, Path] = SNAPSHOT_1) -> dict:
    """One extracted document, for looking around."""
    for item in extract_all(root)[0]:
        if item["doc_key"] == key:
            return item
    raise KeyError(f"no document {key!r} under {root}")


# ---------------------------------------------------------------------------
# Prepare: parse by format first, then clean generically (your TODO 1)
# ---------------------------------------------------------------------------

SKIP_TAGS = frozenset({"head", "script", "style", "nav", "footer"})
BLOCK_TAGS = frozenset(
    "p div h1 h2 h3 h4 h5 h6 li br tr ul ol main section article table body".split()
)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in SKIP_TAGS:
            self.skipping += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS:
            self.skipping = max(0, self.skipping - 1)
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    """Page text without head, script, style, nav or footer; blocks end lines."""
    parser = _TextExtractor()
    parser.feed(raw)
    parser.close()
    return "".join(parser.parts)


def pdf_to_text(raw: str) -> str:
    """Drop running headers (repeated on 2+ pages) and "Page n of m" lines."""
    pages = [page.split("\n") for page in raw.split("\f")]
    on_pages = Counter(
        line for page in pages for line in {x.strip() for x in page if x.strip()}
    )
    out: list[str] = []
    for page in pages:
        kept = []
        for line in page:
            bare = line.strip()
            if bare and (on_pages[bare] >= 2 or re.fullmatch(r"Page \d+ of \d+", bare)):
                continue
            kept.append(line)
        while kept and not kept[-1].strip():
            kept.pop()
        out.extend(kept)
    return "\n".join(out)


def prepare(document: dict) -> str:
    """Turn one raw document into text, according to its format."""
    if document["fmt"] == "html":
        return html_to_text(document["raw"])
    if document["fmt"] == "pdf_text":
        return pdf_to_text(document["raw"])
    if document["fmt"] == "markdown":
        return re.sub(r"(?m)^#{1,6}\s+", "", document["raw"])
    return document["raw"]


# ---------------------------------------------------------------------------
# Metadata, validation and hashing
# ---------------------------------------------------------------------------


def parse_date(value: Any) -> Optional[str]:
    """ISO 8601 UTC ("2026-02-10T20:30:00Z"), or None. Never guesses "now"."""
    if not isinstance(value, str) or not value.strip():
        return None
    readers: tuple[Callable[[str], datetime], ...] = (
        lambda v: datetime.fromisoformat(v.replace("Z", "+00:00")),
        lambda v: datetime.strptime(v, "%m/%d/%Y"),
        lambda v: datetime.strptime(v, "%B %d, %Y"),
        parsedate_to_datetime,
    )
    for read in readers:
        try:
            moment = read(value.strip())
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def epoch(iso: str) -> float:
    """Seconds since 1970 for a date written by parse_date()."""
    moment = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ")
    return moment.replace(tzinfo=timezone.utc).timestamp()


def rule_metadata(text: str) -> dict:
    """Title, effective date and issuing office of a memo, by fixed rules."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    effective = re.search(r"Effective date:\s*([A-Z][a-z]+ \d{1,2}, \d{4})", text)
    office = re.search(r"Issued by:\s*(.+)", text)
    iso = parse_date(effective.group(1)) if effective else None
    return {
        "title": lines[0] if lines else None,
        "effective_date": iso[:10] if iso else None,
        "issuing_office": office.group(1).strip() if office else None,
    }


def normalize_metadata(document: dict, text: str) -> dict:
    """One metadata shape for every source. A missing date stays None."""
    fields, source = document["fields"], document["source"]
    tags: list[str] = []
    category = fields.get("category")
    title = fields.get("title")
    if source == "web":
        title = (title or "").split(" | ")[0].strip()
        written, category = fields.get("last_modified"), "help"
    elif source == "memo":
        written = fields.get("updated")
        tags = [t.strip() for t in fields.get("tags", "").split(",") if t.strip()]
    elif source == "faq":
        written = fields.get("last_modified")
    elif source == "api":
        written = fields.get("updated_at")
        tags = list(fields.get("tags") or [])
    elif source == "pdf":
        found = rule_metadata(text)
        title, written, category = found["title"], found["effective_date"], "policy"
    else:
        raise ValueError(f"unknown source {source!r}")
    return {
        "title": title or None,
        "updated_at": parse_date(written),
        "category": category or "general",
        "tags": tags,
    }


def content_hash(text: str) -> str:
    """SHA-256 of the text with whitespace and letter case normalized."""
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def check_record(record: dict) -> list[str]:
    """Why a record may not enter the knowledge base (empty list: it may)."""
    reasons = []
    if not record.get("title"):
        reasons.append("missing_title")
    if not record.get("updated_at"):
        reasons.append("bad_date")
    if record["n_words"] < MIN_WORDS:
        reasons.append("too_short")
    if record["n_words"] > MAX_WORDS:
        reasons.append("too_long")
    return reasons


def checked_metadata(found: dict) -> dict:
    """The boundary check for model-extracted metadata (schema already passed)."""
    value = found["effective_date"]
    if value is not None:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError(f"effective_date is not YYYY-MM-DD: {value!r}")
        date.fromisoformat(value)  # ValueError for a date like 2026-02-30
    return found


# ---------------------------------------------------------------------------
# Near-duplicate helpers (your TODO 3 uses these)
# ---------------------------------------------------------------------------


def shingles(text: str, k: int = 5) -> set[str]:
    """The set of k-word runs. Reads a-z and 0-9 only: English-style text."""
    words = re.findall(r"[a-z0-9]+", text.casefold())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """True Jaccard similarity of two sets."""
    return len(a & b) / len(a | b) if a or b else 1.0


def estimate_similarity(sig_a: list[int], sig_b: list[int]) -> float:
    """Share of positions where two MinHash signatures agree."""
    if not sig_a or len(sig_a) != len(sig_b):
        raise ValueError("signatures must have the same, non-zero length")
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


# ---------------------------------------------------------------------------
# The chapter-style baseline (code examples 06 and 08), for comparison
# ---------------------------------------------------------------------------

CHAPTER_PHRASES = (
    "This page was automatically generated",
    "Copyright © All rights reserved",
    "Terms and Conditions apply",
)
CHROME_MARKERS = ("var tracker", "font-family", "Home | Claims | Help")


def chapter_clean(text: str) -> str:
    """The chapter's clean_text: strip tags, collapse all whitespace."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return "".join(c for c in text if c.isprintable() or c.isspace()).strip()


def chapter_valid(text: str) -> bool:
    """The chapter's validate_quality: bounds, 10 words, banned phrases."""
    if not 50 <= len(text) <= 100_000 or len(text.split()) < 10:
        return False
    return not any(p.lower() in text.lower() for p in CHAPTER_PHRASES)


def text_defects(texts: list[str]) -> dict:
    """What a reader of the knowledge base would notice in these texts."""
    return {
        "chrome": sum(any(m in t for m in CHROME_MARKERS) for t in texts),
        "glued": [
            word
            for t in texts
            for word in t.split()
            if re.search(r"[a-z]\.[A-Z]", word)
        ],
        "work_search": sum(
            "work search contacts" in " ".join(t.split()) for t in texts
        ),
    }


def baseline_report(root: Union[str, Path] = SNAPSHOT_1, quiet: bool = False) -> dict:
    """Run the chapter-style transform and say what got through."""
    docs, errors = extract_all(root)
    seen: set[str] = set()
    records: dict[str, str] = {}
    rejected, duplicates = [], []
    for item in docs:
        text = chapter_clean(item["raw"])
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not chapter_valid(text):
            rejected.append(item["doc_key"])
        elif digest in seen:
            duplicates.append(item["doc_key"])
        else:
            seen.add(digest)
            records[item["doc_key"]] = text
    result = {
        "documents": len(docs),
        "errors": len(errors),
        "records": records,
        "rejected": rejected,
        "duplicates": duplicates,
        **text_defects(list(records.values())),
    }
    if not quiet:
        print(f"documents in: {len(docs)} (extract errors: {len(errors)})")
        print(f"records out: {len(records)}")
        print(f"rejected: {len(rejected)} ({', '.join(rejected) or 'none'})")
        print(f"duplicates removed: {len(duplicates)}")
        print(f"records with page chrome: {result['chrome']}")
        print(f"glued words: {', '.join(result['glued']) or 'none'}")
        print(f"records stating a work search rule: {result['work_search']}")
    return result


# ---------------------------------------------------------------------------
# State file: written last, replaced in one step
# ---------------------------------------------------------------------------


def load_state(path: Union[str, Path]) -> dict:
    """The committed state, or an empty one on the very first run."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"version": 1, "committed_at": None, "docs": {}}
    state = json.loads(raw)  # a damaged file raises: never silently start over
    if state.get("version") != 1 or not isinstance(state.get("docs"), dict):
        raise ValueError(f"unrecognized state file: {path}")
    return state


def write_atomic(path: Union[str, Path], text: str) -> None:
    """Write to a temporary file, then rename it over the target."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, target)


def commit_state(path: Union[str, Path], state: dict, now: str) -> None:
    """Save `state`, stamped with the run time `now`. Call this last."""
    body = json.dumps({**state, "committed_at": now}, indent=2, sort_keys=True)
    write_atomic(path, body + "\n")


# ---------------------------------------------------------------------------
# Timestamp rule (for comparison) and printed tables
# ---------------------------------------------------------------------------


def timestamp_changes(records: list[dict], watermark: str) -> list[str]:
    """What an "updated_at is newer than the last run" job would re-send."""
    return sorted(r["doc_key"] for r in records if r["updated_at"] > watermark)


def change_detection_rows(
    records: list[dict], changes: dict, watermark: str
) -> list[dict]:
    """Night 2: the timestamp rule and the hash plan, side by side."""
    flagged = set(timestamp_changes(records, watermark))
    verdict = {
        key: status
        for status in ("added", "changed", "unchanged", "deleted")
        for key in changes[status]
    }
    listed = flagged | {k for k, status in verdict.items() if status != "unchanged"}
    order = ("added", "changed", "unchanged", "deleted")
    return [
        {
            "doc_key": key,
            "timestamp_rule": "flagged" if key in flagged else "not flagged",
            "content_hash": verdict[key],
            "what_happened": SNAPSHOT_2_EDITS.get(key, "not in the answer key"),
        }
        for key in sorted(
            listed, key=lambda k: (k not in flagged, order.index(verdict[k]), k)
        )
    ]


def detection_totals(rows: list[dict]) -> dict:
    """Score each rule against the answer key."""
    picks = {
        "timestamp": {r["doc_key"] for r in rows if r["timestamp_rule"] == "flagged"},
        "hash": {r["doc_key"] for r in rows if r["content_hash"] != "unchanged"},
    }
    return {
        name: {
            "flagged": len(keys),
            "right": len(keys & REAL_CHANGES),
            "false_alarms": len(keys - REAL_CHANGES),
            "missed": len(REAL_CHANGES - keys),
        }
        for name, keys in picks.items()
    }


def format_table(rows: list[dict]) -> str:
    """A Markdown table with one column per key of the first row."""
    if not rows:
        return "(no rows)"
    headers = list(rows[0])
    cells = [[str(row[h]).replace("|", "/") for h in headers] for row in rows]
    widths = [
        max(len(h), *(len(line[i]) for line in cells)) for i, h in enumerate(headers)
    ]

    def line(values: list[str]) -> str:
        return "| " + " | ".join(v.ljust(w) for v, w in zip(values, widths)) + " |"

    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), rule, *(line(c) for c in cells)])


def show_sources(root: Union[str, Path] = SNAPSHOT_1) -> None:
    """We Do 1: one row per source, and what could not be read."""
    docs, errors = extract_all(root)
    pages = len(list((_resolve(root) / "api").glob("page_*.json")))
    counts = Counter(d["source"] for d in docs)
    connectors = {
        "web": "HTML files",
        "memo": "Markdown with front matter",
        "faq": "spreadsheet CSV export",
        "api": f"paginated JSON API ({pages} pages)",
        "pdf": "text exported from PDF",
    }
    rows = [
        {"source": s, "documents": counts[s], "connector": c}
        for s, c in connectors.items()
    ]
    print(format_table(rows))
    print(f"total documents: {len(docs)}")
    for error in errors:
        print(f"logged and skipped: {error['path']}: {error['error']}")


def show_metadata(root: Union[str, Path] = SNAPSHOT_1) -> None:
    """We Do 4: each source's own date beside the normalized one."""
    own_field = {
        "web": "last_modified",
        "memo": "updated",
        "faq": "last_modified",
        "api": "updated_at",
    }
    rows = []
    for item in extract_all(root)[0]:
        text = prepare(item)
        if item["source"] == "pdf":
            found = re.search(r"Effective date:\s*(.+)", text)
            written = found.group(1) if found else None
        else:
            written = item["fields"].get(own_field[item["source"]])
        meta = normalize_metadata(item, text)
        rows.append(
            {
                "doc_key": item["doc_key"],
                "date in the source": written,
                "updated_at (UTC)": meta["updated_at"],
                "tags": ", ".join(meta["tags"]) or "-",
            }
        )
    print(format_table(rows))


# ---------------------------------------------------------------------------
# Plumbing for starter.py and solution.py. Your functions are passed in.
# ---------------------------------------------------------------------------


def build_records(
    docs: list[dict], cleaned: dict[str, str], stripped: dict[str, str]
) -> tuple[list[dict], list[dict]]:
    """One record per document. Metadata is read before boilerplate removal."""
    valid, rejected = [], []
    for item in docs:
        key = item["doc_key"]
        text = stripped[key]
        record = {
            "doc_key": key,
            "source": item["source"],
            **normalize_metadata(item, cleaned[key]),
            "text": text,
            "n_words": len(text.split()),
            "content_hash": content_hash(text),
        }
        reasons = check_record(record)
        if reasons:
            rejected.append({"doc_key": key, "reasons": reasons})
        else:
            valid.append(record)
    return valid, rejected


def transform_stats(result: dict) -> dict:
    """The counts a nightly job should log."""
    kinds = Counter(d["kind"] for d in result["dropped"])
    return {
        "extracted": len(result["docs"]),
        "extract_errors": len(result["errors"]),
        "boilerplate_lines": sum(len(v) for v in result["boilerplate"].values()),
        "rejected": len(result["rejected"]),
        "exact_duplicates": kinds["exact"],
        "near_duplicates": kinds["near"],
        "kept": len(result["kept"]),
    }


def write_outputs(
    out_dir: Union[str, Path], records: list[dict], changes: dict
) -> None:
    """The hand-off to a loader: records.jsonl (all kept) and changes.json."""
    lines = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"
        for r in sorted(records, key=lambda r: r["doc_key"])
    )
    write_atomic(Path(out_dir) / "records.jsonl", lines)
    plan = json.dumps(changes, indent=2, sort_keys=True)
    write_atomic(Path(out_dir) / "changes.json", plan + "\n")


def show_runs(
    run_pipeline: Callable[..., dict], workdir: Optional[str] = None
) -> tuple[list[dict], list[dict]]:
    """Run the three nights in an empty folder (temporary unless you pass one)."""
    base = Path(workdir or tempfile.mkdtemp())
    runs: list[dict] = []
    outputs: list[bytes] = []
    detection: list[dict] = []
    try:
        for number, (root, now) in enumerate(RUNS, 1):
            watermark = load_state(base / "state.json")["committed_at"]
            result = run_pipeline(root, base / "state.json", base / "out", now)
            stats, changes = result["stats"], result["changes"]
            outputs.append((base / "out" / "records.jsonl").read_bytes())
            if number == 2:
                records = _read_records(outputs[-1])
                detection = change_detection_rows(records, changes, watermark)
            runs.append(
                {
                    "run": number,
                    "snapshot": Path(root).name,
                    "extracted": stats["extracted"],
                    "errors": stats["extract_errors"],
                    "rejected": stats["rejected"],
                    "exact dup": stats["exact_duplicates"],
                    "near dup": stats["near_duplicates"],
                    "kept": stats["kept"],
                    **{name: len(keys) for name, keys in changes.items()},
                }
            )
    finally:
        if workdir is None:
            shutil.rmtree(base)
    _print_runs(runs, outputs, detection)
    return runs, detection


def _read_records(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def _print_runs(runs: list[dict], outputs: list[bytes], detection: list[dict]) -> None:
    same = "yes" if outputs[1] == outputs[2] else "NO"
    print("Three nightly runs\n" + format_table(runs))
    print(f"records.jsonl after run 3 is byte-identical to run 2: {same}")
    print("\nNight 2: what changed?\n" + format_table(detection))
    for name, score in detection_totals(detection).items():
        print(f"{name} rule: " + ", ".join(f"{k} {v}" for k, v in score.items()))


def show_comparison(root: Union[str, Path], mine: dict) -> list[dict]:
    """The chapter-style baseline beside a transform() result for `root`."""
    base = baseline_report(root, quiet=True)
    stats = mine["stats"]
    ours = text_defects([r["text"] for r in mine["kept"]])
    table = {
        "documents in": (base["documents"], stats["extracted"]),
        "extract errors logged and skipped": (base["errors"], stats["extract_errors"]),
        "rejected": (len(base["rejected"]), stats["rejected"]),
        "exact duplicates removed": (
            len(base["duplicates"]),
            stats["exact_duplicates"],
        ),
        "near duplicates removed": (0, stats["near_duplicates"]),
        "records out": (len(base["records"]), stats["kept"]),
        "records with page chrome": (base["chrome"], ours["chrome"]),
        "glued words": (len(base["glued"]), len(ours["glued"])),
        'records with "work search contacts"': (
            base["work_search"],
            ours["work_search"],
        ),
    }
    rows = [
        {"check": check, "chapter-style baseline": a, "your stage": b}
        for check, (a, b) in table.items()
    ]
    print(format_table(rows))
    return rows


def show_agreement(
    llm: Any,
    ask: Callable[[Any, str], dict],
    clean: Callable[[str], str],
) -> list[dict]:
    """Model metadata (`ask`) beside rule metadata, memos and PDF."""
    texts = {
        d["doc_key"]: clean(prepare(d))
        for d in extract_all(SNAPSHOT_1)[0]
        if d["source"] in ("memo", "pdf")
    }
    rows = []
    for key, text in texts.items():
        rules, found, failure = rule_metadata(text), {}, ""
        try:
            found = ask(llm, text)
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
            failure = f"{type(exc).__name__}: {str(exc)[:60]}"  # shown, not hidden
        for field in METADATA_FIELDS:
            value = found.get(field)
            same = value is not None and " ".join(value.split()) == rules[field]
            rows.append(
                {
                    "doc_key": key,
                    "field": field,
                    "rules": rules[field],
                    "model": failure or value,
                    "result": "ERROR" if failure else "MATCH" if same else "DIFF",
                }
            )
    print(format_table(rows))
    return rows


def show_we_do(todo_checks: tuple[Callable[[], Any], ...]) -> list[int]:
    """The offline We Do output, then which TODOs still raise."""
    print("== We Do 1: five source types ==")
    show_sources()
    print("\n== We Do 2: the chapter-style transform ==")
    baseline_report()
    print("\n== We Do 3: prepared by format, not yet cleaned ==")
    print("--- web:appeals ---")
    print(prepare(doc("web:appeals")).strip())
    print("--- pdf:work-search-memo (start) ---")
    print(prepare(doc("pdf:work-search-memo"))[:300])
    print("\n== We Do 4: metadata ==")
    show_metadata()
    print()
    missing = []
    for number, check in enumerate(todo_checks, 1):
        try:
            check()
        except NotImplementedError:
            missing.append(number)
            print(f"TODO {number} not done yet")
    return missing
