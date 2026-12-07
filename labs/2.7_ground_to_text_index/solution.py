"""
Chapter 2.7 Lab: Ground-to-Text Multimodal Index (reference solution)

Route each asset in a review packet to the right processor, ground it into text
chunks that remember where they came from, index them, and check every answer's
citations and numbers. Run `python3 solution.py`.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Optional

import packet

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable-next=wrong-import-position
from labkit.text import TfidfIndex  # noqa: E402

STRATEGIES = ("text_only", "caption_everything", "routed")
LABELS = ("chart", "table", "general")
NEG = {"not", "no", "isn't", "isnt", "never"}  # words that negate a label
LAYOUT_CUES = ("axes", "legend", "grid")
PROCESSOR_FOR = {"chart": "deplot", "table": "deplot", "general": "caption"}
ROW_BREAK = re.compile(r"\s*<0x0A>\s*")  # how DePlot separates table rows
BRACKETED = re.compile(r"\[([^\]]*)\]")  # one [...] span; group 1 is its contents
CHUNK_ID = re.compile(r"[a-z0-9_]+#\d+")
NUMBER = re.compile(r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?")
ANSWER_RULES = """Answer the question using only the context blocks below. Rules:
1. Cite every fact with the id of its block in square brackets, like [fig1#0].
2. State only numbers that appear in a block you cite (its text or time range).
   Do not add a year, a quarter, a file name or any other figure of your own.
3. When you use an audio block, also give its time range from the block header.
4. Answer in one or two sentences.
5. If the context does not contain the answer, reply exactly: NOT IN CONTEXT"""


@dataclass
class Chunk:
    """One searchable piece of text that remembers where it came from."""

    chunk_id: str
    modality: str  # text, chart, image or audio
    text: str
    source: str  # file name, for the citation
    locator: str  # page, figure id or time range
    original_ref: Optional[str]  # the image or recording to go back to
    meta: dict = field(default_factory=dict)


class Route(NamedTuple):
    processor: str  # text_chunker, whisper, deplot or caption
    reason: str  # kind, classifier, layout_fallback or forced


@dataclass
class Verdict:
    """What the checker found in one answer."""

    cited: list[str]
    unknown: list[str]
    ungrounded_numbers: list[str]
    cited_modalities: list[str]
    abstained: bool
    ok: bool


class GroundingError(Exception):
    """An asset cannot be turned into a chunk without losing what matters."""


# ---------------------------------------------------------------------------
# The four TODOs
# ---------------------------------------------------------------------------


def route_asset(asset: dict) -> Route:
    """TODO 1: choose the processor for one asset (see lab.md, "You Do")."""
    kind = asset.get("kind")
    if kind == "text":
        return Route("text_chunker", "kind")
    if kind == "audio":
        return Route("whisper", "kind")
    if kind != "image":
        raise ValueError(f"unknown asset kind: {kind!r}")
    words = re.findall(r"[a-z']+", (asset.get("classifier_reply") or "").lower())
    found = {
        word
        for i, word in enumerate(words)
        if word in LABELS and not NEG & set(words[max(0, i - 2) : i])
    }
    if len(found) == 1:
        return Route(PROCESSOR_FOR[found.pop()], "classifier")
    hints = asset.get("layout_hints") or {}
    label = "chart" if any(hints.get(cue) for cue in LAYOUT_CUES) else "general"
    return Route(PROCESSOR_FOR[label], "layout_fallback")


def ground_asset(asset: dict, route: Route, recorded: dict) -> list[Chunk]:
    """TODO 2: turn one routed asset into chunks that keep their provenance."""
    if route.processor == "text_chunker":
        return text_page_chunks(asset)
    asset_id = asset["asset_id"]
    if route.processor == "whisper":
        return time_index_chunks(recorded["segments"], asset_id, asset["source_media"])
    if route.processor not in ("deplot", "caption"):
        raise ValueError(f"unknown processor: {route.processor!r}")
    path = asset.get("path")
    if not path:
        raise GroundingError(f"{asset_id}: no path to the original image")
    if route.processor == "deplot":
        output = recorded.get("deplot") or {}
        table = ROW_BREAK.sub("\n", output.get("table") or "").strip()
        if not table:
            raise GroundingError(f"{asset_id}: DePlot returned no table")
        modality, parts = "chart", [table, output.get("summary") or ""]
        meta = {"route": "deplot", "table": table}
    else:
        caption = (recorded.get("caption") or "").strip()
        if not caption:
            raise GroundingError(f"{asset_id}: the caption is empty")
        modality, parts, meta = "image", [caption], {"route": "caption"}
    text = "\n".join(part for part in [asset["title"], *parts] if part)
    return [
        Chunk(f"{asset_id}#0", modality, text, Path(path).name, asset_id, path, meta)
    ]


def time_index_chunks(
    segments: list[dict], asset_id: str, source: str, window_s: float = 300.0
) -> list[Chunk]:
    """TODO 3: group transcript segments into time windows without splitting one."""
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if any(s["end"] < s["start"] for s in segments):
        raise ValueError("a segment ends before it starts")
    if any(b["start"] < a["start"] for a, b in zip(segments, segments[1:])):
        raise ValueError("segments are not in time order")

    def clock(seconds: float) -> str:
        return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"

    windows: list[list[dict]] = []
    current: list[dict] = []
    for segment in segments:
        current.append(segment)
        if segment["end"] - current[0]["start"] >= window_s:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    chunks = []
    for i, window in enumerate(windows):
        start, end = window[0]["start"], window[-1]["end"]
        meta = {
            "start_s": start,
            "end_s": end,
            "speakers": sorted({s["speaker"] for s in window if s.get("speaker")}),
            "n_segments": len(window),
        }
        text = " ".join(s["text"].strip() for s in window)
        locator = f"{clock(start)}-{clock(end)}"
        chunks.append(
            Chunk(f"{asset_id}#{i}", "audio", text, source, locator, source, meta)
        )
    return chunks


# pylint: disable-next=redefined-outer-name
def verify_answer(answer: str, chunks_by_id: dict[str, Chunk]) -> Verdict:
    """TODO 4: check that citations exist and that cited chunks hold the numbers."""

    def numbers(text: str) -> list[str]:
        values = [float(raw.replace(",", "")) for raw in NUMBER.findall(text)]
        return [str(int(v)) if v.is_integer() else repr(v) for v in values]

    tokens = [
        token
        for span in BRACKETED.findall(answer)
        for token in re.split(r"[,;\s]+", span)
        if CHUNK_ID.fullmatch(token)
    ]
    cited = list(dict.fromkeys(tokens))
    known = [chunks_by_id[c] for c in cited if c in chunks_by_id]
    unknown = [c for c in cited if c not in chunks_by_id]
    grounded = {n for c in known for n in numbers(f"{c.text} {c.locator}")}
    stated = dict.fromkeys(numbers(BRACKETED.sub(" ", answer)))
    ungrounded = [n for n in stated if n not in grounded]
    abstained = "NOT IN CONTEXT" in answer.upper() and not cited
    ok = abstained or bool(cited and not unknown and not ungrounded)
    modalities = sorted({c.modality for c in known})
    return Verdict(cited, unknown, ungrounded, modalities, abstained, ok)


# ---------------------------------------------------------------------------
# Provided: the We Do helpers, the index, and the question loop
# ---------------------------------------------------------------------------


def show_assets() -> None:
    """Print the packet: one line per asset, plus alt text for each image."""
    for asset in packet.load_manifest():
        name = asset.get("path") or f"{asset['source_media']} (not shipped)"
        print(f"{asset['asset_id']:<9}{asset['kind']:<6}{asset['title']}\n    {name}")
        if asset["kind"] == "image":
            print(f"    alt text: {packet.alt_text(asset['asset_id'])}")


def naive_char_chunks(text: str, n: int) -> list[str]:
    """Cut text every n characters, ignoring sentences and time."""
    if n <= 0:
        raise ValueError("n must be positive")
    return [text[i : i + n] for i in range(0, len(text), n)]


def show_clip_scores(path: str = "data/recorded/clip_scores.json") -> None:
    """Print CLIP's text-to-image cosines: rows are queries, columns are images."""
    record = packet.read_json(path)
    print(f"CLIP cosines, {record['model']}, recorded {record['recorded_on']}")
    print(f"{'query':<42}" + "".join(f"{a:>7}" for a in record["assets"]) + "  top")
    for query, row in zip(record["queries"], record["scores"]):
        top = record["assets"][row.index(max(row))]
        print(f"{query:<42}" + "".join(f"{x:>7.3f}" for x in row) + f"  {top}")


def text_page_chunks(asset: dict) -> list[Chunk]:
    """One chunk per memo page."""
    source = Path(asset["path"]).name
    return [
        Chunk(f"{asset['asset_id']}#{i}", "text", page, source, f"p.{i + 1}", None)
        for i, page in enumerate(packet.load_memo_pages(asset["path"]))
    ]


def build_chunks(strategy: str) -> list[Chunk]:
    """Every chunk of the packet under one of the three STRATEGIES."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    chunks: list[Chunk] = []
    for asset in packet.load_manifest():
        if strategy == "text_only":
            if asset["kind"] == "text":
                chunks.extend(text_page_chunks(asset))
            continue
        if strategy == "caption_everything" and asset["kind"] == "image":
            route = Route("caption", "forced")
        else:
            route = route_asset(asset)
        recorded = packet.load_recorded(asset["asset_id"])
        chunks.extend(ground_asset(asset, route, recorded))
    return chunks


def build_index(chunks: list[Chunk]) -> TfidfIndex:
    return TfidfIndex({c.chunk_id: c.text for c in chunks})


def search(
    index: TfidfIndex,
    by_id: dict[str, Chunk],
    question: str,
    k: int = 4,
    modality: Optional[str] = None,
) -> list[Chunk]:
    """The k best chunks, optionally only of one modality (a metadata filter)."""
    ranked = [by_id[i] for i, _ in index.search(question, k=len(by_id))]
    return [c for c in ranked if modality in (None, c.modality)][:k]


def render_context(hits: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{c.chunk_id}] ({c.modality}; {c.source}; {c.locator})\n{c.text}"
        for c in hits
    )


def answer(llm: Any, question: str, hits: list[Chunk]) -> str:
    """One model call that must cite the context blocks it used."""
    context = render_context(hits) or "(no matching blocks)"
    prompt = f"{ANSWER_RULES}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.generate(prompt).strip()


def visual_followups(hits: list[Chunk]) -> list[tuple[str, Optional[str]]]:
    """The originals a vision model would re-read after retrieval."""
    return [
        (c.chunk_id, c.original_ref) for c in hits if c.modality in ("chart", "image")
    ]


def grade(verdict: Verdict, correct: bool) -> str:
    """PASS (correct and verified), WRONG, UNGROUNDED or ABSTAIN."""
    if verdict.abstained:
        return "ABSTAIN"
    if not verdict.ok:
        return "UNGROUNDED"
    return "PASS" if correct else "WRONG"


def run_question(llm: Any, chunks: list[Chunk], qid: str) -> dict:
    """Retrieve, then (if there is a model) answer, verify and grade."""
    question = packet.QUESTIONS[qid]
    by_id = {c.chunk_id: c for c in chunks}
    hits = search(build_index(chunks), by_id, question["text"])
    ids = [c.chunk_id for c in hits]
    result: dict[str, Any] = {
        "hits": ids,
        "retrieved": question["expected_chunk"] in ids,
        "followups": visual_followups(hits),
        "answer": None,
        "verdict": None,
        "cell": "SKIP",
    }
    if llm is None:
        return result
    result["answer"] = reply = answer(llm, question["text"], hits)
    try:
        verdict = verify_answer(reply, {c.chunk_id: c for c in hits})
    except NotImplementedError as exc:
        result["cell"] = str(exc)  # "TODO 4": there is an answer but no check yet
        return result
    result["verdict"] = verdict
    result["cell"] = grade(verdict, packet.check_answer(qid, reply))
    return result


def ask(llm: Any, strategy: str, qid: str) -> dict:
    """Ask one question against one index and print everything that happened."""
    result = run_question(llm, build_chunks(strategy), qid)
    print(f"{qid} [{strategy}]: {packet.QUESTIONS[qid]['text']}")
    print(f"retrieved: {', '.join(result['hits']) or 'nothing'}")
    if llm is None:
        print("SKIP: no model backend, so there is no answer to check.")
    else:
        print(f"answer: {result['answer']}")
        print(f"result: {result['cell']}  {result['verdict'] or '(not verified)'}")
    for chunk_id, ref in result["followups"]:
        print(f"visual check (not sent, text-only model): {chunk_id} -> {ref}")
    return result


def compare(llm: Any) -> dict:
    """The grid: three indexes x four questions (at most 12 model calls)."""
    qids = list(packet.QUESTIONS)
    print(f"{'index':<20}" + "".join(f"{q:<12}" for q in qids) + "summary")
    table, notes = {}, []
    for strategy in STRATEGIES:
        try:
            chunks = build_chunks(strategy)
            if llm is not None:
                # Raises while TODO 4 is unwritten, before any model call is spent.
                verify_answer("NOT IN CONTEXT", {})
        except NotImplementedError as exc:
            print(f"{strategy:<20}{exc} not finished")
            continue
        results = {qid: run_question(llm, chunks, qid) for qid in qids}
        cells = {qid: r["cell"] for qid, r in results.items()}
        retrieved = sum(r["retrieved"] for r in results.values())
        correct = sum(cell == "PASS" for cell in cells.values())
        table[strategy] = {"cells": cells, "retrieved": retrieved, "correct": correct}
        score = f"correct {correct}/4" if llm is not None else "no model, no answers"
        print(
            f"{strategy:<20}"
            + "".join(f"{cell:<12}" for cell in cells.values())
            + f"retrieved {retrieved}/4 · {score}"
        )
        for qid, r in results.items():
            if r["cell"] == "UNGROUNDED":
                v = r["verdict"]
                notes.append(
                    f"{strategy} {qid}: cited {v.cited or 'nothing'}, unknown ids "
                    f"{v.unknown}, numbers not in the cited text {v.ungrounded_numbers}"
                )
    for note in notes:
        print(note)
    return table


def todo_status() -> None:
    """Say which TODOs still raise NotImplementedError (correctness: test_lab.py)."""
    assets = {a["asset_id"]: a for a in packet.load_manifest()}
    segments = packet.load_recorded("townhall")["segments"]
    probes = {
        "route_asset": lambda: route_asset(assets["fig2"]),
        "ground_asset": lambda: ground_asset(
            assets["fig1"], Route("deplot", "probe"), packet.load_recorded("fig1")
        ),
        "time_index_chunks": lambda: time_index_chunks(segments, "townhall", "a.mp3"),
        "verify_answer": lambda: verify_answer("NOT IN CONTEXT", {}),
    }
    for number, (name, probe) in enumerate(probes.items(), start=1):
        try:
            probe()
            state = "implemented (check it with python3 test_lab.py)"
        except NotImplementedError:
            state = "not implemented yet"
        print(f"  TODO {number} {name}: {state}")


def main() -> None:
    """The We Do steps, the TODO status and the grid, in one run."""
    import labkit  # pylint: disable=import-outside-toplevel

    show_assets()
    print()
    show_clip_scores()
    print("\nNaive 400-character split of the town hall (first two pieces):")
    for piece in naive_char_chunks(packet.load_transcript(), 400)[:2]:
        print(f"  ...{piece[-60:]!r}")
    print("\nFunctions you write:")
    todo_status()
    llm = labkit.connect(needs={"text"}, call_budget=40, required=False)
    print()
    compare(llm)
    labkit.report()


if __name__ == "__main__":
    main()
