"""
Chapter 5.1 Lab: provided code shared by starter.py and solution.py (read-only).

It scores single replies, runs the model, saves the study, and prints the
scorecard. The four functions you write live in starter.py; the functions here that
need them receive them as arguments.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from desk_data import (
    ANSWER_LINE_RULE,
    DEMOS,
    DIRECT_INSTRUCTION,
    ITEMS,
    ITEMS_BY_ID,
    LIVE_MULTI,
    MODES,
    NUMBER_PATTERN,
    PLAUSIBLE_TRACE,
    TRAIN_ITEM,
    ZERO_SHOT_TRIGGER,
)

HERE = Path(__file__).resolve().parent
_KIT = HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

DEFAULT_RUN = "runs/study.json"
RECORDED_RUN = "fixtures/recorded_study.json"
HAND_WRITTEN = {"placeholder", "designed", "scripted"}


# ---------------------------------------------------------------------------
# Single replies
# ---------------------------------------------------------------------------


def est_tokens(text: str) -> int:
    """About four characters per token: labkit's rule for backends without usage."""
    return math.ceil(len(text) / 4)


def strip_reasoning(text: str) -> str:
    """Drop <think> or <thought> blocks that some models put in their replies."""
    flags = re.IGNORECASE | re.DOTALL
    text = re.sub(r"<(think|thought)\b[^>]*>.*?</\1\s*>", "", text, flags=flags)
    text = re.sub(r".*</(?:think|thought)\s*>", "", text, flags=flags)  # no opener
    text = re.sub(r"<(?:think|thought)\b[^>]*>.*", "", text, flags=flags)  # cut off
    return text.strip()


def naive_first_number(text: str) -> Optional[float]:
    """The tempting shortcut: take the first number in the reply."""
    found = re.search(NUMBER_PATTERN, text)
    return float(found.group().replace(",", "")) if found else None


def is_correct(pred: Any, item: dict) -> bool:
    """Numbers must be within 0.01 of gold, labels must match, None is wrong."""
    if pred is None:
        return False
    if item["kind"] == "number":
        return abs(float(pred) - float(item["gold"])) <= 0.01
    return bool(pred == item["gold"])


def render_demo(demo: dict) -> str:
    """One worked demonstration: Question, Given, numbered Steps, Check, Answer."""
    steps = "\n".join(f"{k}. {step}" for k, step in enumerate(demo["steps"], 1))
    return (
        f"Question: {demo['question']}\nGiven: {demo['given']}\nSteps:\n{steps}\n"
        f"Check: {demo['check']}\nAnswer: {demo['answer']}"
    )


def show_prompt_anatomy() -> None:
    """Print the only lines that differ between the three prompt modes."""
    print("direct adds after the question:")
    print(f"  {DIRECT_INSTRUCTION}\n")
    print("zero_shot_cot adds after the question:")
    print(f"  {ZERO_SHOT_TRIGGER} {ANSWER_LINE_RULE}\n")
    print("few_shot_cot puts two worked demonstrations before the question.")
    print("The first one:\n")
    print(render_demo(DEMOS[0]))


# ---------------------------------------------------------------------------
# Model runs
# ---------------------------------------------------------------------------


def run_condition(
    llm: Any, items: list, mode: str, build_prompt: Callable[..., str]
) -> list[dict]:
    """One uncached call per item in one prompt mode."""
    records = []
    for item in items:
        prompt = build_prompt(item, mode)
        raw = llm.generate(prompt, cache=False)
        reply = strip_reasoning(raw)
        records.append(
            {
                "item_id": item["id"],
                "family": item["family"],
                "mode": mode,
                "prompt_tokens": est_tokens(prompt),
                "reply": reply,
                "reasoning_removed": reply != raw.strip(),
                "seconds": llm.last_usage.get("seconds", 0.0),
                "backend": llm.info["backend"],
                "model": llm.info["model"],
            }
        )
    return records


def wedo_train(llm: Any, extract_answer: Callable[..., Any]) -> None:
    """We Do 2 and 3: the train problem two ways, then a fluent wrong trace."""
    question = TRAIN_ITEM["question"]
    print("We Do 2: one question, two modes\n")
    print(question)
    if llm is None:
        print("\nSKIP: no model backend, so the two model replies are skipped.")
    else:
        tails = {
            "direct": DIRECT_INSTRUCTION,
            "zero_shot_cot": f"{ZERO_SHOT_TRIGGER} {ANSWER_LINE_RULE}",
        }
        for mode, tail in tails.items():
            reply = strip_reasoning(llm.generate(f"{question}\n\n{tail}"))
            usage = llm.last_usage
            more = " [...]" if len(reply) > 400 else ""
            cached = " (cached)" if usage.get("cached") else ""
            print(f"\n--- {mode} ---\n{reply[:400]}{more}")
            print(
                f"estimated output tokens: {est_tokens(reply)} | seconds: "
                f"{usage.get('seconds', 0.0):.1f}{cached} | first number in the "
                f"reply: {naive_first_number(reply)}"
            )
    print("\nWe Do 3: a fluent trace with a hidden error (hand-written)\n")
    print(PLAUSIBLE_TRACE)
    print(f"\nfirst number in the trace: {naive_first_number(PLAUSIBLE_TRACE)}")
    print(f"gold: {TRAIN_ITEM['gold']} (Train A drives alone for the first hour)")
    try:
        value = extract_answer(PLAUSIBLE_TRACE, "number")
    except NotImplementedError:
        print("extract_answer(PLAUSIBLE_TRACE, 'number') -> TODO 2")
        return
    verdict = "correct" if is_correct(value, TRAIN_ITEM) else "WRONG"
    print(f"extract_answer(PLAUSIBLE_TRACE, 'number') -> {value} ({verdict})")


def _resolve(path: str) -> Path:
    """Relative paths are relative to the lab folder, wherever you run from."""
    target = Path(path)
    return target if target.is_absolute() else HERE / target


def _read(path: Path) -> dict:
    data: dict = json.loads(path.read_text(encoding="utf-8"))
    return data


def _write(path: Path, meta: dict, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    body = json.dumps({"meta": meta, "records": records}, indent=1)
    partial.write_text(body + "\n", encoding="utf-8")
    partial.replace(path)


def _meta(llm: Any) -> dict:
    return {
        "backend": llm.info["backend"],
        "model": llm.info["model"],
        "recorded_on": date.today().isoformat(),
    }


def _study_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}{prompt}".encode()).hexdigest()


def _reusable(path: Path, keys: list) -> dict:
    """Saved replies, by key, that the study about to run would ask for again."""
    if not path.exists():
        return {}
    return {
        r["key"]: r
        for r in _read(path)["records"]
        if r.get("key") in keys and r.get("reply")
    }


def run_study(
    llm: Any,
    build_prompt: Callable[..., str],
    path: str = DEFAULT_RUN,
    fresh: bool = False,
) -> list[dict]:
    """Every item in every mode (24 calls), saved after each call.

    A saved reply is reused when the model and the prompt are unchanged, so a
    second run, or a run resumed after a rate limit, only makes the missing calls.
    """
    if llm is None:
        print("SKIP: no model backend, so no study was run.")
        return []
    try:
        slots = [(i, m, build_prompt(i, m)) for m in MODES for i in ITEMS]
    except NotImplementedError as exc:
        print(f"{exc} not finished: study skipped (no model calls made)")
        return []
    keys = [_study_key(llm.info["model"], prompt) for _, _, prompt in slots]
    target = _resolve(path)
    saved = {} if fresh else _reusable(target, keys)

    def done() -> list[dict]:
        return [
            {**saved[k], "item_id": i["id"], "family": i["family"], "mode": m}
            for k, (i, m, _) in zip(keys, slots)
            if k in saved
        ]

    made = 0
    for key, (item, mode, _) in zip(keys, slots):
        if key not in saved:
            record = run_condition(llm, [item], mode, build_prompt)[0]
            saved[key] = {**record, "key": key}
            made += 1
            _write(target, _meta(llm), done())
    records = done()
    print(f"study: {len(records)} replies, {made} new model calls, saved to {path}")
    return records


def has_study(path: str = DEFAULT_RUN) -> bool:
    """True when a complete study of your own has been saved."""
    target = _resolve(path)
    return target.exists() and len(_read(target)["records"]) == len(ITEMS) * len(MODES)


def load_records(path: Optional[str] = None) -> list[dict]:
    """Your saved study, else the recorded one in fixtures/. Says which."""
    if path is not None:
        source = _resolve(path)
    elif has_study():
        source = _resolve(DEFAULT_RUN)
    else:
        source = _resolve(RECORDED_RUN)
    data = _read(source)
    meta, records = data["meta"], data["records"]
    if meta.get("note"):
        print(f"records from {source.name}: {meta['note']}")
    else:
        print(
            f"records from {source.name}: {meta.get('backend')}/{meta.get('model')}, "
            f"run on {meta.get('recorded_on')}"
        )
    loaded: list[dict] = records
    return loaded


# ---------------------------------------------------------------------------
# The scorecard
# ---------------------------------------------------------------------------


def _source(records: list) -> str:
    backends = {str(r.get("backend", "?")) for r in records}
    if backends & HAND_WRITTEN:
        return "hand-written example replies, NOT model output"
    models = sorted({str(r.get("model") or "default model") for r in records})
    return f"{', '.join(sorted(backends))} / {', '.join(models)}"


def compare(
    records: list,
    summarize: Callable[..., dict],
    recommend: Callable[..., str],
) -> None:
    """Print the scorecard, the token ratio, and a mode per question family."""
    if not records:
        print("No records yet: run run_study(llm), or use load_records().")
        return
    try:
        summary = summarize(records)
    except NotImplementedError as exc:
        print(f"{exc} not finished: no scorecard yet")
        return
    families = list(dict.fromkeys(item["family"] for item in ITEMS))
    print(f"Source: {_source(records)}")
    print(
        f"{'family':<8}{'mode':<15}{'acc (k/n)':<12}{'fails':>5}{'out tok':>9}"
        f"{'in tok':>9}{'total':>9}{'sec':>7}"
    )
    for family in families:
        for mode in MODES:
            row = summary.get(f"{family}/{mode}")
            if row is None:
                continue
            score = f"{row['accuracy']:.2f} ({row['correct']}/{row['n']})"
            print(
                f"{family:<8}{mode:<15}{score:<12}{row['extract_fail']:>5}"
                f"{row['mean_out_tokens']:>9.2f}{row['mean_in_tokens']:>9.2f}"
                f"{row['mean_total_tokens']:>9.2f}{row['mean_seconds']:>7.2f}"
            )
    direct = summary.get("multi/direct", {}).get("mean_out_tokens")
    zero = summary.get("multi/zero_shot_cot", {}).get("mean_out_tokens")
    if direct and zero:
        print(
            f"\nMulti-step visible output tokens, zero_shot_cot / direct: "
            f"x{zero / direct:.1f} ({zero:.1f} / {direct:.1f})"
        )
    print("\nCheapest mode within the tolerance of the best accuracy:")
    present = [f for f in families if any(k.startswith(f"{f}/") for k in summary)]
    try:
        for tolerance in (0.0, 0.2):
            picks = "; ".join(
                f"{f} -> {recommend(summary, f, tolerance)}" for f in present
            )
            print(f"  tolerance {tolerance}: {picks}")
    except NotImplementedError as exc:
        print(f"  {exc} not finished")
    removed = sum(bool(r.get("reasoning_removed")) for r in records)
    if removed:
        print(f"{removed} replies had a <think> block; it is left out of the counts.")
    print(
        "\nTokens are estimated from visible text (colab_ai reports no usage); "
        "hidden reasoning, if any, shows only in seconds."
    )


def _smaller_model(llm: Any) -> Optional[str]:
    """Another text model on this backend with 'lite' in its name, if any."""
    current = llm.info["model"].split("/")[-1]
    unwanted = ("image", "tts", "audio", "live", "embedding")
    for name in llm.models():
        lowered = name.lower()
        if "lite" in lowered and not any(word in lowered for word in unwanted):
            if name.split("/")[-1] != current:
                return str(name)
    return None


def _own_direct(model: str) -> list:
    """The direct multi-step replies this model gave in your saved study."""
    target = _resolve(DEFAULT_RUN)
    if not target.exists():
        return []
    return [
        r
        for r in _read(target)["records"]
        if r["mode"] == "direct" and r["item_id"] in LIVE_MULTI and r["model"] == model
    ]


def contrast_models(
    llm: Any,
    model: Optional[str],
    build_prompt: Callable[..., str],
    extract_answer: Callable[..., Any],
) -> None:
    """Optional: direct answers to the multi-step items on a smaller model."""
    if llm is None:
        print("SKIP: no model backend")
        return
    items = [ITEMS_BY_ID[i] for i in LIVE_MULTI]
    try:
        extract_answer("Answer: 1", "number")
        build_prompt(items[0], "direct")
    except NotImplementedError as exc:
        print(f"{exc} not finished: contrast skipped (no model calls made)")
        return
    from labkit import LabkitError  # pylint: disable=import-outside-toplevel

    current = llm.info["model"]
    try:
        model = model or _smaller_model(llm)
        if model is None:
            print("SKIP: no other model with 'lite' in its name; pass model=...")
            return
        other = run_condition(llm.with_model(model), items, "direct", build_prompt)
    except LabkitError as exc:
        print(f"SKIP: the contrast model failed: {exc}")
        return

    def score(records: list) -> str:
        right = 0
        for record in records:
            item = ITEMS_BY_ID[record["item_id"]]
            pred = extract_answer(record["reply"], item["kind"], item["labels"])
            right += is_correct(pred, item)
        return f"{right}/{len(records)}"

    mine = _own_direct(current)
    print("Direct answers, multi-step items:")
    print(f"  {model}: {score(other)}")
    if len(mine) == len(LIVE_MULTI):
        print(f"  {current or 'default model'}: {score(mine)} (from your study)")
    else:
        print(f"  {current or 'default model'}: not measured; run run_study first")


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------


def record_fixture(llm: Any, run: Callable[..., list]) -> None:
    """Maintainers only: replace fixtures/recorded_study.json with a real run."""
    if llm is None:
        raise SystemExit("--record needs a model backend; nothing was written")
    records = [r for mode in MODES for r in run(llm, ITEMS, mode)]
    empty = [f"{r['item_id']}/{r['mode']}" for r in records if not r["reply"]]
    if empty:
        raise SystemExit(f"empty replies for {empty}; nothing was written")
    _write(_resolve(RECORDED_RUN), _meta(llm), records)
    print(f"wrote {len(records)} records to {RECORDED_RUN}")


def main(impl: Any, argv: list) -> None:
    """Prompt anatomy, the We Do steps, then which TODOs are finished."""
    print("We Do 1: prompt anatomy\n")
    show_prompt_anatomy()
    print()
    import labkit  # pylint: disable=import-outside-toplevel

    llm = labkit.connect(needs={"text"}, call_budget=60, required=False)
    if "--record" in argv:
        record_fixture(llm, impl.run_condition)
    else:
        impl.wedo_train(llm)
        probe = {"multi/direct": {"accuracy": 1.0, "mean_total_tokens": 1.0}}
        checks = [
            ("TODO 1", lambda: impl.build_prompt(ITEMS[0], "direct")),
            ("TODO 2", lambda: impl.extract_answer("Answer: 1", "number")),
            ("TODO 3", lambda: impl.summarize([])),
            ("TODO 4", lambda: impl.recommend(probe, "multi")),
        ]
        print()
        for name, check in checks:
            try:
                check()
                print(f"{name}: done")
            except NotImplementedError:
                print(f"{name}: not finished")
    if llm is not None:
        labkit.report()
