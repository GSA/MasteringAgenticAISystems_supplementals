"""
Chapter 5.7 Lab: Episode Recall Ranker (reference solution)

A triage copilot for the fictional GrantsHub portal remembers past debugging
sessions. This module decides which finished sessions are stored, how stored
episodes are ranked and filtered, and how routine ones are merged, and then
checks whether recalled episodes change which check the copilot runs first.

Run `python3 solution.py` to walk through the lab, or call `report(llm)` for the
analyst summary.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from incident_data import CONTEXT, INCIDENT, NEW_TRACES, NOW, REL_FIXTURE, Episode

# The tests and the notebook use some of these through this module.
# pylint: disable=unused-import
from recall_tools import (  # noqa: F401
    Scored,
    ask_conditions,
    build_triage_prompt,
    check_reflection,
    est_tokens,
    first_checks,
    load_store,
    position_of,
    rate_importance,
    reflect,
    run_we_do,
    show_relevance,
    show_report,
    show_scores,
    show_store,
    show_todo_status,
    tfidf_relevance,
)

Weights = tuple[float, float, float]
RelFn = Callable[[str, Sequence[Episode]], Mapping[str, float]]


# TODO 1: what is worth remembering -----------------------------------------


def significance(trace: dict) -> list[str]:
    """Why a finished session should be stored ([] means do not store it).

    Reasons, in this order: "outcome_differs_from_prediction" (predicted_cause is
    not None and differs from root_cause), "multiple_attempts" (attempts >= 2),
    "explicit_feedback" (feedback is "positive" or "negative").
    Raise ValueError if root_cause is missing or empty, or attempts is not an int
    of 1 or more.
    """
    root = trace.get("root_cause")
    if not root:
        raise ValueError("a trace needs a root_cause")
    attempts = trace.get("attempts")
    if not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be an int of 1 or more")
    reasons = []
    if trace.get("predicted_cause") not in (None, root):
        reasons.append("outcome_differs_from_prediction")
    if attempts >= 2:
        reasons.append("multiple_attempts")
    if trace.get("feedback") in ("positive", "negative"):
        reasons.append("explicit_feedback")
    return reasons


# TODO 2: relevance, recency, importance ------------------------------------


def score_episodes(
    episodes: Sequence[Episode],
    rel: Mapping[str, float],
    now: datetime,
    weights: Weights = (0.7, 0.2, 0.1),
    half_life_days: float = 14.0,
) -> list[Scored]:
    """Score every episode and return them best first.

    relevance = rel.get(id, 0) / the largest such value among `episodes`
                (0 for all of them when that largest value is 0)
    recency   = 0.5 ** (age_days / half_life_days),
                age_days = (now - ts).total_seconds() / 86400
    importance = episode.importance / 10
    total     = the weighted sum, weights = (relevance, recency, importance)

    Order: total (high first), then newer ts, then id. Raise ValueError for an
    episode dated after `now`, a negative weight, all-zero weights,
    half_life_days <= 0, or an importance outside 1 to 10.
    """
    if min(weights) < 0 or not any(weights):
        raise ValueError("weights must be zero or more, and not all zero")
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    alpha, beta, gamma = weights
    best = max((rel.get(e.id, 0.0) for e in episodes), default=0.0)
    scored = []
    for ep in episodes:
        if ep.ts > now:
            raise ValueError(f"{ep.id} is dated after now: inject the right clock")
        if not 1 <= ep.importance <= 10:
            raise ValueError(f"{ep.id}: importance must be from 1 to 10")
        relevance = rel.get(ep.id, 0.0) / best if best > 0 else 0.0
        age_days = (now - ep.ts).total_seconds() / 86400
        recency = 0.5 ** (age_days / half_life_days)
        importance = ep.importance / 10
        total = alpha * relevance + beta * recency + gamma * importance
        scored.append(Scored(ep, total, relevance, recency, importance))
    return sorted(
        scored, key=lambda s: (-s.total, -s.episode.ts.timestamp(), s.episode.id)
    )


# TODO 3: filter, floor, top-k, and a token budget --------------------------


def retrieve(  # pylint: disable=too-many-arguments
    episodes: Sequence[Episode],
    query: str,
    context: Mapping[str, Any],
    now: datetime,
    *,
    k: int = 3,
    token_budget: int = 400,
    min_rel: float = 0.05,
    weights: Weights = (0.7, 0.2, 0.1),
    half_life_days: float = 14.0,
    rel_fn: RelFn = tfidf_relevance,
) -> list[Scored]:
    """The episodes to put in the prompt, best first.

    1. Keep episodes whose attributes equal every item of `context`.
    2. Score the kept ones, using rel_fn(query, kept) for relevance.
    3. Drop those with relevance < min_rel.
    4. Walk the ranking: add an episode if its est_tokens still fits the budget,
       otherwise skip it and try the next; stop at k.
    Raise ValueError if k < 1 or token_budget < 1.
    """
    if k < 1 or token_budget < 1:
        raise ValueError("k and token_budget must be 1 or more")
    kept = [e for e in episodes if all(getattr(e, a) == v for a, v in context.items())]
    ranked = score_episodes(kept, rel_fn(query, kept), now, weights, half_life_days)
    chosen: list[Scored] = []
    used = 0
    for item in ranked:
        if len(chosen) == k:
            break
        cost = est_tokens(item.episode)
        if item.relevance < min_rel or used + cost > token_budget:
            continue
        chosen.append(item)
        used += cost
    return chosen


# TODO 4: consolidate routine episodes --------------------------------------


def consolidate(
    episodes: Sequence[Episode], max_importance: int = 3, min_group: int = 3
) -> list[Episode]:
    """Merge repeated routine episodes into one record each.

    Group episodes with importance <= max_importance by (problem_type, fix). A
    group of min_group or more becomes a copy of its most recent member with:
    id "C-{problem_type}-{fix}", count, success_rate (resolved / count, 2
    places), minutes (mean, 1 place), source_ids (sorted), importance (group
    maximum), and summary + " [occurred {n} times; resolved {rate:.0%}; mean
    {m:.1f} min]". Everything else passes through. Return sorted by (ts, id).
    """
    groups: defaultdict[tuple[str, str], list[Episode]] = defaultdict(list)
    result = []
    for ep in episodes:
        if ep.importance <= max_importance:
            groups[(ep.problem_type, ep.fix)].append(ep)
        else:
            result.append(ep)
    for (problem, fix), members in groups.items():
        if len(members) < min_group:
            result.extend(members)
            continue
        newest = max(members, key=lambda e: (e.ts, e.id))
        count = len(members)
        rate = round(sum(e.outcome == "resolved" for e in members) / count, 2)
        mean = round(sum(e.minutes for e in members) / count, 1)
        note = f"occurred {count} times; resolved {rate:.0%}; mean {mean:.1f} min"
        merged = replace(
            newest,
            id=f"C-{problem}-{fix}",
            count=count,
            success_rate=rate,
            minutes=mean,
            source_ids=tuple(sorted(e.id for e in members)),
            importance=max(e.importance for e in members),
            summary=f"{newest.summary} [{note}]",
        )
        result.append(merged)
    return sorted(result, key=lambda e: (e.ts, e.id))


# Provided: these use your TODOs ---------------------------------------------


def ingest(
    store: Sequence[Episode],
    traces: Sequence[Mapping[str, Any]],
    importance: Mapping[str, int],
    now: datetime,
) -> list[Episode]:
    """A new store with the significant traces added, dated `now`."""
    names = "id service env system_version problem_type summary actions".split()
    names += "outcome root_cause fix minutes".split()
    added = [
        Episode(
            ts=now,
            importance=importance[trace["id"]],
            **{name: trace[name] for name in names},
        )
        for trace in traces
        if significance(dict(trace))
    ]
    return [*store, *added]


def compare_first_checks(llm: Any, now: datetime = NOW) -> list[dict]:
    """First checks with no memory, similarity-only memory, and full retrieval."""
    store = load_store()
    try:
        memories: dict[str, list[Scored]] = {
            "none": [],
            "similarity_only": retrieve(
                store, INCIDENT, {}, now, weights=(1, 0, 0), min_rel=0.0
            ),
            "full": retrieve(store, INCIDENT, CONTEXT, now),
        }
    except NotImplementedError as exc:
        print(f"{exc} not finished: compare_first_checks skipped (no model calls)")
        return []
    return ask_conditions(llm, INCIDENT, memories)


def report(llm: Any = None) -> None:
    """The analyst summary: first checks, the ranking, and one merged record."""
    show_report(llm, compare_first_checks, retrieve, consolidate)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    llm = run_we_do()
    store = load_store()
    done = show_todo_status(
        [
            ("TODO 1", lambda: significance(dict(NEW_TRACES[0]))),
            ("TODO 2", lambda: score_episodes(store, REL_FIXTURE, NOW)),
            ("TODO 3", lambda: retrieve(store, INCIDENT, CONTEXT, NOW)),
            ("TODO 4", lambda: consolidate(store)),
        ]
    )
    if done:
        for trace in NEW_TRACES:
            print(f"{trace['id']}: {significance(dict(trace)) or 'not stored'}")
        print()
        report(llm)
    if llm is not None:
        import labkit  # pylint: disable=import-outside-toplevel

        labkit.report()


if __name__ == "__main__":
    main()
