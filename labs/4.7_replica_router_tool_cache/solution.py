"""
Chapter 4.7 Lab: replica router and tool cache (reference solution).

Try starter.py first. `python3 solution.py` prints the whole lab report; only its
optional last step uses a model (at most 3 calls), if you have a backend.
"""

from __future__ import annotations

# pylint: disable=unused-import
import json
from typing import Any, Callable

import fleet_env as fleet
import tool_env as tools
from fleet_env import NoHealthyReplica, ReplicaView, batching_table, show_fleet
from tier_router import (  # noqa: F401  (the notebook and tests use them from here)
    classify_tiers,
    connect_optional,
    keyword_tier,
    load_requests,
    show_tiers,
    tier_report,
)
from tool_env import CacheEntry, CallResult


def pick_round_robin(views: list[ReplicaView], state: dict) -> str:
    """Provided: the next healthy replica in circular order."""
    for _ in range(len(views)):
        view = views[state.setdefault("rr", 0) % len(views)]
        state["rr"] += 1
        if view.healthy:
            return view.name
    raise NoHealthyReplica("no replica is believed healthy")


# --- TODO 1: route by live load ---------------------------------------------


def pick_least_connections(views: list[ReplicaView]) -> str:
    """The healthy replica with the fewest active requests; ties go to the first."""
    healthy = [v for v in views if v.healthy]
    if not healthy:
        raise NoHealthyReplica("no replica is believed healthy")
    return min(healthy, key=lambda v: v.active).name  # min keeps the first tie


def pick_weighted_least_connections(views: list[ReplicaView]) -> str:
    """The healthy replica with the fewest active requests per unit of weight."""
    healthy = [v for v in views if v.healthy]
    if not healthy:
        raise NoHealthyReplica("no replica is believed healthy")
    if any(v.weight < 1 for v in healthy):
        raise ValueError("every healthy replica needs a weight of at least 1")
    return min(healthy, key=lambda v: v.active / v.weight).name


# --- TODO 2 and TODO 3: cache the tool calls --------------------------------


def cache_key(tool: str, args: dict) -> str:
    """One key for every spelling and argument order of the same call."""
    normalized = {}
    for name, value in args.items():
        if isinstance(value, (dict, list)):
            raise TypeError(f"argument {name!r} must be a single value")
        if isinstance(value, str):
            value = " ".join(value.split()).lower()
        normalized[name] = value
    return tool + ":" + json.dumps(normalized, sort_keys=True)


class ToolCache:
    """A read cache in front of the tools, with a TTL and invalidation on write."""

    def __init__(
        self,
        env: tools.ToolEnv,
        ttl_s: float = 300.0,
        invalidate_on_write: bool = True,
        key_fn: Callable[[str, dict], str] | None = None,
    ) -> None:
        self.env = env
        self.ttl_s = ttl_s
        self.invalidate_on_write = invalidate_on_write
        self.key_fn = key_fn or cache_key
        self.entries: dict[str, CacheEntry] = {}
        self.stats = {"hits": 0, "misses": 0, "writes": 0, "invalidated": 0}

    def call(self, tool: str, args: dict, now: float) -> CallResult:
        """Run one tool call at time `now`: cache reads, pass writes through."""
        if tool not in self.env.registry:
            raise ValueError(f"unknown tool: {tool!r}")
        meta = self.env.registry[tool]
        if meta["mode"] == "write":
            value = self.env.execute(tool, args)
            self.stats["writes"] += 1
            if self.invalidate_on_write:
                self.stats["invalidated"] += self.invalidate(meta["tables"])
            return CallResult(value, hit=False)
        key = self.key_fn(tool, args)
        entry = self.entries.get(key)
        if entry is not None and now - entry.stored_at < self.ttl_s:
            self.stats["hits"] += 1
            return CallResult(entry.value, hit=True)
        value = self.env.execute(tool, args)
        self.entries[key] = CacheEntry(value, now, list(meta["tables"]))
        self.stats["misses"] += 1
        return CallResult(value, hit=False)

    def invalidate(self, tables: list[str]) -> int:
        """Drop every entry read from one of `tables`; return how many."""
        changed = set(tables)
        doomed = [k for k, e in self.entries.items() if changed & set(e.tables)]
        for key in doomed:
            del self.entries[key]
        return len(doomed)


# --- Provided: the experiments ----------------------------------------------

ROUTERS: dict[str, Callable[..., str]] = {
    "round_robin": pick_round_robin,
    "least_connections": pick_least_connections,
    "weighted_least_connections": pick_weighted_least_connections,
}
CACHE_POLICIES: dict[str, tuple[str, Callable[[tools.ToolEnv], Any]]] = {
    "none": ("no cache", lambda env: None),
    "memo": ("naive memo", tools.NaiveMemo),
    "ttl": ("TTL 300 s only", lambda env: ToolCache(env, invalidate_on_write=False)),
    "invalidate": ("TTL + invalidation", ToolCache),
    "raw_keys": (
        "TTL + invalidation, raw keys",
        lambda env: ToolCache(env, key_fn=tools.raw_key),
    ),
}


def make_picker(name: str) -> Callable[[list[ReplicaView]], str]:
    """A one-argument picker for the simulator (round robin keeps a pointer)."""
    if name == "round_robin":
        state: dict = {}
        return lambda views: pick_round_robin(views, state)
    return ROUTERS[name]


def run_policy(name: str, crash: bool = True, health_view: str = "aware") -> dict:
    """Simulate one routing policy, print its row and return the numbers."""
    result = fleet.simulate(
        make_picker(name),
        fleet.make_trace(),
        crash=fleet.CRASH if crash else None,
        health_view=health_view,
    )
    result["policy"] = name
    print(fleet.routing_table([(name.replace("_", " "), result)]))
    return result


def compare_routing() -> dict[str, Any]:
    """Four policies on the same traffic, with std-3 crashing at 300 s."""
    return fleet.compare_routes(make_picker)


def run_cache_policy(name: str) -> dict[str, Any]:
    """Replay the tool trace through one cache policy and print its row."""
    label, make_cache = CACHE_POLICIES[name]
    result = tools.replay_tool_trace(make_cache, tools.make_calls())
    print(tools.cache_table([(label, result)]))
    return result


def compare_caching() -> dict[str, Any]:
    """Every cache policy on the same 600 tool calls."""
    return tools.compare_policies(CACHE_POLICIES.values())


def todo_status() -> None:
    """Say which TODOs have code. test_lab.py says whether the code is right."""
    view, env = [ReplicaView("a", 1, 0, True)], tools.ToolEnv()
    pickers = (pick_least_connections, pick_weighted_least_connections)
    probes: dict[str, Callable[[], Any]] = {
        "TODO 1": lambda: [pick(view) for pick in pickers],
        "TODO 2": lambda: ToolCache(env, invalidate_on_write=False).call(
            "get_case_status", {"case_id": "C-1001"}, 0.0
        ),
        "TODO 3": lambda: ToolCache(env).invalidate([]),
    }
    for todo, probe in probes.items():
        try:
            probe()
        except NotImplementedError:
            print(f"{todo}: not finished")
        else:
            print(f"{todo}: written (run test_lab.py to check it)")


def main() -> None:
    """Walk through We Do, then the TODO comparisons and the optional step."""
    print("We Do 1: the fleet")
    show_fleet()
    print("\nWe Do 2: round robin, no crash")
    run_policy("round_robin", crash=False)
    print("\nWe Do 3: batching on one GPU")
    batching_table()
    print("\nWe Do 4: a cache that remembers everything")
    run_cache_policy("memo")
    print("\nYour TODOs")
    todo_status()
    print("\nRouting, with std-3 crashing at 300 s")
    compare_routing()
    print("\nCaching")
    compare_caching()
    print("\nOptional: right-sizing, which model should answer?")
    show_tiers(connect_optional())


if __name__ == "__main__":
    main()
