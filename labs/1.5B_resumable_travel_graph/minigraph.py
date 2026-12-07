"""A tiny stdlib graph runner for Lab 1.5B. Read it; do not edit it.

Method names mirror LangGraph's; semantics are simplified (no super-steps, no
pending writes). A node returns a partial update, and a checkpoint is the state
plus the next node.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any, Callable, get_args, get_origin, get_type_hints

END = "__end__"


class NodeError(Exception):
    """A node raised an exception; `cause` holds the original."""

    def __init__(self, node: str, cause: Exception):
        super().__init__(f"node '{node}' failed: {type(cause).__name__}: {cause}")
        self.node, self.cause = node, cause


class MiniGraph:
    """Nodes, edges, reducers, and a run loop that records checkpoints."""

    def __init__(self, schema: type):
        hints = get_type_hints(schema, include_extras=True)
        self.keys = set(hints)
        # Annotated[list, add] is only a note until a runner reads it, like this:
        self.reducers: dict[str, Callable[[Any, Any], Any]] = {
            key: get_args(hint)[1]
            for key, hint in hints.items()
            if get_origin(hint) is Annotated and callable(get_args(hint)[1])
        }
        self.nodes: dict[str, Callable[[dict], dict]] = {}
        self.edges: dict[str, str] = {}
        self.routes: dict[str, tuple[Callable[[dict], str], dict[str, str]]] = {}
        self.entry = ""

    def add_node(self, name: str, fn: Callable[[dict], dict]) -> None:
        if name == END or name in self.nodes:
            raise ValueError(f"node name {name!r} is reserved or already used")
        self.nodes[name] = fn

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src, router, path_map) -> None:
        self.routes[src] = (router, dict(path_map))

    def set_entry_point(self, name: str) -> None:
        self.entry = name

    def describe(self) -> str:
        """The graph as a text adjacency list."""
        lines = [f"entry: {self.entry}"]
        for name in self.nodes:
            if name in self.routes:
                router, path_map = self.routes[name]
                targets = " | ".join(sorted(set(path_map.values())))
                lines.append(f"{name} --{router.__name__}--> {targets}")
            elif name in self.edges:
                lines.append(f"{name} --> {self.edges[name]}")
        return "\n".join(lines).replace(END, "END")

    def apply_update(self, state: dict, update: dict) -> dict:
        """A new state: reducer keys are combined, all other keys are replaced."""
        new = dict(state)
        for key, value in update.items():
            if key not in self.keys:
                raise KeyError(f"unknown state key {key!r}")
            reducer = self.reducers.get(key)
            new[key] = reducer(state[key], value) if reducer else value
        return new

    def next_node(self, node: str, state: dict) -> str:
        if node in self.routes:
            router, path_map = self.routes[node]
            choice = router(state)
            if choice not in path_map:
                raise ValueError(f"router after {node!r} returned unknown {choice!r}")
            return path_map[choice]
        if node not in self.edges:
            raise ValueError(f"no edge leaves node {node!r}")
        return self.edges[node]

    def run_from(self, node, state, checkpoints, trace, max_steps=25) -> dict:
        """Run from `node` to END, saving a checkpoint after each completed node."""
        for _ in range(max_steps):
            try:
                update = self.nodes[node](state)
            except NotImplementedError:  # an unfinished TODO is not a node failure
                raise
            except Exception as error:
                raise NodeError(node, error) from error
            state = self.apply_update(state, update)
            done, node = node, self.next_node(node, state)
            mark = {"step": len(checkpoints), "node": done, "next": node}
            checkpoints.append({**mark, "state": copy.deepcopy(state)})
            trace.append({**mark, "current_step": state.get("current_step")})
            if node == END:
                return state
        raise RuntimeError(f"graph did not reach END within {max_steps} steps")

    def invoke(self, state, checkpoints=None, trace=None) -> dict:
        """Save the starting checkpoint, then run from the entry node."""
        checkpoints = [] if checkpoints is None else checkpoints
        start = {"step": len(checkpoints), "node": "(start)", "next": self.entry}
        checkpoints.append({**start, "state": copy.deepcopy(state)})
        trace = [] if trace is None else trace
        return self.run_from(self.entry, state, checkpoints, trace)
