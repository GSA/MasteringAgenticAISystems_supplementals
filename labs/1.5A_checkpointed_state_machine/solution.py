"""
Chapter 1.5A Lab: Checkpointed State Machine (reference solution)

Try starter.py first. This file has the same functions, completed.
"""

# pylint: disable=unused-import  # some imports are only for the TODOs
from __future__ import annotations

import copy  # noqa: F401
import hashlib  # noqa: F401
import json  # noqa: F401
import os  # noqa: F401
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import permit_tools
from permit_env import (  # noqa: F401
    PERMIT_SCHEMA,
    TERMINAL,
    TRANSITIONS,
    InvalidTransition,
    Node,
    RecordsService,
    RunResult,
    SchemaError,
    TransientError,
    load_checkpoint,
    make_nodes,
    new_state,
    save_checkpoint,
)
from permit_tools import llm_classifier, print_trace, run_batch, show_machine  # noqa

# ---------------------------------------------------------------------------
# Your engine
# ---------------------------------------------------------------------------


def apply_update(state: dict, update: dict, schema: Dict[str, type]) -> dict:
    """TODO 1: return a NEW state with the update's values in place.

    Each key in `update` replaces the old value. Raise SchemaError if a key is
    not in `schema` (put the key in quotes: unknown field 'permit_tpye'), or if
    type(value) is not exactly schema[key] (so True is not an int; name the
    field, the expected type and the actual type). Change neither input, and
    share no nested dict or list with either of them.
    """
    new, changes = copy.deepcopy(state), copy.deepcopy(update)
    for key, value in changes.items():
        if key not in schema:
            raise SchemaError(f"unknown field {key!r}")
        if type(value) is not schema[key]:  # pylint: disable=unidiomatic-typecheck
            raise SchemaError(
                f"field {key!r} expects {schema[key].__name__}, "
                f"got {type(value).__name__}"
            )
    new.update(changes)
    return new


def step(
    state: dict,
    nodes: Dict[str, Node],
    transitions: Dict[Tuple[str, str], str],
    schema: Dict[str, type],
    log: List[dict],
    clock: Callable[[], float],
) -> dict:
    """TODO 2: make exactly one transition and return the new state.

    1. Find nodes[state["stage"]]; a stage with no node raises InvalidTransition.
    2. Call the node with a deep copy of state. It returns (event, update). Let
       its exceptions through, leaving state and log untouched.
    3. "stage" in update: raise InvalidTransition("nodes may not set stage").
    4. Look up transitions[(stage, event)]; if missing, raise
       InvalidTransition(f"no transition from {stage} on {event!r}").
    5. Merge with apply_update, then set the new stage.
    6. Append one record to log with the keys seq (len(log) + 1), from, event,
       to, changed (sorted keys of update) and ts (clock()).
    On any error, nothing is added to log.
    """
    stage = state["stage"]
    if stage not in nodes:
        raise InvalidTransition(f"no node for stage {stage}")
    event, update = nodes[stage](copy.deepcopy(state))
    if "stage" in update:
        raise InvalidTransition("nodes may not set stage")
    nxt = transitions.get((stage, event))
    if nxt is None:
        raise InvalidTransition(f"no transition from {stage} on {event!r}")
    new = apply_update(state, update, schema)
    new["stage"] = nxt
    log.append(
        {
            "seq": len(log) + 1,
            "from": stage,
            "event": event,
            "to": nxt,
            "changed": sorted(update),
            "ts": clock(),
        }
    )
    return new


# The default tables are only read, never changed.
def run(  # pylint: disable=dangerous-default-value
    doc_id: str,
    nodes: Dict[str, Node],
    checkpoint_path: str,
    transitions: Dict[Tuple[str, str], str] = TRANSITIONS,
    schema: Dict[str, type] = PERMIT_SCHEMA,
    clock: Callable[[], float] = time.time,
) -> RunResult:
    """TODO 3: run one application to a terminal stage, checkpointing as you go.

    - If checkpoint_path exists, load_checkpoint gives (state, log) and the
      result has resumed=True. A checkpoint for another doc_id raises ValueError.
    - Otherwise start from new_state(doc_id) with an empty log.
    - Until state["stage"] is in TERMINAL, call step, and after each successful
      step call save_checkpoint(checkpoint_path, state, log).
    - Catch only TransientError: return RunResult("failed", last good state, log,
      resumed, str(error)) without saving. Let other exceptions through.
    - At the end the status is "done" for DONE, "manual_review" otherwise.
    """
    resumed = os.path.exists(checkpoint_path)
    if resumed:
        state, log = load_checkpoint(checkpoint_path)
        if state["doc_id"] != doc_id:
            raise ValueError(
                f"checkpoint is for {state['doc_id']!r}, not for {doc_id!r}"
            )
    else:
        state, log = new_state(doc_id), []
    while state["stage"] not in TERMINAL:
        try:
            state = step(state, nodes, transitions, schema, log, clock)
        except TransientError as exc:
            return RunResult("failed", state, log, resumed, str(exc))
        save_checkpoint(checkpoint_path, state, log)
    status = "done" if state["stage"] == "DONE" else "manual_review"
    return RunResult(status, state, log, resumed)


def idempotency_key(state: dict) -> str:
    """TODO 4: name this exact write.

    Same document and same content must give the same key, in any process, today
    or next week. The format is "permit:<doc_id>:<digest>", where <digest> is
    the first 12 hex characters of the SHA-256 of state["fields"] written as
    JSON with sorted keys and separators=(",", ":"), encoded as UTF-8. Use only
    doc_id and fields: no stage, record_id, timestamp, uuid4() or hash().
    """
    content = json.dumps(state["fields"], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"permit:{state['doc_id']}:{digest}"


# ---------------------------------------------------------------------------
# Provided: demos that run your engine (see permit_tools.py)
# ---------------------------------------------------------------------------


def compare(impl: Optional[Any] = None) -> None:
    """Print the three recovery strategies side by side."""
    permit_tools.compare(impl or sys.modules[__name__])


def demo_p104(workdir: Optional[str] = None) -> List[RunResult]:
    """Fail P-104 at STORING, then resume it."""
    return permit_tools.demo_p104(sys.modules[__name__], workdir)


def demo_llm_classifier(llm: Any) -> None:
    """Optional and ungraded: a model as the classifier (up to 3 calls)."""
    permit_tools.demo_llm_classifier(sys.modules[__name__], llm)


def main() -> None:
    """Walk through the We Do steps, then show which TODOs are finished."""
    permit_tools.walkthrough(sys.modules[__name__])


if __name__ == "__main__":
    main()
