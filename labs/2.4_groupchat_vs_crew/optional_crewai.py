"""
Optional, ungraded: run the same three tasks through real CrewAI.

Nothing else in the lab imports CrewAI. This file imports it only inside
run_with_crewai(), so it loads fine when CrewAI is not installed. CrewAI calls
the model itself, so these calls are NOT counted by labkit's call budget. A
normal run makes 3 calls; to keep a bad run small, this file allows one
iteration per agent (max_iter=1), no agent retries, and no client retries.

Needs: pip install crewai==1.15.50 (Python 3.10 to 3.13) and a backend with an
OpenAI-compatible endpoint (a GEMINI_API_KEY or a local Ollama model). Plain
Colab AI has no such endpoint, so there this prints SKIP.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Optional

from notice_data import FACT_SHEET, ROLES, TASK_SPECS, check_notice

_KIT = Path(__file__).resolve().parent.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# Opt out of CrewAI's usage telemetry and tracing before CrewAI is imported.
OPT_OUTS = {
    "CREWAI_DISABLE_TELEMETRY": "true",
    "CREWAI_TRACING_ENABLED": "false",
    "OTEL_SDK_DISABLED": "true",
}


def _endpoint(llm: Any) -> Optional[dict]:
    """The OpenAI-compatible endpoint behind llm, or None (never printed)."""
    # pylint: disable=import-outside-toplevel
    try:
        from labkit.adapters import openai_compatible

        return openai_compatible(llm)
    except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-except
        print(f"SKIP CrewAI: no usable endpoint ({type(exc).__name__})")
        return None


def _build_tasks(task_class: Any, agents: dict[str, Any]) -> list[Any]:
    """The lab's TASK_SPECS as CrewAI tasks with the same context rules."""
    tasks: dict[str, Any] = {}
    previous: list[Any] = []
    for spec in TASK_SPECS:
        # Real CrewAI passes ALL earlier outputs when context is left unset, so
        # name the context explicitly to match the lab's "previous task" rule.
        names = spec["context"]
        task = task_class(
            name=spec["name"],
            description=spec["description"],
            expected_output=spec["expected_output"],
            agent=agents[spec["agent"]],
            context=previous if names is None else [tasks[n] for n in names],
        )
        tasks[spec["name"]] = task
        previous = [task]
    return list(tasks.values())


def run_with_crewai(llm: Any) -> Optional[str]:
    """Run the lab's three tasks as a sequential CrewAI crew; None if skipped."""
    # pylint: disable=import-outside-toplevel,import-error
    if importlib.util.find_spec("crewai") is None:
        print("SKIP CrewAI: the crewai package is not installed")
        return None
    params = _endpoint(llm)
    if params is None:
        print(
            "SKIP CrewAI: this backend has no OpenAI-compatible endpoint "
            "(use a GEMINI_API_KEY or Ollama)"
        )
        return None
    os.environ.update(OPT_OUTS)
    try:
        from crewai import LLM, Agent, Crew, Process, Task
    except ImportError as exc:
        print(f"SKIP CrewAI: import failed ({exc})")
        return None

    model = LLM(
        model=f"openai/{params['model']}",
        base_url=params["base_url"],
        api_key=params["api_key"],
        max_retries=0,
    )
    agents = {
        key: Agent(
            **spec, llm=model, allow_delegation=False, max_iter=1, max_retry_limit=0
        )
        for key, spec in ROLES.items()
    }
    tasks = _build_tasks(Task, agents)
    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        tracing=False,
    )
    text = str(crew.kickoff(inputs={"fact_sheet": FACT_SHEET}))
    problems = check_notice(text)
    print(text)
    print(f"\ncheck_notice: {'PASS' if not problems else problems}")
    return text
