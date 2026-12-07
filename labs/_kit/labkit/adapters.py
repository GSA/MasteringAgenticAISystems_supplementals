"""Framework adapters. Each lazy-imports its framework: the kit stays dependency-free.

Planned, not built yet: prompted_tools() (OpenAI-format tools on backends without
native tools). Build it once, here, with the first of labs 2.3 and 2.6.
"""

from __future__ import annotations

from typing import Any, List, Optional

from .core import note_framework_bypass


def openai_compatible(llm: Any) -> Optional[dict]:
    """{"base_url", "api_key", "model"} for an OpenAI-compatible backend, else None.

    Calls a framework makes through this endpoint bypass labkit's counters and
    budget; report() says so. Never print the returned dict (it holds the key).
    """
    backend = getattr(llm, "_backend", None)
    params = backend.openai_params() if backend is not None else None
    if params is not None:
        note_framework_bypass(llm)
    return params


def _role(message: Any) -> str:
    kind = getattr(message, "type", "human")
    return {"system": "system", "ai": "assistant", "tool": "tool"}.get(kind, "user")


def langchain_chat_model(llm: Any) -> Any:
    """A minimal LangChain BaseChatModel that calls llm.chat (works on plain colab_ai).

    No native tool binding: use text/JSON agents, or a key backend through
    openai_compatible() when native tools are the knowledge item.
    """
    # Optional dependency: installed only by labs that use LangChain.
    # pylint: disable=import-outside-toplevel,import-error
    from langchain_core.language_models.chat_models import BaseChatModel  # type: ignore
    from langchain_core.messages import AIMessage  # type: ignore
    from langchain_core.outputs import ChatGeneration, ChatResult  # type: ignore

    class LabkitChatModel(BaseChatModel):  # type: ignore[misc, valid-type]
        """LangChain chat model backed by a labkit LLM."""

        labkit_llm: Any = None

        @property
        def _llm_type(self) -> str:
            return "labkit"

        def _generate(  # pylint: disable=unused-argument
            self,
            messages: List[Any],
            stop: Optional[List[str]] = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> Any:
            history = [{"role": _role(m), "content": str(m.content)} for m in messages]
            text = self.labkit_llm.chat(history)
            if stop:
                for marker in stop:
                    if marker in text:
                        text = text.split(marker, 1)[0]
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=text))]
            )

    return LabkitChatModel(labkit_llm=llm)
