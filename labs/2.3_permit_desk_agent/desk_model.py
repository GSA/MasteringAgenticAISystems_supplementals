"""
Lab 2.3, provided: tool calling by prompt, so a text-only model can drive
create_agent. Read it; do not edit it.

create_agent calls model.bind_tools() and expects AIMessage.tool_calls back.
Plain google.colab.ai has neither, so this wrapper writes the tool catalog into
the prompt, asks for one JSON object, and parses the reply.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, List, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

import labkit

PROTOCOL = (
    "TOOL PROTOCOL. Reply with exactly one JSON object and nothing else.\n"
    'To call a tool: {{"tool": "<tool name>", "args": {{<arguments>}}}}\n'
    'To answer the user: {{"final": "<your answer>"}}\n'
    "Call at most one tool per reply. Never write tool results yourself.\n"
    "Available tools:\n{catalog}"
)


def render_catalog(specs: Sequence[dict]) -> str:
    """One line per tool: - name(arg: type, ...): description"""
    lines = []
    for spec in specs:
        props = spec.get("parameters", {}).get("properties", {})
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
        text = " ".join(spec.get("description", "").split())
        lines.append(f"- {spec['name']}({args}): {text}")
    return "\n".join(lines)


def parse_reply(text: str, tool_names: Sequence[str]) -> AIMessage:
    """Turn the model's text into a tool call or a final answer.

    An unknown tool name passes through: LangChain answers it with an error
    ToolMessage that lists tool_names. Prose counts as a final answer.
    """
    del tool_names  # checked by the agent's tool node, not here
    try:
        data = labkit.extract_json(text)
    except labkit.JSONError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("tool"), str):
        args = data.get("args") if isinstance(data.get("args"), dict) else {}
        call = {
            "name": data["tool"],
            "args": args,
            "id": f"call_{uuid.uuid4().hex[:8]}",
        }
        return AIMessage(content="", tool_calls=[call])
    if isinstance(data, dict) and "final" in data:
        return AIMessage(content=str(data["final"]))
    return AIMessage(content=text.strip())


class PromptedToolChatModel(BaseChatModel):  # pylint: disable=abstract-method
    """A chat model that "binds" tools by describing them in the prompt."""

    inner: Any
    tool_specs: List[dict] = []

    @property
    def _llm_type(self) -> str:
        return "prompted-tools"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> PromptedToolChatModel:
        specs = [convert_to_openai_tool(t)["function"] for t in tools]
        return self.model_copy(update={"tool_specs": specs})

    def render(self, messages: Sequence[BaseMessage]) -> List[BaseMessage]:
        """The messages as a text-only model sees them."""
        system: List[str] = []
        turns: List[BaseMessage] = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system.append(str(msg.content))
            elif isinstance(msg, ToolMessage):
                result = f"Tool result ({msg.name}, {msg.status}): {msg.content}"
                turns.append(HumanMessage(result))
            elif isinstance(msg, AIMessage):
                body: dict = {"final": msg.content}
                if msg.tool_calls:
                    call = msg.tool_calls[0]
                    body = {"tool": call["name"], "args": call["args"]}
                turns.append(AIMessage(json.dumps(body)))
            else:
                turns.append(msg)
        if self.tool_specs:
            system.append(PROTOCOL.format(catalog=render_catalog(self.tool_specs)))
        return [SystemMessage("\n\n".join(system)), *turns]

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = str(self.inner.invoke(self.render(messages)).content)
        message = parse_reply(reply, [spec["name"] for spec in self.tool_specs])
        return ChatResult(generations=[ChatGeneration(message=message)])


def desk_model(llm: Any) -> PromptedToolChatModel:
    """The desk's chat model on any labkit backend."""
    return PromptedToolChatModel(inner=labkit.adapters.langchain_chat_model(llm))
