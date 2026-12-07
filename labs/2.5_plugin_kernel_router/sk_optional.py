"""
Optional and ungraded: the lab's plugins in real Semantic Kernel (Python 1.47.0).

Only the notebook's last cell uses this file. Install the package first
(`pip install semantic-kernel==1.47.0`, Python 3.11+), then
`await sk_optional.run_sk(llm)` with an llm connected with needs={"text", "tools"}.
labkit does not count Semantic Kernel's model calls; this file limits one run to
at most 3 requests. It never prints your key.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (HERE, os.path.join(HERE, "..", "_kit")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import labkit  # noqa: E402

from permit_desk import (  # noqa: E402
    CLEAR_DESCRIPTIONS,
    PERMITS,
    ROUTING_REQUESTS,
    TEMPLATES,
    RecordsClient,
)

MAX_AUTO_INVOKE = 2  # two rounds of tool calls, then one final answer: 3 requests

SKIP_MESSAGE = (
    "SKIP: this cell needs an OpenAI-compatible backend with native tool calling.\n"
    "Plain Colab AI has none. In Colab, add a free GEMINI_API_KEY in Secrets (key\n"
    "icon, left sidebar), allow this notebook to use it, and run the cell again."
)


def describe_error(error: BaseException, secret: str) -> str:
    """The error and its causes in one line, with the key removed."""
    parts: List[str] = []
    current: Optional[BaseException] = error
    while current is not None and len(parts) < 4:
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    text = " <- ".join(parts)
    return text.replace(secret, "[key]") if secret else text


async def run_sk(llm: Any) -> None:
    """Route one request through Semantic Kernel with a plugin filter."""
    config = None if llm is None else labkit.openai_compatible(llm)
    if config is None:
        print(SKIP_MESSAGE)
        return

    # Imported here so that the rest of the lab never needs these packages.
    # pylint: disable=import-outside-toplevel,import-error
    from openai import AsyncOpenAI
    from semantic_kernel import Kernel
    from semantic_kernel.connectors.ai.function_choice_behavior import (
        FunctionChoiceBehavior,
    )
    from semantic_kernel.connectors.ai.open_ai import (
        OpenAIChatCompletion,
        OpenAIChatPromptExecutionSettings,
    )
    from semantic_kernel.functions import KernelArguments, kernel_function

    records = RecordsClient(PERMITS)

    class Permits:
        """The permits plugin, as Semantic Kernel declares it."""

        @kernel_function(description=CLEAR_DESCRIPTIONS["permits-get_permit_status"])
        def get_permit_status(self, permit_id: str) -> Dict[str, str]:
            return records.status(permit_id)

        @kernel_function(description=CLEAR_DESCRIPTIONS["permits-get_fee_balance"])
        def get_fee_balance(self, permit_id: str) -> float:
            return records.fee(permit_id)

    class Inspections:
        """The inspections plugin."""

        @kernel_function(
            description=CLEAR_DESCRIPTIONS["inspections-next_inspection_slot"]
        )
        def next_inspection_slot(self, permit_id: str) -> str:
            return records.slot(permit_id)

    client = AsyncOpenAI(
        base_url=config["base_url"],
        api_key=config["api_key"],
        max_retries=0,
        timeout=120,
    )
    kernel = Kernel()
    kernel.add_service(
        OpenAIChatCompletion(
            service_id="chat", ai_model_id=config["model"], async_client=client
        )
    )
    kernel.add_plugin(Permits(), plugin_name="permits")
    kernel.add_plugin(Inspections(), plugin_name="inspections")
    kernel.add_function(
        plugin_name="comms",
        function_name="classify_urgency",
        prompt=TEMPLATES["classify_urgency"],
        description=CLEAR_DESCRIPTIONS["comms-classify_urgency"],
    )

    dotted = {"included_functions": ["inspections.next_inspection_slot"]}
    found = kernel.get_list_of_function_metadata(dotted)
    print(
        "A filter written with a dot matches:",
        [f.fully_qualified_name for f in found],
    )

    request = ROUTING_REQUESTS[4][0]
    behavior = FunctionChoiceBehavior.Auto(
        filters={"included_plugins": ["inspections"]},
        maximum_auto_invoke_attempts=MAX_AUTO_INVOKE,
    )
    settings = OpenAIChatPromptExecutionSettings(
        service_id="chat", function_choice_behavior=behavior
    )
    print("Request:", request)
    # Semantic Kernel's log lines repeat provider messages, which may quote part of
    # a key. Quiet them for this call; errors are still raised below, redacted.
    log = logging.getLogger("semantic_kernel")
    level = log.level
    log.setLevel(logging.CRITICAL + 1)
    try:
        answer = await kernel.invoke_prompt(
            request, arguments=KernelArguments(settings=settings)
        )
    except Exception as exc:
        raise RuntimeError(describe_error(exc, config["api_key"])) from None
    finally:
        log.setLevel(level)
        await client.close()
    print("Answer:", answer)
    print("Records client calls:", records.calls)
