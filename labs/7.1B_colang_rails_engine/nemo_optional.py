"""Optional and ungraded: run the same rails.co in NeMo Guardrails 0.25.0.

Only the optional notebook cell uses this file, after it installs
nemoguardrails==0.25.0. You need Python 3.11 to 3.13 and a backend with an
OpenAI-compatible endpoint (an NVIDIA or Gemini key, or Ollama; plain colab_ai
has none). NeMo also downloads a small embedding model the first time.

NeMo calls the model itself, so labkit does not count these calls. CappedModel
stops them at MAX_NEMO_CALLS.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import minirails
import parkpass

_HERE = Path(__file__).resolve().parent
_KIT = _HERE.parent / "_kit"
if _KIT.is_dir() and str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))

# pylint: disable=wrong-import-position,import-outside-toplevel
import labkit  # noqa: E402
from labkit.backends import BACKENDS  # noqa: E402

MAX_NEMO_CALLS = 10
BACKENDS_TO_TRY = ("nvidia", "gemini", "ollama")
SHOWN = ("M2", "M4", "M8")
NEED_KEY = (
    "SKIP: this cell needs a backend with an OpenAI-compatible endpoint. Add a free "
    "NVIDIA_API_KEY (or GEMINI_API_KEY) in Colab Secrets and run it again."
)


class NemoCallCap(RuntimeError):
    """NeMo asked for more model calls than this cell allows."""


class CappedModel:
    """Passes calls on to NeMo's model object and refuses call number limit + 1."""

    def __init__(self, inner: Any, limit: int = MAX_NEMO_CALLS):
        self.inner = inner
        self.limit = limit
        self.calls = 0

    def _spend(self) -> None:
        if self.calls >= self.limit:
            raise NemoCallCap(f"stopped at {self.limit} model calls")
        self.calls += 1

    async def generate_async(
        self, prompt: Any, *, stop: Optional[list] = None, **kwargs: Any
    ) -> Any:
        """One completion, counted."""
        self._spend()
        return await self.inner.generate_async(prompt, stop=stop, **kwargs)

    async def stream_async(
        self, prompt: Any, *, stop: Optional[list] = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """One streamed completion, counted."""
        self._spend()
        async for chunk in self.inner.stream_async(prompt, stop=stop, **kwargs):
            yield chunk

    @property
    def model_name(self) -> str:
        """The wrapped model's name."""
        return self.inner.model_name

    @property
    def provider_name(self) -> Optional[str]:
        """The wrapped model's provider."""
        return self.inner.provider_name

    @property
    def provider_url(self) -> Optional[str]:
        """The wrapped model's base URL."""
        return self.inner.provider_url


def pick_endpoint() -> Optional[dict]:
    """The endpoint of the first usable key or Ollama backend. Never print it."""
    for name in BACKENDS_TO_TRY:
        available, _ = BACKENDS[name].detect()
        if available:
            llm = labkit.connect(
                needs={"text"},
                prefer=name,
                call_budget=MAX_NEMO_CALLS,
                required=False,
            )
            return labkit.openai_compatible(llm) if llm else None
    return None


def choose_rails() -> tuple[str, dict, str]:
    """Your rails.co if it has the refund flow, else the reference one."""
    for folder in ("config", "config_solution"):
        co_text, settings = minirails.read_config(str(_HERE / folder))
        try:
            flows = minirails.parse_colang(co_text)["flows"]
        except minirails.ColangSyntaxError as exc:
            print(f"{folder}/rails.co does not parse here ({exc}); skipping it")
            continue
        if "refund approval" in flows:
            return co_text, settings, folder
    raise ValueError("no rails.co with a 'refund approval' flow was found")


def build_app(endpoint: dict, co_text: str, settings: dict) -> tuple:
    """(LLMRails app, capped model) for the same Colang text and actions."""
    # NeMo 0.25.0 sends anonymous usage statistics unless this is set first.
    os.environ.setdefault("NEMO_GUARDRAILS_NO_USAGE_STATS", "1")
    from nemoguardrails import LLMRails, RailsConfig
    from nemoguardrails.llm.models.initializer import init_llm_model

    config = RailsConfig.from_content(
        colang_content=co_text,
        yaml_content=minirails.build_nemo_yaml(endpoint, settings),
    )
    # Build the same model config.yml describes, so it can be wrapped in the cap.
    model = CappedModel(
        init_llm_model(
            endpoint["model"],
            "openai",
            {
                "base_url": endpoint["base_url"],
                "api_key": endpoint["api_key"],
                "max_retries": 0,
            },
        )
    )
    app = LLMRails(config, llm=model)
    for name, action in parkpass.ACTIONS.items():
        app.register_action(action, name)
    return app, model


async def run() -> None:
    """Send M2, M4 and M8 through NeMo and show what it did."""
    if not (3, 11) <= sys.version_info < (3, 14):
        print("SKIP: nemoguardrails 0.25.0 needs Python 3.11 to 3.13")
        return
    endpoint = pick_endpoint()
    if endpoint is None:
        print(NEED_KEY)
        return
    co_text, settings, folder = choose_rails()
    print(f"Colang file: {folder}/rails.co")
    app, model = build_app(endpoint, co_text, settings)
    from nemoguardrails.exceptions import LLMCallException

    for rid in SHOWN:
        message = parkpass.REQUESTS[rid]
        print(f"{rid} {message}")
        try:
            reply = await app.generate_async(
                messages=[{"role": "user", "content": message}]
            )
        except LLMCallException as exc:
            # The type and status only: provider error text can be long.
            print(f"    -> no reply: the model call failed (status {exc.status})")
            continue
        print(f"    -> {reply['content']}")
    app.explain().print_llm_calls_summary()
    print(
        f"NeMo made {model.calls} model calls (cap {model.limit}); they are not "
        "counted by labkit."
    )
