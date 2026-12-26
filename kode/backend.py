"""Talks to Ollama. Everything model-specific lives here."""

from dataclasses import dataclass, field
from typing import Iterator

import httpx
import ollama


class BackendError(Exception):
    """A model or connection problem, worded for the user."""


@dataclass
class Chunk:
    """One streamed piece of a reply. The final one carries the statistics."""

    content: str = ""
    thinking: str = ""
    tool_calls: list = field(default_factory=list)  # [{"name", "arguments"}]
    done: bool = False
    done_reason: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class OllamaBackend:
    def __init__(self, model: str, num_ctx: int, host: str = "", keep_alive="30m", options=None):
        self.model = model
        self.requested_ctx = num_ctx
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.options = dict(options or {})
        self.supports_thinking = False
        self.client = ollama.Client(host=host or None)

    def _explain(self, e: Exception) -> BackendError:
        if isinstance(e, ollama.ResponseError):
            if e.status_code == 404:
                return BackendError(f"Model '{self.model}' isn't installed. Run: ollama pull {self.model}")
            return BackendError(f"Ollama error: {e.error}")
        if isinstance(e, httpx.TimeoutException):
            return BackendError("Ollama timed out.")
        if isinstance(e, (ConnectionError, httpx.TransportError)):
            return BackendError("Can't reach Ollama. Is it running? Start the app, or run: ollama serve")
        return BackendError(f"Unexpected reply from Ollama: {e}")

    ERRORS = (ollama.ResponseError, httpx.HTTPError, ConnectionError, ValueError)

    def models(self) -> list[str]:
        try:
            return sorted(m.model for m in self.client.list().models if m.model)
        except self.ERRORS as e:
            raise self._explain(e) from e

    def inspect(self):
        """Check that the model can call tools, and fit num_ctx to its limit."""
        try:
            info = self.client.show(self.model)
        except self.ERRORS as e:
            raise self._explain(e) from e
        capabilities = info.capabilities
        if capabilities and "tools" not in capabilities:
            raise BackendError(
                f"'{self.model}' doesn't support tool calling, which Kode needs. "
                "Look for the 'tools' tag on ollama.com."
            )
        self.supports_thinking = "thinking" in (capabilities or [])
        limits = [
            v for k, v in (info.modelinfo or {}).items()
            if k.endswith(".context_length") and isinstance(v, int) and v > 0
        ]
        self.num_ctx = min([self.requested_ctx, *limits])

    def _keep_alive(self, value):
        try:
            self.client.generate(
                model=self.model, keep_alive=value, options={**self.options, "num_ctx": self.num_ctx}
            )
        except self.ERRORS as e:
            raise self._explain(e) from e

    def load(self):
        # Same num_ctx as chat(), or Ollama would load the model a second time.
        self._keep_alive(self.keep_alive)

    def unload(self):
        self._keep_alive(0)

    def chat(self, messages, tools=None, think=False, max_tokens=None) -> Iterator[Chunk]:
        """Stream a reply. Closing the iterator makes Ollama stop generating."""
        options = {**self.options, "num_ctx": self.num_ctx}
        if max_tokens:
            options["num_predict"] = max_tokens
        try:
            for part in self.client.chat(
                model=self.model,
                messages=messages,
                tools=tools or None,
                think=think if self.supports_thinking else None,
                options=options,
                keep_alive=self.keep_alive,
                stream=True,
            ):
                message = part.message
                yield Chunk(
                    content=message.content or "",
                    thinking=message.thinking or "",
                    tool_calls=[
                        {"name": c.function.name, "arguments": dict(c.function.arguments)}
                        for c in message.tool_calls or []
                    ],
                    done=bool(part.done),
                    done_reason=part.done_reason or "",
                    prompt_tokens=part.prompt_eval_count or 0,
                    output_tokens=part.eval_count or 0,
                    seconds=(part.eval_duration or 0) / 1e9,
                )
        except self.ERRORS as e:
            raise self._explain(e) from e
