"""One model behind an OpenAI-compatible URL, asked for one JSON object of a fixed shape.

    chat = Chat(HAIKU)                        # a Claude model: the Claude gateway (CLAUDE_GATEWAY_URL, default :4199)
    chat = Chat("orch-model")                 # any other: LITELLM_BASE_URL (default model-queue), LITELLM_MASTER_KEY
    got = chat.ask(INSTRUCTIONS, {"label": ..., "conditions": ...}, LabelVerdict)   # LabelVerdict or None

Each call sends the instructions as the system message and the inputs as one JSON user message, with the output
model's JSON schema as response_format, header `X-Caller: thesis-scorer`, and enable_thinking=false (think=False).
The first attempt is greedy (temperature 0, seed 0); an unreadable reply (not JSON, wrong shape) is tried once more
sampling (temperature RETRY_TEMPERATURE, seed 1), then None. Replies are cached on disk by the sha256 of the request
body (SCORER_CACHE, default ~/.cache/thesis-scorer), so a second score of the same texts makes no calls. The API key
is read from the environment when a call is made and never written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

DEFAULT_BASE_URL = "http://127.0.0.1:4100/v1"   # model-queue in front of LiteLLM
# Dec 2026: the only model is Claude Haiku, served by the Claude gateway (thesis-research-agent
# backend/evqa/claude_gateway.py, OpenAI-compatible); it refuses Qwen aliases, so a record never names the wrong model.
HAIKU = "claude-haiku-5-5"
GATEWAY_URL = "http://127.0.0.1:4199/v1"
CALLER = "thesis-scorer"
RETRY_TEMPERATURE = 0.7
MAX_TOKENS = 4096
T = TypeVar("T", bound=BaseModel)
Send = Callable[[dict[str, Any]], str]


def default_cache() -> Path:
    return Path(os.environ.get("SCORER_CACHE") or Path.home() / ".cache" / "thesis-scorer")


def base_url_for(model: str) -> str:
    """Where a model is served: Claude models at the Claude gateway (CLAUDE_GATEWAY_URL, default GATEWAY_URL), the
    rest at LITELLM_BASE_URL (default DEFAULT_BASE_URL)."""
    if model.startswith("claude"):
        return os.environ.get("CLAUDE_GATEWAY_URL") or GATEWAY_URL
    return os.environ.get("LITELLM_BASE_URL") or DEFAULT_BASE_URL


def openai_send(base_url: str | None = None) -> Send:
    """A sender over the openai client: body -> reply text (base_url default: base_url_for the body's model)."""
    from openai import OpenAI

    client: OpenAI | None = None

    def send(body: dict[str, Any]) -> str:
        nonlocal client
        if client is None:
            client = OpenAI(base_url=base_url or base_url_for(str(body.get("model", ""))),
                            api_key=os.environ.get("LITELLM_MASTER_KEY") or "none",
                            default_headers={"X-Caller": CALLER}, timeout=600, max_retries=3)
        out = client.chat.completions.create(**body)
        return out.choices[0].message.content or ""
    return send


class Chat:
    def __init__(self, model: str, *, think: bool = False, send: Send | None = None, cache: Path | None | bool = None,
                 base_url: str | None = None) -> None:
        """`send` replaces the HTTP call (tests); cache=False turns the disk cache off."""
        self.model = model
        self.think = think
        self.send = send or openai_send(base_url)
        self.cache = None if cache is False else Path(cache) if cache else default_cache()
        self.calls = 0

    @property
    def name(self) -> str:
        return self.model

    def body(self, instructions: str, inputs: dict[str, Any], out: type[BaseModel], attempt: int) -> dict[str, Any]:
        schema = out.model_json_schema()
        system = f"{instructions.strip()}\n\nReply with one JSON object that follows this JSON schema:\n" \
                 f"{json.dumps(schema, sort_keys=True)}"
        body: dict[str, Any] = {
            "model": self.model, "max_tokens": MAX_TOKENS,
            "temperature": 0.0 if attempt == 0 else RETRY_TEMPERATURE, "seed": attempt,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(inputs, ensure_ascii=False, indent=1)}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": out.__name__, "schema": schema}}}
        if not self.think:
            body["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return body

    def _reply(self, body: dict[str, Any]) -> str:
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        path = self.cache / key[:2] / f"{key}.json" if self.cache else None
        if path is not None and path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        self.calls += 1
        reply = self.send(body)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"model": self.model, "reply": reply}), encoding="utf-8")
            tmp.replace(path)
        return reply

    def ask(self, instructions: str, inputs: dict[str, Any], out: type[T]) -> T | None:
        """The reply as `out`, or None when both attempts were unreadable."""
        for attempt in range(2):
            try:
                return out.model_validate_json(_json_part(self._reply(self.body(instructions, inputs, out, attempt))))
            except (ValidationError, ValueError):
                continue
        return None


def _json_part(text: str) -> str:
    """The JSON object in a reply (a model may wrap it in a ``` fence)."""
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object in the reply")
    return text[a:b + 1]
