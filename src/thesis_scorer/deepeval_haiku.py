"""DeepEval adapter for the repository's Claude Code gateway."""
from __future__ import annotations

import asyncio
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from thesis_scorer.llm import Chat, HAIKU


class HaikuJudge(DeepEvalBaseLLM):
    def __init__(self) -> None:
        self.chat = Chat(HAIKU)
        super().__init__(model_name=HAIKU)

    def load_model(self) -> Chat:
        return self.chat

    def get_model_name(self) -> str:
        return HAIKU

    def generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            result = self.chat.ask(prompt, {}, schema)
            if result is None:
                raise ValueError("Haiku did not return the required schema")
            return result
        return self.chat.send({"model": HAIKU, "max_tokens": 4096, "temperature": 0,
                               "messages": [{"role": "user", "content": prompt}]})

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema)
