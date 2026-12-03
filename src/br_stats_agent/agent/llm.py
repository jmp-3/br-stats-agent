"""Model access through LangChain's `init_chat_model`, with the token usage of each call."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from br_stats_agent.evals.harness import Usage

T = TypeVar("T", bound=BaseModel)


class Llm(Protocol):
    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]: ...

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]: ...


def _messages(system: str, prompt: str) -> Sequence[BaseMessage]:
    return [SystemMessage(system), HumanMessage(prompt)]


def _usage(model: str, message: AIMessage) -> Usage:
    usage = message.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
    return Usage(model, usage["input_tokens"], usage["output_tokens"])


class ChatLlm:
    """A Bedrock model through the Converse API, e.g. "us.amazon.nova-2-lite-v1:0"."""

    def __init__(self, model: str, region: str) -> None:
        self.model = model
        chat = init_chat_model(
            model, model_provider="bedrock_converse", region_name=region, temperature=0
        )
        assert isinstance(chat, BaseChatModel)
        self._chat = chat

    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]:
        runnable = self._chat.with_structured_output(schema, include_raw=True)
        result = await runnable.ainvoke(_messages(system, prompt))
        assert isinstance(result, dict)
        if result.get("parsing_error") or result.get("parsed") is None:
            raise ValueError(
                f"the model gave no valid {schema.__name__}: {result.get('parsing_error')}"
            )
        return schema.model_validate(result["parsed"]), _usage(self.model, result["raw"])

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        message = await self._chat.ainvoke(_messages(system, prompt))
        assert isinstance(message, AIMessage)
        return message.text, _usage(self.model, message)
