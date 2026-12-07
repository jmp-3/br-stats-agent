"""Model access through LangChain's `init_chat_model`, with the token usage of each call."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar

from botocore.config import Config
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from br_stats_agent.evals.harness import Usage

T = TypeVar("T", bound=BaseModel)

# Bedrock throttles a burst of calls; adaptive retries slow down and try again.
RETRIES = Config(retries={"max_attempts": 10, "mode": "adaptive"})


class InvalidOutput(ValueError):
    """The model's reply did not fit the schema. The call was still paid for."""

    def __init__(self, message: str, usage: Usage) -> None:
        super().__init__(message)
        self.usage = usage


class Llm(Protocol):
    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]: ...

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]: ...


class ChatModel(Protocol):
    """A model in a conversation, which may call the tools it is given."""

    async def respond(
        self, system: str, messages: Sequence[BaseMessage], tools: Sequence[dict[str, Any]]
    ) -> tuple[AIMessage, Usage]: ...


def _messages(system: str, prompt: str) -> Sequence[BaseMessage]:
    return [SystemMessage(system), HumanMessage(prompt)]


def _usage(model: str, message: AIMessage) -> Usage:
    usage = message.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
    return Usage(model, usage["input_tokens"], usage["output_tokens"])


def _written_json[M: BaseModel](schema: type[M], text: str) -> M | None:
    """The object when a model writes it as text instead of calling the tool."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return schema.model_validate_json(text[start : end + 1])
    except ValidationError:
        return None


def _tool_choice(model: str) -> dict[str, Any]:
    """langchain-aws lets gpt-oss only choose a tool, so it often answers in text; Bedrock
    accepts a forced tool for it."""
    if "gpt-oss" in model:
        return {"supports_tool_choice_values": ("auto", "any", "tool")}
    return {}


class ChatLlm:
    """A Bedrock model through the Converse API, e.g. "us.amazon.nova-2-lite-v1:0"."""

    def __init__(self, model: str, region: str) -> None:
        self.model = model
        chat = init_chat_model(
            model,
            model_provider="bedrock_converse",
            region_name=region,
            temperature=0,
            config=RETRIES,
            **_tool_choice(model),
        )
        assert isinstance(chat, BaseChatModel)
        self._chat = chat

    async def structured(self, schema: type[T], system: str, prompt: str) -> tuple[T, Usage]:
        runnable = self._chat.with_structured_output(schema, include_raw=True)
        result = await runnable.ainvoke(_messages(system, prompt))
        assert isinstance(result, dict)
        raw = result["raw"]
        if result.get("parsed") is None and not raw.tool_calls:
            written = _written_json(schema, raw.text)
            if written is not None:
                return written, _usage(self.model, raw)
        if result.get("parsing_error") or result.get("parsed") is None:
            raise InvalidOutput(
                f"the model gave no valid {schema.__name__}: {result.get('parsing_error')}",
                _usage(self.model, raw),
            )
        return schema.model_validate(result["parsed"]), _usage(self.model, raw)

    async def text(self, system: str, prompt: str) -> tuple[str, Usage]:
        message = await self._chat.ainvoke(_messages(system, prompt))
        assert isinstance(message, AIMessage)
        return message.text, _usage(self.model, message)

    async def respond(
        self, system: str, messages: Sequence[BaseMessage], tools: Sequence[dict[str, Any]]
    ) -> tuple[AIMessage, Usage]:
        message = await self._chat.bind_tools(tools).ainvoke([SystemMessage(system), *messages])
        assert isinstance(message, AIMessage)
        return message, _usage(self.model, message)
