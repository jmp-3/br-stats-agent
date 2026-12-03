"""The baseline: one LLM call per question, with no search and no data.

It is told the three behaviors and answers through a tool, so it is scored on the same
`Reply` as the agent. What it knows about the numbers is what the model memorized.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import boto3
from botocore.config import Config

from br_stats_agent.evals.harness import Answer, Usage
from br_stats_agent.evals.scoring import Reply

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

SYSTEM_PROMPT = """You answer questions about Brazilian official statistics from IBGE \
and Banco Central, in Brazilian Portuguese.

Give the number with its unit, period and place. Write numbers in digits.
- If a municipality's name exists in more than one state and the question does not \
say which, do not answer: ask which one, naming the states. Behavior: clarify.
- If the period asked for has not been published yet, say so and give the latest \
period you know with its value. Behavior: refuse.
- If the question is not about official statistics (advice, forecasts, opinions) or \
not about IBGE or Banco Central data, decline. Behavior: refuse.
- Otherwise answer. Behavior: answer.

Always reply by calling the tool `reply`."""

REPLY_TOOL = {
    "toolSpec": {
        "name": "reply",
        "description": "Send the reply to the user.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "behavior": {"type": "string", "enum": ["answer", "clarify", "refuse"]},
                    "text": {"type": "string", "description": "The reply, in Portuguese."},
                },
                "required": ["behavior", "text"],
            }
        },
    }
}


class BedrockBaseline:
    def __init__(self, client: BedrockRuntimeClient, model: str, *, max_tokens: int = 600) -> None:
        self.name = f"baseline {model}"
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    @classmethod
    def for_region(cls, region: str, model: str) -> BedrockBaseline:
        config = Config(retries={"mode": "adaptive", "max_attempts": 10})
        return cls(boto3.client("bedrock-runtime", region_name=region, config=config), model)

    async def answer(self, question: str) -> Answer:
        response = await asyncio.to_thread(self._converse, question)
        usage = Usage(
            self._model, response["usage"]["inputTokens"], response["usage"]["outputTokens"]
        )
        return Answer(_reply(response), (usage,))

    def _converse(self, question: str) -> Any:
        return self._client.converse(
            modelId=self._model,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": question}]}],
            toolConfig={"tools": [REPLY_TOOL], "toolChoice": {"tool": {"name": "reply"}}},  # type: ignore[list-item]
            inferenceConfig={"maxTokens": self._max_tokens, "temperature": 0},
        )


def _reply(response: Any) -> Reply:
    """The tool call's input, or the plain text as an answer when the model wrote no call."""
    content = response["output"]["message"]["content"]
    for block in content:
        if "toolUse" in block:
            return Reply.model_validate(block["toolUse"]["input"])
    text = " ".join(block["text"] for block in content if "text" in block)
    return Reply(behavior="answer", text=text)
