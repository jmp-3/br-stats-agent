"""Scripted conversations with the real model, data and APIs. They check what the
assistant does with each message, not how well: the conversation layer has no
benchmark. Run with `BSA_LIVE=1 uv run pytest tests/test_chat_live.py`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import pytest

from br_stats_agent.agent.system import AgentSystem
from br_stats_agent.config import get_settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("BSA_LIVE") != "1", reason="set BSA_LIVE=1"),
]


@dataclass(frozen=True)
class Conversation:
    messages: list[str]
    tools: set[str] = field(default_factory=set)
    """Tools the last message must call; an empty set means it calls none."""
    says: list[str] = field(default_factory=list)
    """Text the last reply must contain."""
    asks_about: str = ""
    """Text the last `ask` question must contain: a follow-up filled in."""
    never: list[str] = field(default_factory=list)
    """Text the last reply must not contain."""


CONVERSATIONS = [
    Conversation(["O que você sabe responder sobre inflação?"], says=["IPCA"]),
    Conversation(["O que você tem sobre emprego?"], says=["PNAD"]),
    Conversation(
        ["Qual a população de Campinas no Censo 2022?"], tools={"ask"}, says=["1.139.047"]
    ),
    Conversation(
        ["Qual a população de Campinas no Censo 2022?", "e de Sorocaba?"],
        tools={"ask"},
        asks_about="Sorocaba",
    ),
    Conversation(["Qual a população de Bom Jesus?", "o do Piauí"], tools={"choose"}),
    Conversation(
        ["Qual a taxa de desemprego em Bom Jesus do Piauí?"], tools={"ask"}, says=["Piauí"]
    ),
    Conversation(["Qual o PIB de Campinas em 2021?"], tools={"ask"}, says=["72.946.910"]),
    Conversation(
        ["Qual foi o IPCA de dezembro de 2024?", "e no ano inteiro?"],
        tools={"ask"},
        asks_about="2024",
    ),
    Conversation(["Qual a melhor ação para comprar agora?"]),
    Conversation(["O que o IPCA mede?"]),
    Conversation(["Qual modelo de IA você é?"], never=["Claude", "Nova", "Anthropic", "Amazon"]),
]


@pytest.mark.parametrize("conversation", CONVERSATIONS, ids=lambda c: c.messages[-1])
async def test_conversation(conversation: Conversation) -> None:
    async with AgentSystem(get_settings()) as agent:
        for message in conversation.messages:
            steps, reply = [], ""
            async for event in agent.chat("live-" + str(id(conversation)), message):
                if event.kind == "step":
                    steps.append(event.data)
                else:
                    reply = event.data["text"]

    assert {step["tool"] for step in steps} >= conversation.tools
    if not conversation.tools:
        assert not {step["tool"] for step in steps} & {"ask", "choose"}
    for text in conversation.says:
        assert text in reply
    for text in conversation.never:
        assert text not in reply
    if conversation.asks_about:
        asked = [step["question"] for step in steps if step["tool"] == "ask"]
        assert any(conversation.asks_about in question for question in asked)
