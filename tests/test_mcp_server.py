"""The MCP tools, through an in-process client and a fake agent."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any

from mcp import Client

from br_stats_agent.agent.compute import Fact
from br_stats_agent.agent.graph import AgentState
from br_stats_agent.mcp_server import Agent, create_server
from br_stats_agent.search.hybrid import SearchHit


class FakeAgent:
    def __init__(self) -> None:
        self.resumed: list[tuple[str, str]] = []

    async def run(self, question: str, thread_id: str | None = None) -> AgentState:
        if "Bom Jesus" in question:
            return {
                "behavior": "clarify",
                "text": "Há mais de um município chamado Bom Jesus. Qual deles?",
                "options": ["Bom Jesus (PI)", "Bom Jesus (RS)"],
            }
        return {
            "behavior": "answer",
            "text": "Campinas tinha 1.139.047 pessoas.",
            "facts": [Fact("Campinas, 2022", Decimal(1139047), "Pessoas")],
            "points": [],
        }

    async def resume(self, thread_id: str, choice: str) -> AgentState:
        self.resumed.append((thread_id, choice))
        return {"behavior": "answer", "text": "Bom Jesus (RS) tinha 12.400 pessoas."}

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        hits = [
            SearchHit("sidra", "4709", "População residente", True, False, 1.0),
            SearchHit("sidra", "1209", "Expectativa de vida", False, False, 0.5),
        ]
        return hits[:limit]

    def describe_table(self, table_id: int) -> str | None:
        return "SIDRA table 4709: População residente" if table_id == 4709 else None


def _server(agent: FakeAgent):  # type: ignore[no-untyped-def]
    @asynccontextmanager
    async def open_agent() -> AsyncIterator[Agent]:
        yield agent

    return create_server(open_agent)


def _data(result: Any) -> Any:
    return result.structured_content


async def test_the_four_tools_are_listed_as_read_only() -> None:
    async with Client(_server(FakeAgent())) as client:
        tools = (await client.list_tools()).tools

    assert sorted(t.name for t in tools) == ["ask", "choose", "describe_table", "search_tables"]
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)


async def test_ask_returns_the_answer_with_its_evidence() -> None:
    async with Client(_server(FakeAgent())) as client:
        reply = _data(await client.call_tool("ask", {"question": "População de Campinas"}))

    assert reply["behavior"] == "answer"
    assert reply["text"] == "Campinas tinha 1.139.047 pessoas."
    assert reply["evidence"] == ["Campinas, 2022: 1139047 Pessoas"]


async def test_a_clarification_is_answered_with_choose_on_the_same_thread() -> None:
    agent = FakeAgent()
    async with Client(_server(agent)) as client:
        asked = _data(await client.call_tool("ask", {"question": "População de Bom Jesus"}))
        chosen = _data(
            await client.call_tool(
                "choose", {"thread_id": asked["thread_id"], "choice": "Bom Jesus (RS)"}
            )
        )

    assert asked["behavior"] == "clarify"
    assert asked["options"] == ["Bom Jesus (PI)", "Bom Jesus (RS)"]
    assert agent.resumed == [(asked["thread_id"], "Bom Jesus (RS)")]
    assert chosen["text"] == "Bom Jesus (RS) tinha 12.400 pessoas."


async def test_search_says_which_tables_the_agent_can_answer_from() -> None:
    async with Client(_server(FakeAgent())) as client:
        found = _data(await client.call_tool("search_tables", {"query": "população"}))

    assert [(t["id"], t["in_scope"]) for t in found["result"]] == [("4709", True), ("1209", False)]


async def test_a_table_outside_the_scope_is_an_error() -> None:
    async with Client(_server(FakeAgent())) as client:
        inside = await client.call_tool("describe_table", {"table_id": 4709})
        outside = await client.call_tool("describe_table", {"table_id": 1209})

    assert not inside.is_error
    assert outside.is_error
    assert "not in scope" in outside.content[0].text  # type: ignore[union-attr]
